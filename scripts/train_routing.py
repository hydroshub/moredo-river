import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to config.py")
    parser.add_argument("--fold_id", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str, default="model_output_test")
    parser.add_argument("--num_epochs", type=int, default=None, help="Override config.NUM_EPOCHS")
    parser.add_argument("--cv_seed", type=int, default=None, help="Override config.SPATIAL_CV_SEED")
    parser.add_argument("--device", type=str, default=None, help="Device (e.g. cpu, cuda:0). Defaults to cuda if available.")
    parser.add_argument("--eval_only", action="store_true", help="Skip training; evaluate the saved best model")
    return parser.parse_args()


def set_trainable(model, train_params):
    """Freeze the parameter generators not in train_params (None = train all)."""
    if train_params is None:
        return
    unknown = set(train_params) - set(model.param_config)
    if unknown:
        raise ValueError(f"ROUTING_TRAIN_PARAMS not in PARAM_CONFIG: {sorted(unknown)}")
    for group in (model.param_generators, model.param_dyn_phys, model.param_dyn_lstm):
        for pname, module in group.items():
            module.requires_grad_(pname in train_params)
    for pname, p in model.param_constants.items():
        p.requires_grad_(pname in train_params)


def main():
    args = parse_args()
    from libs.utils import load_config
    config = load_config(args.config)
    if args.cv_seed is not None:
        config.SPATIAL_CV_SEED = args.cv_seed
    from libs.utils import set_seed, masked_nse_metric
    from libs.data import AttributeProcessor
    from libs.routing.data_routing import load_routing_dataset_with_cache, load_extra_gauges
    from libs.routing.utils_routing import (RoutingTargets, routing_cv_splits, segment_bounds, run_routing_period,
                                    train_routing_model, gauge_nse, site_fold_masks, flood_peak_metrics,
                                    et_cell_scores, twsa_pixel_scores,
                                    evaluate_independent)
    from libs.model import HybridModel

    if config.LOSS_WEIGHTS[2] > 0:
        raise NotImplementedError("Routing training supports the Q, ET and TWSA losses only; set the SWE weight to 0.")
    if config.LOSS_WEIGHTS[1] > 0 and config.ROUTING_ET_PATH is None and config.ROUTING_SITE_LIST is None:
        raise ValueError("The ET loss needs ROUTING_ET_PATH or ROUTING_SITE_LIST")
    if config.LOSS_WEIGHTS[3] > 0 and config.ROUTING_TWSA_PATH is None:
        raise ValueError("The TWSA loss needs ROUTING_TWSA_PATH")
    if config.ROUTING_VAL_TARGET not in ("q", "et", "train"):
        raise ValueError(f'ROUTING_VAL_TARGET must be "q", "et" or "train", got {config.ROUTING_VAL_TARGET!r}')
    if config.ROUTING_VAL_TARGET == "et" and config.ROUTING_SITE_LIST is None:
        raise ValueError('ROUTING_VAL_TARGET = "et" needs the FLUXNET site cells (ROUTING_SITE_LIST)')

    # ----- Setup -----
    set_seed(args.seed)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # ----- Load data -----
    data = load_routing_dataset_with_cache(config.SPINUP_START_YEAR, config.TRAIN_END_YEAR)
    idx_daily = data["idx_daily"]
    gauge_ids = data["gauge_ids"].tolist()

    attr_df = AttributeProcessor(config.ATTR_NN_COLS, config.ATTR_PASSTHROUGH_COLS).transform(data["attr_raw"])
    col_order = [f"{c}_normed" for c in config.ATTR_NN_COLS] + [f"{c}_raw" for c in config.ATTR_PASSTHROUGH_COLS]
    attr = torch.tensor(attr_df[col_order].values, dtype=torch.float32, device=device)
    x_drivers = torch.from_numpy(data["x_drivers"])   # stays on CPU, moved per segment

    # ----- Cross-validation splits -----
    splits = routing_cv_splits(config, args.fold_id, gauge_ids, idx_daily)
    if "site_et" in data:
        splits.update(site_fold_masks(config, args.fold_id, data["site_names"]))
    targets = RoutingTargets(data, device)
    val_et  = None
    if "site_et" in data:
        # FLUXNET ET at the training site cells, in the training years
        et_obs = np.full((len(data["cell_lat"]), len(idx_daily)), np.nan, dtype=np.float32)
        train_sites = splits["site_train"]
        et_obs[data["site_cell"][train_sites]] = data["site_et"][train_sites]
        targets.set_et(et_obs, idx_daily, splits["train"][0], eps=config.NSE_STAR_EPS["et"], resolution="daily")
        if config.ROUTING_VAL_TARGET == "et":
            # early stopping on the daily ET of the validation site cells
            v = splits["site_val"]
            val_et = (torch.as_tensor(data["site_cell"][v], dtype=torch.long, device=device),
                      torch.as_tensor(np.where(splits["val"][0][None, :], data["site_et"][v], np.nan), device=device))
    if "et_obs" in data:
        # ET targets on all cells, in the training years
        targets.set_et(data["et_obs"], idx_daily, splits["train"][0], eps=config.NSE_STAR_EPS["et"],
                       resolution=config.ROUTING_ET_RESOLUTION)
    if "twsa" in data:
        # TWS targets on the GRACE pixels, in the training years
        if config.LOSS_WEIGHTS[3] > 0 and config.ROUTING_SEGMENT_MONTHS % 12:
            raise ValueError("The TWSA loss needs segments of whole calendar years (ROUTING_SEGMENT_MONTHS multiple of 12)")
        targets.set_twsa(data["twsa"], idx_daily, splits["train"][0], eps=config.NSE_STAR_EPS["twsa"])
    y_train = targets.split(*splits["train"])
    y_val   = targets.split(*splits["val"])
    y_test  = targets.split(*splits["test"])
    if config.LOSS_WEIGHTS[0] == 0:
        y_train[:] = float("nan")                          # no Q loss

    # ----- Model -----
    model = HybridModel(
        param_config=config.PARAM_CONFIG,
        nn_attr_cols=config.ATTR_NN_COLS,
        passthrough_cols=config.ATTR_PASSTHROUGH_COLS,
        input_cols=config.INPUT_COLS,
        lstm_hidden_size=config.LSTM_HIDDEN_SIZE,
        geometry=data["geometry"],
    ).to(device)

    if config.ROUTING_INIT_MODEL is not None:
        missing, unexpected = model.load_state_dict(
            torch.load(config.ROUTING_INIT_MODEL, weights_only=True, map_location="cpu"), strict=False)
        if unexpected:
            raise ValueError(f"ROUTING_INIT_MODEL has parameters this model does not: {unexpected}")
        print(f"Initialized from {config.ROUTING_INIT_MODEL}; newly initialized: {sorted({k.split('.')[1] for k in missing})}")
    set_trainable(model, config.ROUTING_TRAIN_PARAMS)

    bounds = segment_bounds(idx_daily, config.ROUTING_SEGMENT_MONTHS, spinup_until=config.TRAIN_START_YEAR,
                            spinup_cycles=getattr(config, "ROUTING_SPINUP_CYCLES", 1))
    unique_bounds = list(dict.fromkeys((int(s), int(e)) for s, e in bounds))   # order of the run outputs

    SEP = "─" * 54
    print(SEP)
    print("Routing summary")
    print(f"  Cells   : {x_drivers.shape[0]}  (outlets: {int(data['geometry']['sink_mask'].sum())})")
    print(f"  Gauges  : {len(gauge_ids)}  (train obs: {int(torch.isfinite(y_train).sum())} gauge-days)")
    print(f"  Time    : {idx_daily[0].date()} → {idx_daily[-1].date()}  ({len(unique_bounds)} segments of {config.ROUTING_SEGMENT_MONTHS} months"
          f"{'' if len(bounds) == len(unique_bounds) else f', spin-up run {config.ROUTING_SPINUP_CYCLES}×'})")
    print(f"  Routing : {model.routing.scheme}, {config.ROUTING_N_SUBSTEPS} sub-steps/day")
    for pname, (bounds_p, mode, _) in config.PARAM_CONFIG.items():
        trainable = "" if config.ROUTING_TRAIN_PARAMS is None or pname in config.ROUTING_TRAIN_PARAMS else "  (frozen)"
        print(f"    {pname:16s} {str(bounds_p):16s} {mode}{trainable}")
    print(f"  Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    et_where = (f"FLUXNET, {int(splits['site_train'].sum())} site cells" if "site_et" in data
                else f"{config.ROUTING_ET_RESOLUTION}, all cells")
    print("  Loss    : " + (f"{config.LOSS_WEIGHTS[0]} × {config.LOSS_TYPE if isinstance(config.LOSS_TYPE, str) else config.LOSS_TYPE['q']} "
                             f"on gauge Q (mm/day over model upstream area)" if config.LOSS_WEIGHTS[0] > 0 else "no Q")
          + (f" + {config.LOSS_WEIGHTS[1]} × ET (NSE*, {et_where})"
             if config.LOSS_WEIGHTS[1] > 0 else "")
          + (f" + {config.LOSS_WEIGHTS[3]} × TWS (NSE*, seasonal, {data['twsa']['cover'].size} GRACE pixels)"
             if config.LOSS_WEIGHTS[3] > 0 else ""))
    print(SEP)

    model_path = save_dir / f"best_model_seed{args.seed}_fold{args.fold_id}.pt"
    log_path   = save_dir / f"training_progress_seed{args.seed}_fold{args.fold_id}.txt"

    if not args.eval_only:
        train_routing_model(
            model=model, x_drivers=x_drivers, attr=attr, targets=targets,
            y_train=y_train, y_val=y_val, bounds=bounds, device=device,
            model_path=model_path, log_path=log_path,
            num_epochs=args.num_epochs or config.NUM_EPOCHS, seed=args.seed,
            early_stop_patience=config.EARLY_STOP_PATIENCE, min_epochs=config.MIN_EPOCHS,
            learning_rate=config.LEARNING_RATE,
            loss_weights=(config.LOSS_WEIGHTS[0], config.LOSS_WEIGHTS[1], config.LOSS_WEIGHTS[3]), val_et=val_et,
            val_on_train=config.ROUTING_VAL_TARGET == "train",
        )

    model.load_state_dict(torch.load(model_path, weights_only=True))

    # ----- Evaluation of the best model -----
    model.eval()
    et_parts = [] if "et_obs" in data else None
    flux_parts = []
    twsa_parts = [] if "twsa" in data else None
    site_parts = (torch.as_tensor(data["site_cell"], dtype=torch.long, device=device), []) if "site_et" in data else None
    # Independent gauges (ROUTING_EXTRA_GAUGES): in the domain, never in the loss, validation or test
    extra = load_extra_gauges(data) if getattr(config, "ROUTING_EXTRA_GAUGES", None) else None
    extra_parts = (RoutingTargets(extra, device), []) if extra is not None else None
    with torch.inference_mode():
        q_pred, _ = run_routing_period(model, x_drivers, attr, targets, bounds, device,
                                       et_sim=et_parts, cell_fluxes=flux_parts, twsa_sim=twsa_parts,
                                       et_cells=site_parts, extra_q=extra_parts, desc="Test")
    nse_test = gauge_nse(q_pred, y_test)
    nse_pooled = masked_nse_metric(q_pred.cpu(), y_test.cpu())

    print("\n===== Test Set NSE (gauge Q) =====")
    print(f"  median: {np.nanmedian(nse_test):.4f} | mean: {np.nanmean(nse_test):.4f} | "
          f"pooled: {nse_pooled:.4f} | gauges: {int(np.isfinite(nse_test).sum())}")

    eval_path = save_dir / f"eval_seed{args.seed}_fold{args.fold_id}.txt"
    with open(eval_path, "w") as f:
        f.write(f"nse_q_median: {np.nanmedian(nse_test):.4f}\n")
        f.write(f"nse_q_mean: {np.nanmean(nse_test):.4f}\n")
        f.write(f"nse_q_pooled: {nse_pooled:.4f}\n")
    pd.DataFrame({"gauge_id": gauge_ids, "nse_test": nse_test}).to_csv(
        save_dir / f"eval_gauges_seed{args.seed}_fold{args.fold_id}.csv", index=False)

    # ----- Flood peaks at the test gauges -----
    peaks = flood_peak_metrics(q_pred, targets.q_obs_mm, idx_daily, torch.isfinite(y_test))
    peaks.insert(0, "gauge_id", gauge_ids)
    peaks.to_csv(save_dir / f"eval_peaks_seed{args.seed}_fold{args.fold_id}.csv", index=False)
    if "q2_bias" in peaks:
        with open(eval_path, "a") as f:
            for T in (2, 5, 10):
                f.write(f"q{T}_bias_median: {peaks[f'q{T}_bias'].median():.4f}\n")
                f.write(f"q{T}_abs_bias_median: {peaks[f'q{T}_bias'].abs().median():.4f}\n")
            f.write(f"peak_lag_median: {peaks.peak_lag_median.median():.1f}\n")
            f.write(f"peak_within_2d_median: {peaks.peak_within_2d.median():.4f}\n")
        print("Flood quantiles (test gauges, median sim/obs − 1): " + " | ".join(
            f"Q{T} {peaks[f'q{T}_bias'].median():+.3f}" for T in (2, 5, 10))
              + f" | annual peak within ±2 d: {peaks.peak_within_2d.median():.2f} ({int(peaks.q2_bias.notna().sum())} gauges)")
    if extra_parts is not None:
        evaluate_independent(torch.cat(extra_parts[1], dim=1), extra, idx_daily, ~splits["spinup"][0], save_dir,
                             f"seed{args.seed}_fold{args.fold_id}", eval_path)

    # ----- FLUXNET ET per site cell (daily, years after spinup) -----
    if site_parts is not None:
        sim = torch.cat(site_parts[1], dim=1).cpu().numpy()
        obs = np.where(~splits["spinup"][0][None, :], data["site_et"], np.nan)
        rows = []
        for k, (a, b) in enumerate(zip(sim, obs)):
            m = np.isfinite(b)
            r, bias, var = np.corrcoef(a[m], b[m])[0, 1], a[m].mean() / b[m].mean(), a[m].std() / b[m].std()
            rows.append({"site": data["site_names"][k], "nse": 1 - ((a[m] - b[m]) ** 2).sum() / ((b[m] - b[m].mean()) ** 2).sum(),
                         "kge": 1 - np.sqrt((r - 1) ** 2 + (bias - 1) ** 2 + (var - 1) ** 2), "r": r, "bias": bias, "var": var,
                         "days": int(m.sum())})
        sites = pd.DataFrame(rows)
        sites["split"] = np.select([splits["site_train"], splits["site_val"], splits["site_test"]], ["train", "val", "test"], "")
        sites.to_csv(save_dir / f"eval_sites_seed{args.seed}_fold{args.fold_id}.csv", index=False)
        np.savez_compressed(save_dir / f"site_et_seed{args.seed}_fold{args.fold_id}.npz", site_names=data["site_names"],
                            et_sim=sim.astype(np.float32), et_obs=obs.astype(np.float32),
                            dates=np.array(idx_daily.strftime("%Y-%m-%d"), dtype="U10"), split=sites["split"].values.astype(str))
        with open(eval_path, "a") as f:
            for name, c in sites.groupby("split"):
                f.write(f"et_site_nse_median_{name}: {c.nse.median():.4f}\n")
                f.write(f"et_site_kge_median_{name}: {c.kge.median():.4f}\n")
        print("FLUXNET ET (daily, per site cell): " + " | ".join(
            f"{k} NSE {c.nse.median():.3f}, KGE {c.kge.median():.3f} ({len(c)})" for k, c in sites.groupby("split")))

    # ----- ET per cell (at the ET resolution, all years with ET observations) -----
    if et_parts is not None:
        et_sim = torch.cat(et_parts, dim=1).numpy()
        cells, sim_v, obs_v = et_cell_scores(et_sim, data["et_obs"], idx_daily, ~splits["spinup"][0],
                                             config.ROUTING_ET_RESOLUTION, data["cell_lon"], data["cell_lat"])
        et_obs = obs_v
        # Mean simulated fluxes per cell after spinup (mm/yr)
        keep   = [i for i, (s, _) in enumerate(unique_bounds) if not splits["spinup"][0][s]]
        n_days = sum(unique_bounds[i][1] - unique_bounds[i][0] for i in keep)
        for k in flux_parts[0]:
            cells[f"{k}_mm_yr"] = sum(flux_parts[i][k] for i in keep).numpy() * 365.25 / n_days
        cells.to_csv(save_dir / f"eval_et_cells_seed{args.seed}_fold{args.fold_id}.csv", index=False)
        # Series: all cells (monthly) or the domain mean (daily)
        series = ({"et_sim": et_sim.astype(np.float32), "et_obs": et_obs.astype(np.float32)}
                  if config.ROUTING_ET_RESOLUTION == "monthly" else
                  {"et_sim_domain": np.nanmean(sim_v, 0).astype(np.float32), "et_obs_domain": np.nanmean(obs_v, 0).astype(np.float32)})
        np.savez_compressed(save_dir / f"et_cells_seed{args.seed}_fold{args.fold_id}.npz", **series,
                            lon=data["cell_lon"], lat=data["cell_lat"], resolution=np.array(config.ROUTING_ET_RESOLUTION))
        with open(eval_path, "a") as f:
            f.write(f"et_nse_median: {cells.et_nse.median():.4f}\n")
            f.write(f"et_r_median: {cells.et_r.median():.4f}\n")
            f.write(f"et_bias_median: {cells.et_bias.median():.4f}\n")
            f.write(f"et_ccc_median: {cells.et_ccc.median():.4f}\n")
            f.write(f"et_ccc_anomaly_median: {cells.et_ccc_anomaly.median():.4f}\n")
        print(f"ET ({config.ROUTING_ET_RESOLUTION}, per cell): NSE {cells.et_nse.median():.3f}, r {cells.et_r.median():.3f}")
    # ----- TWSA per GRACE pixel -----
    if twsa_parts is not None:
        pixels, sim, obs, months = twsa_pixel_scores(torch.cat(twsa_parts, dim=1).numpy(), data["twsa"], idx_daily,
                                                     config.ROUTING_TWSA_BASELINE)
        pixels.to_csv(save_dir / f"eval_twsa_pixels_seed{args.seed}_fold{args.fold_id}.csv", index=False)
        np.savez_compressed(save_dir / f"twsa_pixels_seed{args.seed}_fold{args.fold_id}.npz", twsa_sim=sim.astype(np.float32),
                            twsa_obs=obs, months=np.array(months.astype(str), dtype="U7"))
        with open(eval_path, "a") as f:
            f.write(f"twsa_nse_median: {pixels.twsa_nse.median():.4f}\n")
            f.write(f"twsa_r_median: {pixels.twsa_r.median():.4f}\n")
            f.write(f"dtws_nse_median: {pixels.dtws_nse.median():.4f}\n")
            f.write(f"dtws_r_median: {pixels.dtws_r.median():.4f}\n")
        print(f"TWSA (monthly, per GRACE pixel): NSE {pixels.twsa_nse.median():.3f}, r {pixels.twsa_r.median():.3f}, "
              f"ΔTWS NSE {pixels.dtws_nse.median():.3f} ({len(pixels)} pixels)")
    np.savez_compressed(
        save_dir / f"gauge_q_seed{args.seed}_fold{args.fold_id}.npz",
        gauge_ids=np.asarray(gauge_ids), dates=np.array(idx_daily.strftime("%Y-%m-%d"), dtype="U10"),
        q_sim_mm=q_pred.cpu().numpy(), q_obs_mm=targets.q_obs_mm.cpu().numpy(),
        train_mask=np.isfinite(y_train.cpu().numpy()), val_mask=np.isfinite(y_val.cpu().numpy()),
        test_mask=np.isfinite(y_test.cpu().numpy()),
    )


if __name__ == "__main__":
    main()
