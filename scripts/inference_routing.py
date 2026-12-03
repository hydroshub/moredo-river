"""Forward run of a trained model with routing; parameters not in the checkpoint keep their config value."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to config.py")
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--cv_seed", type=int, default=None, help="Override config.SPATIAL_CV_SEED (as in training)")
    parser.add_argument("--output_dir", type=str, default="routing_outputs")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--override", nargs="*", default=[], metavar="KEY=VALUE",
                        help="config settings as Python literals, e.g. ROUTING_SEGMENT_MONTHS=3")
    parser.add_argument("--cell_daily_min_area", type=float, default=None,
                        help="Also save the daily routed discharge of the cells with at least this upstream area (km²)")
    parser.add_argument("--swe_monthly", action="store_true",
                        help="Also save the monthly mean snow water equivalent (mm) of all cells (cell_swe_monthly_*.npz)")
    parser.add_argument("--tws_cells", type=str, default=None,
                        help="npz with lon / lat arrays: also save the daily TWS (mm) of the domain cells at these centres")
    args = parser.parse_args()

    import ast
    from libs.utils import load_config
    config = load_config(args.config)
    for item in args.override:
        key, value = item.split("=", 1)
        setattr(config, key, ast.literal_eval(value))
        print(f"Override: {key} = {getattr(config, key)!r}")
    if args.cv_seed is not None:
        config.SPATIAL_CV_SEED = args.cv_seed
    from libs.data import AttributeProcessor
    from libs.routing.data_routing import load_routing_dataset_with_cache, load_extra_gauges, use_training_domain_attributes
    from libs.routing.utils_routing import (RoutingTargets, routing_cv_splits, segment_bounds, run_routing_period, gauge_nse,
                                    evaluate_independent, et_cell_scores, twsa_pixel_scores)
    from libs.model import HybridModel

    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ----- Data -----
    data = load_routing_dataset_with_cache(config.SPINUP_START_YEAR, config.TRAIN_END_YEAR)
    # Extended domain: the cells of the training domain keep their training attributes
    n_cells, n_changed = use_training_domain_attributes(data, config.SPINUP_START_YEAR, config.TRAIN_END_YEAR)
    if n_cells:
        print(f"Extended domain: {n_cells} cells of the training domain take its attributes ({n_changed} differed)")
    idx_daily = data["idx_daily"]
    gauge_ids = data["gauge_ids"].tolist()
    attr_df = AttributeProcessor(config.ATTR_NN_COLS, config.ATTR_PASSTHROUGH_COLS).transform(data["attr_raw"])
    col_order = [f"{c}_normed" for c in config.ATTR_NN_COLS] + [f"{c}_raw" for c in config.ATTR_PASSTHROUGH_COLS]
    attr = torch.tensor(attr_df[col_order].values, dtype=torch.float32, device=device)
    x_drivers = torch.from_numpy(data["x_drivers"])

    targets = RoutingTargets(data, device)
    targets.set_upstream(data["geometry"])

    # ----- Model -----
    model = HybridModel(
        param_config=config.PARAM_CONFIG,
        nn_attr_cols=config.ATTR_NN_COLS,
        passthrough_cols=config.ATTR_PASSTHROUGH_COLS,
        input_cols=config.INPUT_COLS,
        lstm_hidden_size=config.LSTM_HIDDEN_SIZE,
        geometry=data["geometry"],
    ).to(device)
    model_path = Path(args.model_dir) / f"best_model_seed{args.seed}_fold{args.fold}.pt"
    missing, unexpected = model.load_state_dict(torch.load(model_path, weights_only=True, map_location="cpu"), strict=False)
    if unexpected:
        raise ValueError(f"{model_path} has parameters this model does not: {unexpected}")
    untrained = sorted({k.split('.')[1] for k in missing if k.startswith(("param_generators.", "param_dyn"))})
    if untrained:
        raise ValueError(f"{model_path} has no weights for the parameters {untrained} of this config (they would stay "
                         f"randomly initialised); was it trained with another PARAM_CONFIG?")
    print(f"Loaded {model_path}; not in checkpoint (config value used): {sorted({k.split('.')[1] for k in missing})}")
    model.eval()

    # ----- Forward run -----
    bounds = segment_bounds(idx_daily, config.ROUTING_SEGMENT_MONTHS, spinup_until=config.TRAIN_START_YEAR,
                            spinup_cycles=getattr(config, "ROUTING_SPINUP_CYCLES", 1))
    unrouted_parts, cell_sums = [], []
    # Independent gauges (ROUTING_EXTRA_GAUGES): in the domain, never in the loss, validation or test
    extra = load_extra_gauges(data) if getattr(config, "ROUTING_EXTRA_GAUGES", None) else None
    extra_parts = (RoutingTargets(extra, device), []) if extra is not None else None
    # Gridded ET (ROUTING_ET_PATH) and GRACE TWSA (ROUTING_TWSA_PATH), when loaded: evaluation only, all CV years
    active = np.asarray(idx_daily.year >= config.TRAIN_START_YEAR)
    et_parts = [] if "et_obs" in data else None
    twsa_parts = [] if "twsa" in data else None
    if et_parts is not None:
        targets.set_et(data["et_obs"], idx_daily, active, resolution=config.ROUTING_ET_RESOLUTION)
    if twsa_parts is not None:
        targets.set_twsa(data["twsa"], idx_daily, active)
    daily_parts = None
    if args.cell_daily_min_area is not None:
        daily_cells = np.flatnonzero(np.asarray(data["geometry"]["upstream_area_m2"]) / 1e6 >= args.cell_daily_min_area)
        daily_parts = (torch.as_tensor(daily_cells, device=device), [])
    tws_parts = None
    if args.tws_cells is not None:
        req = np.load(args.tws_cells)
        rlon, rlat = np.asarray(req["lon"], float).ravel(), np.asarray(req["lat"], float).ravel()
        dist = np.hypot(data["cell_lon"][None, :] - rlon[:, None], data["cell_lat"][None, :] - rlat[:, None])
        tws_cells = np.argmin(dist, axis=1)
        if dist[np.arange(len(rlon)), tws_cells].max() > 0.01:
            raise ValueError(f"{args.tws_cells}: centres without a domain cell within 0.01°")
        tws_parts = (torch.as_tensor(tws_cells, device=device), [])
    swe_parts = [] if args.swe_monthly else None
    with torch.inference_mode():
        q_routed, _ = run_routing_period(model, x_drivers, attr, targets, bounds, device,
                                         q_unrouted=unrouted_parts, q_cell_sum=cell_sums, extra_q=extra_parts,
                                         et_sim=et_parts, twsa_sim=twsa_parts, q_cells=daily_parts, tws_cells=tws_parts,
                                         swe_sim=swe_parts, desc="Forward")
    q_unrouted = torch.cat(unrouted_parts, dim=1)

    # Mean routed discharge per cell over the CV years
    unique_bounds = list(dict.fromkeys((int(s), int(e)) for s, e in bounds))   # order of the run outputs
    in_cv = [idx_daily[s].year >= config.TRAIN_START_YEAR for s, _ in unique_bounds]
    n_days = sum(e - s for (s, e), keep in zip(unique_bounds, in_cv) if keep)
    q_cell_mean = sum(q for q, keep in zip(cell_sums, in_cv) if keep) / n_days

    # ----- Scores: test split of this fold, and all CV years -----
    cv_splits = routing_cv_splits(config, args.fold, gauge_ids, idx_daily, verbose=False)
    test_time, test_gauges = cv_splits["test"]
    splits = {"test": cv_splits["test"], "all": (~cv_splits["spinup"][0], np.ones(len(gauge_ids), dtype=bool))}
    years = {k: f"{idx_daily[m].year.min()}–{idx_daily[m].year.max()}" for k, (m, _) in splits.items()}

    table = {"gauge_id": gauge_ids, "area_km2": data["gauge_area_m2"] / 1e6}
    print("\n===== Gauge Q NSE (median over gauges) =====")
    for split, mask in splits.items():
        y = targets.split(*mask)
        for name, q in (("routed", q_routed), ("unrouted", q_unrouted)):
            nse = gauge_nse(q, y)
            table[f"nse_{name}_{split}"] = nse
            print(f"  {split:4s} ({years[split]}) {name:8s}: median {np.nanmedian(nse):.4f} | "
                  f"mean {np.nanmean(nse):.4f} | gauges {int(np.isfinite(nse).sum())}")

    tag = f"seed{args.seed}_fold{args.fold}"
    pd.DataFrame(table).to_csv(out_dir / f"eval_gauges_{tag}.csv", index=False)
    np.savez_compressed(
        out_dir / f"gauge_q_{tag}.npz",
        gauge_ids=np.asarray(gauge_ids), dates=np.array(idx_daily.strftime("%Y-%m-%d"), dtype="U10"),
        q_routed_mm=q_routed.cpu().numpy(), q_unrouted_mm=q_unrouted.cpu().numpy(),
        q_obs_mm=targets.q_obs_mm.cpu().numpy(), test_mask=test_time, test_gauges=test_gauges,
    )
    geo = data["geometry"]
    np.savez_compressed(
        out_dir / f"cell_q_{tag}.npz",
        cell_lon=data["cell_lon"], cell_lat=data["cell_lat"],
        downstream_idx=geo["downstream_idx"].numpy(), sink_mask=geo["sink_mask"].numpy(),
        upstream_area_km2=np.asarray(geo["upstream_area_m2"]) / 1e6,
        q_mean_m3s=q_cell_mean.cpu().numpy(), gauge_ids=np.asarray(gauge_ids), gauge_cell=data["gauge_cell"],
        period=np.array(f"{config.TRAIN_START_YEAR}–{config.TRAIN_END_YEAR}"),
    )
    print(f"\nSaved {out_dir}/eval_gauges_{tag}.csv, gauge_q_{tag}.npz and cell_q_{tag}.npz")
    if daily_parts is not None:                                                     # daily discharge, CV years
        keep = [q for q, k in zip(daily_parts[1], in_cv) if k]
        days = np.concatenate([np.arange(s, e) for (s, e), k in zip(unique_bounds, in_cv) if k])
        np.savez(out_dir / f"cell_q_daily_{tag}.npz", cells=daily_cells, dates=np.array(idx_daily[days].strftime("%Y-%m-%d"), dtype="U10"),
                 q_m3s=torch.cat(keep, dim=1).numpy().astype(np.float16))
        print(f"Saved {out_dir}/cell_q_daily_{tag}.npz: {len(daily_cells)} cells ≥ {args.cell_daily_min_area:g} km², {len(days)} days")
    if tws_parts is not None:                                                       # daily TWS of the requested cells, all days
        np.savez(out_dir / f"cell_tws_daily_{tag}.npz", cells=tws_cells, lon=data["cell_lon"][tws_cells], lat=data["cell_lat"][tws_cells],
                 dates=np.array(idx_daily[np.concatenate([np.arange(s, e) for s, e in unique_bounds])].strftime("%Y-%m-%d"), dtype="U10"),
                 tws_mm=torch.cat(tws_parts[1], dim=1).numpy().astype(np.float32))
        print(f"Saved {out_dir}/cell_tws_daily_{tag}.npz: {len(tws_cells)} cells")
    if swe_parts is not None:                                                       # monthly mean SWE of all cells
        days = idx_daily[np.concatenate([np.arange(s, e) for s, e in unique_bounds])]
        month = days.to_period("M")
        swe = torch.cat(swe_parts, dim=1).float().numpy()
        months = pd.PeriodIndex(sorted(set(month)), freq="M")
        swe_m = np.stack([swe[:, month == m].mean(axis=1) for m in months], axis=1).astype(np.float32)
        np.savez_compressed(out_dir / f"cell_swe_monthly_{tag}.npz", cell_lon=data["cell_lon"], cell_lat=data["cell_lat"],
                            months=np.array([str(m) for m in months]), swe_mm=swe_m)
        print(f"Saved {out_dir}/cell_swe_monthly_{tag}.npz: {swe_m.shape[0]} cells, {swe_m.shape[1]} months")
    if et_parts is not None:
        cells, sim, obs = et_cell_scores(torch.cat(et_parts, dim=1).numpy(), data["et_obs"], idx_daily, active,
                                         config.ROUTING_ET_RESOLUTION, data["cell_lon"], data["cell_lat"])
        cells["et_sim_mm_yr"] = np.nanmean(sim, axis=1) * 365.25
        cells["et_obs_mm_yr"] = np.nanmean(obs, axis=1) * 365.25
        cells.to_csv(out_dir / f"eval_et_cells_{tag}.csv", index=False)
        if config.ROUTING_ET_RESOLUTION == "monthly":                     # mean seasonal cycle per cell (12 months)
            month = np.arange(sim.shape[1]) % 12 if idx_daily[0].month == 1 else None
            if month is not None:
                clim = lambda v: np.stack([np.nanmean(v[:, month == m], axis=1) for m in range(12)], axis=1).astype(np.float32)
                np.savez_compressed(out_dir / f"et_clim_{tag}.npz", et_sim=clim(sim), et_obs=clim(obs),
                                    lon=data["cell_lon"], lat=data["cell_lat"])
        print(f"ET ({config.ROUTING_ET_RESOLUTION}, {int(cells.et_nse.notna().sum())} cells): NSE median "
              f"{cells.et_nse.median():.3f}, CCC of anomalies {cells.et_ccc_anomaly.median():.3f} → {out_dir}/eval_et_cells_{tag}.csv")
    if twsa_parts is not None:
        pixels, _, _, _ = twsa_pixel_scores(torch.cat(twsa_parts, dim=1).cpu().numpy(), data["twsa"], idx_daily,
                                            config.ROUTING_TWSA_BASELINE)
        pixels.to_csv(out_dir / f"eval_twsa_pixels_{tag}.csv", index=False)
        print(f"TWSA ({len(pixels)} GRACE pixels): NSE median {pixels.twsa_nse.median():.3f} → {out_dir}/eval_twsa_pixels_{tag}.csv")
    if extra_parts is not None:
        evaluate_independent(torch.cat(extra_parts[1], dim=1), extra, idx_daily,
                             np.asarray(idx_daily.year >= config.TRAIN_START_YEAR), out_dir, tag)
        print(f"Saved {out_dir}/eval_independent_{tag}.csv and gauge_q_independent_{tag}.npz")


if __name__ == "__main__":
    main()
