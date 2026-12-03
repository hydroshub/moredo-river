"""Routing training and evaluation: whole domain as one batch, Q loss at the gauges (mm/day)."""
import importlib.util
import os
import sys
import numpy as np
import torch
from tqdm import tqdm

from libs.utils import set_seed, target_loss, basin_target_stats, masked_nse_metric, masked_nse_star_loss


class RoutingTargets:
    """Gauge cells and observed Q (mm/day) of one routing domain."""
    def __init__(self, data, device):
        cells = torch.as_tensor(data["gauge_cell"], dtype=torch.long)
        self.cell      = cells.clamp(min=0).to(device)   # [G, k]
        self.cell_mask = (cells >= 0).float().to(device)  # [G, k]
        self.to_mm     = torch.as_tensor(86400.0 * 1000.0 / data["gauge_area_m2"], dtype=torch.float32, device=device)
        self.q_obs_mm  = torch.as_tensor(data["q_obs"], dtype=torch.float32, device=device) * self.to_mm[:, None]

    def gauge_q(self, q_routed):
        # q_routed [C, L, 1] m³/s → [G, L] mm/day
        q = q_routed[:, :, 0][self.cell]
        return (q * self.cell_mask[:, :, None]).sum(dim=1) * self.to_mm[:, None]

    def set_upstream(self, geometry):
        # Area weights [G, C] of each gauge's upstream cells, for gauge_q_unrouted
        from libs.routing.river_network import delineate_upstream
        down = geometry["downstream_idx"]
        area = geometry["cell_area_m2"].to(self.to_mm.device)
        rows = []
        for cells, mask in zip(self.cell.cpu(), self.cell_mask.cpu()):
            seed = torch.zeros(down.numel(), dtype=torch.bool)
            seed[cells[mask > 0]] = True
            rows.append(delineate_upstream(down, seed))
        upstream = torch.stack(rows).float().to(area.device)
        self.upstream = upstream * area[None, :] / (upstream * area[None, :]).sum(dim=1, keepdim=True)

    def gauge_q_unrouted(self, q_total):
        # Upstream runoff of the same day: q_total [C, L, 1] → [G, L] mm/day
        return self.upstream @ q_total[:, :, 0]

    def set_et(self, et_obs, idx_daily, time_mask, eps=0.1, resolution="daily"):
        """ET targets per cell (mm/day), NaN outside time_mask: daily [C, T] or monthly means [C, M]; loss: per-cell NSE*."""
        device = self.to_mm.device
        if resolution == "daily":
            obs = np.where(np.asarray(time_mask)[None, :], et_obs, np.nan).astype(np.float32)
            step = np.arange(len(idx_daily))
        elif resolution == "monthly":
            obs, step = monthly_mean(et_obs, idx_daily, time_mask)
        else:
            raise ValueError(f"Unknown ROUTING_ET_RESOLUTION: '{resolution}'. Expected 'daily' or 'monthly'.")
        self.et_obs   = torch.as_tensor(obs, device=device)
        self.et_stats = tuple(v.to(device) for v in basin_target_stats(torch.as_tensor(obs)))
        self.et_step  = torch.as_tensor(step, device=device)     # day → column of et_obs
        self.et_eps   = eps

    def et_columns(self, s, e):
        # Columns [c0, c1) of et_obs covered by days s:e
        return int(self.et_step[s]), int(self.et_step[e - 1]) + 1

    def et_series(self, et, s, e):
        # Simulated daily ET [C, L, 1] of days s:e → [C, c1 − c0] at the ET resolution
        c0, c1 = self.et_columns(s, e)
        local = self.et_step[s:e] - c0
        n = torch.bincount(local, minlength=c1 - c0).to(et.dtype)
        return torch.zeros(et.shape[0], c1 - c0, device=et.device, dtype=et.dtype).index_add(1, local, et[:, :, 0]) / n

    def et_loss(self, et, s, e):
        sim = self.et_series(et, s, e)
        c0, c1 = self.et_columns(s, e)
        obs = self.et_obs[:, c0:c1]
        return masked_nse_star_loss(sim, obs, eps=self.et_eps, basin_stats=self.et_stats)

    def has_et(self, s, e):
        if getattr(self, "et_obs", None) is None:
            return False
        c0, c1 = self.et_columns(s, e)
        return bool(torch.isfinite(self.et_obs[:, c0:c1]).any())

    def set_twsa(self, twsa, idx_daily, time_mask, eps=1.0, min_months=6):
        """TWSA targets per GRACE pixel [P, M], NaN outside time_mask.
        Anomaly from the calendar-year mean; years with < min_months GRACE months are dropped."""
        device = self.to_mm.device
        self.twsa_cells   = torch.as_tensor(twsa["cell"], dtype=torch.long, device=device)      # cell → pixel pairs
        self.twsa_pixel   = torch.as_tensor(twsa["pixel"], dtype=torch.long, device=device)
        self.twsa_weight  = torch.as_tensor(twsa["weight"], dtype=torch.float32, device=device)
        self.twsa_n_pixel = len(twsa["cover"])
        months = np.asarray((idx_daily.year - idx_daily.year[0]) * 12 + idx_daily.month - idx_daily.month[0])
        self.twsa_step = torch.as_tensor(months, device=device)                                 # day → month
        first = np.unique(months, return_index=True)[1]
        self.twsa_year = torch.as_tensor(np.asarray(idx_daily.year[first]), device=device)       # month → calendar year
        in_train = np.array([np.asarray(time_mask)[months == m].any() for m in range(months.max() + 1)])
        obs = np.where(in_train, twsa["twsa_obs"], np.nan)
        year = idx_daily.year[np.unique(months, return_index=True)[1]]
        target = np.full_like(obs, np.nan)
        for y in np.unique(year):
            o = obs[:, year == y]
            ok = np.isfinite(o).sum(axis=1) >= min_months
            target[np.ix_(ok, year == y)] = o[ok] - np.nanmean(o[ok], axis=1, keepdims=True)
        self.twsa_target = torch.as_tensor(target.astype(np.float32), device=device)
        self.twsa_stats  = tuple(v.to(device) for v in basin_target_stats(self.twsa_target.cpu()))
        self.twsa_eps    = eps

    def twsa_months(self, s, e):
        # Months [m0, m1) covered by days s:e
        return int(self.twsa_step[s]), int(self.twsa_step[e - 1]) + 1

    def twsa_monthly(self, tws, s, e):
        # Daily TWS [C, L, 1] (mm) of days s:e → monthly mean TWS per pixel [P, m1 − m0]
        m0, m1 = self.twsa_months(s, e)
        pixel_daily = torch.zeros(self.twsa_n_pixel, e - s, device=tws.device, dtype=tws.dtype).index_add(
            0, self.twsa_pixel, tws[self.twsa_cells, :, 0] * self.twsa_weight[:, None])
        local = self.twsa_step[s:e] - m0
        n = torch.bincount(local, minlength=m1 - m0).to(tws.dtype)
        return torch.zeros(self.twsa_n_pixel, m1 - m0, device=tws.device, dtype=tws.dtype).index_add(1, local, pixel_daily) / n

    def has_twsa(self, s, e):
        if getattr(self, "twsa_target", None) is None:
            return False
        m0, m1 = self.twsa_months(s, e)
        return bool(torch.isfinite(self.twsa_target[:, m0:m1]).any())

    def twsa_loss(self, tws_monthly, s, e):
        m0, m1 = self.twsa_months(s, e)
        obs = self.twsa_target[:, m0:m1]
        # Subtract the yearly mean over the observed months
        valid = torch.isfinite(obs).to(tws_monthly.dtype)
        year  = self.twsa_year[m0:m1] - self.twsa_year[m0]
        n_y   = int(year[-1]) + 1
        zeros = torch.zeros(tws_monthly.shape[0], n_y, device=tws_monthly.device, dtype=tws_monthly.dtype)
        mean  = zeros.index_add(1, year, tws_monthly * valid) / zeros.index_add(1, year, valid).clamp(min=1)
        sim   = tws_monthly - mean[:, year]
        return masked_nse_star_loss(sim, obs, eps=self.twsa_eps, basin_stats=self.twsa_stats)

    def split(self, time_mask, gauge_mask=None):
        # Observed Q [G, T], NaN outside the split
        y = self.q_obs_mm.clone()
        y[:, ~torch.as_tensor(time_mask, device=y.device)] = float("nan")
        if gauge_mask is not None:
            y[~torch.as_tensor(gauge_mask, device=y.device)] = float("nan")
        return y


def routing_cv_splits(config, fold, gauge_ids, idx_daily, verbose=True):
    """CV splits → {train/val/test/spinup: (time_mask [T], gauge_mask [G])}. Temporal splits years, spatial splits gauges."""
    from libs.data import RandomSpatialCV, PredefinedSpatialCV, TimeBlockCV
    spinup_until = int(config.TRAIN_START_YEAR)
    if config.CV_MODE == "spatial":
        if config.SPATIAL_CV_METHOD == "random":
            cv = RandomSpatialCV(gauge_ids, num_folds=config.NUM_FOLDS, spinup_until=spinup_until, seed=config.SPATIAL_CV_SEED)
        else:
            spec = importlib.util.spec_from_file_location("cv_folds", os.path.abspath(config.SPATIAL_CV_METHOD))
            fold_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(fold_module)
            cv = PredefinedSpatialCV(gauge_ids, fold_dict=fold_module.FOLD_DICT, spinup_until=spinup_until,
                                     train_dict=getattr(fold_module, "TRAIN_DICT", None))
    elif config.CV_MODE == "temporal":
        cv = TimeBlockCV(years=idx_daily.year, num_folds=config.NUM_FOLDS, spinup_until=spinup_until)
    else:
        raise ValueError(f"Unknown CV_MODE: '{config.CV_MODE}'. Expected 'spatial' or 'temporal'.")
    if verbose:
        cv.print_summary(fold, gauge_ids, idx_daily)

    mask_daily = cv.get_full_mask_dict(fold, idx_daily)
    if config.CV_MODE == "spatial":
        gauge_splits = cv.get_splits(fold)
        gauge_mask = {k: np.isin(gauge_ids, gauge_splits[k]) for k in ("train", "val", "test")}
    else:
        gauge_mask = {k: np.ones(len(gauge_ids), dtype=bool) for k in ("train", "val", "test")}
    splits = {k: (mask_daily[f"{k}_mask"], gauge_mask[k]) for k in ("train", "val", "test")}
    splits["spinup"] = (mask_daily["spinup_mask"], np.ones(len(gauge_ids), dtype=bool))
    return splits


def monthly_mean(values, idx_daily, time_mask=None):
    """Daily [C, T] → (monthly means [C, M], month index per day [T]); NaN for incomplete or masked months."""
    month = np.asarray(idx_daily.year * 12 + idx_daily.month - 1)
    month = month - month[0]
    n_months = int(month[-1]) + 1
    days = np.bincount(month, minlength=n_months)
    v = np.asarray(values, dtype=np.float32)
    sums   = np.zeros((v.shape[0], n_months), dtype=np.float32)
    counts = np.zeros((v.shape[0], n_months), dtype=np.float32)
    np.add.at(sums.T, month, np.nan_to_num(v).T)
    np.add.at(counts.T, month, np.isfinite(v).T.astype(np.float32))
    complete = counts == days
    if time_mask is not None:
        complete &= (np.bincount(month, weights=np.asarray(time_mask, dtype=float), minlength=n_months) == days)
    return np.where(complete, sums / np.maximum(counts, 1), np.nan).astype(np.float32), month


def site_fold_masks(config, fold, site_names):
    """Train/val/test masks [S] of FLUXNET site cells from ROUTING_SITE_FOLDS.
    Val cells only with ROUTING_VAL_TARGET "et" (random non-test cells)."""
    test = np.zeros(len(site_names), dtype=bool)
    if config.ROUTING_SITE_FOLDS is not None:
        spec = importlib.util.spec_from_file_location("site_folds", os.path.abspath(config.ROUTING_SITE_FOLDS))
        fold_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fold_module)
        test_sites = set(fold_module.FOLD_DICT[fold])
        test = np.array([any(n in test_sites for n in names.split("+")) for names in site_names])
    val = np.zeros_like(test)
    if getattr(config, "ROUTING_VAL_TARGET", "q") == "et":
        rest = np.flatnonzero(~test)
        np.random.default_rng(config.SPATIAL_CV_SEED + fold).shuffle(rest)
        val[rest[:config.ROUTING_SITE_VAL]] = True
    print(f">> Site cells (FLUXNET ET)  train: {int((~test & ~val).sum())} | val: {int(val.sum())} | test: {int(test.sum())}")
    return {"site_train": ~test & ~val, "site_val": val, "site_test": test}


def segment_bounds(idx_daily, months, spinup_until=None, spinup_cycles=1):
    """(start, end) day indices of segments of `months` calendar months.
    Aligned to January of spinup_until; spin-up segments repeated spinup_cycles times."""
    month = np.asarray(idx_daily.year * 12 + (idx_daily.month - 1))
    if spinup_until is not None:
        month = month - spinup_until * 12
    key = month // months
    _, starts = np.unique(key, return_index=True)
    bounds = list(zip(starts, list(starts[1:]) + [len(idx_daily)]))
    if spinup_until is not None and spinup_cycles > 1:
        spin = [b for b in bounds if idx_daily[b[1] - 1].year < spinup_until]
        bounds = spin * (spinup_cycles - 1) + bounds
    return bounds


def run_routing_period(model, x_drivers, attr, targets, bounds, device,
                       y_train=None, optimizer=None, grad_clip=10.0, stats=None, loss_weights=(1.0, 0.0, 0.0),
                       q_unrouted=None, q_cell_sum=None, et_sim=None, cell_fluxes=None, twsa_sim=None,
                       et_cells=None, extra_q=None, q_cells=None, tws_cells=None, swe_sim=None, desc="Routing"):
    """Run the domain segment by segment (TBPTT); with an optimizer, one step per segment with targets.
    loss_weights = (w_q, w_et, w_twsa). Optional collectors, appended once per segment:
      q_unrouted: unrouted gauge Q; q_cell_sum: per-cell sum of q_routed
      et_sim: ET per cell at the ET resolution; twsa_sim: monthly TWS per GRACE pixel
      cell_fluxes: per-cell segment sums of et and q_total
      et_cells / q_cells / tws_cells: (cells [S], list) → daily ET / routed Q (m³/s) / TWS (mm) [S, L]
      extra_q: (RoutingTargets, list) → Q [G', L] at other gauges; swe_sim: daily SWE [C, L] (mm)
    Returns (gauge Q [G, T], per-step losses (total, q, et, twsa))."""
    state_keys = set(model.init_states(x_drivers.shape[0], device=device).keys())
    diag_keys  = set(model.init_diagnos(1, device=device).keys())
    states, diagnos, hidden = None, None, None
    q_parts, step_losses = [], []
    use_twsa = getattr(targets, "twsa_target", None) is not None

    last = {(int(s), int(e)): i for i, (s, e) in enumerate(bounds)}
    for i, (s, e) in enumerate(tqdm(bounds, desc=desc, unit="seg", file=sys.stderr, leave=False)):
        final    = last[(int(s), int(e))] == i
        x_seq = torch.cat([x_drivers[:, s:e].to(device),
                           attr[:, None, :].expand(-1, e - s, -1)], dim=-1)
        y_seg    = y_train[:, s:e] if y_train is not None else None
        has_q    = y_seg is not None and bool(torch.isfinite(y_seg).any())
        has_et   = optimizer is not None and loss_weights[1] > 0 and targets.has_et(s, e)
        has_twsa = optimizer is not None and loss_weights[2] > 0 and targets.has_twsa(s, e)
        update   = final and optimizer is not None and (has_q or has_et or has_twsa)

        with torch.set_grad_enabled(update):
            out = model(x_seq, states=states, diagnos=diagnos, hidden=hidden)
            q_gauge = targets.gauge_q(out["fluxes"]["q_routed"])
            if use_twsa:
                tws_pixel = targets.twsa_monthly(out["diagnos"]["S_TWS"], s, e)

        if update:
            loss_q    = target_loss("q", q_gauge, y_seg, basin_stats=stats) if has_q else None
            loss_et   = targets.et_loss(out["fluxes"]["et"], s, e) if has_et else None
            loss_twsa = targets.twsa_loss(tws_pixel, s, e) if has_twsa else None
            loss = sum(w * l for w, l in zip(loss_weights, (loss_q, loss_et, loss_twsa)) if l is not None)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            step_losses.append(tuple(np.nan if l is None else l.item() for l in (loss, loss_q, loss_et, loss_twsa)))

        if not final:                                  # repeated spin-up pass
            states  = {k: v[:, -1, :].detach() for k, v in out["states"].items()  if k in state_keys}
            diagnos = {k: v[:, -1, :].detach() for k, v in out["diagnos"].items() if k in diag_keys}
            hidden  = {k: (h.detach(), c.detach()) for k, (h, c) in out["hidden"].items()}
            del out
            continue

        if use_twsa and twsa_sim is not None:
            twsa_sim.append(tws_pixel.detach().cpu())

        q_parts.append(q_gauge.detach())
        if q_unrouted is not None:
            q_unrouted.append(targets.gauge_q_unrouted(out["fluxes"]["q_total"]).detach())
        if q_cell_sum is not None:
            q_cell_sum.append(out["fluxes"]["q_routed"][:, :, 0].sum(dim=1).detach())
        if et_sim is not None:
            et_sim.append(targets.et_series(out["fluxes"]["et"], s, e).detach().cpu())
        if et_cells is not None:
            et_cells[1].append(out["fluxes"]["et"][et_cells[0], :, 0].detach())
        if extra_q is not None:
            extra_q[1].append(extra_q[0].gauge_q(out["fluxes"]["q_routed"]).detach())
        if q_cells is not None:
            q_cells[1].append(out["fluxes"]["q_routed"][q_cells[0], :, 0].detach().cpu())
        if tws_cells is not None:
            tws_cells[1].append(out["diagnos"]["S_TWS"][tws_cells[0], :, 0].detach().cpu())
        if swe_sim is not None:
            swe_sim.append((out["states"]["S_SNOW"] + out["states"]["S_MELTWATER"])[:, :, 0].detach().to(torch.float16).cpu())
        if cell_fluxes is not None:
            cell_fluxes.append({k: out["fluxes"][k][:, :, 0].sum(dim=1).detach().cpu()
                                for k in ("et", "q_total")})
        states  = {k: v[:, -1, :].detach() for k, v in out["states"].items()  if k in state_keys}
        diagnos = {k: v[:, -1, :].detach() for k, v in out["diagnos"].items() if k in diag_keys}
        hidden  = {k: (h.detach(), c.detach()) for k, (h, c) in out["hidden"].items()}
        del out

    return torch.cat(q_parts, dim=1), step_losses


def train_routing_model(model, x_drivers, attr, targets, y_train, y_val, bounds, device,
                        model_path, log_path, num_epochs=100, seed=42, early_stop_patience=10,
                        learning_rate=1e-2, grad_clip=10.0, loss_weights=(1.0, 0.0, 0.0), val_et=None, min_epochs=1,
                        val_on_train=False):
    """TBPTT training with early stopping on gauge Q (y_val), ET of val_et = (cells [S], ET [S, T]),
    or the training loss (val_on_train)."""
    set_seed(seed)
    model.to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    # Per-gauge stats for NSE*
    stats = basin_target_stats(y_train)

    best_val_loss = float("inf")
    no_improve_epochs = 0

    for epoch in range(1, num_epochs + 1):
        # -----
        # Training phase
        # -----
        model.train()
        _, step_losses = run_routing_period(model, x_drivers, attr, targets, bounds, device,
                                            y_train=y_train, optimizer=optimizer, grad_clip=grad_clip,
                                            stats=stats, loss_weights=loss_weights, desc=f"Epoch {epoch} train")
        train_loss, train_q, train_et, train_twsa = (np.nanmean(v) if np.isfinite(v).any() else np.nan
                                                     for v in np.array(step_losses, dtype=float).reshape(-1, 4).T)

        # -----
        # Validation phase
        # -----
        model.eval()
        if val_on_train:
            val_loss, val_nse = float(train_loss), np.array([np.nan])
        else:
            with torch.inference_mode():
                et_val = None if val_et is None else (val_et[0], [])
                q_pred, _ = run_routing_period(model, x_drivers, attr, targets, bounds, device,
                                               et_cells=et_val, desc=f"Epoch {epoch} val")
                if val_et is None:
                    val_loss = target_loss("q", q_pred, y_val).item()
                    val_nse = gauge_nse(q_pred, y_val)
                else:
                    et_pred  = torch.cat(et_val[1], dim=1)
                    val_loss = masked_nse_star_loss(et_pred, val_et[1], eps=0.1).item()
                    val_nse  = gauge_nse(et_pred, val_et[1])

        print(f"Epoch {epoch:3d} | Train: {train_loss:.4f} (q {train_q:.4f}, et {train_et:.4f}, twsa {train_twsa:.4f}) | "
              f"Val: {val_loss:.4f} | steps: {len(step_losses)}")
        if not val_on_train:
            print(f"  -> {'q' if val_et is None else 'et'} val NSE median: {np.nanmedian(val_nse):.4f}")

        scheduler.step(val_loss)

        log_line = (f"Epoch {epoch:03d} | Train: loss={train_loss:.4f}, q={train_q:.4f}, et={train_et:.4f}, twsa={train_twsa:.4f} | "
                    f"Val: loss={val_loss:.4f}, nse_median={np.nanmedian(val_nse):.4f}")
        with open(log_path, "w" if epoch == 1 else "a") as f:
            f.write(log_line + "\n")

        # -----
        # Early stopping
        # -----
        if epoch < min_epochs:
            continue
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve_epochs = 0
            torch.save(model.state_dict(), model_path)
            print("  -> Best model saved.")
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= early_stop_patience:
                print(f"Early stopping at epoch {epoch}")
                break


def gauge_nse(q_pred, y):
    """Per-gauge NSE (NaN for gauges without observations)."""
    q_pred, y = q_pred.cpu(), y.cpu()
    return np.array([masked_nse_metric(q_pred[g], y[g]) if torch.isfinite(y[g]).sum() > 1 else np.nan
                     for g in range(y.shape[0])])


def _gev_quantiles(x, return_periods):
    """Return-period quantiles of a GEV fitted by L-moments (Hosking, 1990)."""
    import math
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = x.size
    i = np.arange(n)
    b0 = x.mean()
    b1 = (i / (n - 1) * x).mean()
    b2 = (i * (i - 1) / ((n - 1) * (n - 2)) * x).mean()
    l1, l2, l3 = b0, 2 * b1 - b0, 6 * b2 - 6 * b1 + b0
    if l2 <= 0:
        return np.full(len(return_periods), l1)
    c = 2.0 / (3.0 + l3 / l2) - math.log(2) / math.log(3)
    k = 7.8590 * c + 2.9554 * c ** 2
    y = -np.log(-np.log(1.0 - 1.0 / np.asarray(return_periods, dtype=np.float64)))   # Gumbel reduced variate
    if abs(k) < 1e-6:                                                                 # Gumbel
        alpha = l2 / math.log(2)
        return l1 - 0.5772156649 * alpha + alpha * y
    alpha = l2 * k / ((1 - 2.0 ** (-k)) * math.gamma(1 + k))
    xi = l1 - alpha * (1 - math.gamma(1 + k)) / k
    return xi + alpha / k * (1 - np.exp(-k * y))


def flood_peak_metrics(q_sim, q_obs, dates, mask, return_periods=(2, 5, 10), year_start_month=11,
                       min_years=10, min_coverage=0.9):
    """Per-gauge flood quantiles (GEV of annual maxima) and peak timing. q_sim, q_obs, mask: [G, T].
    Returns a DataFrame: n_years, q{T}_obs/sim/bias, peak_lag_median (days, + = late), peak_within_2d."""
    import pandas as pd
    q_sim, q_obs, mask = (np.asarray(a.cpu() if torch.is_tensor(a) else a, dtype=np.float64) for a in (q_sim, q_obs, mask))
    dates = pd.DatetimeIndex(dates)
    hyear = np.asarray(dates.year + (dates.month >= year_start_month)) if year_start_month > 1 else np.asarray(dates.year)
    years = np.unique(hyear)
    rows = []
    for g in range(q_obs.shape[0]):
        valid = (mask[g] > 0) & np.isfinite(q_obs[g]) & np.isfinite(q_sim[g])
        am_obs, am_sim, lags = [], [], []
        for y in years:
            days = np.flatnonzero(hyear == y)
            use = days[valid[days]]
            if use.size < min_coverage * days.size:
                continue
            i_obs, i_sim = use[np.argmax(q_obs[g, use])], use[np.argmax(q_sim[g, use])]
            am_obs.append(q_obs[g, i_obs]); am_sim.append(q_sim[g, i_sim]); lags.append(i_sim - i_obs)
        row = {"n_years": len(am_obs)}
        if len(am_obs) >= min_years:
            qo, qs = _gev_quantiles(am_obs, return_periods), _gev_quantiles(am_sim, return_periods)
            for T, o, s in zip(return_periods, qo, qs):
                row.update({f"q{T}_obs": o, f"q{T}_sim": s, f"q{T}_bias": s / o - 1})
            lags = np.asarray(lags)
            row.update(peak_lag_median=float(np.median(lags)), peak_within_2d=float((np.abs(lags) <= 2).mean()))
        rows.append(row)
    return pd.DataFrame(rows)


def concordance(sim, obs):
    """Lin's concordance correlation per row of [N, T] arrays."""
    v = np.isfinite(sim) & np.isfinite(obs)
    n = v.sum(axis=1)
    s, o = np.where(v, sim, np.nan), np.where(v, obs, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        ms, mo = np.nanmean(s, axis=1), np.nanmean(o, axis=1)
        cov = np.nanmean((s - ms[:, None]) * (o - mo[:, None]), axis=1)
        ccc = 2 * cov / (np.nanvar(s, axis=1) + np.nanvar(o, axis=1) + (ms - mo) ** 2)
    return np.where(n >= 3, ccc, np.nan)


def seasonal_anomaly(x, season, smooth=1):
    """x [N, T] minus its mean seasonal cycle (season [T]: month or day of year), optionally smoothed."""
    keys = np.unique(season)
    clim = np.stack([np.nanmean(x[:, season == k], axis=1) for k in keys], axis=1)            # [N, K]
    if smooth > 1:
        h = smooth // 2
        ext = np.concatenate([clim[:, -h:], clim, clim[:, :h]], axis=1)
        csum = np.nancumsum(np.concatenate([np.zeros((len(x), 1)), ext], axis=1), axis=1)
        clim = (csum[:, smooth:] - csum[:, :-smooth]) / smooth
    return x - clim[:, np.searchsorted(keys, season)]


def et_cell_scores(et_sim, et_obs_daily, idx_daily, time_mask, resolution, lon, lat):
    """Per-cell ET scores (NSE, r, bias, CCC, anomaly CCC) over time_mask.
    Returns (DataFrame, sim, obs) at the ET resolution."""
    import pandas as pd
    if resolution == "monthly":
        obs, _ = monthly_mean(et_obs_daily, idx_daily, time_mask)
        season, smooth = np.asarray(pd.period_range(idx_daily[0], idx_daily[-1], freq="M").month), 1
    else:
        obs = np.where(np.asarray(time_mask)[None, :], et_obs_daily, np.nan)
        season, smooth = np.minimum(np.asarray(idx_daily.dayofyear), 365), 31
    valid = np.isfinite(obs)
    sim = np.where(valid, et_sim, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        r   = np.array([np.corrcoef(a[m], b[m])[0, 1] if m.sum() > 2 else np.nan for a, b, m in zip(sim, obs, valid)])
        nse = 1 - np.nansum((sim - obs) ** 2, 1) / np.nansum((obs - np.nanmean(obs, 1, keepdims=True)) ** 2, 1)
        nse = np.where(valid.sum(1) > 2, nse, np.nan)
        bias = np.nanmean(sim, 1) / np.nanmean(obs, 1) - 1
    cells = pd.DataFrame({"lon": lon, "lat": lat, "et_nse": nse, "et_r": r, "et_bias": bias,
                          "et_ccc": concordance(sim, obs),
                          "et_ccc_anomaly": concordance(seasonal_anomaly(sim, season, smooth), seasonal_anomaly(obs, season, smooth))})
    return cells, sim, obs


def twsa_pixel_scores(twsa_sim, tw, idx_daily, baseline):
    """Per-pixel NSE and r of TWSA (baseline years) and of monthly change vs GRACE.
    Returns (DataFrame, sim anomaly, obs anomaly, months)."""
    import pandas as pd
    months = pd.period_range(idx_daily[0], idx_daily[-1], freq="M")
    y0, y1 = baseline
    sim = twsa_sim - twsa_sim[:, (months.year >= y0) & (months.year <= y1)].mean(axis=1, keepdims=True)
    obs = tw["twsa_obs"]
    def nse_r(a_all, b_all):
        v = np.isfinite(b_all)
        r   = np.array([np.corrcoef(a[m], b[m])[0, 1] if m.sum() > 2 else np.nan for a, b, m in zip(a_all, b_all, v)])
        nse = np.array([1 - ((a[m] - b[m]) ** 2).sum() / ((b[m] - b[m].mean()) ** 2).sum() if m.sum() > 2 else np.nan
                        for a, b, m in zip(a_all, b_all, v)])
        return nse, r
    nse, r = nse_r(sim, obs)
    dnse, dr = nse_r(np.diff(sim, axis=1), np.diff(obs, axis=1))
    pixels = pd.DataFrame({"lon": tw["pixel_lon"], "lat": tw["pixel_lat"], "cover": tw["cover"],
                           "twsa_nse": nse, "twsa_r": r, "dtws_nse": dnse, "dtws_r": dr})
    return pixels, sim, obs, months


def gauge_scores(q_sim, q_obs, mask, min_days=365):
    """Per-gauge NSE, KGE, r, alpha (std ratio), beta (mean ratio) over masked days."""
    import pandas as pd
    q_sim, q_obs, mask = (np.asarray(a.cpu() if torch.is_tensor(a) else a, dtype=np.float64) for a in (q_sim, q_obs, mask))
    rows = []
    for a, b, m in zip(q_sim, q_obs, mask > 0):
        m = m & np.isfinite(a) & np.isfinite(b)
        if m.sum() < min_days:
            rows.append({}); continue
        a, b = a[m], b[m]
        r, alpha, beta = np.corrcoef(a, b)[0, 1], a.std() / b.std(), a.mean() / b.mean()
        rows.append({"nse": 1 - ((a - b) ** 2).sum() / ((b - b.mean()) ** 2).sum(),
                     "kge": 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2),
                     "r": r, "alpha": alpha, "beta": beta, "n_days": int(m.sum())})
    return pd.DataFrame(rows, columns=["nse", "kge", "r", "alpha", "beta", "n_days"])


def evaluate_independent(q_sim, extra, idx_daily, time_mask, save_dir, tag, eval_path=None):
    """Score independent gauges over time_mask; write CSV/NPZ to save_dir, append medians to eval_path."""
    import pandas as pd
    targets = RoutingTargets(extra, q_sim.device)
    mask = np.broadcast_to(np.asarray(time_mask)[None, :], targets.q_obs_mm.shape)
    table = pd.concat([pd.DataFrame({"gauge_id": extra["gauge_ids"], "area_km2": extra["reported_area_km2"],
                                     "lon": extra["gauge_lon"], "lat": extra["gauge_lat"]}),
                       gauge_scores(q_sim, targets.q_obs_mm, mask),
                       flood_peak_metrics(q_sim, targets.q_obs_mm, idx_daily, mask)], axis=1)
    table.to_csv(os.path.join(save_dir, f"eval_independent_{tag}.csv"), index=False)
    np.savez_compressed(os.path.join(save_dir, f"gauge_q_independent_{tag}.npz"), gauge_ids=extra["gauge_ids"],
                        dates=np.array(idx_daily.strftime("%Y-%m-%d"), dtype="U10"), q_sim_mm=q_sim.cpu().numpy(),
                        q_obs_mm=targets.q_obs_mm.cpu().numpy(), time_mask=np.asarray(time_mask))
    lines = [f"independent_gauges: {int(table.nse.notna().sum())}"]
    for c in ("nse", "kge", "r", "alpha", "beta") + tuple(f"q{T}_bias" for T in (2, 5, 10) if f"q{T}_bias" in table):
        lines.append(f"independent_{c}_median: {table[c].median():.4f}")
    if eval_path is not None:
        with open(eval_path, "a") as f:
            f.write("\n".join(lines) + "\n")
    print(f"Independent gauges ({int(table.nse.notna().sum())}, area p50 {table.area_km2.median():.0f} km²): "
          f"NSE median {table.nse.median():.3f}, KGE {table.kge.median():.3f}"
          + ("" if "q2_bias" not in table else " | Q2 / Q5 / Q10 bias " + " / ".join(f"{table[f'q{T}_bias'].median():+.3f}" for T in (2, 5, 10))))
    return table
