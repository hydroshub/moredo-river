# SPDX-License-Identifier: EUPL-1.2
# Copyright (c) 2026 Max Planck Institute for Biogeochemistry
"""River network (0.1° cells), gauge domains and GRDC discharge.
downstream_idx: local index of the downstream cell; sinks (outlets, cells draining out of the domain) point to themselves.
"""

import numpy as np
import torch

# geometry key -> variable in parameters.nc
_FIELD_MAP = {
    "cell_area_m2":          "catchment_area",
    "river_length_m":        "river_length",
    "river_width_m":         "river_width",
    "catchment_elevation_m": "catchment_elevation",
    "downstream_distance_m": "downstream_distance",
}

def _grid_spec(nx, ny):
    """Global regular-grid geometry from the map size (e.g. 3600x1800 -> 0.1°).
    Column cx counts east from the west edge, row cy south from the north edge; catchment_id = cx*ny + cy."""
    nx, ny = int(nx), int(ny)
    res = 360.0 / nx
    if abs(res - 180.0 / ny) > 1e-9:
        raise ValueError(f"non-square grid cells: nx={nx}, ny={ny}.")
    return {
        "nx": nx,
        "ny": ny,
        "res": res,
        "lon_west_centre": -180.0 + 0.5 * res,
        "lat_north_centre": 90.0 - 0.5 * res,
    }


def _land_cid(lon, lat, grid):
    """Cell centres (lon, lat) → catchment_id (cx*ny + cy)."""
    res = grid["res"]
    cx = np.rint((np.asarray(lon, dtype=np.float64) - grid["lon_west_centre"]) / res).astype(np.int64)
    cy = np.rint((grid["lat_north_centre"] - np.asarray(lat, dtype=np.float64)) / res).astype(np.int64)
    return cx * grid["ny"] + cy


def _read_nc(parameters_nc):
    from netCDF4 import Dataset

    with Dataset(parameters_nc, "r") as ds:
        grid = _grid_spec(ds.variables["nx"][:], ds.variables["ny"][:])
        cx = np.asarray(ds.variables["catchment_x"][:]).astype(np.int64)
        cy = np.asarray(ds.variables["catchment_y"][:]).astype(np.int64)
        raw = {
            "grid": grid,
            "catchment_id": np.asarray(ds.variables["catchment_id"][:]).astype(np.int64),
            "downstream_id": np.asarray(ds.variables["downstream_id"][:]).astype(np.int64),
            # cell centres from grid indices (the stored lon/lat are sub-grid outlet coordinates)
            "longitude": grid["lon_west_centre"] + cx * grid["res"],
            "latitude": grid["lat_north_centre"] - cy * grid["res"],
            "basin_id": np.asarray(ds.variables["catchment_basin_id"][:]).astype(np.int64),
            "upstream_area_m2": np.asarray(ds.variables["upstream_area"][:]).astype(np.float64),
        }
        for key, var in _FIELD_MAP.items():
            raw[key] = np.asarray(ds.variables[var][:])
    return raw


def _assemble(raw, keep, device, dtype):
    """Geometry dict for the cells at global positions keep (in this order).
    Outlets and cells draining out of keep become sinks."""
    keep = np.asarray(keep, dtype=np.int64)
    cid_s = raw["catchment_id"][keep]
    did_s = raw["downstream_id"][keep]

    # Downstream catchment_id -> local position
    order = np.argsort(cid_s)
    sorted_cid = cid_s[order]
    j = np.clip(np.searchsorted(sorted_cid, did_s), 0, sorted_cid.size - 1)
    found = sorted_cid[j] == did_s
    down_local = np.where(found, order[j], np.arange(keep.size))

    self_loop = did_s == cid_s
    sink = self_loop | (~found)
    down_local = np.where(sink, np.arange(keep.size), down_local).astype(np.int64)

    geometry = {
        "downstream_idx": torch.as_tensor(down_local, dtype=torch.long, device=device),
        "sink_mask": torch.as_tensor(sink, dtype=torch.bool, device=device),
    }
    for key in _FIELD_MAP:
        arr = np.ascontiguousarray(raw[key][keep])
        geometry[key] = torch.as_tensor(arr, dtype=dtype, device=device)

    # Elevation of the downstream cell (river mouths: own elevation)
    order_all = np.argsort(raw["catchment_id"])
    pos = order_all[np.clip(np.searchsorted(raw["catchment_id"], did_s, sorter=order_all), 0, order_all.size - 1)]
    pos = np.where(raw["catchment_id"][pos] == did_s, pos, keep)
    geometry["downstream_elevation_m"] = torch.as_tensor(np.ascontiguousarray(raw["catchment_elevation_m"][pos]),
                                                         dtype=dtype, device=device)

    # Bookkeeping (numpy)
    geometry["grid"] = raw["grid"]
    geometry["catchment_id"] = cid_s
    geometry["basin_id"] = raw["basin_id"][keep]
    geometry["upstream_area_m2"] = raw["upstream_area_m2"][keep]
    geometry["longitude"] = raw["longitude"][keep]
    geometry["latitude"] = raw["latitude"][keep]
    return geometry


def load_river_geometry(parameters_nc, select=None, bbox=None, device="cpu", dtype=torch.float64):
    """Routing geometry from parameters.nc, in file order.
    select: bool mask or index of cells to keep; bbox: (lon_min, lon_max, lat_min, lat_max) on cell centres."""
    raw = _read_nc(parameters_nc)
    if select is not None:
        sel = np.asarray(select)
        keep = np.where(sel)[0] if sel.dtype == bool else sel.astype(np.int64)
    elif bbox is not None:
        lo, hi, la, ha = bbox
        m = (raw["longitude"] >= lo) & (raw["longitude"] <= hi) & (raw["latitude"] >= la) & (raw["latitude"] <= ha)
        keep = np.where(m)[0]
    else:
        keep = np.arange(raw["catchment_id"].size, dtype=np.int64)
    return _assemble(raw, keep, device, dtype)


def build_geometry_for_coords(parameters_nc, target_lon, target_lat, device="cpu", dtype=torch.float64):
    """Routing geometry in the order of the given cell centres (land-model cells).
    Returns (geometry, land_keep_mask [n_land]); the mask marks cells that are river-network cells."""
    raw = _read_nc(parameters_nc)
    cat_key = raw["catchment_id"]                # = cx*ny + cy
    tgt_key = _land_cid(target_lon, target_lat, raw["grid"])

    order = np.argsort(cat_key)
    sorted_key = cat_key[order]
    j = np.clip(np.searchsorted(sorted_key, tgt_key), 0, sorted_key.size - 1)
    found = sorted_key[j] == tgt_key
    land_keep_mask = found
    keep = order[j[found]]                       # global positions, in target order
    geometry = _assemble(raw, keep, device, dtype)
    return geometry, land_keep_mask


def delineate_upstream(downstream_idx, seed_mask, max_iter=20000):
    """Bool mask [n] of the seed cells and all cells draining into them."""
    basin = seed_mask.clone()
    for _ in range(max_iter):
        new = basin | basin[downstream_idx]
        if torch.equal(new, basin):
            break
        basin = new
    return basin


def build_training_domain(parameters_nc, gauge_ids, min_area_km2=1000.0,
                          allocation_path=None, extra_catchment_ids=None,
                          device="cpu", dtype=torch.float64):
    """Domain = union of the gauges' upstream basins (and of extra_catchment_ids with their upstream cells).
    Returns dict: longitude / latitude / catchment_id [n_dom], geometry, gauge_ids [G],
    gauge_cell [G] or [G, 2] with allocation_path (two outlet cells), gauge_cell_mask."""
    from netCDF4 import Dataset

    geo = load_river_geometry(parameters_nc, device="cpu", dtype=dtype)        # global
    n = geo["catchment_id"].size
    cid = geo["catchment_id"]

    multi_gauge = allocation_path is not None
    if allocation_path is None:
        with Dataset(parameters_nc, "r") as ds:
            g_sid = np.asarray(ds.variables["gauge_station_id"][:]).astype(np.int64)
            g_cid = np.asarray(ds.variables["gauge_catchment_id"][:]).astype(np.int64)
            g_cid2 = np.full_like(g_cid, -1)
    else:

        alloc = load_gauge_allocation(allocation_path)
        g_sid = alloc["gauge_station_id"]
        g_cid = alloc["gauge_catchment_id"]
        g_cid2 = alloc["gauge_catchment_id2"]
    want = np.isin(g_sid, np.asarray(list(gauge_ids), dtype=np.int64))
    g_sid, g_cid, g_cid2 = g_sid[want], g_cid[want], g_cid2[want]

    # gauge catchment_id -> global array position
    order = np.argsort(cid); scid = cid[order]
    j1 = np.clip(np.searchsorted(scid, g_cid), 0, scid.size - 1)
    found1 = scid[j1] == g_cid
    valid2 = g_cid2 >= 0
    j2 = np.zeros_like(j1)
    found2 = np.zeros_like(found1, dtype=bool)
    if valid2.any():
        j2[valid2] = np.clip(np.searchsorted(scid, g_cid2[valid2]), 0, scid.size - 1)
        found2[valid2] = scid[j2[valid2]] == g_cid2[valid2]
    found = found1 & (~valid2 | found2)
    g_sid, g_cid, g_cid2 = g_sid[found], g_cid[found], g_cid2[found]
    j1, j2, valid2, found2 = j1[found], j2[found], valid2[found], found2[found]
    gpos1 = order[j1]
    gpos2 = np.full_like(gpos1, -1)
    gpos2[valid2] = order[j2[valid2]]

    # Drop gauges with too small basins
    if min_area_km2 > 0:
        area = geo["upstream_area_m2"][gpos1].copy()
        area[valid2] += geo["upstream_area_m2"][gpos2[valid2]]
        big = area >= min_area_km2 * 1e6
        g_sid, g_cid, g_cid2 = g_sid[big], g_cid[big], g_cid2[big]
        gpos1, gpos2, valid2 = gpos1[big], gpos2[big], valid2[big]
    if gpos1.size == 0:
        raise ValueError("no gauges left after the min_area_km2 filter.")

    # union of the gauges' upstream basins
    seed = torch.zeros(n, dtype=torch.bool)
    seed[torch.as_tensor(gpos1, dtype=torch.long)] = True
    if valid2.any():
        seed[torch.as_tensor(gpos2[valid2], dtype=torch.long)] = True
    if extra_catchment_ids is not None:
        seed |= torch.as_tensor(np.isin(cid, np.asarray(extra_catchment_ids, dtype=np.int64)))
    union = delineate_upstream(geo["downstream_idx"], seed)
    dom = torch.where(union)[0].numpy()
    dom_lon, dom_lat = geo["longitude"][dom], geo["latitude"][dom]

    # Geometry of the domain cells (gauge outlets become sinks)
    geometry, _ = build_geometry_for_coords(parameters_nc, dom_lon, dom_lat, device=device, dtype=dtype)

    # gauge -> domain-local cell index
    dom_cid = geometry["catchment_id"]
    o2 = np.argsort(dom_cid); sdc = dom_cid[o2]
    jj1 = np.clip(np.searchsorted(sdc, g_cid), 0, sdc.size - 1)
    gf1 = sdc[jj1] == g_cid
    jj2 = np.zeros_like(jj1)
    gf2 = np.ones_like(gf1, dtype=bool)
    if valid2.any():
        jj2[valid2] = np.clip(np.searchsorted(sdc, g_cid2[valid2]), 0, sdc.size - 1)
        gf2[valid2] = sdc[jj2[valid2]] == g_cid2[valid2]
    gf = gf1 & gf2
    cell1 = o2[jj1][gf]
    cell2 = np.full_like(cell1, -1)
    valid2 = valid2[gf]
    if valid2.any():
        cell2[valid2] = o2[jj2[gf][valid2]]
    gauge_cell = np.stack([cell1, cell2], axis=1) if multi_gauge else cell1
    gauge_cell_mask = gauge_cell >= 0 if multi_gauge else np.ones_like(gauge_cell, dtype=bool)
    return {
        "longitude": dom_lon,
        "latitude": dom_lat,
        "geometry": geometry,
        "gauge_ids": g_sid[gf],
        "gauge_cell": torch.as_tensor(gauge_cell, dtype=torch.long),
        "gauge_cell_mask": torch.as_tensor(gauge_cell_mask, dtype=torch.bool),
        "catchment_id": dom_cid,
    }


# -----
# Gauge discharge
# -----


_EPOCH = np.datetime64("1700-01-01")


def load_gauge_allocation(allocation_path):
    """Gauge-allocation CSV → dict of arrays; gauge_catchment_id2 is the optional second outlet cell (-1 = none)."""
    import csv

    rows = []
    with open(allocation_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    if not rows:
        return {
            "gauge_station_id": np.array([], dtype=np.int64),
            "gauge_catchment_id": np.array([], dtype=np.int64),
            "gauge_catchment_id2": np.array([], dtype=np.int64),
            "gauge_reported_area_km2": np.array([], dtype=np.float64),
            "gauge_allocated_area_km2": np.array([], dtype=np.float64),
        }
    return {
        "gauge_station_id": np.array([int(r["gauge_station_id"]) for r in rows], dtype=np.int64),
        "gauge_catchment_id": np.array([int(r["gauge_catchment_id"]) for r in rows], dtype=np.int64),
        "gauge_catchment_id2": np.array([int(r.get("gauge_catchment_id2", -1)) for r in rows], dtype=np.int64),
        "gauge_reported_area_km2": np.array([float(r["gauge_reported_area_km2"]) for r in rows], dtype=np.float64),
        "gauge_allocated_area_km2": np.array([float(r["gauge_allocated_area_km2"]) for r in rows], dtype=np.float64),
    }


def _allocation_arrays(parameters_nc, allocation_path=None):
    if allocation_path is not None:
        alloc = load_gauge_allocation(allocation_path)
        from netCDF4 import Dataset

        with Dataset(parameters_nc, "r") as ds:
            catchment_id = np.asarray(ds.variables["catchment_id"][:]).astype(np.int64)
        valid1 = np.isin(alloc["gauge_catchment_id"], catchment_id)
        cid2 = alloc["gauge_catchment_id2"]
        valid2 = (cid2 < 0) | np.isin(cid2, catchment_id)
        valid = valid1 & valid2
        return (
            alloc["gauge_station_id"][valid],
            alloc["gauge_reported_area_km2"][valid],
            alloc["gauge_allocated_area_km2"][valid],
        )

    from netCDF4 import Dataset

    with Dataset(parameters_nc, "r") as ds:
        p_sid = np.asarray(ds.variables["gauge_station_id"][:]).astype(np.int64)
        area_rep = np.asarray(ds.variables["gauge_reported_area_km2"][:]).astype(np.float64)
        area_alloc = np.asarray(ds.variables["gauge_allocated_area_km2"][:]).astype(np.float64)
    return p_sid, area_rep, area_alloc


def select_gauges(parameters_nc, merged_nc, bbox=None, start="2001-01-01", end="2020-12-31",
                  area_tol=0.2, min_area_km2=1000.0, min_days=1095, min_obs_runoff=0.05,
                  allocation_path=None, max_area_km2=None):
    """Gauge ids (int64) with matching area (area_tol), in bbox, within the area limits,
    ≥ min_days observed days and mean runoff ≥ min_obs_runoff (mm/day)."""
    from netCDF4 import Dataset

    p_sid, area_rep, area_alloc = _allocation_arrays(parameters_nc, allocation_path)
    # Area match and size limits
    snap_ok = np.abs(area_alloc - area_rep) / np.maximum(area_rep, 1.0) <= area_tol
    keep = snap_ok & (area_rep >= min_area_km2) & (area_alloc >= min_area_km2)
    if max_area_km2 is not None:
        keep &= (area_rep <= max_area_km2) & (area_alloc <= max_area_km2)
    p_sid, area_rep = p_sid[keep], area_rep[keep]
    rep_by_sid = dict(zip(p_sid.tolist(), area_rep.tolist()))

    with Dataset(merged_nc, "r") as ds:
        m_sid = np.asarray(ds.variables["id"][:]).astype(np.int64)
        gx = np.asarray(ds.variables["geo_x"][:]).astype(np.float64)
        gy = np.asarray(ds.variables["geo_y"][:]).astype(np.float64)
    in_region = np.ones(m_sid.size, bool) if bbox is None else (
        (gx >= bbox[0]) & (gx <= bbox[1]) & (gy >= bbox[2]) & (gy <= bbox[3]))
    cand = np.array([s for s in m_sid[in_region] if int(s) in rep_by_sid], dtype=np.int64)
    if cand.size == 0:
        return cand

    obs = load_gauge_discharge(merged_nc, cand.tolist(), start, end)
    sids = obs["gauge_ids"].astype(np.int64) if isinstance(obs["gauge_ids"], np.ndarray) else np.asarray(obs["gauge_ids"])
    q = obs["discharge"]
    mean_obs = np.array([float(np.nanmean(q[g].numpy())) if obs["n_days"][g] > 0 else np.nan
                         for g in range(len(sids))])
    rep = np.array([rep_by_sid[int(s)] for s in sids])
    implied_runoff = mean_obs / np.maximum(rep, 1.0) * 86.4        # mm/day
    ok = (obs["n_days"] >= min_days) & (implied_runoff >= min_obs_runoff) & np.isfinite(mean_obs)
    return sids[ok]


def _day_index(date):
    return int((np.datetime64(date) - _EPOCH) / np.timedelta64(1, "D"))


def load_gauge_discharge(merged_nc, gauge_ids, start, end, device="cpu", dtype=torch.float32):
    """Daily GRDC discharge (m³/s) for start–end (inclusive); ids not in the file are dropped.
    Returns dict: gauge_ids [G], order [G] (index into the input ids), discharge [G, T] (NaN = missing),
    std [G] and n_days [G] over the observed days."""
    from netCDF4 import Dataset

    t0, t1 = _day_index(start), _day_index(end)
    want = np.asarray(list(gauge_ids), dtype=np.int64)
    with Dataset(merged_nc, "r") as ds:
        ids = np.asarray(ds.variables["id"][:]).astype(np.int64)
        time = np.asarray(ds.variables["time"][:]).astype(np.int64)
        tmask = (time >= t0) & (time <= t1)
        ti = np.where(tmask)[0]
        # Requested ids -> file columns
        id_to_col = {int(v): k for k, v in enumerate(ids)}
        order = np.array([i for i, s in enumerate(want) if int(s) in id_to_col], dtype=np.int64)
        cols = np.array([id_to_col[int(want[i])] for i in order], dtype=np.int64)
        if cols.size == 0:
            raise ValueError("none of the requested gauges are present in the merged file.")
        # read the (time-window, gauge) block
        block = np.asarray(ds.variables["runoff_mean"][ti[0]:ti[-1] + 1, :])[:, cols]

    # Place on the full daily axis (gaps in the file → NaN)
    T = t1 - t0 + 1
    q = np.full((T, cols.size), np.nan, dtype=np.float32)
    q[time[ti] - t0, :] = block
    q = q.T                                              # [n_g, T]
    q = np.where(q >= 0, q, np.nan)                      # drop negatives / missing

    finite = np.isfinite(q)
    n_days = finite.sum(axis=1)
    std = np.array([q[g, finite[g]].std() if n_days[g] > 1 else np.nan for g in range(q.shape[0])])

    return {
        "gauge_ids": want[order],
        "order": order,
        "discharge": torch.as_tensor(q, dtype=dtype, device=device),
        "std": torch.as_tensor(std, dtype=dtype, device=device),
        "n_days": n_days,
    }
