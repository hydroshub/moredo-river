"""Data loading for routing (0.1° river-network cells, GRDC gauges)."""
import os
import sys
import warnings
import numpy as np
import pandas as pd
import torch
import xarray as xr
from scipy.spatial import cKDTree
from tqdm import tqdm
import config

from libs.data import get_config_hash
from libs.routing.river_network import (select_gauges, build_training_domain, build_geometry_for_coords,
                                load_gauge_discharge, _read_nc, _land_cid)

LAI_STAT_KEYS = ("LAI_AVG", "LAI_MAX", "LAI_MIN")
NETWORK_ATTRS = ("upstream_area",)            # from the river network (km²), not from attribute files
DRIVER_MISSING_VALUES = (-9999.0, -32767.0)   # fill values not decoded by xarray


# -----
# Gridded files → cell centres
# -----
def open_grid(path, var_name=None):
    da = xr.open_dataset(path)[var_name] if var_name is not None else xr.open_dataarray(path)
    if 'number' in da.dims:
        da = da.isel(number=0)
    if 'number' in da.coords:
        da = da.drop_vars('number')
    rename_map = {k: v for k, v in (('latitude', 'lat'), ('longitude', 'lon')) if k in da.dims}
    if rename_map:
        da = da.rename(rename_map)
    if 'time' in da.dims:
        da['time'] = da['time'].dt.floor('D')
        da = da.transpose('time', 'lat', 'lon')
    return da


class NearestValidPixel:
    """Nearest valid grid pixel for each cell centre, within a window around the cells."""
    def __init__(self, grid_lat, grid_lon, cell_lat, cell_lon, pad=1.0):
        grid_lat, grid_lon = np.asarray(grid_lat), np.asarray(grid_lon)
        lat_in = np.flatnonzero((grid_lat >= cell_lat.min() - pad) & (grid_lat <= cell_lat.max() + pad))
        lon_in = np.flatnonzero((grid_lon >= cell_lon.min() - pad) & (grid_lon <= cell_lon.max() + pad))
        self.lat_slice = slice(lat_in.min(), lat_in.max() + 1)
        self.lon_slice = slice(lon_in.min(), lon_in.max() + 1)
        self.win_lat   = grid_lat[self.lat_slice]
        self.win_lon   = grid_lon[self.lon_slice]
        self.cell_lat  = cell_lat
        self.cell_lon  = cell_lon

    def window(self, da):
        return da.isel(lat=self.lat_slice, lon=self.lon_slice)

    def fit(self, valid, name):
        # valid: bool [win_lat, win_lon]
        iy, ix = np.nonzero(valid)
        if iy.size == 0:
            raise ValueError(f"{name}: no valid pixels around the routing domain")
        coslat = np.cos(np.deg2rad(self.cell_lat.mean()))
        tree = cKDTree(np.column_stack([self.win_lat[iy], self.win_lon[ix] * coslat]))
        dist, k = tree.query(np.column_stack([self.cell_lat, self.cell_lon * coslat]))
        self.iy, self.ix, self.dist = iy[k], ix[k], dist
        res = abs(float(self.win_lat[1] - self.win_lat[0]))
        n_moved = int((dist > 0.75 * res).sum())
        print(f"  {name}: grid {res:.3f}°, {n_moved} cells use a neighbouring valid pixel "
              f"(max distance {dist.max():.2f}°)")
        return self

    def take(self, arr):
        # [..., win_lat, win_lon] → [..., cells]
        return arr[..., self.iy, self.ix]


def load_cell_attributes(attr_paths, cell_lat, cell_lon):
    """Raw attributes at the cell centres, each column from the first file that has it.
    cover_* fall back to glc_pc_s01–22; missing LAI statistics are added later (add_lai_stats)."""
    lai_stats = [config.ATTR_COLS_MAP[k] for k in LAI_STAT_KEYS]
    glc       = [f'glc_pc_s{i:02d}' for i in range(1, 23)]
    todo      = [c for c in config.ATTR_COLS if c not in NETWORK_ATTRS]
    out       = {}
    for path in attr_paths:
        ds = xr.open_dataset(path)
        ds = ds.rename({k: v for k, v in (('latitude', 'lat'), ('longitude', 'lon')) if k in ds.dims})
        cols = [c for c in todo if c in ds.data_vars]
        if any(c.startswith('cover_') and c not in ds.data_vars for c in todo) and all(g in ds.data_vars for g in glc):
            cols += glc
            todo = [c for c in todo if not c.startswith('cover_')]
        if not cols:
            continue
        finder = NearestValidPixel(ds['lat'].values, ds['lon'].values, cell_lat, cell_lon)
        win = finder.window(ds[cols]).load()
        valid = np.all([np.isfinite(win[c].transpose('lat', 'lon').values) for c in cols], axis=0)
        finder.fit(valid, f"attributes {os.path.basename(path)} ({len(cols)} columns)")
        for c in cols:
            out[c] = finder.take(win[c].transpose('lat', 'lon').values)
        todo = [c for c in todo if c not in out]

    missing = [c for c in todo if c not in lai_stats]
    if missing:
        raise ValueError(f"Attributes missing in ROUTING_ATTR_PATHS: {missing}")
    return pd.DataFrame(out)


def add_lai_stats(attr_raw, x_drivers):
    """Missing LAI statistics from the LAI driver: mean, 99th and 1st percentile."""
    lai = x_drivers[:, :, list(config.DRIVER_COLS_MAP).index("LAI")]
    fns = {"LAI_AVG": lambda a: a.mean(axis=1),
           "LAI_MAX": lambda a: np.percentile(a, 99, axis=1),
           "LAI_MIN": lambda a: np.percentile(a, 1, axis=1)}
    for k in LAI_STAT_KEYS:
        col = config.ATTR_COLS_MAP[k]
        if col not in attr_raw.columns:
            attr_raw[col] = fns[k](lai)
            print(f"  {col}: computed from the LAI driver ({lai.shape[1]} days)")
    return attr_raw


def load_cell_series(path, cell_lat, cell_lon, idx_daily, name, valid_range=None, max_distance=None):
    """One daily variable at the cell centres → [cells, T]; path: monthly-file template or (template, varname).
    valid_range: (low, high) in file units, outside = missing; max_distance (°): farther cells get NaN."""
    def invalid(a):
        bad = np.isin(a, DRIVER_MISSING_VALUES)
        if valid_range is not None:
            with np.errstate(invalid="ignore"):
                bad |= (a < valid_range[0]) | (a > valid_range[1])
        return bad
    path_template, var_name = path if isinstance(path, tuple) else (path, None)
    files = [path_template.format(year=p.year, month=p.month)
             for p in pd.period_range(idx_daily[0], idx_daily[-1], freq="M")]

    finder, dates, values = None, [], []
    for f in tqdm(files, desc=f"Loading {name}", file=sys.stderr):
        da = open_grid(f, var_name=var_name)
        if finder is None:
            finder = NearestValidPixel(da['lat'].values, da['lon'].values, cell_lat, cell_lon)
            first = finder.window(da.isel(time=0)).values
            finder.fit(np.isfinite(first) & ~invalid(first), name)
        values.append(finder.take(finder.window(da).values))   # [days, cells]
        dates.append(pd.DatetimeIndex(da['time'].values))
        da.close()

    dates = dates[0].append(dates[1:])
    if not dates.equals(idx_daily):
        raise ValueError(f"{name}: file dates do not cover {idx_daily[0].date()}–{idx_daily[-1].date()} day by day")
    arr = np.concatenate(values, axis=0).T.astype(np.float32)
    arr[invalid(arr)] = np.nan
    if max_distance is not None:
        far = finder.dist > max_distance
        if far.any():
            print(f"  {name}: {int(far.sum())} cells farther than {max_distance}° from a valid pixel → NaN")
        arr[far] = np.nan
    return arr


def load_cell_drivers(driver_paths, cell_lat, cell_lon, start_year, end_year, convert=None):
    """Daily drivers at the cell centres → ([cells, T, n_drivers], idx_daily).
    convert: {key: (scale, offset)}, value = file_value * scale + offset."""
    convert = convert or {}
    idx_daily = pd.date_range(f"{start_year}-01-01", f"{end_year}-12-31", freq="D")
    keys = list(config.DRIVER_COLS_MAP)
    out = np.empty((len(cell_lat), len(idx_daily), len(keys)), dtype=np.float32)
    for j, key in enumerate(keys):
        scale, offset = convert.get(key, (1.0, 0.0))
        valid = getattr(config, "ROUTING_DRIVER_VALID", {}).get(key)
        out[:, :, j] = load_cell_series(driver_paths[key], cell_lat, cell_lon, idx_daily, key, valid) * scale + offset

    n_nan = np.isnan(out).sum(axis=(0, 1))
    if n_nan.any():
        warnings.warn(f"[drivers] NaN values filled with the cell's temporal mean: "
                      f"{dict(zip(keys, n_nan.tolist()))}")
        for j in np.flatnonzero(n_nan):                  # in place, one driver at a time (large domains)
            col = out[:, :, j]
            gap = np.isnan(col)
            col[gap] = np.broadcast_to(np.nanmean(col, axis=1, keepdims=True), col.shape)[gap]
    return out, idx_daily


def load_cell_et_with_cache(cell_lat, cell_lon, catchment_id, idx_daily, cache_dir="cache"):
    """Daily ET (mm/day) at the cell centres → [cells, T], NaN before ROUTING_ET_START_YEAR; cached."""
    et_hash = get_config_hash({
        "catchment_id": get_config_hash({"cid": catchment_id.tolist()}),
        "et_path": list(config.ROUTING_ET_PATH) if isinstance(config.ROUTING_ET_PATH, tuple) else config.ROUTING_ET_PATH,
        "et_start_year": config.ROUTING_ET_START_YEAR,
        "start": str(idx_daily[0].date()), "end": str(idx_daily[-1].date()),
    })
    cache_path = os.path.join(cache_dir, f"cached_routing_et_{et_hash}.npz")
    if os.path.exists(cache_path):
        print(f"[Cache] Loaded routing ET: {cache_path}")
        return np.load(cache_path)["et_obs"]
    et = np.full((len(cell_lat), len(idx_daily)), np.nan, dtype=np.float32)
    t0 = np.searchsorted(idx_daily, pd.Timestamp(f"{config.ROUTING_ET_START_YEAR}-01-01"))
    et[:, t0:] = load_cell_series(config.ROUTING_ET_PATH, cell_lat, cell_lon, idx_daily[t0:], "ET", max_distance=0.5)
    np.savez(cache_path + ".tmp.npz", et_obs=et)
    os.replace(cache_path + ".tmp.npz", cache_path)   # complete file only
    print(f"[Cache] Saved routing ET: {cache_path}")
    return et


def overlap_with_grid(lat, lon, half, lat0, lon0, res):
    """Overlap of square cells (half-width half °) with grid pixels (edges lat0 / lon0 + k·res, res ≥ 2·half).
    Returns cell index, pixel row, pixel column and fraction of the cell."""
    parts = []
    for dy in (0, 1):
        iy = np.floor((lat - half - lat0) / res).astype(np.int64) + dy
        oy = np.minimum(lat + half, lat0 + (iy + 1) * res) - np.maximum(lat - half, lat0 + iy * res)
        for dx in (0, 1):
            ix = np.floor((lon - half - lon0) / res).astype(np.int64) + dx
            ox = np.minimum(lon + half, lon0 + (ix + 1) * res) - np.maximum(lon - half, lon0 + ix * res)
            frac = np.clip(oy, 0, None) * np.clip(ox, 0, None) / (2 * half) ** 2
            keep = frac > 1e-6
            parts.append((np.flatnonzero(keep), iy[keep], ix[keep], frac[keep]))
    return [np.concatenate(v) for v in zip(*parts)]


def load_twsa_pixels(cell_lat, cell_lon, cell_area_m2, idx_daily):
    """GRACE TWS anomaly (mm) per GRACE pixel covered ≥ ROUTING_TWSA_MIN_COVER by the domain.
    Returns dict: cell / pixel / weight (cell → pixel area weights), pixel_lat / pixel_lon / cover [P],
    twsa_obs [P, M] (monthly, NaN = no GRACE month)."""
    path, var = config.ROUTING_TWSA_PATH
    ds  = xr.open_dataset(path, decode_times=False)
    da  = ds[var].assign_coords(lon=((ds["lon"] + 180.0) % 360.0) - 180.0).sortby("lon").sortby("lat")
    glat, glon = da["lat"].values, da["lon"].values
    res = float(glat[1] - glat[0])
    lat0, lon0 = glat[0] - res / 2, glon[0] - res / 2

    # Domain cells → pixels
    cell, iy, ix, frac = overlap_with_grid(cell_lat, cell_lon, 0.05, lat0, lon0, res)
    a = np.asarray(cell_area_m2, dtype=np.float64)[cell] * frac
    keys, inv = np.unique(np.column_stack([iy, ix]), axis=0, return_inverse=True)
    inv = inv.ravel()
    dom_area = np.bincount(inv, weights=a, minlength=len(keys))

    # Land area per pixel
    land = open_grid(config.ROUTING_ATTR_PATHS[0], "ele_mt_sav").sortby("lat")
    land = land.sel(lat=slice(cell_lat.min() - 1, cell_lat.max() + 1), lon=slice(cell_lon.min() - 1, cell_lon.max() + 1))
    llat, llon = np.meshgrid(land["lat"].values, land["lon"].values, indexing="ij")
    ok = np.isfinite(land.values)
    li, liy, lix, lfrac = overlap_with_grid(llat[ok], llon[ok], 0.05, lat0, lon0, res)
    land_a = (np.deg2rad(0.1) * 6.371e6) ** 2 * np.cos(np.deg2rad(llat[ok][li])) * lfrac
    land_area = pd.Series(land_a).groupby([liy, lix]).sum()
    cover = dom_area / np.array([land_area.get((r, c), np.inf) for r, c in keys])
    used  = np.flatnonzero(cover >= config.ROUTING_TWSA_MIN_COVER)
    pixel_of_key = np.full(len(keys), -1)
    pixel_of_key[used] = np.arange(len(used))
    keep = pixel_of_key[inv] >= 0

    # GRACE of the used pixels, by calendar month (several records in one month are averaged)
    units  = ds["time"].attrs.get("units", ds["time"].attrs.get("Units"))
    times  = pd.Timestamp(units.split("since")[1].strip().rstrip("Z")) + pd.to_timedelta(ds["time"].values, "D")
    months = pd.period_range(idx_daily[0], idx_daily[-1], freq="M")
    vals   = da.transpose("time", "lat", "lon").values[:, keys[used, 0], keys[used, 1]] * config.ROUTING_TWSA_SCALE
    twsa_obs = pd.DataFrame(vals, index=times.to_period("M")).groupby(level=0).mean().reindex(months).to_numpy().T
    y0, y1 = config.ROUTING_TWSA_BASELINE
    twsa_obs -= np.nanmean(twsa_obs[:, (months.year >= y0) & (months.year <= y1)], axis=1, keepdims=True)
    print(f"[TWSA] {len(used)} GRACE pixels of {res}° (domain covers ≥ {config.ROUTING_TWSA_MIN_COVER:.0%} of their land), "
          f"{int(np.isfinite(twsa_obs[0]).sum())} GRACE months")
    out = {"cell": cell[keep], "pixel": pixel_of_key[inv][keep], "weight": a[keep] / dom_area[inv][keep],
           "cover": cover[used], "pixel_lat": glat[keys[used, 0]], "pixel_lon": glon[keys[used, 1]],
           "twsa_obs": twsa_obs.astype(np.float32)}
    agg = getattr(config, "ROUTING_TWSA_AGG_DEG", None)
    if agg:
        out = aggregate_twsa_pixels(out, dom_area[used], agg)
    return out


def aggregate_twsa_pixels(tw, pixel_area, agg):
    """Aggregate GRACE pixels to blocks of agg degrees (domain-area weights); same keys as load_twsa_pixels."""
    by = np.floor(tw["pixel_lat"] / agg).astype(np.int64)
    bx = np.floor(tw["pixel_lon"] / agg).astype(np.int64)
    _, block = np.unique(np.column_stack([by, bx]), axis=0, return_inverse=True)
    block = block.ravel()
    nb = block.max() + 1
    w = np.asarray(pixel_area, dtype=np.float64)
    wsum = np.bincount(block, weights=w, minlength=nb)
    obs = tw["twsa_obs"].astype(np.float64)
    ok = np.isfinite(obs)
    num = np.zeros((nb, obs.shape[1])); den = np.zeros((nb, obs.shape[1]))
    np.add.at(num, block, np.where(ok, obs, 0.0) * w[:, None])
    np.add.at(den, block, ok * w[:, None])
    full = den >= wsum[:, None] * (1 - 1e-9)                          # a block month needs GRACE on all its pixels
    obs_b = np.where(full, num / np.maximum(den, 1e-12), np.nan)
    # cells: weight within the block = weight within the pixel × pixel area / block area
    cpix = tw["pixel"]
    cw = tw["weight"] * w[cpix] / wsum[block[cpix]]
    mean = lambda v: np.bincount(block, weights=v * w, minlength=nb) / wsum
    print(f"[TWSA] aggregated to {nb} blocks of {agg}° (median {int(np.median(np.bincount(block)))} GRACE pixels per block)")
    return {"cell": tw["cell"], "pixel": block[cpix], "weight": cw, "cover": mean(tw["cover"]),
            "pixel_lat": mean(tw["pixel_lat"]), "pixel_lon": mean(tw["pixel_lon"]), "twsa_obs": obs_b.astype(np.float32)}


# -----
# Domain and gauges
# -----
def select_routing_gauges(start, end):
    if config.ROUTING_GAUGE_LIST is not None:
        return pd.read_csv(config.ROUTING_GAUGE_LIST, header=None)[0].astype(np.int64).to_numpy()
    # ROUTING_BBOX: one (lon_min, lon_max, lat_min, lat_max) box or a list of boxes
    bboxes = config.ROUTING_BBOX if isinstance(config.ROUTING_BBOX, list) else [config.ROUTING_BBOX]
    selected = [select_gauges(
        config.ROUTING_PARAMETERS_NC, config.ROUTING_GAUGE_Q_NC, bbox=bbox,
        start=start, end=end, area_tol=config.ROUTING_AREA_TOL, min_area_km2=config.ROUTING_MIN_AREA_KM2,
        min_days=config.ROUTING_MIN_DAYS, allocation_path=config.ROUTING_GAUGE_ALLOCATION,
        max_area_km2=config.ROUTING_MAX_AREA_KM2,
    ) for bbox in bboxes]
    return pd.unique(np.concatenate(selected))


def load_sites():
    """FLUXNET sites of ROUTING_SITE_LIST → DataFrame (index: site name) with lon, lat, igbp and cell (catchment id)."""
    names = [s.strip() for s in open(config.ROUTING_SITE_LIST) if s.strip()]
    info  = pd.read_csv(config.ROUTING_SITE_INFO).set_index("sitename").loc[names]
    raw   = _read_nc(config.ROUTING_PARAMETERS_NC)
    cid   = _land_cid(info["lon"].values, info["lat"].values, raw["grid"])
    if not np.isin(cid, raw["catchment_id"]).all():
        raise ValueError(f"Sites without a river-network cell: {list(info.index[~np.isin(cid, raw['catchment_id'])])}")
    return pd.DataFrame({"lon": info["lon"].values, "lat": info["lat"].values, "igbp": info["igbp_land_use"].values,
                         "cell": cid}, index=info.index)


def add_cells(dom, catchment_ids):
    """Append the cells that are not yet in the domain; appended cells drain nowhere and receive no inflow."""
    n_dom = len(dom["longitude"])
    new   = np.setdiff1d(np.unique(catchment_ids), dom["catchment_id"])
    if new.size == 0:                                  # all cells already in the domain (e.g. FLUXNET sites in the basins)
        return dom
    raw   = _read_nc(config.ROUTING_PARAMETERS_NC)
    pos   = np.searchsorted(raw["catchment_id"], new, sorter=np.argsort(raw["catchment_id"]))
    pos   = np.argsort(raw["catchment_id"])[pos]
    lon   = np.concatenate([dom["longitude"], raw["longitude"][pos]])
    lat   = np.concatenate([dom["latitude"], raw["latitude"][pos]])
    geometry, _ = build_geometry_for_coords(config.ROUTING_PARAMETERS_NC, lon, lat, dtype=torch.float32)
    if not np.array_equal(geometry["catchment_id"][:n_dom], dom["catchment_id"]):
        raise ValueError("Appended cells changed the order of the domain cells")
    # Cut the links to and from the appended cells
    down = geometry["downstream_idx"].clone()
    cut  = (torch.arange(len(down)) >= n_dom) | (down >= n_dom)
    down[cut] = torch.arange(len(down))[cut]
    geometry["downstream_idx"] = down
    geometry["sink_mask"]      = geometry["sink_mask"] | cut
    dom.update(geometry=geometry, longitude=lon, latitude=lat, catchment_id=geometry["catchment_id"])
    return dom


def load_site_et(sites, catchment_id, idx_daily):
    """FLUXNET ET (mm/day, from latent heat) per site cell → (cells [S], names [S], et [S, T]); sites sharing a cell are averaged."""
    flux = xr.open_dataset(config.ROUTING_SITE_ET_NC)["flux_data"].sel(site=sites.index.values)
    flux = flux.reindex(time=idx_daily)
    le   = flux.sel(variable="Qle").transpose("site", "time").values                        # W/m²
    t_c  = flux.sel(variable="Tair").transpose("site", "time").values - 273.15
    et   = le * 86400.0 / ((2.501 - 0.002361 * np.where(np.isfinite(t_c), t_c, 10.0)) * 1e6)
    pos  = pd.Series(np.arange(len(catchment_id)), index=catchment_id)[sites["cell"].values].values
    cells, inv = np.unique(pos, return_inverse=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        et_cell = np.stack([np.nanmean(et[inv == k], axis=0) for k in range(len(cells))]).astype(np.float32)
    names = np.array(["+".join(sites.index[inv == k]) for k in range(len(cells))])
    print(f"[Sites] {len(sites)} FLUXNET sites in {len(cells)} cells, {int(np.isfinite(et_cell).sum())} site-days of ET")
    return cells, names, et_cell


def country_cells(countries):
    """Catchment ids of the river-network cells whose centre lies in the countries (Natural Earth ADMIN names)."""
    import shapefile
    from matplotlib.path import Path as MPath
    raw = _read_nc(config.ROUTING_PARAMETERS_NC)
    pts = np.column_stack([raw["longitude"], raw["latitude"]])
    inside = np.zeros(len(pts), dtype=bool)
    reader = shapefile.Reader(config.ROUTING_COUNTRIES_SHP)
    field = [f[0] for f in reader.fields[1:]].index("ADMIN")
    found = set()
    for rec, shp in zip(reader.records(), reader.shapes()):
        if rec[field] not in countries:
            continue
        found.add(rec[field])
        p = np.asarray(shp.points)
        for a, b in zip(shp.parts, list(shp.parts[1:]) + [len(p)]):
            part = p[a:b]
            (x0, y0), (x1, y1) = part.min(0), part.max(0)
            box = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
            inside[box] |= MPath(part).contains_points(pts[box])
    if set(countries) - found:
        raise ValueError(f"Countries not in {config.ROUTING_COUNTRIES_SHP}: {sorted(set(countries) - found)}")
    return raw["catchment_id"][inside]


def build_routing_domain(gauge_ids):
    """Union of the gauges' upstream basins, extended by ROUTING_DOMAIN_* settings,
    plus the FLUXNET site cells as unrouted single cells."""
    extra_ids = []
    countries = getattr(config, "ROUTING_DOMAIN_COUNTRIES", None)
    if countries:
        extra_ids.append(country_cells(countries))
    bbox = getattr(config, "ROUTING_DOMAIN_BBOX", None)
    if bbox is not None:
        raw = _read_nc(config.ROUTING_PARAMETERS_NC)
        lon, lat = raw["longitude"], raw["latitude"]
        extra_ids.append(raw["catchment_id"][(lon >= bbox[0]) & (lon <= bbox[1]) & (lat >= bbox[2]) & (lat <= bbox[3])])
    if getattr(config, "ROUTING_DOMAIN_EXTRA_BASINS", False):
        a = pd.read_csv(config.ROUTING_EXTRA_GAUGES)
        err = (a["gauge_allocated_area_km2"] - a["gauge_reported_area_km2"]).abs() / a["gauge_reported_area_km2"]
        a = a[err <= config.ROUTING_AREA_TOL]
        cid = np.concatenate([a["gauge_catchment_id"].to_numpy(), a["gauge_catchment_id2"].to_numpy()])
        extra_ids.append(cid[cid >= 0].astype(np.int64))
    dom = build_training_domain(
        config.ROUTING_PARAMETERS_NC, list(gauge_ids), min_area_km2=config.ROUTING_MIN_AREA_KM2,
        allocation_path=config.ROUTING_GAUGE_ALLOCATION, dtype=torch.float32,
        extra_catchment_ids=np.concatenate(extra_ids) if extra_ids else None,
    )
    if config.ROUTING_SITE_LIST is not None:
        dom = add_cells(dom, load_sites()["cell"].values)
    # A gauge can be allocated to two cells: its Q is their sum, its area their upstream area
    cells = dom["gauge_cell"].numpy().reshape(len(dom["gauge_ids"]), -1)
    cells = np.where(dom["gauge_cell_mask"].numpy().reshape(cells.shape), cells, -1)
    upstream_area = dom["geometry"]["upstream_area_m2"]
    dom["gauge_cell"]    = cells
    dom["gauge_area_m2"] = np.where(cells >= 0, upstream_area[np.clip(cells, 0, None)], 0.0).sum(axis=1)
    return dom


def load_routing_dataset_with_cache(start_year, end_year, cache_dir="cache"):
    """Routing domain, cell drivers / attributes and gauge Q (cached).
    Returns dict: geometry, x_drivers [C, T, n_drivers], attr_raw [C, cols], gauge_cell [G, 1 or 2] (-1 = none),
    q_obs [G, T] (m³/s), ...; optional et_obs [C, T], site_et [S, T] (mm/day) and twsa."""
    start, end = f"{start_year}-01-01", f"{end_year}-12-31"
    gauge_ids = select_routing_gauges(f"{config.TRAIN_START_YEAR}-01-01", end)
    print(f"[Routing] Gauges selected: {len(gauge_ids)}")
    dom = build_routing_domain(gauge_ids)
    geometry = dom["geometry"]
    print(f"[Routing] Domain: {geometry['catchment_id'].size} cells, {len(dom['gauge_ids'])} gauges, "
          f"{int(geometry['sink_mask'].sum())} outlets")

    config_hash = get_config_hash({
        "parameters_nc": config.ROUTING_PARAMETERS_NC,
        "gauge_q_nc": config.ROUTING_GAUGE_Q_NC,
        "catchment_id": get_config_hash({"cid": geometry["catchment_id"].tolist()}),
        "gauge_ids": dom["gauge_ids"].tolist(),
        "attr_paths": list(config.ROUTING_ATTR_PATHS),
        "driver_paths": {k: list(v) if isinstance(v, tuple) else v for k, v in config.ROUTING_DRIVER_PATHS.items()},
        "driver_convert": {k: list(v) for k, v in config.ROUTING_DRIVER_CONVERT.items()},
        # only when set (keeps old hashes)
        **({"driver_valid": {k: list(v) for k, v in config.ROUTING_DRIVER_VALID.items()}}
           if getattr(config, "ROUTING_DRIVER_VALID", None) else {}),
        "input_cols": config.INPUT_COLS,
        "start_year": start_year,
        "end_year": end_year,
    })
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"cached_routing_{config_hash}.npz")

    cell_lat = np.asarray(dom["latitude"], dtype=np.float64)
    cell_lon = np.asarray(dom["longitude"], dtype=np.float64)

    if os.path.exists(cache_path):
        npz = np.load(cache_path, allow_pickle=False)
        x_drivers = npz["x_drivers"]
        idx_daily = pd.to_datetime(npz["idx_daily"])
        attr_raw  = pd.DataFrame(npz["attr_values"], columns=npz["attr_columns"].tolist())
        q_obs     = npz["q_obs"]
        print(f"[Cache] Loaded routing dataset: {cache_path}")
    else:
        attr_raw = load_cell_attributes(config.ROUTING_ATTR_PATHS, cell_lat, cell_lon)
        x_drivers, idx_daily = load_cell_drivers(config.ROUTING_DRIVER_PATHS, cell_lat, cell_lon,
                                                 start_year, end_year, convert=config.ROUTING_DRIVER_CONVERT)
        attr_raw = add_lai_stats(attr_raw, x_drivers)
        obs = load_gauge_discharge(config.ROUTING_GAUGE_Q_NC, dom["gauge_ids"].tolist(), start, end)
        if not np.array_equal(obs["gauge_ids"], dom["gauge_ids"]):
            raise ValueError("Some domain gauges are missing in ROUTING_GAUGE_Q_NC")
        q_obs = obs["discharge"].numpy()
        np.savez(cache_path + ".tmp.npz",
                 x_drivers=x_drivers,
                 idx_daily=np.array(idx_daily.strftime("%Y-%m-%d"), dtype="U10"),
                 attr_values=attr_raw.to_numpy(dtype=np.float64),
                 attr_columns=np.array(attr_raw.columns, dtype=str),
                 q_obs=q_obs)
        os.replace(cache_path + ".tmp.npz", cache_path)   # complete file only
        print(f"[Cache] Saved routing dataset: {cache_path}")

    attr_raw["upstream_area"] = np.asarray(geometry["upstream_area_m2"]) / 1e6

    data = {
        "geometry": geometry,
        "cell_lon": cell_lon,
        "cell_lat": cell_lat,
        "x_drivers": x_drivers,
        "attr_raw": attr_raw,
        "gauge_ids": dom["gauge_ids"],
        "gauge_cell": dom["gauge_cell"],
        "gauge_area_m2": dom["gauge_area_m2"],
        "q_obs": q_obs,
        "idx_daily": idx_daily,
        "gauge_lon": cell_lon[dom["gauge_cell"][:, 0]],
        "gauge_lat": cell_lat[dom["gauge_cell"][:, 0]],
    }
    if config.ROUTING_SITE_LIST is not None:
        if config.ROUTING_ET_PATH is not None:
            raise ValueError("Set either ROUTING_SITE_LIST (FLUXNET ET) or ROUTING_ET_PATH (gridded ET), not both")
        data["site_cell"], data["site_names"], data["site_et"] = load_site_et(load_sites(), geometry["catchment_id"], idx_daily)
    elif getattr(config, "ROUTING_ET_PATH", None) is not None:
        data["et_obs"] = load_cell_et_with_cache(cell_lat, cell_lon, geometry["catchment_id"], idx_daily, cache_dir)
    if getattr(config, "ROUTING_TWSA_PATH", None) is not None:
        data["twsa"] = load_twsa_pixels(cell_lat, cell_lon, np.asarray(geometry["cell_area_m2"]), idx_daily)
    return data


def load_extra_gauges(data):
    """Independent evaluation gauges (ROUTING_EXTRA_GAUGES) in the domain, never used in training.
    Returns dict for RoutingTargets (gauge_cell [G, 2], -1 = none; q_obs [G, T] m³/s), or None if none left."""
    a = pd.read_csv(config.ROUTING_EXTRA_GAUGES)
    pos = {int(c): i for i, c in enumerate(data["geometry"]["catchment_id"])}
    cell1 = a["gauge_catchment_id"].map(pos)
    cell2 = a["gauge_catchment_id2"].map(pos)
    in_domain = cell1.notna() & ((a["gauge_catchment_id2"] < 0) | cell2.notna())
    err = (a["gauge_allocated_area_km2"] - a["gauge_reported_area_km2"]).abs() / a["gauge_reported_area_km2"]
    a = a.assign(cell1=cell1, cell2=cell2)[in_domain & (err <= config.ROUTING_AREA_TOL)
                                           & ~a["gauge_station_id"].isin(data["gauge_ids"])]
    if a.empty:
        return None
    idx_daily = data["idx_daily"]
    obs = load_gauge_discharge(config.ROUTING_GAUGE_Q_NC, a["gauge_station_id"].tolist(),
                               idx_daily[0].strftime("%Y-%m-%d"), idx_daily[-1].strftime("%Y-%m-%d"))
    a = a.iloc[obs["order"]]
    q_obs = obs["discharge"].numpy()
    active = np.asarray(idx_daily.year >= config.TRAIN_START_YEAR)
    keep = np.isfinite(q_obs[:, active]).sum(axis=1) >= config.ROUTING_MIN_DAYS
    a, q_obs = a[keep], q_obs[keep]
    if a.empty:
        return None
    cells = np.stack([a["cell1"].to_numpy(), a["cell2"].fillna(-1).to_numpy()], axis=1).astype(np.int64)
    upstream_area = np.asarray(data["geometry"]["upstream_area_m2"])
    return {
        "gauge_ids": a["gauge_station_id"].to_numpy(np.int64),
        "gauge_cell": cells,
        "gauge_area_m2": np.where(cells >= 0, upstream_area[np.clip(cells, 0, None)], 0.0).sum(axis=1),
        "q_obs": q_obs,
        "reported_area_km2": a["gauge_reported_area_km2"].to_numpy(),
        "gauge_lon": data["cell_lon"][cells[:, 0]],
        "gauge_lat": data["cell_lat"][cells[:, 0]],
    }


def use_training_domain_attributes(data, start_year, end_year):
    """Extended domain: copy the training-domain attributes to its cells (nearest-pixel match can differ).
    Returns (n training-domain cells, n changed)."""
    keys = ("ROUTING_DOMAIN_BBOX", "ROUTING_DOMAIN_COUNTRIES", "ROUTING_DOMAIN_EXTRA_BASINS")
    extended = {k: getattr(config, k, None) for k in keys}
    if not any(extended.values()):
        return 0, 0
    for k in keys:
        setattr(config, k, None)
    try:
        ref = load_routing_dataset_with_cache(start_year, end_year)
    finally:
        for k, v in extended.items():
            setattr(config, k, v)
    pos = {int(c): i for i, c in enumerate(ref["geometry"]["catchment_id"])}
    rows = [i for i, c in enumerate(data["geometry"]["catchment_id"]) if int(c) in pos]
    src = [pos[int(data["geometry"]["catchment_id"][i])] for i in rows]
    cols = list(ref["attr_raw"].columns)
    new = ref["attr_raw"].iloc[src][cols].to_numpy(float)
    changed = int((np.abs(data["attr_raw"].iloc[rows][cols].to_numpy(float) - new) > 1e-9).any(axis=1).sum())
    data["attr_raw"].loc[data["attr_raw"].index[rows], cols] = new
    return len(rows), changed
