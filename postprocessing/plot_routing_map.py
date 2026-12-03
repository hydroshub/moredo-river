"""Map of routing forward runs: mean routed discharge, gauge NSE and hydrographs at 4 gauges.

Reads the outputs of scripts/inference_routing.py in --run_dir for one or more folds. With several
folds (spatial CV), discharge is the mean over the fold models and each gauge is shown from the
fold where it is a test gauge. Writes routing_map_{tag}.png/.pdf to --run_dir (or --out_dir / --name).
"""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

# Optional map layers under MOREDO_DATA_DIR (as in configs/config_base.py); skipped when missing
DATA_DIR    = os.environ.get("MOREDO_DATA_DIR", "path/to/data")
GRDC_BASINS = os.path.join(DATA_DIR, "GRDC/new_GRDC/stationbasins-6.geojson")                     # station names
BORDERS     = os.path.join(DATA_DIR, "NaturalEarth/cultural/ne_10m_admin_0_boundary_lines_land.shp")
LAND        = os.path.join(DATA_DIR, "NaturalEarth/physical/ne_10m_land.shp")
LAND_COLOR, OCEAN_COLOR = "#f2f2f0", "#d4e6f4"   # light grey land, light blue ocean
STATIONS    = [6435060, 6242401, 6340110, 6335602]   # Rhine @ Lobith, Danube @ Kienstock, Elbe @ Neu Darchau, Neckar @ Plochingen

SURFACE, INK, INK_2, INK_3, GRID = "#ffffff", "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
# Discharge: sequential blue. NSE classes: green below 0, reds darkening from 0 to ≥ 0.7
BLUES      = ["#b7d3f6", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
NSE_BINS   = [-np.inf, 0.0, 0.3, 0.5, 0.7, np.inf]
NSE_LABELS = ["< 0", "0 – 0.3", "0.3 – 0.5", "0.5 – 0.7", "≥ 0.7"]
ORANGES    = ["#31a354", "#fcbba1", "#fb6a4a", "#de2d26", "#a50f15"]
ROUTED, UNROUTED, COMPARE = "#2a78d6", INK_3, "#e8730c"


def station_names(path):
    try:
        j = json.loads(open(path, encoding="latin-1").read())
    except OSError:
        return {}
    out = {}
    for f in j["features"]:
        a = f["attributes"]
        out[int(a["grdc_no"])] = (str(a.get("river") or "").title(), str(a.get("station") or "").title())
    return out


def draw_borders(ax, extent):
    try:
        import shapefile
        for shp in shapefile.Reader(BORDERS).shapes():
            pts = np.asarray(shp.points)
            if len(pts) == 0:
                continue
            x0, y0 = pts.min(0); x1, y1 = pts.max(0)
            if x1 < extent[0] or x0 > extent[1] or y1 < extent[2] or y0 > extent[3]:
                continue
            for a, b in zip(shp.parts, list(shp.parts[1:]) + [len(pts)]):
                ax.plot(pts[a:b, 0], pts[a:b, 1], color=INK_2, lw=0.9, solid_capstyle="round", zorder=1.5,
                        path_effects=[pe.withStroke(linewidth=2.2, foreground=SURFACE)])
    except Exception as err:
        print(f"(country borders skipped: {err})")


def draw_land(ax, extent):
    """Ocean as the axes background, land polygons (Natural Earth 10 m) in light grey."""
    ax.set_facecolor(OCEAN_COLOR)
    try:
        import shapefile
        from matplotlib.path import Path as MPath
        from matplotlib.patches import PathPatch
        for shp in shapefile.Reader(LAND).shapes():
            pts = np.asarray(shp.points)
            if len(pts) == 0:
                continue
            verts, codes = [], []
            for a, b in zip(shp.parts, list(shp.parts[1:]) + [len(pts)]):
                part = pts[a:b]
                x0, y0 = part.min(0); x1, y1 = part.max(0)
                if x1 < extent[0] or x0 > extent[1] or y1 < extent[2] or y0 > extent[3]:
                    continue
                verts.extend(part.tolist()); codes.extend([MPath.MOVETO] + [MPath.LINETO] * (len(part) - 1))
            if verts:
                ax.add_patch(PathPatch(MPath(verts, codes), facecolor=LAND_COLOR, edgecolor="none", zorder=0.5))
    except Exception as err:
        print(f"(land skipped: {err})")


def load_runs(run, seed, folds):
    """Mean cell discharge over the folds; per gauge the fold where it is tested."""
    cells, gqs, tables = [], [], []
    for f in folds:
        tag = f"seed{seed}_fold{f}"
        cell_file = run / f"cell_q_{tag}.npz"                       # may be absent (no cell outputs)
        cells.append(np.load(cell_file) if cell_file.exists() else None)
        gqs.append(np.load(run / f"gauge_q_{tag}.npz"))
        tables.append(pd.read_csv(run / f"eval_gauges_{tag}.csv"))

    q = np.mean([c["q_mean_m3s"] for c in cells], axis=0) if cells[0] is not None else None
    t = tables[0][["gauge_id", "area_km2"]].copy()
    t["fold_idx"] = -1
    for i, gq in enumerate(gqs):
        tested = gq["test_gauges"] if "test_gauges" in gq.files else np.ones(len(t), dtype=bool)
        t.loc[tested & (t.fold_idx < 0), "fold_idx"] = i
    for col in ("nse_routed_test", "nse_unrouted_test"):
        t[col] = [tables[i][col][g] if i >= 0 else np.nan for g, i in enumerate(t.fold_idx)]
    return cells[0], q, gqs, t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--folds", type=int, nargs="+", required=True, help="One fold, or all folds of a spatial CV")
    parser.add_argument("--stations", type=int, nargs="+", default=STATIONS, help="GRDC ids of the hydrograph panels")
    parser.add_argument("--year", type=int, default=2013, help="Year shown in the hydrographs")
    parser.add_argument("--out_dir", default=None, help="Output directory (default: --run_dir)")
    parser.add_argument("--name", default=None, help="Output file name without extension (default: routing_map_{tag})")
    parser.add_argument("--label", default="routed", help="Label of this run in the hydrographs")
    parser.add_argument("--compare_dir", default=None,
                        help="Run directory of a second model: its routed Q replaces the unrouted Q in the hydrographs")
    parser.add_argument("--compare_label", default="compare", help="Label of the --compare_dir run in the hydrographs")
    parser.add_argument("--independent", action="store_true",
                        help="Also show the independent gauges of --run_dir (eval_independent_*.csv, NSE mean over the "
                             "folds) as small squares")
    parser.add_argument("--bbox", type=float, nargs=4, default=None, metavar=("LON_MIN", "LON_MAX", "LAT_MIN", "LAT_MAX"),
                        help="Map extent (cell centres); default: all cells of the run")
    args = parser.parse_args()

    run = Path(args.run_dir)
    out = Path(args.out_dir) if args.out_dir else run
    out.mkdir(parents=True, exist_ok=True)
    cell, q, gqs, t = load_runs(run, args.seed, args.folds)
    cmp = load_runs(Path(args.compare_dir), args.seed, args.folds) if args.compare_dir else None
    names   = station_names(GRDC_BASINS)
    spatial = len(args.folds) > 1
    tag     = f"seed{args.seed}_fold{args.folds[0]}" if not spatial else f"seed{args.seed}_spatialcv"

    lon, lat   = cell["cell_lon"], cell["cell_lat"]
    down, sink = cell["downstream_idx"], cell["sink_mask"].astype(bool)
    t["cell"]  = cell["gauge_cell"][:, 0]
    letters    = "ABCDEFGH"[:len(args.stations)]

    test_dates  = pd.to_datetime(gqs[0]["dates"])[gqs[0]["test_mask"].astype(bool)]
    test_period = f"{test_dates.year.min()}–{test_dates.year.max()}"
    if spatial:
        q_desc   = f"mean of {len(args.folds)} fold models"
        nse_desc = "spatial CV, test gauges"
    else:
        q_desc   = f"fold {args.folds[0]}"
        nse_desc = f"test years {test_period}"

    # ----- Layout: map left, hydrographs right -----
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK_3, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK, "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(13, 7.4), facecolor=SURFACE)
    gs  = fig.add_gridspec(len(args.stations), 2, width_ratios=[1.45, 0.67], wspace=0.12, hspace=0.55,
                           left=0.045, right=0.98, top=0.92, bottom=0.15)
    ax  = fig.add_subplot(gs[:, 0], facecolor=SURFACE)
    ax.set_anchor("NW")

    # River network: cell → downstream cell, width and colour by mean discharge
    interior = ~sink
    seg = np.stack([np.column_stack([lon[interior], lat[interior]]),
                    np.column_stack([lon[down[interior]], lat[down[interior]]])], axis=1)
    qi    = np.clip(q[interior], 0.1, None)
    order = np.argsort(qi)   # big rivers on top
    norm  = LogNorm(vmin=1, vmax=np.percentile(qi, 99.9))
    cmap  = LinearSegmentedColormap.from_list("blues", BLUES)
    width = 0.25 + 2.6 * np.clip(norm(qi), 0, 1) ** 1.5
    lc = LineCollection(seg[order], cmap=cmap, norm=norm, linewidths=width[order], capstyle="round", zorder=2)
    lc.set_array(qi[order])
    ax.add_collection(lc)

    b = args.bbox if args.bbox else (lon.min(), lon.max(), lat.min(), lat.max())
    extent = (b[0] - 0.2, b[1] + 0.2, b[2] - 0.2, b[3] + 0.2)
    draw_land(ax, extent)
    draw_borders(ax, extent)

    # Gauges: NSE class
    gx, gy = lon[t.cell], lat[t.cell]
    nse = t.nse_routed_test.to_numpy()
    has = np.isfinite(nse)
    ncm   = ListedColormap(ORANGES)
    nnorm = BoundaryNorm(NSE_BINS[1:-1], ncm.N, extend="both")
    ax.scatter(gx[~has], gy[~has], s=22, facecolor=SURFACE, edgecolor=INK_3, lw=0.8, zorder=4)
    ax.scatter(gx[has], gy[has], s=38, c=nse[has], cmap=ncm, norm=nnorm, edgecolor=INK_2, lw=0.7, zorder=5)
    n_ind = 0
    if args.independent:
        per = [pd.read_csv(run / f"eval_independent_seed{args.seed}_fold{f}.csv").set_index("gauge_id") for f in args.folds]
        ind = per[0][["lon", "lat"]].assign(nse=pd.concat([p.nse for p in per], axis=1).mean(axis=1)).dropna()
        n_ind = len(ind)
        ax.scatter(ind.lon, ind.lat, s=13, marker="s", c=ind.nse, cmap=ncm, norm=nnorm, edgecolor=INK_2, lw=0.4, zorder=4.5)
    for letter, gid in zip(letters, args.stations):
        r = t.index[t.gauge_id == gid][0]
        ax.scatter(gx[r], gy[r], s=120, facecolor="none", edgecolor=INK, lw=1.4, zorder=6)
        ax.annotate(letter, (gx[r], gy[r]), xytext=(7, 6), textcoords="offset points", fontsize=10,
                    fontweight="bold", color=INK, zorder=7, path_effects=[pe.withStroke(linewidth=3, foreground=SURFACE)])

    ax.set_xlim(extent[:2]); ax.set_ylim(extent[2:])
    ax.set_aspect(1 / np.cos(np.deg2rad(np.mean(extent[2:]))))
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
    ax.tick_params(length=2)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.set_title(f"Mean routed discharge {cell['period']} and gauge NSE ({nse_desc})",
                 loc="left", fontsize=10, color=INK, pad=8)

    # Legends
    cax = ax.inset_axes([0.0, -0.105, 0.45, 0.025])          # below the map, under the longitude axis
    cb  = fig.colorbar(lc, cax=cax, orientation="horizontal")
    cb.set_label(f"Mean routed discharge (m³/s), {q_desc}", color=INK, fontsize=10)
    cb.outline.set_visible(False); cax.tick_params(labelsize=10, length=2)
    cax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    handles = [Line2D([], [], marker="o", ls="", ms=6.5, mfc=c, mec=INK_2, mew=0.7, label=l) for c, l in zip(ORANGES, NSE_LABELS)]
    if (~has).any():
        handles.append(Line2D([], [], marker="o", ls="", ms=5.5, mfc=SURFACE, mec=INK_3, label="no test data"))
    if args.independent:
        handles += [Line2D([], [], marker="o", ls="", ms=6.5, mfc=SURFACE, mec=INK_2, mew=0.7, label=f"held-out ({int(has.sum())})"),
                    Line2D([], [], marker="s", ls="", ms=4, mfc=SURFACE, mec=INK_2, mew=0.6, label=f"independent ({n_ind})")]
    leg = ax.legend(handles=handles, title="Gauge NSE", loc="lower right",
                    fontsize=10, title_fontsize=10, frameon=True, framealpha=0.92, edgecolor=GRID,
                    facecolor=SURFACE, borderpad=0.7, labelcolor=INK)
    leg.get_title().set_color(INK)

    # ----- Hydrographs at the representative gauges (each from the fold where it is tested) -----
    hydro = []
    for k, (letter, gid) in enumerate(zip(letters, args.stations)):
        h  = fig.add_subplot(gs[k, 1], facecolor=SURFACE)
        hydro.append(h)
        r  = t.index[t.gauge_id == gid][0]
        gq = gqs[max(t.fold_idx[r], 0)]
        g  = list(gq["gauge_ids"]).index(gid)
        dates  = pd.to_datetime(gq["dates"])
        sel    = dates.year == args.year
        to_m3s = t.area_km2[r] * 1e6 / 86.4e6
        if cmp is None:
            h.plot(dates[sel], gq["q_unrouted_mm"][g, sel] * to_m3s, color=UNROUTED, lw=0.9, ls=(0, (3, 1.5)),
                   label="unrouted", zorder=2)
        else:
            cg = cmp[2][max(cmp[3].fold_idx[r], 0)]
            h.plot(dates[sel], cg["q_routed_mm"][list(cg["gauge_ids"]).index(gid), sel] * to_m3s, color=COMPARE, lw=1.1,
                   label=args.compare_label, zorder=2)
        h.plot(dates[sel], gq["q_routed_mm"][g, sel] * to_m3s, color=ROUTED, lw=1.4, label=args.label, zorder=3)
        h.plot(dates[sel], gq["q_obs_mm"][g, sel] * to_m3s, color=INK, lw=1.0, label="observed", zorder=4)
        river, station = names.get(int(gid), ("", ""))
        label = f"{river.replace(' River', '')} @ {station}" if river or station else f"GRDC {gid}"
        h.set_title(f"{letter}   {label}  ({t.area_km2[r]:,.0f} km²)", loc="left", fontsize=10,
                    color=INK, fontweight="bold")
        other = (f"unrouted {t.nse_unrouted_test[r]:.2f}" if cmp is None
                 else f"{args.compare_label} {cmp[3].nse_routed_test[r]:.2f}")
        h.text(0.995, 0.96, f"NSE: {args.label} {t.nse_routed_test[r]:.2f} · {other}",
               transform=h.transAxes, ha="right", va="top",
               fontsize=10, color=INK, zorder=5, bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec="none", alpha=0.9))
        h.set_ylabel("Q (m³/s)")
        h.set_ylim(bottom=0)
        h.grid(axis="y", color=GRID, lw=0.6); h.set_axisbelow(True)
        for side in ("top", "right"):
            h.spines[side].set_visible(False)
        h.tick_params(length=2)
        h.margins(x=0)
        h.set_ylim(top=h.get_ylim()[1] * 1.15)
        h.xaxis.set_major_locator(mdates.MonthLocator())
        h.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        if k == 0:
            h.legend(loc="lower right", bbox_to_anchor=(1.0, 1.28), fontsize=10, frameon=False,
                     ncol=3, labelcolor=INK, handlelength=2.2)
        if k < len(args.stations) - 1:
            h.set_xticklabels([])
    h.set_xlabel(f"{args.year} (daily)")                     # under the months of the last hydrograph

    fig.canvas.draw()
    shift = min(a.get_position().x0 for a in hydro) - (ax.get_position().x1 + 0.065)   # 0.065: y ticks and label
    if shift > 0:
        for a in hydro:
            p = a.get_position(); a.set_position([p.x0 - shift, p.y0, p.width, p.height])
    name = args.name or f"routing_map_{tag}"
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=220, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.08)
    print(f"Saved {out}/{name}.png and .pdf")


if __name__ == "__main__":
    main()
