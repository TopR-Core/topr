"""Write a self-contained HTML map of a TopR run for inspection.

    python tools/grid_viewer.py <run_dir> [-o grid.html] [--title "Bad Honnef"]

<run_dir> is the output_folder of create_grid with output_format="geojson": the folder that
holds the LV and/or MV run folders (or one of those folders itself). The page shows the
buildings, LV cables coloured by subgrid, parallel cables, ring closures, busbars, service lines, MV cables,
MV/LV stations coloured by transformer utilisation, customer stations, HV/MV infeeds,
distributors and open points, with a sortable station table. It needs no server: open it in any browser.

Coordinates are projected to EPSG:3035 and stored as integer decimetres relative to the
south-west corner of the area, which keeps a town of ~10 000 buildings at about 2 MB.
"""

import argparse
import json
import subprocess
import warnings
from datetime import UTC
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

TEMPLATE = Path(__file__).with_name("grid_viewer.html")


def _read(folder, name):
    if folder is None:
        return None
    path = folder / f"{name}.geojson"
    if not path.exists():
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return gpd.read_file(path).to_crs(3035)


def _num(value, digits=None):
    value = pd.to_numeric(value, errors="coerce")
    if pd.isna(value):
        return None
    return round(float(value), digits) if digits is not None else float(value)


def _find_runs(run_dir):
    candidates = [run_dir, *sorted(p for p in run_dir.iterdir() if p.is_dir())]
    lv = next((p for p in candidates if (p / "lv_lines.geojson").exists()), None)
    mv = next((p for p in candidates if (p / "mv_lines.geojson").exists()), None)
    if lv is None and mv is None:
        raise SystemExit(f"no TopR geojson output (lv_lines/mv_lines) found in {run_dir}")
    return lv, mv


def build_data(run_dir):
    """The viewer's data: compact geometry per layer, station attributes and a summary."""
    lv_dir, mv_dir = _find_runs(Path(run_dir))
    area = _read(lv_dir, "area_boundary")
    if area is None:
        area = _read(mv_dir, "area_boundary")
    x0, y0, x1, y1 = area.total_bounds
    x0, y0, x1, y1 = x0 - 300, y0 - 300, x1 + 300, y1 + 300

    def flat(coords):
        a = np.asarray(coords)[:, :2]
        return np.round((a - [x0, y0]) * 10).astype(int).ravel().tolist()

    def lines(gdf):
        out = []
        for geom in gdf.geometry:
            if geom is None:
                out.append([])
                continue
            parts = geom.geoms if geom.geom_type.startswith("Multi") else [geom]
            out.append([flat(p.coords) for p in parts])
        return out

    def polys(gdf, tolerance):
        out = []
        for geom in [] if gdf is None else gdf.geometry:
            if geom is None:
                continue
            geom = geom.simplify(tolerance)
            if geom.geom_type in ("LineString", "LinearRing"):
                out.append(flat(geom.coords))
                continue
            for p in getattr(geom, "geoms", [geom]):
                if hasattr(p, "exterior"):
                    out.append(flat(p.exterior.coords))
        return out

    def seg_ids(series):
        return [None if pd.isna(s) else int(s) for s in pd.to_numeric(series, errors="coerce")]

    data = {"extent": [0, 0, round((x1 - x0) * 10), round((y1 - y0) * 10)]}
    data["area"] = polys(area, 2)
    data["buildings"] = {
        kind: polys(_read(lv_dir, f"buildings_{kind}"), 0.5)
        for kind in ["residential", "commercial", "other"]
    }
    empty = {"geom": [], "seg": [], "par": [], "km": []}
    data["lv_main"], data["lv_service"], data["lv_station_links"] = empty, empty, []
    data["lv_rings"], data["lv_busbars"] = [], []
    data["stations"], data["cds"], data["no_points"], data["customers"] = [], [], [], []
    summary = {}

    ll = _read(lv_dir, "lv_lines")
    if ll is not None:
        main = ll[ll.line_type == "line_connections"]
        par = main.get("parallel_cable", pd.Series(False, index=main.index))
        data["lv_main"] = {
            "geom": lines(main),
            "seg": seg_ids(main.segment_id),
            "par": [bool(p) for p in par.fillna(False)],
        }
        svc = ll[ll.line_type == "line_buildings"]
        data["lv_service"] = {"geom": lines(svc), "seg": seg_ids(svc.segment_id)}
        data["lv_station_links"] = lines(ll[ll.line_type == "substation_connection"])
        ring = main.get("ring_closure", pd.Series(False, index=main.index))
        data["lv_rings"] = lines(main[ring.fillna(False).astype(bool)])
        summary["lv_main_km"] = round(float(main.length_km.sum()), 1)
        summary["lv_service_km"] = round(float(svc.length_km.sum()), 1)

        bb = _read(lv_dir, "lv_busbars")
        if bb is not None and not bb.empty:
            data["lv_busbars"] = lines(bb)

        sw = _read(lv_dir, "lv_switches")
        if sw is not None and not sw.empty:
            open_sw = sw[~sw.closed.astype(bool)]
            data["no_points"] = [flat([(p.x, p.y)]) for p in open_sw.geometry]
        cds = _read(lv_dir, "lv_cable_distributors")
        if cds is not None:
            data["cds"] = [flat([(p.x, p.y)]) for p in cds.geometry]

        nodes = _read(lv_dir, "lv_nodes")
        bc = nodes[nodes.node_type == "building_connection"].copy()
        bc["segment_id"] = pd.to_numeric(bc.segment_id, errors="coerce")
        for col in ["n_households", "peak_kw"]:
            bc[col] = pd.to_numeric(bc.get(col, 0), errors="coerce").fillna(0)
        per_seg = bc.groupby("segment_id").agg(
            buildings=("dave_name", "size"),
            households=("n_households", "sum"),
            installed_kw=("peak_kw", "sum"),
        )
        main_km = (
            main.assign(seg=pd.to_numeric(main.segment_id, errors="coerce"))
            .groupby("seg")
            .length_km.sum()
        )

        subs = _read(lv_dir, "substations_mv_lv")
        trafos = _read(lv_dir, "transformers_mv_lv")
        trafo_by_sub = (
            trafos.set_index("subst_dave_name")
            if trafos is not None and "subst_dave_name" in trafos.columns
            else None
        )
        for i, s in subs.iterrows():
            seg = _num(s.get("segment_id"))
            seg = float(i) if seg is None else seg
            t = (
                trafo_by_sub.loc[s.dave_name]
                if trafo_by_sub is not None and s.dave_name in trafo_by_sub.index
                else None
            )
            agg = per_seg.loc[seg] if seg in per_seg.index else None
            data["stations"].append(
                {
                    "name": s.dave_name,
                    "xy": flat([(s.geometry.x, s.geometry.y)]),
                    "seg": int(seg),
                    "source": s.get("source"),
                    "trafo": None if t is None else f"{int(t.parallel)} x {t.std_type}",
                    "kva": _num(s.get("trafo_kva")),
                    "util": _num(s.get("utilisation"), 3),
                    "sim_kw": _num(s.get("sim_kw"), 1),
                    "feeders": None if _num(s.get("feeder_count")) is None else int(s.feeder_count),
                    "buildings": 0 if agg is None else int(agg.buildings),
                    "households": 0 if agg is None else int(agg.households),
                    "installed_kw": 0 if agg is None else round(float(agg.installed_kw), 1),
                    "main_km": round(float(main_km.get(seg, 0.0)), 3),
                }
            )
        stations = data["stations"]
        summary.update(
            {
                "building_connections": len(bc),
                "households": int(bc.n_households.sum()),
                "coincident_mw": round(sum(s["sim_kw"] or 0 for s in stations) / 1000, 2),
                "stations": len(stations),
                "stations_osm": sum(1 for s in stations if s["source"] == "osm"),
                "two_unit_stations": sum(
                    1 for s in stations if s["trafo"] and not s["trafo"].startswith("1 x")
                ),
                "over_planning": sum(1 for s in stations if (s["util"] or 0) > 0.7),
                "over_rating": sum(1 for s in stations if (s["util"] or 0) > 1.0),
            }
        )
        if trafos is not None and not trafos.empty:
            mva = trafos.std_type.str.split().str[0].astype(float) * trafos.parallel.fillna(1)
            summary["trafo_mva"] = round(float(mva.sum()), 2)

    cust = _read(lv_dir, "substations_mv_customer")
    if cust is None:
        cust = _read(mv_dir, "substations_mv_customer")
    for _, c in [] if cust is None else cust.iterrows():
        label = c.get("name")
        data["customers"].append(
            {
                "name": c.dave_name,
                "label": None if pd.isna(label) else str(label),
                "building": c.get("building"),
                "kw": _num(c.get("sim_kw"), 0),
                "xy": flat([(c.geometry.x, c.geometry.y)]),
            }
        )
    if data["customers"]:
        summary["customers"] = len(data["customers"])
        summary["customers_mw"] = round(sum(c["kw"] or 0 for c in data["customers"]) / 1000, 1)

    data["mv"], data["hvmv"], data["mv_open_points"] = {"geom": []}, [], []
    ml = _read(mv_dir, "mv_lines")
    if ml is not None:
        data["mv"] = {"geom": lines(ml)}
        summary["mv_km"] = round(float(ml.length_km.sum()), 1)
        msw = _read(mv_dir, "mv_switches")
        if msw is not None and not msw.empty:
            data["mv_open_points"] = [
                flat([(p.x, p.y)]) for p in msw[~msw.closed.astype(bool)].geometry
            ]
        if "ring_id" in ml.columns:
            summary["mv_rings"] = int(ml["ring_id"].nunique())
        mn = _read(mv_dir, "mv_nodes")
        feeds = (
            mn.related_hvmv_substation.value_counts().to_dict()
            if mn is not None and "related_hvmv_substation" in mn.columns
            else {}
        )
        hv = _read(mv_dir, "substations_hv_mv")
        for _, r in [] if hv is None else hv.iterrows():
            label = r.get("name") or r.get("subst_name") or r.dave_name
            data["hvmv"].append(
                {
                    "name": str(label),
                    "xy": flat([(r.geometry.x, r.geometry.y)]),
                    "feeds": int(feeds.get(r.dave_name, 0)),
                }
            )
        summary["hvmv"] = len(data["hvmv"])
    data["summary"] = summary
    return data


def _git_revision():
    try:
        return subprocess.run(
            ["git", "describe", "--always", "--dirty"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_viewer(run_dir, out_path, title=None):
    run_dir = Path(run_dir)
    data = build_data(run_dir)
    revision = _git_revision()
    meta = " · ".join(
        part
        for part in [
            str(run_dir.resolve()),
            f"generated {datetime.now(UTC).date().isoformat()}",
            f"TopR {revision}" if revision else None,
        ]
        if part
    )
    run = {"title": title or run_dir.resolve().name, "meta": meta}
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = (
        TEMPLATE.read_text(encoding="utf-8")
        .replace("/*DATA*/", payload)
        .replace("/*RUN*/", json.dumps(run).replace("</", "<\\/"))
    )
    Path(out_path).write_text(html, encoding="utf-8")
    return Path(out_path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("-o", "--output", default=None, help="default: <run_dir>/grid.html")
    parser.add_argument("--title", default=None, help="page heading, default: folder name")
    args = parser.parse_args(argv)
    out = args.output or Path(args.run_dir) / "grid.html"
    path = write_viewer(args.run_dir, out, args.title)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
