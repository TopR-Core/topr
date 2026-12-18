"""Summarise a TopR output folder and compare two of them.

Used to measure how a code change moves the generated grid, so that every entry in
docs/result_changes.rst can quote numbers rather than impressions. Point it at folders
written with ``output_format="geojson"``; LV and MV subfolders are both recognised.

    python tools/grid_metrics.py summary <run_dir>
    python tools/grid_metrics.py compare <baseline_dir> <candidate_dir>

Lengths are recomputed in EPSG:3035 from the geometries and reported alongside the
``length_km`` column, so a change to how ``length_km`` is computed shows up as a
divergence between the two.
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import geopandas as gpd

_METRIC_CRS = "EPSG:3035"


def _read(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return gpd.read_file(path) if path.exists() else None


def _counts(df, column, prefix):
    if df is None or column not in df.columns:
        return {}
    counts = df[column].fillna("<none>").astype(str).value_counts()
    return {f"{prefix}[{key}]": int(value) for key, value in counts.items()}


def _lengths(df, prefix, by=None):
    if df is None or df.empty:
        return {}
    geo_km = df.geometry.to_crs(_METRIC_CRS).length / 1000
    out = {f"{prefix}.geom_km": round(float(geo_km.sum()), 3)}
    if "length_km" in df.columns:
        out[f"{prefix}.length_km"] = round(float(df["length_km"].fillna(0).sum()), 3)
    if by is not None and by in df.columns:
        for key, km in geo_km.groupby(df[by].fillna("<none>").astype(str)).sum().items():
            out[f"{prefix}.geom_km[{key}]"] = round(float(km), 3)
    return out


def _lv_metrics(folder):
    m = {}
    nodes = _read(folder / "lv_nodes.geojson")
    lines = _read(folder / "lv_lines.geojson")
    subs = _read(folder / "substations_mv_lv.geojson")
    trafos = _read(folder / "transformers_mv_lv.geojson")
    switches = _read(folder / "lv_switches.geojson")
    m["lv.nodes"] = 0 if nodes is None else len(nodes)
    m.update(_counts(nodes, "node_type", "lv.nodes"))
    m["lv.lines"] = 0 if lines is None else len(lines)
    m.update(_counts(lines, "line_type", "lv.lines"))
    m.update(_lengths(lines, "lv.lines", by="line_type"))
    if lines is not None and "parallel_cable" in lines.columns:
        m["lv.lines.parallel_cable"] = int(lines["parallel_cable"].fillna(False).astype(bool).sum())
    m["lv.substations"] = 0 if subs is None else len(subs)
    m.update(_counts(subs, "source", "lv.substations"))
    customers = _read(folder / "substations_mv_customer.geojson")
    m["lv.mv_customers"] = 0 if customers is None else len(customers)
    if customers is not None:
        m["lv.mv_customers.mw"] = round(float(customers["sim_kw"].sum()) / 1000, 3)
    if trafos is not None:
        m.update(_counts(trafos, "std_type", "lv.trafos"))
        mva = trafos["std_type"].astype(str).str.split().str[0].astype(float)
        m["lv.trafos.installed_mva"] = round(float((mva * trafos["parallel"].fillna(1)).sum()), 3)
    m["lv.switches"] = 0 if switches is None else len(switches)
    if nodes is not None and "segment_id" in nodes.columns:
        bc = nodes[nodes["node_type"] == "building_connection"]
        per_seg = bc.groupby("segment_id").size()
        if not per_seg.empty:
            m["lv.buildings_per_subgrid.median"] = float(per_seg.median())
            m["lv.buildings_per_subgrid.max"] = int(per_seg.max())
    return m


def _mv_metrics(folder):
    m = {}
    nodes = _read(folder / "mv_nodes.geojson")
    lines = _read(folder / "mv_lines.geojson")
    hvmv = _read(folder / "substations_hv_mv.geojson")
    m["mv.nodes"] = 0 if nodes is None else len(nodes)
    m.update(_counts(nodes, "node_type", "mv.nodes"))
    m["mv.lines"] = 0 if lines is None else len(lines)
    m.update(_lengths(lines, "mv.lines"))
    m["mv.hvmv_substations"] = 0 if hvmv is None else len(hvmv)
    if lines is not None and "ring_id" in lines.columns:
        m["mv.rings"] = int(lines["ring_id"].nunique())
        m["mv.rings.stations_max"] = int(lines.groupby("ring_id").size().max() - 1)
    if nodes is not None and "related_hvmv_substation" in nodes.columns:
        mvlv = nodes[nodes["node_type"].isin({"mvlv_substation", "mv_customer"})]
        m["mv.mvlv_without_hvmv"] = int(mvlv["related_hvmv_substation"].isna().sum())
    return m


def summarise(run_dir):
    """
    Metrics for run_dir itself and every subfolder that holds TopR output, keyed by folder
    name. A folder from a combined MV + LV run gets both groups of metrics.
    """
    run_dir = Path(run_dir)
    out = {}
    for folder in [run_dir, *sorted(p for p in run_dir.iterdir() if p.is_dir())]:
        metrics = {}
        if (folder / "lv_lines.geojson").exists():
            metrics.update(_lv_metrics(folder))
        if (folder / "mv_lines.geojson").exists():
            metrics.update(_mv_metrics(folder))
        if metrics:
            out[folder.name] = metrics
    if not out:
        raise SystemExit(f"no TopR geojson output (lv_lines/mv_lines) found in {run_dir}")
    return out


def compare(base, cand):
    rows = []
    for run in sorted(set(base) | set(cand)):
        b, c = base.get(run, {}), cand.get(run, {})
        for key in sorted(set(b) | set(c)):
            vb, vc = b.get(key), c.get(key)
            if vb == vc:
                continue
            if isinstance(vb, (int, float)) and isinstance(vc, (int, float)) and vb:
                rel = f"{(vc - vb) / abs(vb):+.1%}"
            else:
                rel = ""
            rows.append((run, key, vb, vc, rel))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("summary").add_argument("run_dir")
    cmp_parser = sub.add_parser("compare")
    cmp_parser.add_argument("baseline_dir")
    cmp_parser.add_argument("candidate_dir")
    args = parser.parse_args(argv)
    if args.cmd == "summary":
        json.dump(summarise(args.run_dir), sys.stdout, indent=2)
        print()
        return
    rows = compare(summarise(args.baseline_dir), summarise(args.candidate_dir))
    if not rows:
        print("no differences")
        return
    print("| run | metric | baseline | candidate | change |")
    print("|---|---|---|---|---|")
    for run, key, vb, vc, rel in rows:
        print(f"| {run} | {key} | {vb} | {vc} | {rel} |")


if __name__ == "__main__":
    main()
