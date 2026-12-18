"""Measure the structure of a TopR LV grid and compare it with reference DSO grids.

    python tools/lv_structure.py <run_dir> [<run_dir> ...] [--json]

<run_dir> is an output folder written with output_format="geojson" (or the LV run folder
inside it). The measures follow the definitions of the reference statistics in
tools/lv_structure_reference.json: outgoing cables (Abgänge) per station, feeder groups
and rings, islands and loops, open points, cable distributors (KVS). docs/lv_structure.rst
explains them. All are taken in the normal operating state, open switches open. A second
table breaks the main ones down by building density, as the references do: stations with at
least five buildings, classed by the median, over their buildings, of the other buildings
within 100 m.
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

REFERENCE = Path(__file__).with_name("lv_structure_reference.json")

# metric -> label, in the order printed
LABELS = {
    "stations": "MV/LV stations",
    "abgaenge_median": "Abgänge per station, median",
    "abgaenge_p10": "Abgänge per station, p10",
    "abgaenge_p90": "Abgänge per station, p90",
    "single_customer_share": "Abgänge supplying one building",
    "radial_share": "Abgänge in radial feeders",
    "radial_reach_m_median": "Radial feeders: reach (m), median",
    "radial_cable_m_median": "Radial feeders: cable (m), median",
    "ring_share": "Abgänge in rings closed at the busbar",
    "ring_parallel_share": "  of which parallel-cable pairs",
    "ring_loop_m_median": "Shortest loop through the busbar (m), median",
    "internal_loop_area_share": "Station areas with a loop away from the busbar",
    "multi_station_share": "Stations in multi-station islands",
    "gc_multi_station_share": "Buildings in multi-station islands",
    "mesh_share": "Abgänge in meshes between stations",
    "mesh_two_station_share": "Multi-station islands of two stations",
    "open_points_per_station": "Open points per station",
    "open_points_per_abgang": "Open points per Abgang",
    "open_point_position_median": "Open point position between stations, median",
    "open_rings_per_station": "Opened rings per station",
    "open_ring_position_median": "Opened ring: open point position, median",
    "kvs_per_station": "KVS per station",
    "kvs_per_km": "KVS per km of cable",
    "kvs_pass_through_share": "KVS with two cables (pass-through)",
    "kvs_open_point_share": "KVS holding an open point",
    "cable_m_per_gc_30_50": "Cable per building (m), density 30-50",
    "density_p25": "Station building density, p25",
    "density_p50": "Station building density, median",
    "density_p75": "Station building density, p75",
}

# building density classes: other buildings within 100 m (x 31.8 = buildings per km2)
DENSITY_CLASSES = {"<15": (0, 15), "15-30": (15, 30), "30-50": (30, 50), ">=50": (50, np.inf)}
DENSITY_MIN_GCS = 5
# metric -> label of the density table; per class, means over its stations, except the
# island metrics
DENSITY_LABELS = {
    "station_share": "Share of stations",
    "abgaenge": "Abgänge per station",
    "gcs_per_abgang": "Buildings per Abgang",
    "cable_m_per_gc": "Cable per building (m)",
    "not_radial_share": "Abgänge not radial",
    "kvs_per_station": "KVS per station",
    "multi_station_island_share": "Islands fed by several stations",
    "single_island_loops_per_km": "Loops per km, single-station islands, median",
}


def _read(folder, name):
    path = folder / f"{name}.geojson"
    if not path.exists():
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return gpd.read_file(path)


def find_lv_run(run_dir):
    run_dir = Path(run_dir)
    for folder in [run_dir, *sorted(p for p in run_dir.iterdir() if p.is_dir())]:
        if (folder / "lv_lines.geojson").exists():
            return folder
    raise SystemExit(f"no TopR LV output (lv_lines.geojson) found in {run_dir}")


def load(lv_dir):
    lv_dir = Path(lv_dir)
    frames = {
        "lines": _read(lv_dir, "lv_lines"),
        "nodes": _read(lv_dir, "lv_nodes"),
        "switches": _read(lv_dir, "lv_switches"),
        "stations": _read(lv_dir, "substations_mv_lv"),
    }
    if frames["switches"] is None:
        frames["switches"] = pd.DataFrame(columns=["dave_name", "bus", "line", "closed"])
    return frames


def _cycle_rank(graph):
    if graph.number_of_nodes() == 0:
        return 0
    return graph.number_of_edges() - graph.number_of_nodes() + nx.number_connected_components(graph)


def _without_parallels(graph):
    out = nx.MultiGraph()
    out.add_nodes_from(graph.nodes)
    out.add_edges_from((u, v, k) for u, v, k, par in graph.edges(keys=True, data="par") if not par)
    return out


def _operating_graph(lines, switches, all_closed=False):
    """Every cable as an edge; at an open switch the cable's end is cut from the bus."""
    open_sw = switches.iloc[0:0] if all_closed else switches[~switches["closed"].astype(bool)]
    cut = {
        (line, bus): f"open:{name}"
        for name, bus, line in open_sw[["dave_name", "bus", "line"]].values
    }
    par = (
        lines["parallel_cable"]
        if "parallel_cable" in lines.columns
        else pd.Series(False, index=lines.index)
    )
    graph = nx.MultiGraph()
    for name, fb, tb, km, p in zip(
        lines["dave_name"],
        lines["from_bus"],
        lines["to_bus"],
        lines["length_km"],
        par,
        strict=False,
    ):
        graph.add_edge(
            cut.get((name, fb), fb),
            cut.get((name, tb), tb),
            key=name,
            m=float(km) * 1000.0,
            par=bool(p) if p is not None and p == p else False,
        )
    return graph


def _per_subgrid(lines, nodes, switches, station_seg, island_of, island_stations, dist):
    """
    Cable (km) and KVS of every station's subgrid, by segment_id. A cable or KVS without
    one is shared equally: a cable (a tie between two stations) among the subgrids of its
    two ends, a KVS (on the boundary of two subgrids) among the islands it touches through
    its own node and its open switches, each island's share to its station nearest along the
    cables.
    """
    node_seg = pd.to_numeric(nodes.set_index("dave_name")["segment_id"], errors="coerce")
    node_seg = {**node_seg.dropna().to_dict(), **station_seg.dropna().to_dict()}
    line_seg = pd.to_numeric(lines["segment_id"], errors="coerce")
    cable_km = lines.groupby(line_seg)["length_km"].sum().to_dict()
    for fb, tb, km in lines.loc[line_seg.isna(), ["from_bus", "to_bus", "length_km"]].values:
        ends = {node_seg[n] for n in (fb, tb) if n in node_seg}
        for s in ends:
            cable_km[s] = cable_km.get(s, 0.0) + float(km) / len(ends)

    kvs = nodes[nodes["node_type"] == "cable_distributor"]
    kvs_seg = pd.to_numeric(kvs["segment_id"], errors="coerce").value_counts().to_dict()
    open_sw = switches[~switches["closed"].astype(bool)]
    for name in kvs.loc[pd.to_numeric(kvs["segment_id"], errors="coerce").isna(), "dave_name"]:
        sides = [name, *(f"open:{sw}" for sw in open_sw.loc[open_sw["bus"] == name, "dave_name"])]
        owners = set()
        for side in sides:
            if side not in island_of:
                continue
            sts = [b for b in island_stations[island_of[side]] if b in dist]
            if sts:
                owners.add(min(sts, key=lambda b, side=side: dist[b].get(side, np.inf)))
        for b in owners:
            s = station_seg.get(b)
            if s == s and s is not None:
                kvs_seg[s] = kvs_seg.get(s, 0.0) + 1.0 / len(owners)
    return pd.Series(cable_km, dtype=float), pd.Series(kvs_seg, dtype=float)


def _median(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return round(float(np.median(values)), 2) if values else None


def measure(frames):
    """Structure metrics of one LV grid, keyed as in LABELS."""
    lines, nodes, switches, stations = (
        frames["lines"],
        frames["nodes"],
        frames["switches"],
        frames["stations"],
    )
    busbars = set(stations["dave_name"])
    gcs = set(nodes.loc[nodes["node_type"] == "building_connection", "dave_name"])
    kvs = set(nodes.loc[nodes["node_type"] == "cable_distributor", "dave_name"])
    graph = _operating_graph(lines, switches)
    m = {"stations": len(busbars)}

    islands = list(nx.connected_components(graph))
    island_of = {n: i for i, comp in enumerate(islands) for n in comp}
    island_stations = [comp & busbars for comp in islands]

    # feeder groups: what stays connected once the busbars are taken out
    inner = graph.copy()
    inner.remove_nodes_from(busbars)
    groups = list(nx.connected_components(inner))
    group_of = {n: i for i, comp in enumerate(groups) for n in comp}
    dist = {
        b: nx.single_source_dijkstra_path_length(graph, b, weight="m")
        for b in busbars
        if b in graph
    }

    abgaenge = {}
    for b in busbars:
        if b not in graph:
            continue
        for _, far, key, par in graph.edges(b, keys=True, data="par"):
            if far in group_of:
                abgaenge.setdefault(group_of[far], []).append((b, far, key, par))

    rows = []
    per_station = pd.Series(0, index=sorted(busbars), dtype=int)
    for g, cables in abgaenge.items():
        comp = groups[g]
        n_gc = len(comp & gcs)
        if n_gc == 0:
            continue
        sts = {b for b, *_ in cables}
        # each cable counts at its own station, also when it supplies a group shared with others
        for b, *_ in cables:
            per_station[b] += 1
        reach = max(min(dist[b].get(n, np.inf) for b in sts) for n in comp & gcs)
        sub = inner.subgraph(comp)
        cable_m = sum(d for *_, d in sub.edges(keys=True, data="m")) + sum(
            graph.edges[b, far, key]["m"] for b, far, key, _ in cables
        )
        loop_m = None
        if len(sts) == 1 and len(cables) > 1:
            loop_m = np.inf
            for i, (_, far_i, key_i, _) in enumerate(cables):
                d_i = nx.single_source_dijkstra_path_length(sub, far_i, weight="m")
                for _, far_j, key_j, _ in cables[i + 1 :]:
                    loop = graph.edges[next(iter(sts)), far_i, key_i]["m"] + d_i.get(far_j, np.inf)
                    loop_m = min(loop_m, loop + graph.edges[next(iter(sts)), far_j, key_j]["m"])
        rows.append(
            {
                "group": g,
                "station": next(iter(sts)),
                "stations": len(sts),
                "abg": len(cables),
                "non_parallel": sum(1 for *_, par in cables if not par),
                "gcs": n_gc,
                "reach": reach,
                "cable_m": cable_m,
                "loop_m": loop_m,
                "loops": _cycle_rank(sub),
            }
        )
    columns = ["group", "station", "stations", "abg", "non_parallel", "gcs", "reach", "cable_m"]
    grp = pd.DataFrame(rows, columns=[*columns, "loop_m", "loops"])
    m["abgaenge_median"] = float(per_station.median()) if len(per_station) else None
    m["abgaenge_p10"] = float(per_station.quantile(0.1)) if len(per_station) else None
    m["abgaenge_p90"] = float(per_station.quantile(0.9)) if len(per_station) else None
    total = max(int(per_station.sum()), 1)
    single = (grp["abg"] == 1) & (grp["gcs"] == 1)
    m["single_customer_share"] = round(float(single.sum()) / total, 3)
    radial = grp[(grp["abg"] == 1) & (grp["loops"] == 0)]
    m["radial_share"] = round(float(radial["abg"].sum()) / total, 3)
    m["radial_reach_m_median"] = _median(radial["reach"])
    m["radial_cable_m_median"] = _median(radial["cable_m"])
    rings = grp[(grp["stations"] == 1) & (grp["abg"] > 1)]
    m["ring_share"] = round(float(rings["abg"].sum()) / total, 3)
    pairs = rings[rings["non_parallel"] <= 1]
    m["ring_parallel_share"] = round(float(pairs["abg"].sum()) / total, 3)
    m["ring_loop_m_median"] = _median(rings["loop_m"])

    # loops in single-station islands, parallel cables left out
    internal = []
    for comp, sts in zip(islands, island_stations, strict=False):
        if len(sts) != 1:
            continue
        sub = _without_parallels(graph.subgraph(comp))
        sub.remove_nodes_from(sts)
        internal.append(_cycle_rank(sub) > 0)
    m["internal_loop_area_share"] = round(float(np.mean(internal)), 3) if internal else None
    m["multi_station_share"] = round(
        sum(len(s) for s in island_stations if len(s) > 1) / max(len(busbars), 1), 3
    )
    shared = [comp for comp, s in zip(islands, island_stations, strict=False) if len(s) > 1]
    m["gc_multi_station_share"] = round(
        sum(len(comp & gcs) for comp in shared) / max(len(gcs), 1), 3
    )
    m["mesh_share"] = round(float(grp.loc[grp["stations"] > 1, "abg"].sum()) / total, 3)
    sizes = [len(s) for s in island_stations if len(s) > 1]
    m["mesh_two_station_share"] = round(sizes.count(2) / len(sizes), 3) if sizes else None

    # open points with both sides supplied
    per_station_op = dict.fromkeys(busbars, 0)
    positions, ring_positions, open_kvs, open_rings = [], [], set(), 0
    open_sw = switches[~switches["closed"].astype(bool)]
    for name, bus in open_sw[["dave_name", "bus"]].values:
        side_a, side_b = bus, f"open:{name}"
        if side_a not in island_of or side_b not in island_of:
            continue
        sts_a, sts_b = island_stations[island_of[side_a]], island_stations[island_of[side_b]]
        if not sts_a or not sts_b:
            continue
        open_kvs.add(bus)
        for b in sts_a | sts_b:
            per_station_op[b] += 1
        d_a = min(dist[b].get(side_a, np.inf) for b in sts_a)
        d_b = min(dist[b].get(side_b, np.inf) for b in sts_b)
        position = min(d_a, d_b) / (d_a + d_b) if np.isfinite(d_a + d_b) and d_a + d_b > 0 else None
        if island_of[side_a] == island_of[side_b] and group_of.get(side_a) != group_of.get(side_b):
            open_rings += 1  # an opened ring: two feeder groups joined at the busbar
            ring_positions.append(position)
        if island_of[side_a] != island_of[side_b]:
            positions.append(position)
    n_op = sum(per_station_op.values())
    m["open_points_per_station"] = round(n_op / max(len(busbars), 1), 2)
    m["open_points_per_abgang"] = round(n_op / total, 2)
    m["open_point_position_median"] = _median(positions)
    m["open_rings_per_station"] = round(open_rings / max(len(busbars), 1), 2)
    m["open_ring_position_median"] = _median(ring_positions)

    physical = _operating_graph(lines, switches, all_closed=True)
    degree = [physical.degree(k) for k in kvs if k in physical]
    km_total = float(lines["length_km"].sum())
    m["kvs_per_station"] = round(len(kvs) / max(len(busbars), 1), 2)
    m["kvs_per_km"] = round(len(kvs) / km_total, 2) if km_total else None
    m["kvs_pass_through_share"] = (
        round(float(np.mean([d == 2 for d in degree])), 3) if degree else None
    )
    m["kvs_open_point_share"] = round(len(open_kvs & kvs) / max(len(kvs), 1), 3)

    # building density: the other buildings within 100 m of each, and its station's median
    bc = nodes[nodes["node_type"] == "building_connection"].to_crs(3035)
    if not len(bc) or "segment_id" not in bc.columns or "segment_id" not in stations.columns:
        return m
    xy = np.c_[bc.geometry.x, bc.geometry.y]
    within = pd.Series(
        [len(x) - 1 for x in cKDTree(xy).query_ball_point(xy, 100)], index=bc["dave_name"]
    )
    seg = pd.to_numeric(bc["segment_id"], errors="coerce")
    density = pd.Series(within.to_numpy(), index=bc.index).groupby(seg).median()
    for q in (25, 50, 75):
        m[f"density_p{q}"] = round(float(density.quantile(q / 100)), 1)
    n_gc = seg.value_counts()
    station_seg = pd.to_numeric(stations.set_index("dave_name")["segment_id"], errors="coerce")
    cable_km, kvs_seg = _per_subgrid(
        lines, nodes, switches, station_seg, island_of, island_stations, dist
    )
    medium = density[(density >= 30) & (density < 50)].index
    medium = [s for s in medium if n_gc.get(s, 0) >= DENSITY_MIN_GCS]
    values = [cable_km.get(s, 0.0) * 1000.0 / n_gc[s] for s in medium]
    m["cable_m_per_gc_30_50"] = round(float(np.mean(values)), 1) if values else None

    # per station: Abgänge, those not radial, buildings, cable and KVS of its subgrid
    radial_groups = set(grp.loc[(grp["abg"] == 1) & (grp["loops"] == 0), "group"])
    not_radial = dict.fromkeys(busbars, 0)
    for g, cables in abgaenge.items():
        if g in set(grp["group"]) and g not in radial_groups:
            for b, *_ in cables:
                not_radial[b] += 1
    st_rows = []
    for b, sg in station_seg.items():
        gcs_b = int(n_gc.get(sg, 0))
        if gcs_b < DENSITY_MIN_GCS or sg not in density.index:
            continue
        abg = int(per_station.get(b, 0))
        st_rows.append(
            {
                "density": density[sg],
                "abgaenge": abg,
                "gcs_per_abgang": gcs_b / abg if abg else np.nan,
                "cable_m_per_gc": cable_km.get(sg, 0.0) * 1000.0 / gcs_b,
                "not_radial_share": not_radial[b] / abg if abg else np.nan,
                "kvs_per_station": float(kvs_seg.get(sg, 0.0)),
            }
        )
    st = pd.DataFrame(st_rows, columns=["density", *list(DENSITY_LABELS)[1:6]])

    # per island with a station: its buildings' median density, its stations, its loops per km
    gc_names = set(within.index)
    isl_rows = []
    for comp, sts in zip(islands, island_stations, strict=False):
        members = [n for n in comp if n in gc_names]
        if not sts or len(members) < DENSITY_MIN_GCS:
            continue
        sub = _without_parallels(graph.subgraph(comp))
        km = sum(d for *_, d in graph.subgraph(comp).edges(keys=True, data="m")) / 1000.0
        isl_rows.append(
            {
                "density": float(within[members].median()),
                "multi": len(sts) > 1,
                "loops_per_km": _cycle_rank(sub) / km if len(sts) == 1 and km > 0 else np.nan,
            }
        )
    isl = pd.DataFrame(isl_rows, columns=["density", "multi", "loops_per_km"])

    by_density = {}
    for name, (lo, hi) in DENSITY_CLASSES.items():
        cls = st[(st["density"] >= lo) & (st["density"] < hi)]
        cls_isl = isl[(isl["density"] >= lo) & (isl["density"] < hi)]
        out = {"station_share": round(len(cls) / len(st), 3) if len(st) else None}
        for key in list(DENSITY_LABELS)[1:6]:
            vals = cls[key].dropna()
            out[key] = round(float(vals.mean()), 2) if len(vals) else None
        out["multi_station_island_share"] = (
            round(float(cls_isl["multi"].mean()), 3) if len(cls_isl) else None
        )
        out["single_island_loops_per_km"] = _median(cls_isl["loops_per_km"])
        by_density[name] = out
    m["by_density"] = by_density
    return m


def _fmt(key, value):
    if value is None:
        return ""
    if key.endswith("_share"):
        return f"{value:.0%}"
    if isinstance(value, float):
        return f"{value:.0f}" if abs(value) >= 10 else f"{value:.2g}"
    return str(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", nargs="+")
    parser.add_argument("--json", action="store_true", help="print the metrics as JSON")
    args = parser.parse_args(argv)
    results = {}
    for run_dir in args.run_dirs:
        lv_dir = find_lv_run(run_dir)
        results[str(run_dir)] = measure(load(lv_dir))
    if args.json:
        json.dump(results, sys.stdout, indent=2)
        print()
        return
    reference = {
        k: v for k, v in json.loads(REFERENCE.read_text()).items() if not k.startswith("_")
    }
    names = [Path(r).name for r in results] + list(reference)
    print("| metric | " + " | ".join(names) + " |")
    print("|---" * (len(names) + 1) + "|")
    for key, label in LABELS.items():
        values = [res.get(key) for res in results.values()]
        values += [ref.get(key) for ref in reference.values()]
        print(f"| {label} | " + " | ".join(_fmt(key, v) for v in values) + " |")
    print()
    print("By building density (others within 100 m), stations with at least 5 buildings")
    print()
    print("| metric | density | " + " | ".join(names) + " |")
    print("|---" * (len(names) + 2) + "|")
    for key, label in DENSITY_LABELS.items():
        for cls in DENSITY_CLASSES:
            values = [res.get("by_density", {}).get(cls, {}).get(key) for res in results.values()]
            values += [
                ref.get("by_density", {}).get(cls, {}).get(key) for ref in reference.values()
            ]
            print(f"| {label} | {cls} | " + " | ".join(_fmt(key, v) for v in values) + " |")


if __name__ == "__main__":
    main()
