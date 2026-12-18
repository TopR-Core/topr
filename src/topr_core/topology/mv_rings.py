# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

"""
MV feeders as open rings, planned for their load.

Every MV/LV and customer station is supplied from its network-nearest HV/MV substation. The
stations of one substation are grouped into rings by a sweep around it, each ring within
``mv_ring_max_load_fraction`` of the cable's rated current and ``mv_ring_max_stations``.
A ring leaves the substation, runs along the roads through its stations in turn and comes
back, one cable between each pair of neighbours. It is operated open at the station where
the loads of its two halves are closest, so either half can supply the whole ring if the
other fails (n-1). A station that alone exceeds the limit, a large customer, gets a ring of
its own with as many parallel cables as its load needs, and a warning.
"""

import warnings
from itertools import pairwise
from math import ceil
from math import sqrt

import numpy as np
from geopandas import GeoDataFrame
from geopandas import GeoSeries
from networkx import Graph
from networkx import connected_components
from networkx import multi_source_dijkstra
from networkx import number_connected_components
from networkx import single_source_dijkstra
from pandas import DataFrame
from shapely.geometry import LineString
from shapely.geometry import Point

from topr_core.settings import dave_settings

_STATION_TYPES = {"mvlv_substation", "mv_customer"}
_CABLE_COLUMNS = ["from_bus", "to_bus", "length_km", "parallel", "ring_id", "ring_section"]
_SWITCH_COLUMNS = ["bus", "line_section", "closed", "ring_id"]


def _cable_rating_kva():
    from topr_core.topology.lv_voltage import _cable

    max_i_ka = _cable(dave_settings["mv_line_std_type"])[2]
    return sqrt(3) * dave_settings["mv_voltage"] * max_i_ka * 1000


def station_loads_kva(grid_data, names):
    """Coincident peak of every station in kVA: its subgrid's peak (sim_kw) for an MV/LV
    station, its building's own peak for a customer station, mv_station_default_kw where
    no load estimate exists (a station from a supplied file without sim_kw)."""
    sim = {}
    stations = grid_data.components_power.substations
    for table in (stations.mv_lv, getattr(stations, "mv_customer", GeoDataFrame([]))):
        if not table.empty and "sim_kw" in table.columns:
            sim.update(zip(table["dave_name"], table["sim_kw"], strict=True))
    return {name: station_load_kva(sim.get(name)) for name in names}


def station_load_kva(sim_kw):
    """A station's coincident peak in kVA from its sim_kw; mv_station_default_kw without one."""
    try:
        kw = float(sim_kw)
    except (TypeError, ValueError):
        kw = float("nan")
    if kw != kw:
        kw = dave_settings["mv_station_default_kw"]
    return kw / dave_settings["cos_phi_residential"]


def _sweep_groups(names, xy, origin, load, limit_kva, max_n, count=None):
    """Stations around one substation, cut into rings by angle: as few as the load and the
    station limit allow, each about the same load, starting after the widest empty sector.
    An item may stand for count[item] stations (an LV island), which stay together."""
    if not names:
        return []
    count = count or dict.fromkeys(names, 1)
    angle = {n: np.arctan2(xy[n][1] - origin[1], xy[n][0] - origin[0]) for n in names}
    ordered = sorted(names, key=angle.get)
    gaps = [
        (angle[ordered[(i + 1) % len(ordered)]] - angle[ordered[i]]) % (2 * np.pi)
        for i in range(len(ordered))
    ]
    start = (int(np.argmax(gaps)) + 1) % len(ordered)
    ordered = ordered[start:] + ordered[:start]
    total = sum(load[n] for n in ordered)
    k = max(ceil(total / limit_kva), ceil(sum(count.values()) / max_n), 1)
    target = total / k
    groups, current, acc, n_st = [], [], 0.0, 0
    for n in ordered:
        full = current and (
            acc + load[n] > limit_kva
            or n_st + count[n] > max_n
            or (acc + load[n] / 2 > target and len(groups) < k - 1)
        )
        if full:
            groups.append(current)
            current, acc, n_st = [], 0.0, 0
        current.append(n)
        acc += load[n]
        n_st += count[n]
    if current:
        groups.append(current)
    return groups


def _tour(stops, root, dist):
    """Order a ring's stations for a short tour root -> stations -> root (2-opt)."""
    route = [root, *stops, root]

    def length(r):
        return sum(dist[a][b] for a, b in pairwise(r))

    improved = True
    while improved:
        improved = False
        for i in range(1, len(route) - 2):
            for j in range(i + 1, len(route) - 1):
                candidate = route[:i] + route[i : j + 1][::-1] + route[j + 1 :]
                if length(candidate) < length(route) - 1e-9:
                    route, improved = candidate, True
    return route


def _lv_islands(grid_data, stations):
    """The LV island of every station (lv_island of the MV/LV station table); a station on
    its own, and every customer station, is an island of its own."""
    mv_lv = grid_data.components_power.substations.mv_lv
    island = {}
    if not mv_lv.empty and "lv_island" in mv_lv.columns:
        island = {
            s: f"lv_{int(i)}"
            for s, i in zip(mv_lv["dave_name"], mv_lv["lv_island"], strict=True)
            if i == i
        }
    return {s: island.get(s, s) for s in stations}


def _course(path, node_xy, edge_geom):
    """The road course along a node path as one LineString, from its first node to its last."""
    coords = [node_xy[path[0]]]
    for a, b in pairwise(path):
        pts = list(edge_geom[frozenset((a, b))].coords)
        if Point(pts[-1]).distance(Point(node_xy[a])) < Point(pts[0]).distance(Point(node_xy[a])):
            pts = pts[::-1]
        for p in pts[1:]:
            if p != coords[-1]:
                coords.append(p)
        if coords[-1] != node_xy[b]:
            coords.append(node_xy[b])
    return LineString(coords) if len(coords) > 1 else LineString([coords[0], coords[0]])


def build_mv_rings(grid_data):
    """
    Replace the MV road network by open rings from each HV/MV substation (see module doc).

    Afterwards mv_lines holds one cable per pair of neighbouring stops of a ring, drawn
    along the roads (ring_id, ring_section), mv_nodes only the HV/MV substations and the
    stations (with ring_id and related_hvmv_substation), and mv_switches the open point of
    every ring: a normally-open switch in a station on the cable to its neighbour.
    """
    mv_nodes = grid_data.mv_data.mv_nodes
    mv_lines = grid_data.mv_data.mv_lines
    if mv_nodes.empty or mv_lines.empty:
        return

    graph = Graph()
    edge_geom = {}
    # the way type of a road the selection left out, where the backbone bridged one (mv_backbone)
    bridged = mv_lines["road_bridge"] if "road_bridge" in mv_lines else [None] * len(mv_lines)
    edge_bridge = {}
    for fb, tb, km, geom, way in zip(
        mv_lines["from_bus"],
        mv_lines["to_bus"],
        mv_lines["length_km"],
        mv_lines.geometry,
        bridged,
        strict=True,
    ):
        if fb and tb and fb != tb and geom is not None:
            weight = max(float(km or 0.0), 1e-6)
            if not graph.has_edge(fb, tb) or graph[fb][tb]["weight"] > weight:
                graph.add_edge(fb, tb, weight=weight)
                edge_geom[frozenset((fb, tb))] = geom
                edge_bridge[frozenset((fb, tb))] = way if isinstance(way, str) else None
    node_xy = {n: (g.x, g.y) for n, g in zip(mv_nodes["dave_name"], mv_nodes.geometry, strict=True)}
    metric = mv_nodes.set_index("dave_name").geometry.to_crs(dave_settings["crs_meter"])
    xy_m = {n: (g.x, g.y) for n, g in metric.items()}

    hvmv = list(mv_nodes.loc[mv_nodes["node_type"] == "hvmv_substation", "dave_name"])
    hvmv = [n for n in hvmv if n in graph]
    stations = list(mv_nodes.loc[mv_nodes["node_type"].isin(_STATION_TYPES), "dave_name"])
    src_dist, paths = multi_source_dijkstra(graph, hvmv, weight="weight") if hvmv else ({}, {})
    feeder_of = {s: paths[s][0] for s in stations if s in paths}
    # stations meshed on LV (lv_island, see mesh_neighbouring_stations) are one unit: one
    # substation, one ring, one side of its open point, so no current circulates through MV
    load = station_loads_kva(grid_data, stations)
    limit = dave_settings["mv_ring_max_load_fraction"] * _cable_rating_kva()
    max_n = dave_settings["mv_ring_max_stations"]
    unit_of = _lv_islands(grid_data, stations)
    members = {}
    for s in stations:
        members.setdefault(unit_of[s], []).append(s)
    # an island that no ring can take whole, or that no one substation reaches, is split up
    # again: its LV ties open (separate_lv_islands)
    component = {n: i for i, nodes in enumerate(connected_components(graph)) for n in nodes}
    apart = {}
    for unit, sts in list(members.items()):
        if len(sts) < 2:
            continue
        island_load = sum(load[s] for s in sts)
        sources = {component.get(feeder_of.get(s)) for s in sts}
        if island_load > limit:
            apart[unit] = f"{island_load / 1000:.1f} MVA, above the ring limit"
        elif len(sts) > max_n:
            apart[unit] = f"{len(sts)} stations, more than mv_ring_max_stations"
        elif None in sources or len(sources) > 1:
            apart[unit] = "no HV/MV substation reaches all its stations"
        else:
            nearest = min(sts, key=src_dist.get)
            for s in sts:
                feeder_of[s] = feeder_of[nearest]
            continue
        del members[unit]
        for s in sts:
            unit_of[s] = s
            members[s] = [s]
    if apart:
        from topr_core.topology.lv_meshing import separate_lv_islands

        separate_lv_islands(grid_data, {int(u[3:]): why for u, why in apart.items()})

    unreached = set(stations) - set(feeder_of)
    if unreached:
        msg = (
            f"MV rings found no HV/MV substation for {len(unreached)} of {len(stations)} "
            f"stations: no road path exists. They remain in the output as isolated nodes. "
            f"The MV graph has {number_connected_components(graph)} connected components."
        )
        print(f"[MV rings] WARNING: {msg}", flush=True)
        warnings.warn(msg, stacklevel=2)

    crs = mv_lines.crs

    cables, switches, ring_of = [], [], {}
    n_rings = 0
    for root in hvmv:
        mine = [s for s in stations if feeder_of.get(s) == root]
        units = list(dict.fromkeys(unit_of[s] for s in mine))
        unit_xy = {u: tuple(np.mean([xy_m[s] for s in members[u]], axis=0)) for u in units}
        unit_load = {u: sum(load[s] for s in members[u]) for u in units}
        unit_count = {u: len(members[u]) for u in units}
        unit_groups = _sweep_groups(units, unit_xy, xy_m[root], unit_load, limit, max_n, unit_count)
        groups = [[s for u in g for s in members[u]] for g in unit_groups]
        if not groups:
            continue
        # road distances and paths between this substation's stops
        dist, route_paths = {}, {}
        for stop in [root, *mine]:
            d, p = single_source_dijkstra(graph, stop, weight="weight")
            dist[stop], route_paths[stop] = d, p
        for group in groups:
            ring = n_rings
            n_rings += 1
            # only a station above the limit on its own makes a ring exceed it: no grouping
            # helps, so the ring gets parallel cables instead of one overloaded cable
            ring_load = sum(load[s] for s in group)
            parallel = max(ceil(ring_load / limit), 1)
            if parallel > 1:
                msg = (
                    f"MV ring {ring} from {root} carries {ring_load / 1000:.1f} MVA, above the "
                    f"ring limit of {limit / 1000:.1f} MVA ({', '.join(group)}): it is laid "
                    f"with {parallel} parallel cables. A customer of this size is often "
                    f"connected at HV or to the busbar of the HV/MV substation; set "
                    f"mv_customer_file or mv_line_std_type if that is known."
                )
                print(f"[MV rings] WARNING: {msg}", flush=True)
                warnings.warn(msg, stacklevel=2)
            route = _tour(group, root, dist)
            stops = route[1:-1]
            # open point where the two halves carry the most equal load, among the places
            # that leave every LV island whole on one side
            cum = np.cumsum([load[s] for s in stops])
            first, last = {}, {}
            for i, s in enumerate(stops):
                first.setdefault(unit_of[s], i)
                last[unit_of[s]] = i
            allowed = [
                i for i in range(len(stops)) if not any(first[u] <= i < last[u] for u in first)
            ]
            j = min(allowed, key=lambda i: abs(2 * cum[i] - cum[-1]))
            for k, (a, b) in enumerate(pairwise(route)):
                course = _course(route_paths[a][b], node_xy, edge_geom)
                ways = {edge_bridge.get(frozenset(e)) for e in pairwise(route_paths[a][b])} - {None}
                # the half behind the open point is supplied from the far end of the ring
                upstream, downstream = (a, b) if k <= j else (b, a)
                if k > j:
                    course = LineString(course.coords[::-1])
                cables.append(
                    {
                        "from_bus": upstream,
                        "to_bus": downstream,
                        "length_km": dist[a][b],
                        "parallel": parallel,
                        "ring_id": ring,
                        "ring_section": k,
                        "road_bridge": ", ".join(sorted(ways)) if ways else None,
                        "geometry": course,
                    }
                )
                if k == j + 1:
                    switches.append(
                        {
                            "bus": stops[j],
                            "line_section": len(cables) - 1,
                            "closed": False,
                            "ring_id": ring,
                        }
                    )
            for s in stops:
                ring_of[s] = ring
        print(
            f"[MV rings] {root}: {len(mine)} station(s), "
            f"{sum(load[s] for s in mine) / 1000:.1f} MVA in {len(groups)} ring(s)",
            flush=True,
        )

    # with no ring at all (no station reaches a substation) the tables stay empty, with columns
    lines = GeoDataFrame(
        DataFrame(cables, columns=[*_CABLE_COLUMNS, "geometry"]), geometry="geometry", crs=crs
    )
    lines.insert(0, "dave_name", [f"line_5_{i}" for i in range(len(lines))])
    # a section running over a bridged way names it; without any bridge the column is left out
    road_bridge = [c.get("road_bridge") for c in cables]
    if any(road_bridge):
        lines["road_bridge"] = road_bridge
    lines["line_type"] = "mv_ring"
    lines["std_type"] = dave_settings["mv_line_std_type"]
    lines["voltage_level"] = 5
    lines["voltage_kv"] = dave_settings["mv_voltage"]
    lines["source"] = "topr internal"
    _offset_from_lv(lines)

    served = set(feeder_of.values())
    unused = set(mv_nodes.loc[mv_nodes["node_type"] == "hvmv_substation", "dave_name"]) - served
    if unused:
        print(f"[MV rings] removing {len(unused)} HV/MV substation(s) that feed no station")
        hv_mv = grid_data.components_power.substations.hv_mv
        if not hv_mv.empty and "dave_name" in hv_mv.columns:
            grid_data.components_power.substations.hv_mv = hv_mv[
                ~hv_mv["dave_name"].isin(unused)
            ].reset_index(drop=True)
    keep = mv_nodes["node_type"].isin(_STATION_TYPES) | mv_nodes["dave_name"].isin(served)
    nodes = mv_nodes[keep].reset_index(drop=True)
    nodes["related_hvmv_substation"] = nodes["dave_name"].map(feeder_of)
    nodes["ring_id"] = nodes["dave_name"].map(ring_of)

    sw = GeoDataFrame(
        DataFrame(switches, columns=_SWITCH_COLUMNS),
        geometry=[Point(node_xy[s["bus"]]) for s in switches],
        crs=crs,
    )
    sw["line"] = lines["dave_name"].to_numpy()[sw.pop("line_section").astype(int).to_numpy()]
    sw.insert(0, "dave_name", [f"switch_5_{i}" for i in range(len(sw))])
    sw["switch_type"] = dave_settings["mv_switch_type"]
    grid_data.mv_data.mv_lines = lines
    grid_data.mv_data.mv_nodes = nodes
    grid_data.mv_data.mv_switches = sw
    print(
        f"[MV rings] {n_rings} open ring(s), {len(lines)} cable section(s), "
        f"{lines['length_km'].sum():.1f} km; ring limit {limit / 1000:.1f} MVA, "
        f"{max_n} stations",
        flush=True,
    )


def _offset_from_lv(lines):
    """Draw the MV cables a few metres off the LV cables of the same streets, as the road
    network used to be, and apart from each other where several share a street. The ends
    stay on their stations."""
    from topr_core.topology.lv_subgrid_clustering import draw_shared_trenches_apart

    if lines.empty:
        return
    metric = lines.geometry.to_crs(dave_settings["crs_meter"])
    dx, dy = 2.0, 4.0  # metres, as the MV road network was drawn
    moved = []
    for geom in metric:
        pts = list(geom.coords)
        inner = [(x + dx, y + dy) for x, y, *_ in pts[1:-1]]
        moved.append(LineString([pts[0], *inner, pts[-1]]))
    shifted = GeoSeries(moved, crs=dave_settings["crs_meter"], index=lines.index).to_crs(lines.crs)
    ends = lines.geometry
    lines["geometry"] = [
        LineString([e.coords[0], *s.coords[1:-1], e.coords[-1]])
        for e, s in zip(ends, shifted, strict=True)
    ]
    draw_shared_trenches_apart(lines, rank=lambda row: 0, max_lanes=48)
