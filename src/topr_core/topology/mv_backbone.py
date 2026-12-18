# Copyright (c) 2022-2024 by Fraunhofer Institute for Energy Economics and Energy System Technology (IEE)
# Kassel and individual contributors (see AUTHORS file for details).
# All rights reserved.
# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

"""
Build the MV road backbone directly from OSM roads.

This mirrors the road preprocessing in low_voltage.create_lv_topology, with two
substitutions: roads are filtered by dave_settings["roads_mv"] rather than ["roads_lv"],
and the things that connect to the road are MV/LV substations rather than buildings.

MV previously reused the LV network as its backbone, which confined it to the roads LV was
allowed to use and carried LV's building-driven segmentation into the MV graph.
"""

import functools
import operator
from collections import Counter
from itertools import pairwise
from math import hypot

import numpy as np
from dask_geopandas import from_geopandas
from geopandas import GeoDataFrame
from geopandas import GeoSeries
from networkx import Graph
from networkx import connected_components
from networkx import multi_source_dijkstra
from pandas import concat
from pyproj import Transformer
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely import union_all
from shapely.geometry import LineString
from shapely.geometry import Point
from shapely.ops import nearest_points

from topr_core.components.substations import mv_customers
from topr_core.geography.geo_utils import search_line_connections
from topr_core.geography.geo_utils import snap_to_lines
from topr_core.settings import dave_settings

_COORD_ROUND = 9


def _coord_key(x, y):
    """Coordinate key used to match line endpoints to nodes."""
    return (round(x, _COORD_ROUND), round(y, _COORD_ROUND))


def mv_roads(grid_data):
    """
    Roads usable for MV routing: filtered by roads_mv and touching a road junction.

    Mirrors low_voltage.create_lv_topology steps 3, with roads_mv in place of roads_lv.
    """
    roads = grid_data.roads.roads
    if "highway" in roads.columns:
        roads = roads[roads["highway"].isin(dave_settings["roads_mv"])]
    if roads.empty or grid_data.roads.road_junctions.empty:
        return roads.iloc[0:0]
    roads_geom_dask = from_geopandas(roads.geometry, npartitions=dave_settings["cpu_number"])
    return roads[
        roads_geom_dask.distance(union_all(grid_data.roads.road_junctions.geometry)).compute()
        < 1e-8
    ]


# OSM highway values that are no route for a cable: planned roads, platforms, indoor ways
_NOT_A_ROUTE = frozenset({"proposed", "platform", "elevator", "corridor", "raceway"})


def _to_metres():
    return Transformer.from_crs(
        dave_settings["crs_main"], dave_settings["crs_meter"], always_xy=True
    )


def _road_graph(geoms, highways):
    """
    Ways as a graph over their exact lon/lat vertices: ways meet at a shared OSM node, so
    that coordinate is the junction. Edges carry their length in metres and the way's type.
    """
    to_m = _to_metres()
    graph = Graph()
    for highway, geom in zip(highways, geoms, strict=True):
        for part in getattr(geom, "geoms", [geom]):
            coords = list(part.coords)
            xs, ys = to_m.transform(*zip(*coords, strict=False))
            for i in range(len(coords) - 1):
                if coords[i] != coords[i + 1]:
                    length = hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i])
                    graph.add_edge(coords[i], coords[i + 1], length=length, highway=highway)
    return graph


def _mv_road_graph(roads_filter, nodes, tolerance=1e-8):
    """
    The MV roads as _road_graph, joined also where a node lies between two vertices of a road:
    _node_roads splits the road there, within the same tolerance, so the backbone joins them.
    """
    graph = _road_graph(roads_filter.geometry, roads_filter["highway"])
    edges = list(graph.edges)
    tree = STRtree([LineString(e) for e in edges])
    on_edge = {}
    for p in nodes:
        for i in tree.query(p.buffer(tolerance)):
            if tree.geometries[i].distance(p) < tolerance:
                on_edge.setdefault(i, set()).add(p.coords[0])
    to_m = _to_metres()
    for i, points in on_edge.items():
        a, b = edges[i]
        highway = graph.edges[a, b]["highway"]
        graph.remove_edge(a, b)
        run = [a, *sorted(points, key=lambda c: tree.geometries[i].project(Point(c))), b]
        xs, ys = to_m.transform(*zip(*run, strict=True))
        for k in range(len(run) - 1):
            length = hypot(xs[k + 1] - xs[k], ys[k + 1] - ys[k])
            graph.add_edge(run[k], run[k + 1], length=length, highway=highway)
    return graph


def bridge_isolated_stations(grid_data, roads_filter, road_nodes, service_points):
    """
    Bridge each piece of MV road that carries a station but no way to an HV/MV substation.

    roads_mv leaves out some way types (steps, cycleways, roads under construction, ...). Where
    that cuts a station's road off from every HV/MV substation, the station would stay
    unconnected (mv_rings: "no road path exists"). For such a piece, and only for it, the
    shortest way over all road types to the roads an HV/MV substation reaches is added; the
    rest of the area keeps roads_mv. A piece with no way at all stays as it is.

    The pieces are those the backbone will have: two roads also meet where a node lies between
    the vertices of one of them (_mv_road_graph).

    INPUT:
        **roads_filter** (GeoDataFrame) - the roads the backbone is built from \n
        **road_nodes** (GeoSeries) - its nodes: road junctions and the stations' service nodes \n
        **service_points** (GeoSeries) - the stations' service nodes

    OUTPUT:
        **bridges** (GeoDataFrame, crs_main) - the added stretches, off the MV roads, each
            from node to node; column highway: the way types they run along \n
        **nodes** (list of Point) - their ends: on an MV road, or on another bridge
    """
    crs_main = dave_settings["crs_main"]
    none = GeoDataFrame({"highway": []}, geometry=[], crs=crs_main), []
    hv_mv = getattr(grid_data.components_power.substations, "hv_mv", None)
    if hv_mv is None or hv_mv.empty or service_points.empty or roads_filter.empty:
        return none
    mv_graph = _mv_road_graph(roads_filter.to_crs(crs_main), road_nodes)
    component = {v: k for k, vs in enumerate(connected_components(mv_graph)) for v in vs}
    # an HV/MV substation joins the backbone at its nearest road node, as create_mv_topology
    # inserts it: a road junction or a station's service node
    to_m = _to_metres()
    node_xy = np.column_stack(to_m.transform(list(road_nodes.x), list(road_nodes.y)))
    hv_xy = hv_mv.geometry.to_crs(crs_main)
    _, at = cKDTree(node_xy).query(np.column_stack(to_m.transform(list(hv_xy.x), list(hv_xy.y))))
    at_hv = road_nodes.iloc[np.atleast_1d(at)]
    # by coordinate key, as the backbone names its nodes: a service point within it of a
    # junction is that junction
    piece = {_coord_key(*v): c for v, c in component.items()}
    supplied = {piece.get(_coord_key(p.x, p.y)) for p in at_hv} - {None}
    isolated = {piece.get(_coord_key(p.x, p.y)) for p in service_points} - {None} - supplied
    if not isolated:
        return none

    # the other ways, joined to the MV roads where they share a vertex with them
    roads = grid_data.roads.roads.drop(roads_filter.index)
    roads = roads[~roads["highway"].isin(_NOT_A_ROUTE)].to_crs(crs_main)
    graph = _road_graph(roads.geometry, roads["highway"])
    graph.add_edges_from(mv_graph.edges(data=True))
    pieces, on_bridge, n_bridged = [], set(), 0
    for k in sorted(isolated):
        # an earlier bridge is part of the network it joins: a piece behind it ends there
        reached = {v for v, c in component.items() if c in supplied} | on_bridge
        sources = [v for v, c in component.items() if c == k]
        if not reached or component[sources[0]] in supplied:
            continue  # joined by an earlier bridge
        dist, paths = multi_source_dijkstra(graph, sources, weight="length")
        targets = [v for v in reached if v in dist]
        if not targets:
            continue  # no way over any road either
        path = paths[min(targets, key=dist.get)]
        # the stretches off the MV roads
        run = []
        for a, b in pairwise(path):
            if mv_graph.has_edge(a, b):
                if len(run) > 1:
                    pieces.append(run)
                run = []
            else:
                run = run or [a]
                run.append(b)
        if len(run) > 1:
            pieces.append(run)
        supplied |= {component[v] for v in path if v in component}
        on_bridge |= set(path)
        n_bridged += 1

    if not pieces:
        return none
    # a piece is cut where it meets an MV road or another piece's end: every stretch runs from
    # node to node
    ends = {v for p in pieces for v in (p[0], p[-1])}
    ends |= {v for p in pieces for v in p[1:-1] if v in component}
    stretches = []
    for p in pieces:
        cut = [0] + [i for i in range(1, len(p) - 1) if p[i] in ends] + [len(p) - 1]
        stretches += [p[i : j + 1] for i, j in pairwise(cut)]
    pieces = stretches
    bridges = GeoDataFrame(
        {
            "highway": [
                ", ".join(sorted({graph.edges[a, b]["highway"] for a, b in pairwise(p)}))
                for p in pieces
            ]
        },
        geometry=[LineString(p) for p in pieces],
        crs=crs_main,
    )
    nodes = [Point(v) for v in sorted(ends)]
    length = bridges.to_crs(dave_settings["crs_meter"]).length
    by_type = length.groupby(bridges["highway"]).sum().round().astype(int).to_dict()
    print(
        f"[MV backbone] {n_bridged} station road piece(s) without an HV/MV substation "
        f"bridged over {int(length.sum())} m of other ways {by_type}",
        flush=True,
    )
    return bridges, nodes


def self_touch_points(roads):
    """
    Where a road meets itself: a way closing on one of its own nodes, or crossing itself.

    The noding splits the road there, so the point has to be a node, or the pieces meeting
    there carry one node each and lose their lines. road_junctions only intersects different
    roads, so it does not find these.
    """
    points = []
    for geom in roads.geometry[~roads.is_simple]:
        pieces = union_all([geom])
        ends = Counter(
            c for p in getattr(pieces, "geoms", [pieces]) for c in (p.coords[0], p.coords[-1])
        )
        points += [Point(c) for c, n in ends.items() if n >= 3]
    return points


def substation_service_nodes(substations, roads_filter):
    """
    Project each MV/LV substation onto the road network.

    The MV counterpart of the building projection in create_lv_topology: it is what the
    roads get split at, so a substation joins the backbone at an exact point on the road
    rather than at whichever junction happens to be nearest.
    """
    if substations.empty or roads_filter.empty:
        return GeoSeries([], crs=dave_settings["crs_main"])
    # in metres, so "nearest" is nearest on the ground rather than favouring north-south
    multiline_roads = union_all(roads_filter.geometry.to_crs(dave_settings["crs_meter"]))
    points = [
        nearest_points(geom, multiline_roads)[1]
        for geom in substations.geometry.to_crs(dave_settings["crs_meter"])
    ]
    points = GeoSeries(points, crs=dave_settings["crs_meter"]).to_crs(dave_settings["crs_main"])
    return snap_to_lines(points, roads_filter.geometry).drop_duplicates()


def create_mv_backbone(grid_data):
    """
    Build the MV road network from roads_mv and return (mv_nodes, mv_lines).

    Both frames satisfy the contract create_mv_topology expects of a backbone: unique
    dave_name, node_type in {road_junction, service_node}, and from_bus/to_bus referring to
    node names exactly.

    INPUT:
        **grid_data** (attrdict) - needs roads.roads, roads.road_junctions and
            components_power.substations.mv_lv

    OUTPUT:
        **mv_nodes** (GeoDataFrame) \n
        **mv_lines** (GeoDataFrame)
    """
    # local import; nothing on the LV side imports MV, so a module-level import would work too
    from topr_core.topology.low_voltage import _node_roads

    empty_nodes = GeoDataFrame(geometry=[], crs=dave_settings["crs_main"])
    empty_lines = GeoDataFrame(geometry=[], crs=dave_settings["crs_main"])

    roads_filter = mv_roads(grid_data)
    if roads_filter.empty:
        print("[MV backbone] no roads_mv roads touch a road junction — backbone is empty.")
        return empty_nodes, empty_lines

    junctions = grid_data.roads.road_junctions
    mvlv, customers = grid_data.components_power.substations.mv_lv, mv_customers(grid_data)
    service_points = substation_service_nodes(
        concat([mvlv[["geometry"]], customers[["geometry"]]]) if not customers.empty else mvlv,
        roads_filter,
    )

    # --- nodes: road junctions plus the substation projections
    node_geoms, node_types = [], []
    seen = set()
    for geom in [*junctions.geometry, *self_touch_points(roads_filter)]:
        key = _coord_key(geom.x, geom.y)
        if key not in seen:
            seen.add(key)
            node_geoms.append(geom)
            node_types.append("road_junction")
    for geom in service_points:
        key = _coord_key(geom.x, geom.y)
        if key not in seen:
            seen.add(key)
            node_geoms.append(geom)
            node_types.append("service_node")

    # --- bridges for stations the road selection cuts off. Their ends are nodes, and the roads
    # are split there below; the bridges themselves join them directly, not through the
    # noding: a way crossing itself (a staircase) would be cut there into pieces without a node.
    bridges, bridge_nodes = bridge_isolated_stations(
        grid_data,
        roads_filter,
        GeoSeries(node_geoms, crs=dave_settings["crs_main"]),
        service_points,
    )
    for geom in bridge_nodes:
        key = _coord_key(geom.x, geom.y)
        if key not in seen:
            seen.add(key)
            node_geoms.append(geom)
            node_types.append("road_junction")

    mv_nodes = GeoDataFrame(
        {
            "geometry": node_geoms,
            "node_type": node_types,
            "voltage_level": 5,
            "voltage_kv": dave_settings["mv_voltage"],
            "source": "topr internal",
        },
        crs=dave_settings["crs_main"],
    )
    mv_nodes.insert(0, "dave_name", [f"node_5_{i}" for i in range(len(mv_nodes))])

    # --- lines: split the roads at every node, then connect consecutive nodes along each road
    split_points = GeoDataFrame(geometry=GeoSeries(node_geoms), crs=dave_settings["crs_main"])
    roads_noded = _node_roads(roads_filter.geometry, split_points)
    line_geoms = functools.reduce(
        operator.iadd,
        roads_noded.apply(lambda road: search_line_connections(road, split_points)).to_list(),
        [],
    )
    # the bridges, from node to node, and the ways they follow; they can be all there is
    road_bridge = [None] * len(line_geoms) + list(bridges["highway"])
    line_geoms += list(bridges.geometry)
    if not line_geoms:
        print("[MV backbone] roads carry no node pairs — backbone is empty.")
        return empty_nodes, empty_lines

    # connect_grid_nodes builds each line as [start_node] + road vertices + [end_node], so the
    # endpoints are the node geometries themselves. Naming the buses here avoids the
    # coordinate-hash lookup the LV path does afterwards, where float drift silently drops a line.
    name_by_coord = {
        _coord_key(geom.x, geom.y): name
        for geom, name in zip(mv_nodes.geometry, mv_nodes.dave_name, strict=False)
    }
    from_bus = [name_by_coord.get(_coord_key(*geom.coords[0])) for geom in line_geoms]
    to_bus = [name_by_coord.get(_coord_key(*geom.coords[-1])) for geom in line_geoms]

    mv_lines = GeoDataFrame(
        {
            "geometry": line_geoms,
            "line_type": "line_connections",
            "std_type": dave_settings["mv_line_std_type"],
            "voltage_kv": dave_settings["mv_voltage"],
            "voltage_level": 5,
            "source": "topr internal",
            "from_bus": from_bus,
            "to_bus": to_bus,
        },
        crs=dave_settings["crs_main"],
    )
    if not bridges.empty:
        mv_lines["road_bridge"] = road_bridge
    # drop degenerate lines and any endpoint that failed to match a node, so the graph in
    # cluster_mv_feeders never silently loses an edge
    n_before = len(mv_lines)
    mv_lines = mv_lines[mv_lines["from_bus"].notna() & mv_lines["to_bus"].notna()]
    mv_lines = mv_lines[mv_lines["from_bus"] != mv_lines["to_bus"]].reset_index(drop=True)
    mv_lines.insert(0, "dave_name", [f"line_5_{i}" for i in range(len(mv_lines))])
    mv_lines["length_km"] = (
        mv_lines.geometry.to_crs(dave_settings["crs_meter"]).length / 1000
        if not mv_lines.empty
        else []
    )

    print(
        f"[MV backbone] {len(mv_nodes)} nodes "
        f"({node_types.count('road_junction')} junctions, "
        f"{node_types.count('service_node')} substation service nodes), "
        f"{len(mv_lines)} lines, {mv_lines['length_km'].sum():.1f} km"
        + (f" ({n_before - len(mv_lines)} dropped)" if n_before != len(mv_lines) else "")
    )
    return mv_nodes, mv_lines
