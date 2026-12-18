# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

"""
Meshed operation of the LV grid between neighbouring stations (lv_operation = "meshed").

A normally-meshed DSO (DSO-C, docs/lv_structure.rst) runs most of its LV grid as islands fed
by two, sometimes three to five stations, joined by the cables that a radially operated DSO
keeps open between them. Here those cables are the open points between the subgrids of two
stations; closing all of them between chosen pairs of neighbours meshes the two.
"""

import re
import warnings
from collections import Counter
from itertools import pairwise

import networkx as nx
import numpy as np

from topr_core.settings import dave_settings
from topr_core.topology.lv_subgrid_clustering import lv_setting


def station_ties(grid_data):
    """
    The open points between the subgrids of two stations: {(seg_a, seg_b): [switch]}.

    An open point sits in a distributor on a cable between two subgrids: the cable it
    switches leads into one subgrid, the distributor's other cables into the other. A
    distributor need not have a subgrid of its own, so the sides are told by the subgrids of
    the nodes and cables beyond it.
    """
    switches = getattr(grid_data.lv_data, "lv_switches", None)
    if switches is None or switches.empty:
        return {}
    lines = grid_data.lv_data.lv_lines
    seg = grid_data.lv_data.lv_nodes.set_index("dave_name")["segment_id"].to_dict()
    line_seg = dict(zip(lines["dave_name"], lines["segment_id"], strict=True))
    ends = dict(
        zip(lines["dave_name"], zip(lines["from_bus"], lines["to_bus"], strict=True), strict=True)
    )
    at = {}
    for name, (fb, tb) in ends.items():
        at.setdefault(fb, []).append(name)
        at.setdefault(tb, []).append(name)

    def side(node, line):
        """The subgrid on the far side of node, seen from line."""
        own = seg.get(node)
        if own == own and own is not None:
            return own
        found = Counter(
            line_seg[other]
            for other in at.get(node, [])
            if other != line and line_seg.get(other) == line_seg.get(other)
        )
        return found.most_common(1)[0][0] if found else None

    ties = {}
    for name, bus, line, closed in switches[["dave_name", "bus", "line", "closed"]].values:
        if bool(closed) or line not in ends:
            continue
        fb, tb = ends[line]
        other = tb if fb == bus else fb
        a, b = side(bus, line), seg.get(other, line_seg.get(line))
        if b != b or b is None:
            b = line_seg.get(line)
        if a is None or b is None or a != a or b != b or a == b:
            continue
        ties.setdefault(tuple(sorted((int(a), int(b)))), []).append(name)
    return ties


def mesh_neighbouring_stations(grid_data):
    """
    Join neighbouring stations into meshed islands by closing the open points between them.

    lv_mesh_station_share of the stations end up in an island with neighbours, in islands
    whose sizes follow lv_mesh_island_sizes (DSO-C: mostly two stations, some three to
    five). Stations are first paired with a neighbour (a matching that prefers more open
    points between them, then the closer); then some pairs grow, a station still on its own
    joining an island of its neighbours. Islands have at most mv_ring_max_stations stations,
    so that one MV ring can take each. Every open point between two stations of one island is
    closed (mesh_tie = True and lv_island on the switch); a tie cable that stays open is not
    laid. Each MV/LV station gets lv_island, the island it feeds: the MV rings keep an
    island's stations on one side of the same ring's open point, so that no current
    circulates through MV.
    """
    stations = grid_data.components_power.substations.mv_lv
    switches = getattr(grid_data.lv_data, "lv_switches", None)
    if stations.empty:
        return
    n = len(stations)
    stations["lv_island"] = range(n)
    # a subgrid's segment_id is its station's row
    row = (
        {int(s): i for i, s in enumerate(stations["segment_id"]) if s == s}
        if "segment_id" in stations.columns
        else {i: i for i in range(n)}
    )
    ties = {
        (row[a], row[b]): names
        for (a, b), names in station_ties(grid_data).items()
        if a in row and b in row
    }
    if not ties:
        print("[meshing] no open point between two stations; every station keeps its island")
        return
    target = lv_setting(grid_data, "lv_mesh_station_share") * n
    sizes_wanted = {
        int(k): float(v)
        for k, v in lv_setting(grid_data, "lv_mesh_island_sizes").items()
        if 1 < int(k) <= dave_settings["mv_ring_max_stations"]
    }
    if not sizes_wanted:
        target, sizes_wanted = 0, {2: 1.0}
    max_size = max(sizes_wanted)
    total_share = sum(sizes_wanted.values())
    mean_size = sum(k * v for k, v in sizes_wanted.items()) / total_share
    n_islands = max(int(round(target / mean_size)), 1) if target > 0 else 0
    # islands of at least k stations wanted, from the size distribution
    at_least = {
        k: int(round(n_islands * sum(v for j, v in sizes_wanted.items() if j >= k) / total_share))
        for k in range(3, max_size + 1)
    }
    xy = stations.geometry.to_crs(dave_settings["crs_meter"])
    xy = np.c_[xy.x, xy.y]

    parent = list(range(n))
    size = [1] * n

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def distance(p):
        return float(np.hypot(*(xy[p[0]] - xy[p[1]])))

    meshed = 0

    def join(a, b):
        nonlocal meshed
        ra, rb = find(a), find(b)
        meshed += (size[ra] == 1) + (size[rb] == 1)
        parent[rb] = ra
        size[ra] += size[rb]

    # pairs first, as many as the ties allow (a matching that prefers more ties, then closer
    # neighbours), the strongest first ...
    graph = nx.Graph()
    for p, names in ties.items():
        graph.add_edge(*p, weight=len(names) + 1.0 / (1.0 + distance(p)))
    pairs = sorted(
        (tuple(sorted(p)) for p in nx.max_weight_matching(graph)),
        key=lambda p: -graph.edges[p]["weight"],
    )
    for a, b in pairs[:n_islands]:
        join(a, b)
    order = sorted(ties, key=lambda p: (-len(ties[p]), distance(p)))

    def grow(k, quota):
        """Let a station still on its own join islands of k - 1 stations until quota
        islands have k or more."""
        for a, b in order:
            if sum(1 for i in range(n) if find(i) == i and size[i] >= k) >= quota:
                return
            ra, rb = find(a), find(b)
            if ra == rb or sorted((size[ra], size[rb])) != [1, k - 1]:
                continue
            join(a, b)

    # ... then some of them grow to three and more stations, as the size distribution asks
    for k in range(3, max_size + 1):
        grow(k, at_least[k])
    # where the ties did not allow enough of those, more pairs and larger islands make up
    # the share of meshed stations
    for a, b in pairs[n_islands:]:
        if meshed >= target:
            break
        if size[find(a)] == 1 and size[find(b)] == 1:
            join(a, b)
    for k in range(3, max_size + 1):
        for a, b in order:
            if meshed >= target:
                break
            ra, rb = find(a), find(b)
            if ra != rb and 1 in (size[ra], size[rb]) and size[ra] + size[rb] <= k:
                join(a, b)

    root = [find(i) for i in range(n)]
    stations["lv_island"] = root
    closing = {
        name: root[a] for (a, b), names in ties.items() if root[a] == root[b] for name in names
    }
    switches["mesh_tie"] = switches["dave_name"].isin(closing)
    switches["lv_island"] = switches["dave_name"].map(closing)
    switches.loc[switches["mesh_tie"], "closed"] = True
    grid_data.lv_data.lv_switches = switches
    _drop_open_tie_cables(grid_data)
    sizes = Counter(Counter(root).values())
    print(
        f"[meshing] {meshed} of {n} stations meshed with neighbours through {len(closing)} "
        f"closed tie(s); islands by number of stations: {dict(sorted(sizes.items()))}",
        flush=True,
    )


def _drop_open_tie_cables(grid_data):
    """A tie cable is laid to mesh two stations; one between stations left apart is not."""
    lines = grid_data.lv_data.lv_lines
    switches = grid_data.lv_data.lv_switches
    if "tie_cable" in lines.columns:
        is_tie = lines["tie_cable"].fillna(False).astype(bool)
        open_ties = set(switches.loc[~switches["closed"].astype(bool), "line"])
        unused = is_tie & lines["dave_name"].isin(open_ties)
        grid_data.lv_data.lv_lines = lines[~unused].reset_index(drop=True)
        switches = switches[~switches["line"].isin(set(lines.loc[unused, "dave_name"]))]
    grid_data.lv_data.lv_switches = switches.reset_index(drop=True)


def separate_lv_islands(grid_data, islands):
    """
    Split LV islands up again that the MV rings cannot supply as one ({lv_island: reason}):
    above a ring's load or station limit, or with no HV/MV substation that reaches all their
    stations. Their ties open, each station feeds its own subgrid, and the tie cables laid to
    mesh them go.
    """
    stations = grid_data.components_power.substations.mv_lv
    rows = stations["lv_island"].isin(list(islands)).to_numpy()
    stations.loc[rows, "lv_island"] = stations["lv_island"].max() + 1 + np.arange(rows.sum())
    switches = getattr(getattr(grid_data, "lv_data", None), "lv_switches", None)
    if switches is not None and "lv_island" in switches.columns:
        reopen = switches["lv_island"].isin(list(islands))
        switches.loc[reopen, ["closed", "mesh_tie"]] = False
        switches.loc[reopen, "lv_island"] = np.nan
        _drop_open_tie_cables(grid_data)
    reasons = "; ".join(f"island {i}: {why}" for i, why in sorted(islands.items()))
    msg = (
        f"{len(islands)} LV island(s) of {int(rows.sum())} stations cannot be supplied as one "
        f"from MV and are operated radially instead ({reasons})"
    )
    print(f"[meshing] WARNING: {msg}", flush=True)
    warnings.warn(msg, stacklevel=2)


def mark_inline_switches(grid_data):
    """
    In meshed operation, a switch on a cable between two subgrids is a switch in the cable,
    not a cabinet: a distributor that holds a switch and joins only two cables becomes a
    ``cable_switch`` node. DSO-C's open points sit at such in-line switches, and its
    cabinets are branching points.
    """
    nodes, lines = grid_data.lv_data.lv_nodes, grid_data.lv_data.lv_lines
    switches = getattr(grid_data.lv_data, "lv_switches", None)
    if switches is None or switches.empty or nodes.empty:
        return
    degree = Counter(lines["from_bus"]) + Counter(lines["to_bus"])
    inline = (
        (nodes["node_type"] == "cable_distributor")
        & nodes["dave_name"].isin(set(switches["bus"]))
        & (nodes["dave_name"].map(degree).fillna(0) == 2)
    )
    nodes.loc[inline, "node_type"] = "cable_switch"
    knots = getattr(grid_data.lv_data, "lv_knots", None)
    if knots is not None and not knots.empty and "node_type" in knots.columns:
        knots.loc[knots["dave_name"].isin(set(nodes.loc[inline, "dave_name"])), "node_type"] = (
            "cable_switch"
        )
    print(f"[meshing] {int(inline.sum())} switch(es) in a cable rather than a cabinet")


def place_tie_open_points_in_cabinets(grid_data):
    """
    In radial operation, the open point of a tie cable sits in a cabinet
    (cable_dist_type = "open_point"), as a radially operated DSO keeps its open points.
    Run after the parallel cables, which would otherwise be routed through these cabinets.
    """
    switches = getattr(grid_data.lv_data, "lv_switches", None)
    lines, nodes = grid_data.lv_data.lv_lines, grid_data.lv_data.lv_nodes
    if switches is None or switches.empty or "tie_cable" not in lines.columns:
        return
    ties = set(lines.loc[lines["tie_cable"].fillna(False).astype(bool), "dave_name"])
    at = set(switches.loc[switches["line"].isin(ties) & ~switches["closed"].astype(bool), "bus"])
    new = nodes["dave_name"].isin(at) & (nodes["node_type"] != "cable_distributor")
    nodes.loc[new, "node_type"] = "cable_distributor"
    nodes.loc[new, "cable_dist_type"] = "open_point"
    knots = getattr(grid_data.lv_data, "lv_knots", None)
    if knots is not None and not knots.empty and "node_type" in knots.columns:
        on = knots["dave_name"].isin(set(nodes.loc[new, "dave_name"]))
        knots.loc[on, "node_type"] = "cable_distributor"
        knots.loc[on, "cable_dist_type"] = "open_point"
    print(f"[ties] {int(new.sum())} open point cabinet(s) for tie cables", flush=True)


def add_branching_distributors(grid_data):
    """
    In meshed operation, street junctions where three or more cables branch get a closed
    cabinet (``cable_dist_type = "branching"``), those where the most cables meet first and,
    among those, the nearer to a station, until there are lv_kvs_per_km cabinets per km of
    LV cable. DSO-C's cabinets are almost all such closed branching points; the radially
    operated default has its cabinets where the open points are.
    """
    nodes, lines = grid_data.lv_data.lv_nodes, grid_data.lv_data.lv_lines
    if nodes.empty or lines.empty:
        return
    target = int(round(lv_setting(grid_data, "lv_kvs_per_km") * float(lines["length_km"].sum())))
    have = int((nodes["node_type"] == "cable_distributor").sum())
    if have >= target:
        return
    cables = lines[lines["line_type"].isin(["line_connections", "substation_connection"])]
    degree = Counter(cables["from_bus"]) + Counter(cables["to_bus"])
    graph = nx.Graph()
    graph.add_weighted_edges_from(
        zip(cables["from_bus"], cables["to_bus"], cables["length_km"], strict=True)
    )
    stations = set(grid_data.components_power.substations.mv_lv["dave_name"]) & set(graph)
    dist = nx.multi_source_dijkstra_path_length(graph, stations) if stations else {}
    junction = nodes[(nodes["node_type"] == "road_junction") & nodes["dave_name"].map(degree).ge(3)]
    ranked = sorted(junction["dave_name"], key=lambda n: (-degree[n], dist.get(n, float("inf"))))[
        : target - have
    ]
    chosen = nodes["dave_name"].isin(set(ranked))
    nodes.loc[chosen, "node_type"] = "cable_distributor"
    nodes.loc[chosen, "cable_dist_type"] = "branching"
    print(f"[meshing] {int(chosen.sum())} closed branching cabinet(s) at street junctions")


def add_tie_cables(grid_data, lv_lines_orig):
    """
    Join each feeder group that is still on its own to the nearest other cable by a tie cable
    (Querverbindung): along streets that carry no cable, at most lv_tie_cable_max_m, from any
    point of the group.

    A DSO joins its feeders this way; TopR's feeders otherwise meet only where their streets
    do, and most feeder ends lie at the end of a street. In meshed operation a tie to a cable
    of the same station is closed, joining two of its outgoing cables into a ring, and a tie
    to another station's cable gets a normally-open switch where it leaves the group, an open
    point between the two that mesh_neighbouring_stations closes when it meshes them. In
    radial operation every tie is open where it leaves the group: an open point to a
    neighbouring station, or an opened ring within a station's area, as a radially operated
    DSO builds them for supply in a fault. There each group's nearest tie to a neighbouring
    station is laid, searched apart from those within its own station's area, of which only
    lv_tie_rings_per_station per station are laid, those between feeder groups farthest
    from the station first. Tie cables carry tie_cable and ring_closure, so
    that the crossroads distributors and parallel cables, which are built on feeder trees,
    leave them out.
    """
    import heapq

    from geopandas import GeoDataFrame
    from pandas import concat
    from shapely.geometry import LineString
    from shapely.geometry import Point

    max_m = lv_setting(grid_data, "lv_tie_cable_max_m") or 0
    meshed = getattr(grid_data, "lv_operation", dave_settings["lv_operation"]) == "meshed"
    nodes, lines = grid_data.lv_data.lv_nodes, grid_data.lv_data.lv_lines
    if max_m <= 0 or lines.empty or lv_lines_orig is None or lv_lines_orig.empty:
        return
    stations = set(grid_data.components_power.substations.mv_lv["dave_name"])
    switches = grid_data.lv_data.lv_switches
    open_lines = set(switches.loc[~switches["closed"].astype(bool), "line"])
    main = lines[lines["line_type"].isin(["line_connections", "substation_connection"])]
    cables = nx.Graph()
    cables.add_weighted_edges_from(
        zip(main["from_bus"], main["to_bus"], main["length_km"], strict=True)
    )
    # feeder groups: what the closed cables join once the busbars are taken out
    live = nx.Graph()
    live.add_edges_from(
        (fb, tb)
        for fb, tb, name in zip(main["from_bus"], main["to_bus"], main["dave_name"], strict=True)
        if name not in open_lines and fb not in stations and tb not in stations
    )
    group = {n: i for i, comp in enumerate(nx.connected_components(live)) for n in comp}
    members = {}
    for n, g in group.items():
        members.setdefault(g, set()).add(n)
    feeder = dict(zip(nodes["dave_name"], nodes["feeder_id"], strict=True))
    seg = dict(zip(nodes["dave_name"], nodes["segment_id"], strict=True))

    # streets that carry no cable yet; a cable of a split feeder starts at a copy of its
    # junction (<junction>_abg<k>, split_station_feeders) and runs along the same street
    def junction(n):
        return re.sub(r"_abg\d+$", "", str(n))

    occupied = {frozenset((junction(a), junction(b))) for a, b in cables.edges}
    roads = lv_lines_orig[lv_lines_orig["line_type"] == "line_connections"]
    street = nx.Graph()
    for fb, tb, km, geom in zip(
        roads["from_bus"], roads["to_bus"], roads["length_km"], roads.geometry, strict=True
    ):
        if fb != tb and frozenset((fb, tb)) not in occupied:
            street.add_edge(fb, tb, m=float(km) * 1000, geom=geom)

    def nearest_other(g, accept=None):
        """Shortest cable-free street path from group g to another group's cable, one that
        accept(start, end) accepts if given."""
        heap = [(0.0, n, [n]) for n in members[g] if n in street]
        heapq.heapify(heap)
        done = set()
        while heap:
            d, node, path = heapq.heappop(heap)
            if node in done or d > max_m:
                continue
            done.add(node)
            if group.get(node, g) != g and (accept is None or accept(path[0], node)):
                return d, path
            if node in cables and len(path) > 1:
                continue  # a cable node of no group (a station) or of this one: not through it
            for nxt, data in street[node].items():
                if nxt not in done:
                    heapq.heappush(heap, (d + data["m"], nxt, [*path, nxt]))
        return None

    def candidates(accept=None):
        found = [(g, nearest_other(g, accept)) for g in members]
        return sorted(((r[0], g, r[1]) for g, r in found if r is not None), key=lambda t: t[0])

    rings_left = None
    if meshed:
        found = candidates()
    else:
        # each group's nearest tie to a neighbouring station, all of them; and its nearest
        # within its station's area, those between the groups farthest out first, up to
        # lv_tie_rings_per_station per station. Searched apart, so that a nearer cable of
        # the group's own station cannot hide a neighbour's
        per_station = lv_setting(grid_data, "lv_tie_rings_per_station")
        rings_left = int(round(per_station * len(stations)))
        reach = nx.multi_source_dijkstra_path_length(cables, stations & set(cables))

        def remote(t):
            return min(reach.get(t[2][0], 0.0), reach.get(t[2][-1], 0.0))

        neighbour = candidates(lambda a, b: seg.get(a) != seg.get(b))
        within = candidates(lambda a, b: seg.get(a) == seg.get(b))
        found = neighbour + sorted(within, key=remote, reverse=True)
    joined = {g: g for g in members}

    def root(g):
        while joined[g] != g:
            g = joined[g]
        return g

    node_xy = {n: (p.x, p.y) for n, p in zip(nodes["dave_name"], nodes.geometry, strict=True)}
    rows, new_switches = [], []
    for d, g, path in found:
        start, end = path[0], path[-1]
        a, b = root(g), root(group[end])
        if a == b:
            continue  # joined to it already through another tie
        same = seg.get(start) == seg.get(end)
        if same and rings_left is not None:
            if rings_left <= 0:
                continue
            rings_left -= 1
        joined[b] = a
        coords = [node_xy[start]]
        for u, v in pairwise(path):
            pts = list(street[u][v]["geom"].coords)
            if Point(pts[-1]).distance(Point(coords[-1])) < Point(pts[0]).distance(
                Point(coords[-1])
            ):
                pts = pts[::-1]
            coords += pts[1:]
        name = f"line_tie_{len(rows)}"
        rows.append(
            {
                "dave_name": name,
                "from_bus": start,
                "to_bus": end,
                "line_type": "line_connections",
                "length_km": d / 1000,
                "std_type": dave_settings["lv_line_std_type"],
                "voltage_kv": 0.4,
                "voltage_level": 7,
                "feeder_id": feeder.get(start),
                "segment_id": seg.get(start) if same else None,
                "intersegment": not same,
                "ring_closure": True,
                "tie_cable": True,
                "source": "tie cable",
                "geometry": LineString(coords),
            }
        )
        if not (same and meshed):
            # in radial operation the open point goes into a cabinet at the end where more
            # cables meet, not at a dead end
            at, other = (start, end)
            if not meshed and cables.degree(end) > cables.degree(start):
                at, other = end, start
            new_switches.append(
                {
                    "dave_name": f"switch_tie_{len(new_switches)}",
                    "bus": at,
                    "target_bus": other,
                    "line": name,
                    "closed": False,
                    "switch_type": dave_settings["lv_switch_type"],
                    "geometry": Point(node_xy[at]),
                }
            )
    if not rows:
        return
    grid_data.lv_data.lv_lines = concat(
        [lines, GeoDataFrame(rows, geometry="geometry", crs=lines.crs)], ignore_index=True
    )
    if new_switches:
        grid_data.lv_data.lv_switches = concat(
            [switches, GeoDataFrame(new_switches, geometry="geometry", crs=lines.crs)],
            ignore_index=True,
        )
    n_other = sum(seg.get(r["from_bus"]) != seg.get(r["to_bus"]) for r in rows)
    print(
        f"[ties] {len(rows)} tie cable(s), {sum(r['length_km'] for r in rows):.1f} km: "
        f"{len(rows) - n_other} within a station's area, {n_other} to a neighbouring station; "
        f"{len(new_switches)} open",
        flush=True,
    )
