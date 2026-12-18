# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

"""
Load-based LV design rules: service-line cross-section and the voltage drop along feeders.

Both use the cable data of the pandapower standard types, so that what is planned here is
what a power flow on the exported model sees.
"""

from functools import cache
from math import acos
from math import ceil
from math import tan

import networkx as nx
import numpy as np
import pandas as pd
from geopandas import GeoDataFrame
from shapely.geometry import Point

from topr_core.settings import dave_settings

_U_N = 400.0  # nominal LV voltage, V


@cache
def _cable(std_type):
    """(r, x in ohm/km, rated current in kA) of a pandapower line standard type."""
    from pandapower import create_empty_network
    from pandapower import load_std_type

    data = load_std_type(create_empty_network(), std_type, element="line")
    return data["r_ohm_per_km"], data["x_ohm_per_km"], data["max_i_ka"]


def _current_ka(p_kw):
    return p_kw / (3**0.5 * _U_N * dave_settings["cos_phi_residential"])


def own_peak_kw(nodes):
    """A building's own coincident peak: installed peak times g of its own households."""
    from topr_core.analysis.aggregation import own_coincident_kw

    return own_coincident_kw(nodes)


def service_cable(p_kw):
    """
    Cross-section and number of parallel cables for a service line carrying ``p_kw``.

    The smallest of ``lv_service_std_types`` whose rated current, times
    ``lv_line_threshold_fraction`` as for the street cables, carries the building's own
    coincident peak; above the largest, that type laid in parallel.
    """
    fraction = dave_settings["lv_line_threshold_fraction"]
    i_ka = _current_ka(p_kw)
    types = dave_settings["lv_service_std_types"]
    for std_type in types:
        if i_ka <= fraction * _cable(std_type)[2]:
            return std_type, 1
    largest = types[-1]
    return largest, max(1, ceil(i_ka / (fraction * _cable(largest)[2])))


def size_service_lines(grid_data):
    """Give every service line the cross-section its building's own peak needs."""
    nodes, lines = grid_data.lv_data.lv_nodes, grid_data.lv_data.lv_lines
    if lines.empty or "peak_kw" not in nodes.columns:
        return
    bc = nodes[nodes["node_type"] == "building_connection"]
    p_kw = dict(zip(bc["dave_name"], own_peak_kw(bc), strict=True))
    svc = lines["line_type"] == "line_buildings"
    cables = [service_cable(p_kw.get(b, 0.0)) for b in lines.loc[svc, "from_bus"]]
    lines.loc[svc, "std_type"] = [c[0] for c in cables]
    lines.loc[svc, "parallel"] = [c[1] for c in cables]
    grid_data.lv_data.lv_lines = lines
    sizes = lines.loc[svc, "std_type"].value_counts().to_dict()
    n_par = sum(1 for c in cables if c[1] > 1)
    print(f"[service_lines] sized by load: {sizes}, {n_par} with parallel cables", flush=True)


def _linear_flow(grid_data, across_stations=False):
    """
    The linearised power flow of subgrid_voltage_drops: ({node: d}, [(line, from, to, y)],
    loads), d the complex relative voltage drop of every node fed from a busbar and y the
    admittance of every cable in the solve, or None without loads. Every busbar is held at
    nominal voltage (d = 0), and a cable joining two stations' subgrids is left out, unless
    ``across_stations``: then the closed ties between stations are in, and every busbar is
    fed through the impedance of the transformer its load gets (_pick_mvlv_trafo) from one
    MV node at nominal voltage, so that the stations of a mesh share its load as their
    transformers do.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    from topr_core.analysis.aggregation import group_coincidence

    nodes, lines = grid_data.lv_data.lv_nodes, grid_data.lv_data.lv_lines
    stations = grid_data.components_power.substations.mv_lv
    if lines.empty or stations.empty or "segment_id" not in nodes.columns:
        return None
    if "peak_kw" not in nodes.columns:
        return None
    bc = nodes[(nodes["node_type"] == "building_connection") & nodes["segment_id"].notna()]
    own_kw = dict(zip(bc["dave_name"], own_peak_kw(bc), strict=True))
    p_w = dict(
        zip(
            bc["dave_name"],
            bc["peak_kw"].fillna(0.0) * group_coincidence(bc, bc["segment_id"]) * 1000,
            strict=True,
        )
    )
    tan_phi = tan(acos(dave_settings["cos_phi_residential"]))

    live = lines
    if not across_stations:
        live = lines[lines["segment_id"].notna() | (lines["line_type"] == "substation_connection")]
        if "intersegment" in live.columns:
            live = live[~live["intersegment"].fillna(False).astype(bool)]
    switches = getattr(grid_data.lv_data, "lv_switches", None)
    if switches is not None and not switches.empty and "closed" in switches.columns:
        open_lines = set(switches.loc[~switches["closed"].astype(bool), "line"])
        if "dave_name" in live.columns:
            live = live[~live["dave_name"].isin(open_lines)]
    std = live["std_type"] if "std_type" in live.columns else None
    par = live["parallel"] if "parallel" in live.columns else None
    names = live["dave_name"] if "dave_name" in live.columns else live.index.to_series()

    graph = nx.Graph()
    branches = []
    min_km = dave_settings["min_line_length_km"]
    for k, (name, fb, tb, km, kind) in enumerate(
        zip(
            names,
            live["from_bus"],
            live["to_bus"],
            live["length_km"],
            live["line_type"],
            strict=True,
        )
    ):
        std_type = None if std is None or not isinstance(std.iloc[k], str) else std.iloc[k]
        n = 1 if par is None or pd.isna(par.iloc[k]) else int(par.iloc[k])
        if kind == "line_buildings" and std_type is None:
            std_type, n = service_cable(own_kw.get(fb, 0.0))
        r, x, _ = _cable(std_type or dave_settings["lv_line_std_type"])
        y = n / (complex(r, x) * max(float(km), min_km))
        branches.append((name, fb, tb, y))
        if graph.has_edge(fb, tb):
            graph.edges[fb, tb]["y"] += y
        else:
            graph.add_edge(fb, tb, y=y)

    busbars = set(stations["dave_name"]) & set(graph)
    slack = busbars
    if across_stations and busbars and "segment_id" in stations.columns:
        _add_transformers(
            graph,
            stations[stations["dave_name"].isin(busbars)],
            bc,
            p_w,
            getattr(grid_data, "area_type", None),
        )
        slack = {_MV}
    fed = set().union(*(c for c in nx.connected_components(graph) if c & slack))
    free = sorted(fed - slack)
    if not free:
        return None
    index = {n: i for i, n in enumerate(free)}
    rows, cols, vals = [], [], []
    for a, b, y in graph.subgraph(fed).edges(data="y"):
        for u, v in ((a, b), (b, a)):
            if u in index:
                rows.append(index[u])
                cols.append(index[u])
                vals.append(y)
                if v in index:
                    rows.append(index[u])
                    cols.append(index[v])
                    vals.append(-y)
    size = len(free)
    admittance = coo_matrix((vals, (rows, cols)), shape=(size, size)).tocsc()
    s = np.array([p_w.get(n, 0.0) * complex(1, -tan_phi) for n in free]) / _U_N**2
    d = spsolve(admittance, s)
    drop = dict.fromkeys(slack, 0j) | {n: complex(d[index[n]]) for n in free}
    return drop, [b for b in branches if b[1] in fed], set(p_w)


_MV = "__mv__"


def _add_transformers(graph, stations, bc, p_w, area_type=None):
    """Join every station busbar to the MV node _MV through its transformer's impedance,
    the transformer that create_mv_lv_trafos picks for the station's coincident load in the
    grid's area type (two units where an urban station needs them)."""
    from pandapower import create_empty_network
    from pandapower import load_std_type

    from topr_core.components.transformers import _pick_mvlv_trafo

    net = create_empty_network()
    seg_w = {}
    for name, seg in zip(bc["dave_name"], bc["segment_id"], strict=True):
        seg_w[seg] = seg_w.get(seg, 0.0) + p_w.get(name, 0.0)
    for busbar, seg in zip(stations["dave_name"], stations["segment_id"], strict=True):
        kva = seg_w.get(seg, 0.0) / 1000 / dave_settings["cos_phi_residential"]
        std_type, units = _pick_mvlv_trafo(kva, area_type)
        data = load_std_type(net, std_type, element="trafo")
        z_base = _U_N**2 / (data["sn_mva"] * 1e6)
        r = data["vkr_percent"] / 100 * z_base
        x = ((data["vk_percent"] / 100) ** 2 - (data["vkr_percent"] / 100) ** 2) ** 0.5 * z_base
        graph.add_edge(busbar, _MV, y=units / complex(r, x))


def subgrid_voltage_drops(grid_data):
    """
    Relative voltage drop from the station busbar to every building connection, by name.

    A linearised power flow over the LV cables as built: every cable at its standard type
    (lv_line_std_type where it has none, a service line at the cross-section its building
    needs) and number of parallel cables, cables behind a normally-open switch left out,
    every station busbar held at nominal voltage. Each building draws its peak at the
    coincidence factor of its whole subgrid, the loads of the exported model. With
    Y d = (P - jQ) / U_n^2 the drop of a building is about Re(d): for a radial feeder the
    sum of (P R + Q X) / U_n^2 over the cable sections, P and Q what flows through each.
    Loads draw more current at a lower voltage, so Re(d) / (1 - Re(d)) is returned; on the
    Hertingshausen test area that is within 0.1 percentage points of a full power flow.
    """
    flow = _linear_flow(grid_data)
    if flow is None:
        return {}
    drop, _, loads = flow
    return {n: d.real / (1 - d.real) for n, d in drop.items() if n in loads}


def size_lv_cables(grid_data, rounds=3):
    """
    Lay a cable section in parallel wherever it would carry more than lv_cable_max_loading
    of its rating at peak load, as a DSO lays a second cable or a larger one.

    The currents come from the linearised power flow of subgrid_voltage_drops, in the
    operating state (open points open, closed ties between stations closed), with the loads
    of the exported model. Laying cables in parallel draws current into them where the grid
    is meshed, so the flow is solved again, up to ``rounds`` times. Service lines are sized
    for their building (size_service_lines) and left out.
    """
    limit = dave_settings["lv_cable_max_loading"]
    added = 0
    for _ in range(rounds):
        flow = _linear_flow(grid_data, across_stations=True)
        if flow is None:
            return
        drop, branches, _ = flow
        lines = grid_data.lv_data.lv_lines
        kind = dict(zip(lines["dave_name"], lines["line_type"], strict=True))
        std = dict(zip(lines["dave_name"], lines["std_type"], strict=True))
        if "parallel" not in lines.columns:
            lines["parallel"] = None
        par = dict(zip(lines["dave_name"], lines["parallel"], strict=True))
        need = {}
        for name, fb, tb, y in branches:
            if kind.get(name) == "line_buildings":
                continue
            n = 1 if pd.isna(par.get(name)) else int(par[name])
            std_type = std.get(name) if isinstance(std.get(name), str) else None
            rated_ka = _cable(std_type or dave_settings["lv_line_std_type"])[2]
            # (P - jQ) / U_n flows where y (U_n d) does: sqrt(3) times the line current
            i_ka = abs(y * _U_N * (drop[tb] - drop[fb])) / 3**0.5 / 1000
            # i_ka is what all n cables of the section carry together
            if i_ka > limit * rated_ka * n:
                need[name] = ceil(i_ka / (limit * rated_ka))
        if not need:
            break
        rows = lines["dave_name"].isin(need)
        lines.loc[rows, "parallel"] = lines.loc[rows, "dave_name"].map(need)
        added += len(need)
    if added:
        print(f"[cable_sizing] {added} cable section(s) laid in parallel for their load")


def voltage_relief_stations(grid_data, limit=None):
    """
    A new station for every subgrid in which a building's voltage drop exceeds ``limit``
    (lv_max_voltage_drop), among the buildings that exceed it: beside the street node of that
    subgrid (junction or service node) nearest the load-weighted centre of the worst one and
    those close to it, set off it by lv_substation_shift_m. Clustering connects a relief
    station to its nearest street node, so it is placed next to one in the subgrid's network. Further stations follow on the next round if one is not
    enough; none is placed within 30 m of an existing station.
    """
    limit = dave_settings["lv_max_voltage_drop"] if limit is None else limit
    drops = subgrid_voltage_drops(grid_data)
    nodes = grid_data.lv_data.lv_nodes
    over = {n: d for n, d in drops.items() if d > limit}
    if not over:
        return GeoDataFrame(geometry=[], crs=dave_settings["crs_main"]), drops
    metric = nodes.set_index("dave_name").to_crs(dave_settings["crs_meter"])
    bc = metric[metric["node_type"] == "building_connection"]
    candidates = metric[metric["node_type"].isin(["road_junction", "service_node"])]
    stations = grid_data.components_power.substations.mv_lv.to_crs(dave_settings["crs_meter"])
    points = []
    for seg, names in bc.loc[list(over)].groupby("segment_id").groups.items():
        worst = max(names, key=over.get)
        # the buildings over the limit near the worst one: within half its distance to the
        # centre of all of them, so that two far ends of one subgrid get a station each
        group = bc.loc[list(names)]
        xy = np.array([(p.x, p.y) for p in group.geometry])
        w = group["peak_kw"].fillna(0.0).to_numpy() + 1e-6
        centre = (xy * w[:, None]).sum(axis=0) / w.sum()
        wxy = np.array([bc.geometry[worst].x, bc.geometry[worst].y])
        near = np.linalg.norm(xy - wxy, axis=1) <= max(np.linalg.norm(centre - wxy) / 2, 50.0)
        target = (xy[near] * w[near, None]).sum(axis=0) / w[near].sum()
        pool = candidates[candidates["segment_id"] == seg]
        if pool.empty:
            continue
        at = pool.geometry.distance(Point(target)).idxmin()
        junction = np.array([pool.geometry[at].x, pool.geometry[at].y])
        if stations.distance(Point(junction)).min() < 30:
            continue
        # stood off its junction towards the buildings, as placed stations are
        away = target - junction
        norm = np.linalg.norm(away)
        away = away / norm if norm > 1e-6 else np.array([1.0, 0.0])
        points.append(Point(junction + away * dave_settings["lv_substation_shift_m"]))
    relief = GeoDataFrame(geometry=points, crs=dave_settings["crs_meter"]).to_crs(
        dave_settings["crs_main"]
    )
    return relief, drops
