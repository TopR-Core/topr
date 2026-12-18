# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

from contextlib import nullcontext
from math import cos
from math import pi
from math import sin
from types import SimpleNamespace

import networkx as nx
import pandas as pd
import pytest
from geopandas import GeoDataFrame
from geopandas import GeoSeries
from shapely.geometry import LineString
from shapely.geometry import Point

from topr_core.settings import dave_settings
from topr_core.topology.mv_rings import _cable_rating_kva
from topr_core.topology.mv_rings import build_mv_rings

X0, Y0 = 4200000.0, 3000000.0


def _lonlat(geoms):
    return GeoSeries(geoms, crs="EPSG:3035").to_crs("EPSG:4326")


def _star(n_roads=8, per_road=4, kw=1500):
    """An HV/MV substation H with n_roads streets leaving it, a junction every 250 m and
    an MV/LV station of kw beside each junction."""
    pos = {"H": (X0, Y0)}
    kinds = {"H": "hvmv_substation"}
    edges = []
    for r in range(n_roads):
        a = 2 * pi * r / n_roads
        prev = "H"
        for k in range(1, per_road + 1):
            j, s = f"J{r}_{k}", f"S{r}_{k}"
            pos[j] = (X0 + 250 * k * cos(a), Y0 + 250 * k * sin(a))
            pos[s] = (pos[j][0] + 10 * sin(a), pos[j][1] - 10 * cos(a))
            kinds[j], kinds[s] = "road_junction", "mvlv_substation"
            edges += [(prev, j), (j, s)]
            prev = j
    names = list(pos)
    nodes = GeoDataFrame(
        {"dave_name": names, "node_type": [kinds[n] for n in names]},
        geometry=_lonlat([Point(pos[n]) for n in names]),
    )
    lines = GeoDataFrame(
        {
            "from_bus": [a for a, _ in edges],
            "to_bus": [b for _, b in edges],
            "length_km": [Point(pos[a]).distance(Point(pos[b])) / 1000 for a, b in edges],
        },
        geometry=_lonlat([LineString([pos[a], pos[b]]) for a, b in edges]),
    )
    stations = [n for n in names if kinds[n] == "mvlv_substation"]
    mv_lv = GeoDataFrame(
        {"dave_name": stations, "sim_kw": kw}, geometry=_lonlat([Point(pos[s]) for s in stations])
    )
    return SimpleNamespace(
        mv_data=SimpleNamespace(mv_nodes=nodes, mv_lines=lines),
        components_power=SimpleNamespace(
            substations=SimpleNamespace(
                mv_lv=mv_lv, mv_customer=GeoDataFrame([]), hv_mv=GeoDataFrame([])
            )
        ),
    )


def _check_rings(grid_data, n_stations, kw):
    lines = grid_data.mv_data.mv_lines
    switches = grid_data.mv_data.mv_switches
    nodes = grid_data.mv_data.mv_nodes.set_index("dave_name")
    limit = dave_settings["mv_ring_max_load_fraction"] * _cable_rating_kva()
    seen = []
    for ring, cables in lines.groupby("ring_id"):
        graph = nx.MultiGraph(list(zip(cables.from_bus, cables.to_bus, strict=True)))
        stations = [n for n in graph if n != "H"]
        seen += stations
        # a closed loop through the substation and every station once
        assert nx.is_connected(graph)
        assert all(d == 2 for _, d in graph.degree)
        assert len(stations) <= dave_settings["mv_ring_max_stations"]
        assert len(stations) * kw / dave_settings["cos_phi_residential"] <= limit
        # one open point, in a station of the ring, on one of its cables
        sw = switches[switches.ring_id == ring]
        assert len(sw) == 1
        assert sw.bus.iloc[0] in stations
        assert sw.line.iloc[0] in set(cables.dave_name)
        # every cable runs away from the substation towards the open point
        directed = nx.DiGraph(list(zip(cables.from_bus, cables.to_bus, strict=True)))
        assert directed.in_degree("H") == 0
        assert (nodes.loc[stations, "ring_id"] == ring).all()
    assert sorted(seen) == sorted(nodes.index[nodes.node_type == "mvlv_substation"])
    assert len(seen) == n_stations


def test_stations_are_grouped_into_open_rings_within_the_limits():
    # 32 stations of 1.5 MW: about 50 MVA, more than five rings' worth
    grid_data = _star()
    build_mv_rings(grid_data)
    _check_rings(grid_data, 32, 1500)
    lines = grid_data.mv_data.mv_lines
    assert lines.ring_id.nunique() >= 6
    # cables follow the roads: a ring's length is that of its road course
    assert (lines.geometry.notna()).all()
    assert lines.length_km.min() > 0
    # no road was bridged (mv_backbone), so the export has no column for it
    assert "road_bridge" not in lines


def test_the_station_limit_applies_with_little_load(monkeypatch):
    monkeypatch.setitem(dave_settings, "mv_ring_max_stations", 5)
    grid_data = _star(kw=100)
    build_mv_rings(grid_data)
    _check_rings(grid_data, 32, 100)
    assert grid_data.mv_data.mv_lines.ring_id.nunique() == pytest.approx(32 / 5, abs=1)


def _two_road_islands(monkeypatch):
    """The HV/MV substation H beside one street, the only MV/LV station S beside another
    that no road joins to the first, run through create_mv_topology."""
    import topr_core.topology.medium_voltage as medium_voltage

    pos = {"J0": (X0, Y0), "J1": (X0 + 300, Y0), "J2": (X0, Y0 + 2000), "J3": (X0 + 300, Y0 + 2000)}
    roads = GeoDataFrame(
        {"from_bus": ["J0", "J2"], "to_bus": ["J1", "J3"]},
        geometry=_lonlat([LineString([pos["J0"], pos["J1"]]), LineString([pos["J2"], pos["J3"]])]),
    )
    junctions = GeoDataFrame(
        {"dave_name": list(pos), "node_type": "road_junction"},
        geometry=_lonlat([Point(p) for p in pos.values()]),
    )
    hv_mv = GeoDataFrame(
        {"dave_name": ["H"]}, geometry=_lonlat([Point(X0 + 150, Y0 - 20)]), crs="EPSG:4326"
    )
    mv_lv = GeoDataFrame(
        {"dave_name": ["S"], "sim_kw": [400.0]},
        geometry=_lonlat([Point(X0 + 150, Y0 + 2020)]),
    )
    grid_data = SimpleNamespace(
        mv_data=SimpleNamespace(mv_nodes=GeoDataFrame([]), mv_lines=GeoDataFrame([])),
        components_power=SimpleNamespace(
            substations=SimpleNamespace(mv_lv=mv_lv, mv_customer=GeoDataFrame([]), hv_mv=hv_mv)
        ),
    )
    monkeypatch.setattr(medium_voltage, "create_hv_mv_substations", lambda gd: hv_mv)
    monkeypatch.setattr(medium_voltage, "create_mv_lv_substations", lambda gd: None)
    monkeypatch.setattr(medium_voltage, "read_mv_customer_stations", lambda gd: None)
    monkeypatch.setattr(medium_voltage, "mv_customer_nodes", lambda gd: GeoDataFrame([]))
    monkeypatch.setattr(
        medium_voltage, "create_mv_backbone", lambda gd: (junctions.copy(), roads.copy())
    )
    return grid_data, medium_voltage.create_mv_topology


@pytest.mark.parametrize("structure", ["open_rings", "shortest_path_tree"])
def test_a_station_without_a_road_to_a_substation_stays_as_an_isolated_node(monkeypatch, structure):
    monkeypatch.setitem(dave_settings, "mv_feeder_structure", structure)
    grid_data, create_mv_topology = _two_road_islands(monkeypatch)
    expect = pytest.warns(UserWarning, match="no road path")
    with expect if structure == "open_rings" else nullcontext():
        create_mv_topology(grid_data)
    nodes = grid_data.mv_data.mv_nodes
    assert "S" in set(nodes["dave_name"])
    if structure == "open_rings":
        # no ring: empty tables that still have their columns, and no substation feeding nothing
        assert grid_data.mv_data.mv_lines.empty
        assert {"from_bus", "to_bus", "ring_id", "parallel"} <= set(grid_data.mv_data.mv_lines)
        assert grid_data.mv_data.mv_switches.empty
        assert {"bus", "line", "closed"} <= set(grid_data.mv_data.mv_switches)
        assert "H" not in set(nodes["dave_name"])


def test_a_station_above_the_ring_limit_gets_parallel_cables():
    # one 20 MW customer among ordinary stations: a ring of its own, not one overloaded cable
    grid_data = _star(n_roads=4, per_road=2, kw=400)
    big = "S0_2"
    grid_data.components_power.substations.mv_lv.loc[
        grid_data.components_power.substations.mv_lv.dave_name == big, "sim_kw"
    ] = 20000.0
    with pytest.warns(UserWarning, match="parallel cables"):
        build_mv_rings(grid_data)
    lines = grid_data.mv_data.mv_lines
    limit = dave_settings["mv_ring_max_load_fraction"] * _cable_rating_kva()
    load = 20000.0 / dave_settings["cos_phi_residential"]
    ring = grid_data.mv_data.mv_nodes.set_index("dave_name").at[big, "ring_id"]
    own = lines[lines.ring_id == ring]
    assert set(own.from_bus) | set(own.to_bus) == {"H", big}
    # every cable of the ring within the planning limit, in normal operation and n-1
    assert (own.parallel * limit >= load).all()
    assert (lines.loc[lines.ring_id != ring, "parallel"] == 1).all()


def test_stations_meshed_on_lv_stay_on_one_side_of_one_ring():
    # pair the k-th stations of neighbouring roads into LV islands, as meshed operation does
    grid_data = _star()
    mv_lv = grid_data.components_power.substations.mv_lv
    road = mv_lv.dave_name.str.extract(r"S(\d+)_(\d+)").astype(int)
    mv_lv["lv_island"] = (road[0] // 2) * 10 + road[1]
    build_mv_rings(grid_data)
    _check_rings(grid_data, 32, 1500)
    lines = grid_data.mv_data.mv_lines
    open_lines = set(grid_data.mv_data.mv_switches.line)
    side = {}
    for ring, cables in lines.groupby("ring_id"):
        live = cables[~cables.dave_name.isin(open_lines)]
        graph = nx.DiGraph(list(zip(live.from_bus, live.to_bus, strict=True)))
        for half, first in enumerate(graph.successors("H")):
            for s in nx.descendants(graph, first) | {first}:
                side[s] = (ring, half)
    for _, island in mv_lv.groupby("lv_island"):
        assert len({side[s] for s in island.dave_name}) == 1


def _islands_of(grid_data):
    mv_lv = grid_data.components_power.substations.mv_lv
    return dict(zip(mv_lv.dave_name, mv_lv.lv_island, strict=True))


def test_an_island_above_the_ring_limit_is_split_up_again():
    # two neighbouring 8 MW stations: each fits a ring (8.4 MVA), the two together do not
    grid_data = _star(n_roads=4, per_road=2, kw=400)
    mv_lv = grid_data.components_power.substations.mv_lv
    big = mv_lv.dave_name.isin(["S0_1", "S0_2"])
    mv_lv.loc[big, "sim_kw"] = 8000.0
    mv_lv["lv_island"] = range(len(mv_lv))
    mv_lv.loc[big, "lv_island"] = 0
    with pytest.warns(UserWarning, match="above the ring limit"):
        build_mv_rings(grid_data)
    island = _islands_of(grid_data)
    assert island["S0_1"] != island["S0_2"]
    assert len(set(island.values())) == len(island)
    _check_rings(grid_data, 8, 0)
    limit = dave_settings["mv_ring_max_load_fraction"] * _cable_rating_kva()
    ring = grid_data.mv_data.mv_nodes.set_index("dave_name")["ring_id"]
    load = mv_lv.set_index("dave_name")["sim_kw"] / dave_settings["cos_phi_residential"]
    assert (load.groupby(ring[load.index]).sum() <= limit).all()


def test_an_island_with_more_stations_than_a_ring_is_split_up_again(monkeypatch):
    monkeypatch.setitem(dave_settings, "mv_ring_max_stations", 2)
    grid_data = _star(n_roads=4, per_road=3, kw=100)
    mv_lv = grid_data.components_power.substations.mv_lv
    mv_lv["lv_island"] = range(len(mv_lv))
    mv_lv.loc[mv_lv.dave_name.isin(["S0_1", "S0_2", "S0_3"]), "lv_island"] = 0
    with pytest.warns(UserWarning, match="more than mv_ring_max_stations"):
        build_mv_rings(grid_data)
    assert len(set(_islands_of(grid_data).values())) == len(mv_lv)
    _check_rings(grid_data, 12, 100)


def test_an_island_across_two_unconnected_road_networks_is_split_up_again():
    # two separate star networks, each with its own substation; one station of each meshed
    a, b = _star(n_roads=2, per_road=1, kw=400), _star(n_roads=2, per_road=1, kw=400)
    for frame in ("mv_nodes", "mv_lines"):
        other = getattr(b.mv_data, frame)
        for col in ("dave_name", "from_bus", "to_bus"):
            if col in other:
                other[col] = "B" + other[col]
        other["geometry"] = other.geometry.translate(0.1, 0.0)
        setattr(a.mv_data, frame, GeoDataFrame(pd.concat([getattr(a.mv_data, frame), other])))
    mv_lv_b = b.components_power.substations.mv_lv
    mv_lv_b["dave_name"] = "B" + mv_lv_b["dave_name"]
    mv_lv = GeoDataFrame(pd.concat([a.components_power.substations.mv_lv, mv_lv_b]))
    mv_lv["lv_island"] = [0, 1, 0, 2]
    a.components_power.substations.mv_lv = mv_lv.reset_index(drop=True)
    with pytest.warns(UserWarning, match="no HV/MV substation reaches all"):
        build_mv_rings(a)
    nodes = a.mv_data.mv_nodes.set_index("dave_name")
    assert nodes.at["S0_1", "related_hvmv_substation"] == "H"
    assert nodes.at["BS0_1", "related_hvmv_substation"] == "BH"
    assert len(set(_islands_of(a).values())) == 4
