# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from geopandas import GeoDataFrame
from geopandas import read_file
from pandapower.topology import create_nxgraph
from shapely.geometry import Point

from topr_core import create_grid
from topr_core.analysis.aggregation import coincidence_factor
from topr_core.analysis.aggregation import coincidence_units
from topr_core.analysis.aggregation import coincident_load_kw
from topr_core.analysis.aggregation import group_coincidence
from topr_core.analysis.aggregation import load_category
from topr_core.analysis.aggregation import load_vectors


def test_coincidence_counts_households():
    nodes = GeoDataFrame(
        {"n_households": [1, 20, 0, None]},
        geometry=[Point(0, 0)] * 4,
    )
    # households for residential buildings, one unit for a connection without households
    assert coincidence_units(nodes).tolist() == [1, 20, 1, 1]
    # a 20-household block is diversified against 20 households, not g(1) = 1
    assert coincidence_factor(20) < 0.25


def test_non_residential_peaks_follow_floor_area_and_use():
    import pandas as pd

    from topr_core.analysis.aggregation import nonresidential_peak_kw
    from topr_core.settings import dave_settings

    footprint = pd.Series([1000.0] * 8)
    levels = pd.Series([None, "2", None, None, "x", "inf", float("inf"), "-inf"], dtype=object)
    tag = pd.Series(["school", "school", "warehouse", "commercial", "chapel"] + ["school"] * 3)
    peak = nonresidential_peak_kw(footprint, levels, tag)
    # a school of three floors (the default) at 20 W/m2, of two where OSM says so; a
    # malformed or infinite count falls back to the default; all scaled by the calibrated factor
    factor = dave_settings["nonresidential_peak_factor"]
    expected = [60.0, 40.0, 11.0, 80.0, 80.0, 60.0, 60.0, 60.0]
    assert peak.tolist() == pytest.approx([kw * factor for kw in expected])


def test_each_load_category_is_diversified_on_its_own():
    # a school among 200 households: the households' load tends to g_inf = 0.07 of their
    # installed peak, the school keeps its own; one factor for all would dilute it to 0.1
    nodes = GeoDataFrame(
        {
            "building": ["house"] * 200 + ["school", "retail", "retail"],
            "n_households": [1] * 200 + [0, 0, 0],
            "peak_kw": [30.0] * 200 + [150.0, 80.0, 80.0],
            "segment_id": 0,
        },
        geometry=[Point(0, 0)] * 203,
    )
    assert load_category(nodes).value_counts().to_dict() == {
        "residential": 200,
        "commercial": 2,
        "public": 1,
    }
    g = group_coincidence(nodes, nodes.segment_id)
    assert g.iloc[0] == pytest.approx(coincidence_factor(200))
    assert g.iloc[200] == 1.0
    assert g.iloc[201] == pytest.approx(coincidence_factor(2, "commercial"))
    total = coincident_load_kw(load_vectors(nodes).sum(axis=0))
    assert total == pytest.approx((nodes.peak_kw * g).sum())
    assert total > 200 * 30 * coincidence_factor(200) + 150


def test_buildings_without_load_leave_the_diversity_of_the_others_alone():
    # a shop among 100 residential buildings whose census cells hold no households: they
    # carry no load, so the shop keeps its full peak instead of being diversified against them
    nodes = GeoDataFrame(
        {
            "building": ["retail"] + ["house"] * 100,
            "n_households": [0] * 101,
            "peak_kw": [150.0] + [0.0] * 100,
            "segment_id": 0,
        },
        geometry=[Point(0, 0)] * 101,
    )
    assert coincident_load_kw(load_vectors(nodes).sum(axis=0)) == pytest.approx(150.0)
    g = group_coincidence(nodes, nodes.segment_id)
    assert (nodes.peak_kw * g).sum() == pytest.approx(150.0)


def _hertingshausen():
    return (
        read_file(
            Path(__file__).resolve().parents[2] / "examples" / "example_geodata.gpkg",
            layer="hertingshausen",
        )
        .iloc[0]
        .geometry
    )


# both grids are built once per module and shared by its tests, which must not change them
@pytest.fixture(scope="module")
def hertingshausen_export(offline_osm_module):
    return create_grid(
        own_area=_hertingshausen(),
        power_levels=["lv"],
        transformers=True,
        loads=True,
        convert_power=["pandapower"],
        save_data=False,
        area_type="semi-urban",
    )


def test_lv_export_feeds_every_load_through_its_station(hertingshausen_export):
    grid_data, net = hertingshausen_export
    stations = set(grid_data.components_power.substations.mv_lv.dave_name)
    # the transformer's LV side is the station busbar, from which every feeder leaves
    assert set(grid_data.components_power.transformers.mv_lv.bus_lv) <= stations
    # without an MV grid, every transformer and every customer station has a slack of its own
    customers = grid_data.components_power.substations.mv_customer
    assert len(net.ext_grid) == len(net.trafo) + len(customers)
    graph = create_nxgraph(net, respect_switches=True)
    fed = set().union(*(c for c in nx.connected_components(graph) if c & set(net.ext_grid.bus)))
    assert set(net.load.bus) <= fed


def test_lv_loads_add_up_to_the_coincident_station_load(hertingshausen_export):
    # one load per building at the coincidence factor of its category over its subgrid, so a
    # station's loads sum to the coincident load its transformer was sized for
    grid_data, _ = hertingshausen_export
    loads = grid_data.components_power.loads
    nodes = grid_data.lv_data.lv_nodes.set_index("dave_name")
    loads = loads.assign(segment_id=loads.bus.map(nodes.segment_id))
    stations = grid_data.components_power.substations.mv_lv
    for seg_id, group in loads.groupby("segment_id"):
        assert group.p_mw.sum() * 1000 == pytest.approx(
            stations.loc[int(seg_id), "sim_kw"], rel=1e-3
        )
        assert (group.groupby("landuse").coincidence_factor.nunique() == 1).all()


@pytest.fixture(scope="module")
def hertingshausen_combined_export(offline_osm_module, tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("combined")
    area = (
        read_file(
            Path(__file__).resolve().parents[2] / "examples" / "example_geodata.gpkg",
            layer="hertingshausen",
        )
        .iloc[0]
        .geometry
    )
    # one HV/MV substation at the area's centre, so the MV step needs no OEP request
    hvmv = tmp_path / "hvmv.geojson"
    GeoDataFrame({"id": [1]}, geometry=[area.centroid], crs="EPSG:4326").to_file(hvmv)
    return create_grid(
        own_area=area,
        power_levels=["lv", "mv"],
        transformers=True,
        loads=True,
        convert_power=["pandapower"],
        save_data=False,
        area_type="semi-urban",
        hvmv_substation_file=hvmv,
    )


def test_combined_export_keeps_the_transformer_boundary(hertingshausen_combined_export):
    # in a combined run the station's MV node and its LV busbar share the station's name
    # in TopR; the export used to put both transformer terminals on the 20 kV node
    grid_data, net = hertingshausen_combined_export
    assert len(net.trafo) > 0
    assert (net.trafo.hv_bus != net.trafo.lv_bus).all()
    assert (net.bus.loc[net.trafo.hv_bus, "vn_kv"].to_numpy() == 20).all()
    assert (net.bus.loc[net.trafo.lv_bus, "vn_kv"].to_numpy() == 0.4).all()
    # every load is supplied, and an LV load only through a transformer: without them no
    # LV load bus may still be connected to an external grid
    ext = set(net.ext_grid.bus)
    with_trafos = create_nxgraph(net, respect_switches=True)
    fed = set().union(*(c for c in nx.connected_components(with_trafos) if c & ext))
    assert set(net.load.bus) <= fed
    without_trafos = create_nxgraph(net, respect_switches=True, include_trafos=False)
    bypass = set().union(*(c for c in nx.connected_components(without_trafos) if c & ext))
    lv_loads = set(net.load.bus[net.bus.loc[net.load.bus, "vn_kv"].to_numpy() == 0.4])
    assert not lv_loads & bypass
    # the customer stations' loads sit on their own 20 kV nodes, supplied by the MV grid
    customers = grid_data.components_power.substations.mv_customer
    mv_loads = net.load[net.bus.loc[net.load.bus, "vn_kv"].to_numpy() == 20]
    assert len(customers) > 0
    assert sorted(net.bus.loc[mv_loads.bus, "name"]) == sorted(customers.dave_name)
    assert set(mv_loads.bus) <= bypass


def test_a_separate_mv_run_carries_the_customer_loads(offline_osm, tmp_path):
    # as examples/badhonnef_example.py does: an LV run, then an MV run that reads its
    # stations and customer stations from the LV run's files
    from math import acos
    from math import tan

    from topr_core.settings import dave_settings

    area = _hertingshausen()
    hvmv = tmp_path / "hvmv.geojson"
    GeoDataFrame({"id": [1]}, geometry=[area.centroid], crs="EPSG:4326").to_file(hvmv)
    create_grid(
        own_area=area,
        power_levels=["lv"],
        transformers=True,
        loads=False,
        output_format="geojson",
        output_folder=tmp_path,
        filename="lv",
        area_type="semi-urban",
    )
    customers = read_file(tmp_path / "lv" / "substations_mv_customer.geojson")
    _grid_data, net = create_grid(
        own_area=area,
        power_levels=["mv"],
        transformers=False,
        loads=True,
        convert_power=["pandapower"],
        save_data=False,
        hvmv_substation_file=hvmv,
        mvlv_substation_file=tmp_path / "lv" / "substations_mv_lv.geojson",
        mv_customer_file=tmp_path / "lv" / "substations_mv_customer.geojson",
    )
    assert len(customers) > 0
    # one load per customer station, on its own 20 kV bus, at its building's own peak
    load_bus = net.bus.loc[net.load.bus, "name"].to_numpy()
    loads = net.load.assign(station=load_bus).set_index("station")
    assert sorted(loads.index) == sorted(customers.dave_name)
    assert (net.bus.loc[net.load.bus, "vn_kv"] == 20).all()
    expected = customers.set_index("dave_name").sim_kw / 1000
    assert loads.p_mw.sort_index().to_numpy() == pytest.approx(expected.sort_index().to_numpy())
    tan_phi = tan(acos(dave_settings["cos_phi_residential"]))
    assert (loads.q_mvar / loads.p_mw).to_numpy() == pytest.approx(tan_phi)


def test_the_grid_carries_its_full_peak_load(hertingshausen_combined_export):
    # with the largest customers on MV, the load flow converges at the full peak the grid was
    # designed for, and no cable or MV line is overloaded. It used to fail at a fifth of it:
    # two stores of 2.5 and 3 MW hung on LV, and MV lines of a few millimetres. 33 buildings
    # of one long feeder were below 0.9 pu
    import copy

    from pandapower import runpp

    from topr_core.settings import dave_settings

    net = copy.deepcopy(hertingshausen_combined_export[1])
    runpp(net, max_iteration=30)
    assert net.res_line.loading_percent.max() < 100
    assert net.res_bus.vm_pu[net.bus.vn_kv == 20].min() > 0.97
    # no building loses more than lv_max_voltage_drop between its station's busbar and
    # itself: service lines are sized for their building, and a subgrid that would exceed
    # the limit gets a relief station
    vm = net.res_bus.vm_pu
    graph = create_nxgraph(net, respect_switches=True, include_trafos=False)
    for busbar in net.trafo.lv_bus:
        subgrid = list(nx.node_connected_component(graph, busbar))
        assert vm[busbar] - vm[subgrid].min() <= dave_settings["lv_max_voltage_drop"]


def test_every_mv_ring_survives_the_loss_of_either_end(hertingshausen_combined_export):
    # each ring is operated open at one station; with that switch closed, either of the two
    # cables leaving the HV/MV substation can fail and the other supplies the whole ring
    import copy

    from pandapower import runpp

    grid_data, net = hertingshausen_combined_export
    rings = grid_data.mv_data.mv_lines.groupby("ring_id")
    switches = grid_data.mv_data.mv_switches
    # with up to mv_ring_max_stations (20) stations per ring, the test area fits in one
    assert len(switches) == rings.ngroups >= 1
    assert not switches.closed.any()
    line_idx = {name: i for i, name in net.line.name.items()}
    for ring, cables in rings:
        cables = cables.sort_values("ring_section")
        for end in (cables.dave_name.iloc[0], cables.dave_name.iloc[-1]):
            n = copy.deepcopy(net)
            ring_switch = switches.loc[switches.ring_id == ring, "dave_name"].iloc[0]
            n.switch.loc[n.switch.name == ring_switch, "closed"] = True
            n.line.loc[line_idx[end], "in_service"] = False
            runpp(n, max_iteration=30)
            mv = n.line.index[n.bus.vn_kv[n.line.from_bus].to_numpy() == 20]
            assert n.res_line.loading_percent[mv].max() < 100, (ring, end)
            assert n.res_bus.vm_pu[n.bus.vn_kv == 20].min() > 0.9


@pytest.fixture(scope="module")
def hertingshausen_heavy_export(offline_osm_module):
    # the loads TopR planned for before its calibration (30 kW per household, the per-use
    # densities unscaled): heavy enough that feeders need parallel cables
    from topr_core.settings import dave_settings

    heavy = {"peak_load_household_kw": 30, "nonresidential_peak_factor": 1.0}
    saved = {key: dave_settings[key] for key in heavy}
    dave_settings.update(heavy)
    try:
        return create_grid(
            own_area=_hertingshausen(),
            power_levels=["lv"],
            transformers=True,
            loads=True,
            convert_power=["pandapower"],
            save_data=False,
            area_type="semi-urban",
        )
    finally:
        dave_settings.update(saved)


def test_heavy_feeders_are_laid_in_parallel_on_their_own_course(hertingshausen_heavy_export):
    # an overloaded section gets n identical cables joined at both ends (parallel = n), not a
    # second cable along the other side of the street
    grid_data, net = hertingshausen_heavy_export
    lines = grid_data.lv_data.lv_lines
    assert "parallel_cable" not in lines.columns
    assert not lines.dave_name.str.contains("_par").any()
    cables = lines[lines.line_type != "line_buildings"]
    assert (cables.parallel.fillna(1) > 1).any()
    assert (net.line.parallel > 1).any()


def test_second_transformer_only_above_the_planning_ceiling():
    from topr_core.components.transformers import _pick_mvlv_trafo
    from topr_core.components.transformers import mvlv_trafo_ceiling_kva

    # placement still plans semi-urban stations for one unit ...
    from topr_core.settings import dave_settings

    tau = dave_settings["lv_subgrid_max_utilisation"]
    assert mvlv_trafo_ceiling_kva("semi-urban") == pytest.approx(tau * 630)
    assert _pick_mvlv_trafo(400, "semi-urban") == ("0.63 MVA 20/0.4 kV", 1)
    # ... a subgrid that ends up above it keeps one unit while that is not overloaded ...
    assert _pick_mvlv_trafo(500, "semi-urban") == ("0.63 MVA 20/0.4 kV", 1)
    # ... and gets a second unit only near its rating
    assert _pick_mvlv_trafo(595, "semi-urban") == ("0.63 MVA 20/0.4 kV", 1)
    assert _pick_mvlv_trafo(605, "semi-urban") == ("0.63 MVA 20/0.4 kV", 2)
    assert _pick_mvlv_trafo(700, "semi-urban") == ("0.63 MVA 20/0.4 kV", 2)
    assert _pick_mvlv_trafo(700, "rural") == ("0.63 MVA 20/0.4 kV", 1)


def test_stations_get_several_outgoing_cables(hertingshausen_export):
    # large feeders are split at a fork onto a cable of their own, and large customers get
    # one; both run from the station busbar to their tap along the existing cables
    grid_data, _ = hertingshausen_export
    lines = grid_data.lv_data.lv_lines
    stations = set(grid_data.components_power.substations.mv_lv.dave_name)
    cables = lines[lines.line_type == "substation_connection"]
    kind = cables.feeder_cable.fillna("street")
    assert {"street", "split", "dedicated"} <= set(kind)
    assert set(cables.from_bus) <= stations
    # relief stations serve the few buildings beyond the voltage limit, often on one cable
    st = grid_data.components_power.substations.mv_lv
    planned = set(st.dave_name[st.get("placed_for").ne("voltage")])
    assert cables[cables.from_bus.isin(planned)].groupby("from_bus").size().median() >= 3
    # one busbar cable per feeder
    assert not cables.feeder_id.duplicated().any()
    # a dedicated cable ends at its customer's service line and nothing else
    for tap in cables.loc[kind == "dedicated", "to_bus"]:
        at_tap = lines[(lines.from_bus == tap) | (lines.to_bus == tap)]
        assert sorted(at_tap.line_type) == ["line_buildings", "substation_connection"]


def test_no_station_gets_more_cables_than_busbar_bays(offline_osm, monkeypatch):
    # split and dedicated cables take a bay of their own only while one is free
    from topr_core.settings import dave_settings

    monkeypatch.setitem(dave_settings, "lv_max_feeders_per_station", 3)
    grid_data, _ = create_grid(
        own_area=_hertingshausen(),
        power_levels=["lv"],
        transformers=True,
        loads=True,
        convert_power=["pandapower"],
        save_data=False,
        area_type="semi-urban",
    )
    lines = grid_data.lv_data.lv_lines
    cables = lines[lines.line_type == "substation_connection"]
    added = cables.feeder_cable.notna()
    street = cables[~added].groupby("from_bus").size()
    per_station = cables.groupby("from_bus").size()
    assert (per_station <= street.reindex(per_station.index, fill_value=0).clip(lower=3)).all()


def test_rings_stay_within_one_station(hertingshausen_export):
    # rings are closed only between cables of the same station, so in the operating state
    # every station still has an island of its own
    grid_data, net = hertingshausen_export
    assert grid_data.lv_data.lv_lines.ring_closure.fillna(False).astype(bool).any()
    stations = grid_data.components_power.substations.mv_lv.dave_name
    busbars = set(net.bus.index[net.bus.name.isin({f"{s}_lv" for s in stations})])
    assert len(busbars) == len(stations)
    graph = create_nxgraph(net, respect_switches=True, include_trafos=False)
    assert all(len(c & busbars) <= 1 for c in nx.connected_components(graph))


def test_open_points_sit_in_junction_distributors(hertingshausen_export):
    import pandas as pd

    grid_data, _ = hertingshausen_export
    nodes, lines = grid_data.lv_data.lv_nodes, grid_data.lv_data.lv_lines
    switches = grid_data.lv_data.lv_switches
    junctions = set(nodes.loc[nodes.cable_dist_type == "open_point", "dave_name"])
    assert junctions & set(switches.loc[~switches.closed.astype(bool), "bus"])
    # a distributor where at least three cables meet, not a box on a single cable
    cables = pd.concat([lines.from_bus, lines.to_bus]).value_counts()
    assert all(cables[n] >= 3 for n in junctions)


def test_radial_ties_are_open_points_in_cabinets(hertingshausen_export):
    # in radial operation every tie cable is laid open, to a neighbouring station or as an
    # opened ring, with its switch in a cabinet; test_rings_stay_within_one_station checks
    # that no tie joins two stations
    grid_data, _ = hertingshausen_export
    nodes, lines = grid_data.lv_data.lv_nodes, grid_data.lv_data.lv_lines
    switches = grid_data.lv_data.lv_switches
    ties = set(lines.loc[lines.tie_cable.fillna(False).astype(bool), "dave_name"])
    assert ties
    open_sw = switches[~switches.closed.astype(bool) & switches.line.isin(ties)]
    assert set(open_sw.line) == ties
    cabinets = set(nodes.loc[nodes.node_type == "cable_distributor", "dave_name"])
    assert set(open_sw.bus) <= cabinets
    # and so they reach pandapower: an open line switch on every tie, at one of its ends
    net = hertingshausen_export[1]
    line_of = dict(zip(net.line.name, net.line.index, strict=True))
    sw = net.switch[(net.switch.et == "l") & ~net.switch.closed]
    for tie in ties:
        on = sw[sw.element == line_of[tie]]
        assert len(on) >= 1
        ends = set(net.line.loc[line_of[tie], ["from_bus", "to_bus"]])
        assert set(on.bus) <= ends


def test_no_two_cables_are_drawn_on_top_of_each_other(hertingshausen_export):
    from tests.topology.test_shared_trenches import overlapping_pairs

    grid_data, _ = hertingshausen_export
    assert overlapping_pairs(grid_data.lv_data.lv_lines) == []


def test_cables_end_on_their_busbars(hertingshausen_export):
    grid_data, _ = hertingshausen_export
    lines = grid_data.lv_data.lv_lines
    busbars = grid_data.lv_data.lv_busbars.set_index("bus").geometry.to_crs("EPSG:3035")
    metric = lines.geometry.to_crs("EPSG:3035")
    stations = set(grid_data.components_power.substations.mv_lv.dave_name)
    assert stations <= set(busbars.index)
    terminals = {}
    for geom, fb, tb in zip(metric, lines.from_bus, lines.to_bus, strict=True):
        for end, bus in ((0, fb), (-1, tb)):
            if bus in busbars.index:
                p = Point(geom.coords[end])
                assert busbars[bus].distance(p) < 1e-3
                terminals.setdefault(bus, []).append(busbars[bus].project(p))
    # side by side: no two cables share a terminal
    assert all(min(np.diff(sorted(t)), default=1) > 0.3 for t in terminals.values())


@pytest.fixture(scope="module")
def hertingshausen_meshed_export(offline_osm_module, tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("meshed")
    area = _hertingshausen()
    hvmv = tmp_path / "hvmv.geojson"
    GeoDataFrame({"id": [1]}, geometry=[area.centroid], crs="EPSG:4326").to_file(hvmv)
    return create_grid(
        own_area=area,
        power_levels=["lv", "mv"],
        transformers=True,
        loads=True,
        convert_power=["pandapower"],
        save_data=False,
        area_type="semi-urban",
        hvmv_substation_file=hvmv,
        lv_operation="meshed",
    )


def test_meshed_operation_joins_neighbouring_stations(hertingshausen_meshed_export):
    import copy

    from pandapower import runpp

    from topr_core.settings import dave_settings

    grid_data, net = hertingshausen_meshed_export
    lines, switches = grid_data.lv_data.lv_lines, grid_data.lv_data.lv_switches
    assert lines.tie_cable.fillna(False).astype(bool).any()
    assert switches.mesh_tie.fillna(False).astype(bool).any()
    assert (grid_data.lv_data.lv_nodes.node_type == "cable_switch").any()
    # in the operating state, islands fed by two or more transformers
    graph = create_nxgraph(net, respect_switches=True, include_trafos=False)
    busbar_bus = dict(zip(net.trafo.lv_bus, net.trafo.name, strict=True))
    shared = [c for c in nx.connected_components(graph) if len(c & set(busbar_bus)) > 1]
    stations = grid_data.components_power.substations.mv_lv
    assert len(shared) >= 3
    assert stations.lv_island.value_counts().gt(1).sum() == len(shared)
    # each of them on one side of the open point of one MV ring
    mv = grid_data.mv_data.mv_lines
    live = mv[~mv.dave_name.isin(set(grid_data.mv_data.mv_switches.line))]
    side = {}
    for ring, cables in live.groupby("ring_id"):
        ring_graph = nx.DiGraph(list(zip(cables.from_bus, cables.to_bus, strict=True)))
        root = next(n for n in ring_graph if ring_graph.in_degree(n) == 0)
        for half, first in enumerate(ring_graph.successors(root)):
            for s in nx.descendants(ring_graph, first) | {first}:
                side[s] = (ring, half)
    for _, island in stations.groupby("lv_island"):
        assert len({side.get(s) for s in island.dave_name}) == 1
    # and the grid still carries its full peak within its ratings and the voltage limit
    net = copy.deepcopy(net)
    runpp(net, max_iteration=30)
    assert net.res_line.loading_percent.max() < 100
    assert net.res_trafo.loading_percent.max() < 100
    # an island is fed from several busbars at slightly different voltages, and its lowest
    # voltage is measured here from each of them
    vm = net.res_bus.vm_pu
    for busbar in net.trafo.lv_bus:
        island = list(nx.node_connected_component(graph, busbar))
        assert vm[busbar] - vm[island].min() <= dave_settings["lv_max_voltage_drop"] + 0.01


def test_the_combined_export_is_complete(hertingshausen_combined_export, tmp_path):
    # the files a downstream reader builds the grid from: every line ends on a station, knot
    # or connection, also behind relief stations added in a later design round; with the open
    # switches applied, every MV/LV station feeds an LV island of its own
    from geopandas import read_file

    from topr_core.io.combine_outputs import combine_grid_outputs

    grid_data, _ = hertingshausen_combined_export
    combine_grid_outputs(grid_data, tmp_path)
    stations, knots, gcs, lines, switches, trafos = (
        read_file(tmp_path / f"{name}.geojson")
        for name in ("stations", "knots", "grid_connections", "lines", "switches", "transformers")
    )
    # every node and line has a name of its own (two parallel copies of one junction had one)
    assert knots.dave_name.is_unique
    assert lines.dave_name.is_unique
    known = set(stations.dave_name) | set(knots.dave_name) | set(gcs.dave_name)
    assert set(lines.from_bus) | set(lines.to_bus) <= known
    assert (grid_data.components_power.substations.mv_lv.placed_for == "voltage").any()
    assert {"std_type", "parallel"} <= set(lines.columns)
    # the grid's own switches sit at an end of their line; those in a station are its bays'
    assert set(switches.switch_level) == {"hv", "mv", "lv"}
    grid = switches[switches.station.isna()]
    assert set(grid.switch_level) <= {"mv", "lv"}
    assert set(grid.line) <= set(lines.dave_name)
    ends = dict(zip(lines.dave_name, zip(lines.from_bus, lines.to_bus, strict=True), strict=True))
    assert all(bus in ends[line] for bus, line in zip(grid.bus, grid.line, strict=True))
    mv_lv = set(stations.dave_name[stations.station_type == "mv_lv"])
    assert set(trafos.subst_dave_name[trafos.voltage_level == 6]) == mv_lv
    # an open switch cuts its line from its node, an open bay switch from its station
    lv = lines[lines.line_type == "lv"]
    bays = switches[switches.station.notna() & (switches.switch_type != "ground_disconnector")]
    cut = {
        (line, bus) for line, bus, closed in grid[["line", "bus", "closed"]].values if not closed
    } | {
        (line, st) for line, st, closed in bays[["line", "station", "closed"]].values if not closed
    }
    graph = nx.Graph()
    for name, fb, tb in zip(lv.dave_name, lv.from_bus, lv.to_bus, strict=True):
        graph.add_edge(
            f"open:{name}" if (name, fb) in cut else fb, f"open:{name}" if (name, tb) in cut else tb
        )
    assert all(len(c & mv_lv) <= 1 for c in nx.connected_components(graph))
    closed = nx.Graph(list(zip(lv.from_bus, lv.to_bus, strict=True)))
    assert any(len(c & mv_lv) > 1 for c in nx.connected_components(closed))


def test_the_grids_own_lv_switches_carry_the_nh_fuse_of_their_cable(
    hertingshausen_combined_export, tmp_path
):
    # the cabinets' outlets and the open points are NH fuse switch strips, each fused at or below
    # the rating of every cable it may feed: its own, and at a node of two cables the other one
    from topr_core.components.station_interiors import _cable_rated_a
    from topr_core.io.combine_outputs import combine_grid_outputs
    from topr_core.settings import dave_settings

    grid_data, net = hertingshausen_combined_export
    combine_grid_outputs(grid_data, tmp_path)
    switches, lines = (read_file(tmp_path / f"{name}.geojson") for name in ("switches", "lines"))
    lv = lines[lines.line_type == "lv"]
    grid = switches[switches.station.isna() & (switches.switch_level == "lv")]
    assert set(grid.switch_type) == {"fused_switch"}
    # TopR's own table names the type as the export does; pandapower knows only the switch part
    lv_switches = grid_data.lv_data.lv_switches
    assert set(lv_switches.switch_type) == {"fused_switch"}
    in_net = net.switch[net.switch.name.isin(lv_switches.dave_name)]
    assert len(in_net) == len(lv_switches)
    assert set(in_net.type) == {"LBS"}
    # a street cable's parallel cables are lines of their own, each with a switch of its own
    parallel = dict(zip(lv.dave_name, lv.parallel.fillna(1), strict=True))
    assert {parallel[line] for line in grid.line} == {1}
    std_types = lv.std_type.fillna(dave_settings["lv_line_std_type"])  # as pandapower has them
    rated = {n: _cable_rated_a(t) for n, t in zip(lv.dave_name, std_types, strict=True)}
    at = {}
    for name, a, b in zip(lv.dave_name, lv.from_bus, lv.to_bus, strict=True):
        at.setdefault(a, []).append(name)
        at.setdefault(b, []).append(name)
    fuses = dave_settings["lv_feeder_fuse_ratings_a"]
    for bus, line, fuse in grid[["bus", "line", "fuse_rating_a"]].values:
        fed = at[bus] if len(at[bus]) == 2 else [line]
        assert fuse == max(f for f in fuses if f <= min(rated[cable] for cable in fed))
    assert {len(at[bus]) for bus in grid.bus} >= {2, 3}  # both between cables and at cabinets
    # a fused switch has the rating of its fuse only, every other switch no fuse
    fused = switches.switch_type == "fused_switch"
    assert switches.rated_current_a[fused].isna().all()
    assert switches.fuse_rating_a[fused].notna().all()
    assert switches.fuse_rating_a[~fused].isna().all()


def test_every_station_is_opened_up_into_its_bays(hertingshausen_combined_export, tmp_path):
    # busbars, bays and switches of every station: each terminal names a busbar, a bay's own
    # node, a cable, a transformer winding or the customer. In the normal switching state every
    # cable whose bay is closed reaches a transformer of its station, and a customer station
    # joins its cables and the customer. The rings' open points are cable bay switches.
    from geopandas import read_file

    from topr_core.components.station_interiors import hvmv_units
    from topr_core.io.combine_outputs import combine_grid_outputs
    from topr_core.topology.mv_rings import station_load_kva

    grid_data, _ = hertingshausen_combined_export
    combine_grid_outputs(grid_data, tmp_path)
    stations, busbars, switches, trafos, lines, knots = (
        read_file(tmp_path / f"{name}.geojson")
        for name in ("stations", "busbars", "switches", "transformers", "lines", "knots")
    )
    assert set(busbars.station) == set(stations.dave_name)
    assert switches.dave_name.is_unique
    inside = switches[switches.station.notna()]
    # each drawn as its single-line diagram in its place: busbars as lines, each switch and
    # transformer in a place of its own near the station's point
    assert (busbars.geom_type == "LineString").all()
    at = dict(zip(stations.dave_name, stations.geometry.to_crs("EPSG:3035"), strict=True))
    drawn = {}
    for station, point in [
        *zip(inside.station, inside.geometry.to_crs("EPSG:3035"), strict=True),
        *zip(trafos.subst_dave_name, trafos.geometry.to_crs("EPSG:3035"), strict=True),
    ]:
        drawn.setdefault(station, []).append(point)
    for station, points in drawn.items():
        assert len({(round(p.x, 3), round(p.y, 3)) for p in points}) == len(points), station
        assert max(p.distance(at[station]) for p in points) < 10, station
    names = set(busbars.dave_name) | set(inside.bay + "_n1") | set(inside.bay + "_n2")
    names |= set(stations.dave_name + "_customer")
    assert set(inside.bus.dropna()) | set(inside.target_bus.dropna()) <= names
    assert set(inside.line.dropna()) <= set(lines.dave_name)
    assert set(inside.transformer.dropna()) <= set(trafos.dave_name)
    assert set(trafos.hv_bay_id) | set(trafos.lv_bay_id) <= set(inside.dave_name)
    rings = grid_data.mv_data.mv_switches
    assert set(rings.dave_name) <= set(inside.dave_name[~inside.closed.astype(bool)])
    kv = dict(zip(lines.dave_name, lines.voltage_kv.astype(float), strict=True))
    for unit, hv, lv in trafos[["dave_name", "voltage_kv_hv", "voltage_kv_lv"]].values:
        kv[(unit, "hv")], kv[(unit, "lv")] = float(hv), float(lv)
    for station, bays in inside.groupby("station"):
        graph, cables, windings = nx.Graph(), {}, {}
        for row in bays[bays.switch_type != "ground_disconnector"].itertuples():
            if isinstance(row.target_bus, str):
                far = row.target_bus
                if far.endswith("_customer"):
                    cables[far] = 20.0
            elif isinstance(row.line, str):
                far = row.line
                cables[far] = kv[far]
            else:
                far = (row.transformer, row.side)
                windings[far] = kv[far]
            if row.closed:
                graph.add_edge(row.bus, far)
        for cable, volts in cables.items():
            if cable not in graph:
                continue  # its bay is open
            reach = nx.node_connected_component(graph, cable)
            if windings:
                assert any(w in reach for w, v in windings.items() if v == volts), (station, cable)
            else:
                assert set(cables) & set(graph) <= reach, station
    # an HV/MV substation's units carry the stations it supplies when one fails
    supplied = knots[knots.knot_type == "mv"].dave_name
    load = sum(station_load_kva(s) for s in stations.set_index("dave_name").sim_kw[supplied])
    units = trafos[trafos.voltage_level == 4]
    n_units, mva = hvmv_units(load)
    assert len(units) == n_units
    assert set(units.std_type) == {f"{mva:g} MVA 110/20 kV"}


def test_a_run_without_transformers_combines_without_them(offline_osm, tmp_path):
    # an LV run without transformers: its stations are opened up into their bays all the same,
    # and the combined export leaves the transformer layer out
    from topr_core.io.combine_outputs import combine_grid_outputs

    grid_data = create_grid(
        own_area=_hertingshausen(),
        power_levels=["lv"],
        transformers=False,
        loads=False,
        save_data=False,
        area_type="semi-urban",
    )
    combine_grid_outputs(grid_data, tmp_path)
    assert not (tmp_path / "transformers.geojson").exists()
    stations, busbars, switches = (
        read_file(tmp_path / f"{name}.geojson") for name in ("stations", "busbars", "switches")
    )
    assert set(busbars.station) == set(stations.dave_name)
    bays = switches[switches.station.notna()]
    assert set(bays.station) == set(stations.dave_name)
    assert "transformer" not in set(bays.bay_kind)


def test_separate_runs_combine_into_one_connected_grid(offline_osm, tmp_path):
    # an LV run, then an MV run on its stations, combined through both entry points: every
    # transformer's HV terminal is an MV node of the combined grid, reached from an HV/MV
    # substation over the MV cables (the LV run alone names them node_5_*)
    from topr_core.io.combine_outputs import combine_from_dirs
    from topr_core.io.combine_outputs import combine_grid_outputs

    area = _hertingshausen()
    hvmv = tmp_path / "hvmv.geojson"
    GeoDataFrame({"id": [1]}, geometry=[area.centroid], crs="EPSG:4326").to_file(hvmv)
    lv_grid_data = create_grid(
        own_area=area,
        power_levels=["lv"],
        transformers=True,
        loads=False,
        output_format="geojson",
        output_folder=tmp_path,
        filename="lv",
        area_type="semi-urban",
    )
    mv_grid_data = create_grid(
        own_area=area,
        power_levels=["mv"],
        transformers=False,
        loads=False,
        output_format="geojson",
        output_folder=tmp_path,
        filename="mv",
        hvmv_substation_file=hvmv,
        mvlv_substation_file=tmp_path / "lv" / "substations_mv_lv.geojson",
        mv_customer_file=tmp_path / "lv" / "substations_mv_customer.geojson",
    )
    lv_only = read_file(tmp_path / "lv" / "transformers_mv_lv.geojson")
    assert lv_only.bus_hv.str.startswith("node_5_").all()
    combine_from_dirs(tmp_path / "mv", tmp_path / "lv", tmp_path / "from_dirs")
    combine_grid_outputs(mv_grid_data, tmp_path / "in_memory", lv_grid_data=lv_grid_data)
    for out in ("from_dirs", "in_memory"):
        stations, knots, lines, trafos = (
            read_file(tmp_path / out / f"{name}.geojson")
            for name in ("stations", "knots", "lines", "transformers")
        )
        mv_nodes = set(knots.dave_name[knots.knot_type == "mv"])
        trafos = trafos[trafos.voltage_level == 6]  # the MV/LV units; HV/MV ones have no HV node
        assert set(trafos.bus_hv) <= mv_nodes
        assert (trafos.bus_hv == trafos.subst_dave_name).all()
        mv = lines[lines.line_type == "mv"]
        graph = nx.Graph(list(zip(mv.from_bus, mv.to_bus, strict=True)))
        sources = set(stations.dave_name[stations.station_type == "hv_mv"]) & set(graph)
        assert sources
        fed = set().union(*(nx.node_connected_component(graph, s) for s in sources))
        assert set(trafos.bus_hv) <= fed
