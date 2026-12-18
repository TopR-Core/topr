# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

import networkx as nx
from geopandas import GeoDataFrame
from shapely.geometry import LineString
from shapely.geometry import Point

from topr_core.create import format_input_levels
from topr_core.dave_structure import create_empty_dataset
from topr_core.model_utils import cluster_mv_feeders
from topr_core.topology.lv_subgrid_clustering import LVSubgridCreator
from topr_core.topology.lv_subgrid_clustering import _move_endpoint

CRS = "EPSG:4326"


def _mv_grid(nodes, lines):
    """nodes: [(name, node_type, x)], lines: [(from, to, length_km)] on a line at y = 50."""
    grid_data = create_empty_dataset()
    pos = {name: Point(7 + x / 100, 50) for name, _, x in nodes}
    grid_data.mv_data.mv_nodes = GeoDataFrame(
        {"dave_name": [n for n, _, _ in nodes], "node_type": [t for _, t, _ in nodes]},
        geometry=[pos[n] for n, _, _ in nodes],
        crs=CRS,
    )
    grid_data.mv_data.mv_lines = GeoDataFrame(
        {
            "dave_name": [f"l{i}" for i in range(len(lines))],
            "from_bus": [f for f, _, _ in lines],
            "to_bus": [t for _, t, _ in lines],
            "length_km": [k for _, _, k in lines],
        },
        geometry=[LineString([pos[f], pos[t]]) for f, t, _ in lines],
        crs=CRS,
    )
    grid_data.components_power.substations.hv_mv = GeoDataFrame(
        {"dave_name": [n for n, t, _ in nodes if t == "hvmv_substation"]},
        geometry=[pos[n] for n, t, _ in nodes if t == "hvmv_substation"],
        crs=CRS,
    )
    return grid_data


def test_mv_feeders_follow_network_distance_and_drop_unreachable_hvmv():
    # A feeds both stations; B is closer to s2 in a straight line but only reachable
    # through a long detour; C is not connected at all (e.g. across a river)
    nodes = [
        ("A", "hvmv_substation", 0),
        ("B", "hvmv_substation", 3),
        ("C", "hvmv_substation", 9),
        ("j1", "road_junction", 1),
        ("j2", "road_junction", 2),
        ("s1", "mvlv_substation", 1),
        ("s2", "mvlv_substation", 2),
    ]
    lines = [("A", "j1", 1), ("j1", "j2", 1), ("j1", "s1", 0.1), ("j2", "s2", 0.1), ("B", "j2", 50)]
    grid_data = _mv_grid(nodes, lines)
    cluster_mv_feeders(grid_data)
    out = grid_data.mv_data.mv_nodes.set_index("dave_name")
    assert out.loc["s1", "related_hvmv_substation"] == "A"
    assert out.loc["s2", "related_hvmv_substation"] == "A"
    # B and C feed nothing: they are dropped, and no feeder is routed from them
    assert {"B", "C"}.isdisjoint(out.index)
    assert set(grid_data.components_power.substations.hv_mv.dave_name) == {"A"}
    assert "B" not in set(grid_data.mv_data.mv_lines.from_bus) | set(
        grid_data.mv_data.mv_lines.to_bus
    )


def test_unreachable_nodes_are_not_merged_into_a_segment():
    creator = LVSubgridCreator(None, None, None)
    g = nx.Graph()
    g.add_edge("S0", "a", weight=1)
    g.add_edge("S1", "b", weight=1)
    g.add_edge("island1", "island2", weight=1)  # no substation reaches these
    creator.network_graph = g
    segments = creator._assign_nodes_by_network_distance(["S0", "S1"])
    assert segments == {0: {"S0", "a"}, 1: {"S1", "b"}}


def test_move_endpoint_keeps_the_course():
    road = LineString([(0, 0), (1, 1), (2, 0)])
    moved = _move_endpoint(road, Point(2, 0), Point(2, 0.1))
    assert list(moved.coords) == [(0, 0), (1, 1), (2, 0.1)]


def test_lv_runs_before_mv():
    assert format_input_levels(["MV", "LV"]) == ["lv", "mv"]
    assert format_input_levels(["all"]) == ["lv", "mv"]


def _line_set(grid_data):
    lines = grid_data.mv_data.mv_lines
    return {frozenset(pair) for pair in zip(lines.from_bus, lines.to_bus, strict=True)}


def test_cable_between_hvmv_substations_is_dropped_when_one_is_unused():
    nodes = [
        ("A", "hvmv_substation", 0),
        ("B", "hvmv_substation", 1),
        ("s1", "mvlv_substation", -1),
    ]
    grid_data = _mv_grid(nodes, [("A", "s1", 0.1), ("A", "B", 0.2)])
    cluster_mv_feeders(grid_data)
    assert "B" not in set(grid_data.mv_data.mv_nodes.dave_name)
    assert _line_set(grid_data) == {frozenset({"A", "s1"})}


def test_cable_between_two_active_hvmv_substations_is_dropped():
    # each source feeds its own station; the A-B cable is on no feeder path and would
    # join the two feeder trees
    nodes = [
        ("A", "hvmv_substation", 0),
        ("B", "hvmv_substation", 1),
        ("s1", "mvlv_substation", -1),
        ("s2", "mvlv_substation", 2),
    ]
    grid_data = _mv_grid(nodes, [("A", "s1", 0.1), ("B", "s2", 0.1), ("A", "B", 0.2)])
    cluster_mv_feeders(grid_data)
    assert _line_set(grid_data) == {frozenset({"A", "s1"}), frozenset({"B", "s2"})}


def test_combined_run_keeps_lv_stations_over_the_custom_file(tmp_path):
    # LV runs first in a combined run; MV must connect LV's final stations, not reload the
    # file, which would restore removed stations, undo relocations and drop segment_id
    from topr_core.components.substations import create_mv_lv_substations

    path = tmp_path / "mvlv.geojson"
    GeoDataFrame(
        {"dave_name": ["substation_6_0", "substation_6_1"]},
        geometry=[Point(7.0, 50.0), Point(7.01, 50.0)],
        crs=CRS,
    ).to_file(path)
    grid_data = create_empty_dataset()
    grid_data.mvlv_substation_file = path
    lv_final = GeoDataFrame(
        {"dave_name": ["substation_6_0"], "segment_id": [0], "voltage_level": [6]},
        geometry=[Point(7.0005, 50.0)],
        crs=CRS,
    )
    grid_data.components_power.substations.mv_lv = lv_final.copy()
    out = create_mv_lv_substations(grid_data)
    assert list(out.dave_name) == ["substation_6_0"]
    assert out.geometry.iloc[0].equals(Point(7.0005, 50.0))
    assert list(out.segment_id) == [0]


def test_mv_only_run_loads_the_custom_file(tmp_path):
    from topr_core.components.substations import create_mv_lv_substations

    path = tmp_path / "mvlv.geojson"
    GeoDataFrame(
        {"dave_name": ["substation_6_0", "substation_6_1"]},
        geometry=[Point(7.0, 50.0), Point(7.01, 50.0)],
        crs=CRS,
    ).to_file(path)
    grid_data = create_empty_dataset()
    grid_data.mvlv_substation_file = path
    assert len(create_mv_lv_substations(grid_data)) == 2
