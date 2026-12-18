# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

import importlib.util
import json
from pathlib import Path

import pandas as pd
from geopandas import GeoDataFrame
from shapely.geometry import Point

_tools = Path(__file__).resolve().parents[2] / "tools"
_spec = importlib.util.spec_from_file_location("lv_structure", _tools / "lv_structure.py")
lv_structure = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lv_structure)


def _grid():
    # station S: a radial feeder to one building, and a ring of two cables closed at k;
    # station T: one feeder with two buildings, separated from S's ring by an open switch at k
    lines = pd.DataFrame(
        [
            ("r", "S", "a", 0.10),
            ("r_b", "a", "b1", 0.01),
            ("c1", "S", "x", 0.10),
            ("c2", "S", "y", 0.12),
            ("x_k", "x", "k", 0.08),
            ("y_k", "y", "k", 0.07),
            ("x_b", "x", "b2", 0.01),
            ("y_b", "y", "b3", 0.01),
            ("t1", "T", "z", 0.15),
            ("z_k", "z", "k", 0.15),
            ("z_b", "z", "b4", 0.01),
            ("z_b5", "z", "b5", 0.01),
        ],
        columns=["dave_name", "from_bus", "to_bus", "length_km"],
    )
    lines["parallel_cable"] = False
    lines["segment_id"] = [0] * 8 + [1] * 4
    types = {"b1": "building_connection", "b2": "building_connection"}
    types |= {"b3": "building_connection", "b4": "building_connection", "b5": "building_connection"}
    types["k"] = "cable_distributor"
    names = ["a", "b1", "x", "y", "k", "b2", "b3", "z", "b4", "b5"]
    nodes = GeoDataFrame(
        {
            "dave_name": names,
            "node_type": [types.get(n, "road_junction") for n in names],
            "segment_id": [0, 0, 0, 0, 0, 0, 0, 1, 1, 1],
        },
        geometry=[Point(7 + i / 1000, 50) for i in range(len(names))],
        crs="EPSG:4326",
    )
    switches = pd.DataFrame(
        [("sw", "k", "z_k", False)], columns=["dave_name", "bus", "line", "closed"]
    )
    stations = pd.DataFrame({"dave_name": ["S", "T"]})
    return {"lines": lines, "nodes": nodes, "switches": switches, "stations": stations}


def test_rings_radials_and_open_points_are_told_apart():
    m = lv_structure.measure(_grid())
    # S has three cables (one radial to one building, two forming a ring), T one
    assert m["abgaenge_median"] == 2.0
    assert m["single_customer_share"] == 0.25
    assert m["ring_share"] == 0.5
    assert m["ring_loop_m_median"] == 370
    # S's cable to one building and T's feeder are radial; the ring is not
    assert m["radial_share"] == 0.5
    # the open switch at k separates the two stations, so neither island is shared
    assert m["multi_station_share"] == 0
    assert m["gc_multi_station_share"] == 0
    assert m["mesh_share"] == 0
    assert m["mesh_two_station_share"] is None
    assert m["internal_loop_area_share"] == 0
    assert m["open_points_per_station"] == 1
    assert m["open_point_position_median"] == round(180 / 480, 2)
    assert m["kvs_open_point_share"] == 1


def test_closing_the_open_point_joins_the_islands():
    grid = _grid()
    grid["switches"]["closed"] = True
    m = lv_structure.measure(grid)
    assert m["multi_station_share"] == 1
    assert m["open_points_per_station"] == 0
    # one island of two stations with every building; S's ring and T's feeder are a mesh
    assert m["gc_multi_station_share"] == 1
    assert m["mesh_two_station_share"] == 1
    assert m["mesh_share"] == 0.75
    assert m["radial_share"] == 0.25
    # S's three cables and T's one now supply one group; each still counts at its station
    assert m["abgaenge_median"] == 2.0
    assert m["abgaenge_p10"] == 1.2


def test_an_opened_ring_is_told_from_a_border_open_point():
    grid = _grid()
    # open S's ring at k as well: two of S's cables meet there, one switched off
    extra = pd.DataFrame([("sw2", "k", "y_k", False)], columns=grid["switches"].columns)
    grid["switches"] = pd.concat([grid["switches"], extra], ignore_index=True)
    m = lv_structure.measure(grid)
    assert m["ring_share"] == 0
    assert m["open_rings_per_station"] == 0.5
    # 180 m from S on the x side, 190 m on the y side
    assert m["open_ring_position_median"] == round(180 / 370, 2)


def test_a_grid_without_supplied_buildings_gives_empty_measures():
    grid = _grid()
    grid["nodes"]["node_type"] = "road_junction"
    m = lv_structure.measure(grid)
    assert m["abgaenge_median"] == 0
    assert m["ring_share"] == 0
    assert m["radial_reach_m_median"] is None


def test_reference_has_every_metric_it_is_compared_on():
    reference = json.loads(lv_structure.REFERENCE.read_text())
    for dso in ("DSO-A", "DSO-B", "DSO-C"):
        assert set(reference[dso]) - {"by_density"} <= set(lv_structure.LABELS)
        assert set(reference[dso]["by_density"]) == set(lv_structure.DENSITY_CLASSES)
        for values in reference[dso]["by_density"].values():
            assert set(values) <= set(lv_structure.DENSITY_LABELS)


def test_metrics_by_building_density(monkeypatch):
    monkeypatch.setattr(lv_structure, "DENSITY_MIN_GCS", 1)
    frames = _grid()
    frames["stations"]["segment_id"] = [0, 1]
    m = lv_structure.measure(frames)
    # the buildings lie about 70 m apart in a row: both stations are in the sparsest class
    sparse = m["by_density"]["<15"]
    assert sparse["station_share"] == 1
    assert m["by_density"]["30-50"]["abgaenge"] is None
    # S: 3 Abgänge, two of them a ring, 3 buildings on 500 m and the KVS k; T: 1, 2, 320 m
    assert sparse["abgaenge"] == 2
    assert sparse["gcs_per_abgang"] == 1.5
    assert sparse["cable_m_per_gc"] == round((500 / 3 + 320 / 2) / 2, 2)
    assert sparse["not_radial_share"] == round((2 / 3 + 0) / 2, 2)
    assert sparse["kvs_per_station"] == 0.5
    # two single-station islands: S's with the ring (one loop on 500 m), T's without
    assert sparse["multi_station_island_share"] == 0
    assert sparse["single_island_loops_per_km"] == 1.0


def test_a_boundary_cabinet_without_a_subgrid_is_shared(monkeypatch):
    # k, where S's ring meets T's open point, has no segment_id (as an interfeeder cabinet
    # does): it touches S's island through its node and T's through the open switch
    monkeypatch.setattr(lv_structure, "DENSITY_MIN_GCS", 1)
    frames = _grid()
    frames["stations"]["segment_id"] = [0, 1]
    frames["nodes"]["segment_id"] = frames["nodes"]["segment_id"].astype(float)
    frames["nodes"].loc[frames["nodes"].dave_name == "k", "segment_id"] = None
    m = lv_structure.measure(frames)
    assert m["kvs_per_station"] == 0.5
    assert m["by_density"]["<15"]["kvs_per_station"] == 0.5


def test_a_tie_between_two_subgrids_is_shared(monkeypatch):
    # T's cable to k as a tie between the two subgrids (no segment_id): half to each
    monkeypatch.setattr(lv_structure, "DENSITY_MIN_GCS", 1)
    frames = _grid()
    frames["stations"]["segment_id"] = [0, 1]
    lines = frames["lines"]
    lines["segment_id"] = lines["segment_id"].astype(float)
    lines.loc[lines.dave_name == "z_k", "segment_id"] = None
    m = lv_structure.measure(frames)
    s_m, t_m = (500 + 75) / 3, (320 - 150 + 75) / 2
    assert m["by_density"]["<15"]["cable_m_per_gc"] == round((s_m + t_m) / 2, 2)


def _three_stations():
    """A: 20 buildings 5 m apart (19 others within 100 m each), B: 6 buildings 150 m apart
    (none), C: 3 buildings. A and B are joined by a closed cable into one island."""
    rows, lines = [], []

    def feeder(station, seg, n, step, y):
        prev = station
        rows.append((station, "lv_station", seg, (0.0, y)))
        for i in range(n):
            j, b = f"{station}j{i}", f"{station}b{i}"
            rows.append((j, "road_junction", seg, (step * (i + 1), y)))
            rows.append((b, "building_connection", seg, (step * (i + 1), y + 5)))
            lines.append((f"{prev}-{j}", prev, j, step / 1000, seg))
            lines.append((f"{j}-{b}", j, b, 0.005, seg))
            prev = j
        return prev

    end_a = feeder("A", 0, 20, 5.0, 0.0)
    end_b = feeder("B", 1, 6, 150.0, 1000.0)
    feeder("C", 2, 3, 20.0, 3000.0)
    lines.append(("A-B", end_a, end_b, 1.0, None))
    names = [r[0] for r in rows]
    nodes = GeoDataFrame(
        {
            "dave_name": names,
            "node_type": [r[1] for r in rows],
            "segment_id": [float(r[2]) for r in rows],
        },
        geometry=[Point(4200000 + r[3][0], 3000000 + r[3][1]) for r in rows],
        crs="EPSG:3035",
    ).to_crs("EPSG:4326")
    nodes = nodes[nodes.node_type != "lv_station"].reset_index(drop=True)
    lines = pd.DataFrame(
        lines, columns=["dave_name", "from_bus", "to_bus", "length_km", "segment_id"]
    )
    lines["parallel_cable"] = False
    switches = pd.DataFrame(columns=["dave_name", "bus", "line", "closed"])
    stations = pd.DataFrame({"dave_name": ["A", "B", "C"], "segment_id": [0, 1, 2]})
    return {"lines": lines, "nodes": nodes, "switches": switches, "stations": stations}


def test_density_classes_at_the_production_minimum():
    m = lv_structure.measure(_three_stations())
    by = m["by_density"]
    # C has fewer than five buildings and is left out; A is in 15-30, B in <15
    assert by["15-30"]["station_share"] == 0.5
    assert by["<15"]["station_share"] == 0.5
    assert by["30-50"]["station_share"] == 0
    assert by["15-30"]["gcs_per_abgang"] == 20
    assert by["<15"]["gcs_per_abgang"] == 6
    # the A-B tie, 1 km, is shared between the two subgrids
    assert by["15-30"]["cable_m_per_gc"] == round((100 + 100 + 500) / 20, 2)
    assert by["<15"]["cable_m_per_gc"] == round((900 + 30 + 500) / 6, 2)
    # one island spans A and B, classed by its buildings' median density (19 others: 15-30)
    assert by["15-30"]["multi_station_island_share"] == 1
    assert by["<15"]["multi_station_island_share"] is None
