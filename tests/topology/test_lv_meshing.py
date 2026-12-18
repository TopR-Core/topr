# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

from collections import Counter
from types import SimpleNamespace

import pandas as pd
import pytest
from geopandas import GeoDataFrame
from geopandas import GeoSeries
from shapely.geometry import Point

import topr_core.topology.lv_meshing as lv_meshing
from topr_core.settings import dave_settings

X0, Y0 = 4200000.0, 3000000.0


def _stations(rows=5, cols=8):
    """rows x cols stations 300 m apart, each joined to its right and lower neighbour by an
    open point, by two where the column is even."""
    n = rows * cols
    stations = GeoDataFrame(
        {"dave_name": [f"substation_6_{i}" for i in range(n)], "segment_id": range(n)},
        geometry=GeoSeries(
            [Point(X0 + 300 * (i % cols), Y0 + 300 * (i // cols)) for i in range(n)],
            crs="EPSG:3035",
        ).to_crs("EPSG:4326"),
    )
    ties = {}
    for i in range(n):
        r, c = divmod(i, cols)
        for j in [i + 1] * (c < cols - 1) + [i + cols] * (r < rows - 1):
            ties[(i, j)] = [f"sw_{i}_{j}_{k}" for k in range(1 + (c % 2 == 0))]
    switches = pd.DataFrame(
        {
            "dave_name": [s for names in ties.values() for s in names],
            "closed": False,
        }
    )
    switches["line"] = switches["dave_name"].str.replace("sw", "line")
    grid_data = SimpleNamespace(
        lv_operation="meshed",
        lv_data=SimpleNamespace(lv_switches=switches, lv_lines=pd.DataFrame({"dave_name": []})),
        components_power=SimpleNamespace(substations=SimpleNamespace(mv_lv=stations)),
    )
    return grid_data, ties


def test_stations_are_meshed_into_islands_of_dso_c_sizes(monkeypatch):
    grid_data, ties = _stations()
    monkeypatch.setattr(lv_meshing, "station_ties", lambda grid_data: ties)
    lv_meshing.mesh_neighbouring_stations(grid_data)
    settings = dave_settings["lv_meshed_settings"]
    island = grid_data.components_power.substations.mv_lv["lv_island"].tolist()
    sizes = Counter(Counter(island).values())
    meshed = sum(k * v for k, v in sizes.items() if k > 1)
    # the share of stations with a neighbour, in islands of mostly two stations
    assert meshed >= settings["lv_mesh_station_share"] * len(island)
    assert max(sizes) <= max(settings["lv_mesh_island_sizes"])
    multi = sum(v for k, v in sizes.items() if k > 1)
    assert sizes[2] / multi == pytest.approx(settings["lv_mesh_island_sizes"][2], abs=0.15)
    assert sizes[3] > 0
    # exactly the open points between two stations of one island are closed
    switches = grid_data.lv_data.lv_switches.set_index("dave_name")
    for (a, b), names in ties.items():
        same = island[a] == island[b]
        assert (switches.loc[names, "closed"] == same).all()
        assert (switches.loc[names, "mesh_tie"] == same).all()


def test_radial_operation_meshes_nothing():
    grid_data, _ = _stations()
    grid_data.lv_operation = "radial"
    # the pipeline calls the step only in meshed operation; the settings it reads say why
    assert lv_meshing.lv_setting(grid_data, "lv_ring_share") == dave_settings["lv_ring_share"]
    # radial operation lays tie cables too, but leaves them open (add_tie_cables)
    assert lv_meshing.lv_setting(grid_data, "lv_tie_cable_max_m") > 0
    assert lv_meshing.lv_setting(grid_data, "lv_tie_rings_per_station") < 1


def test_a_zero_station_share_leaves_every_station_on_its_own(monkeypatch):
    grid_data, ties = _stations()
    monkeypatch.setattr(lv_meshing, "station_ties", lambda grid_data: ties)
    monkeypatch.setitem(dave_settings["lv_meshed_settings"], "lv_mesh_station_share", 0.0)
    lv_meshing.mesh_neighbouring_stations(grid_data)
    island = grid_data.components_power.substations.mv_lv["lv_island"]
    assert island.is_unique
    assert not grid_data.lv_data.lv_switches["closed"].any()


def test_islands_are_no_larger_than_an_mv_ring_takes(monkeypatch):
    grid_data, ties = _stations()
    monkeypatch.setattr(lv_meshing, "station_ties", lambda grid_data: ties)
    monkeypatch.setitem(dave_settings, "mv_ring_max_stations", 2)
    lv_meshing.mesh_neighbouring_stations(grid_data)
    island = grid_data.components_power.substations.mv_lv["lv_island"]
    assert Counter(island).most_common(1)[0][1] == 2


def test_separating_an_island_opens_its_ties(monkeypatch):
    grid_data, ties = _stations()
    monkeypatch.setattr(lv_meshing, "station_ties", lambda grid_data: ties)
    lv_meshing.mesh_neighbouring_stations(grid_data)
    stations = grid_data.components_power.substations.mv_lv
    before = stations["lv_island"].copy()
    first, second = Counter(before).most_common(2)
    with pytest.warns(UserWarning, match="operated radially"):
        lv_meshing.separate_lv_islands(grid_data, {first[0]: "a reason"})
    after = stations["lv_island"]
    # the island's stations each on their own now, every other island untouched
    split = before == first[0]
    assert after[split].is_unique
    assert not after[split].isin(after[~split]).any()
    assert (after[before == second[0]] == second[0]).all()
    switches = grid_data.lv_data.lv_switches.set_index("dave_name")
    for (a, b), names in ties.items():
        closed = after[a] == after[b]
        assert (switches.loc[names, "closed"] == closed).all()


def test_a_nearer_cable_of_its_own_station_does_not_hide_a_neighbour():
    # stations S and T with two feeder groups each along one street: 20 m gaps within each
    # station's area, 30 m between a2 (S) and b1 (T). Each group's nearest cable is its own
    # station's, yet the tie to the neighbour is laid
    from shapely.geometry import LineString

    x = {"a1": 0, "a2": 20, "b1": 50, "b2": 70}
    pos = {n: (X0 + v, Y0) for n, v in x.items()}
    pos |= {f"{n}e": (X0 + v, Y0 + 10) for n, v in x.items()}
    pos |= {"S": (X0 + 10, Y0 - 100), "T": (X0 + 60, Y0 - 100)}
    seg = {n: 0 if n.startswith(("a", "S")) else 1 for n in pos}
    cables = [(f"c_{n}", "S" if n[0] == "a" else "T", n, 0.1, "substation_connection") for n in x]
    cables += [(f"c_{n}e", n, f"{n}e", 0.01, "line_connections") for n in x]
    streets = [("a1", "a2", 0.02), ("a2", "b1", 0.03), ("b1", "b2", 0.02)]

    def frame(rows):
        return GeoDataFrame(
            {
                "dave_name": [r[0] for r in rows],
                "from_bus": [r[1] for r in rows],
                "to_bus": [r[2] for r in rows],
                "length_km": [r[3] for r in rows],
                "line_type": [r[4] for r in rows],
            },
            geometry=GeoSeries(
                [LineString([pos[r[1]], pos[r[2]]]) for r in rows], crs="EPSG:3035"
            ).to_crs("EPSG:4326"),
        )

    lines = frame(cables)
    orig = frame(
        cables + [(f"s{i}", a, b, km, "line_connections") for i, (a, b, km) in enumerate(streets)]
    )
    names = [n for n in pos if n not in ("S", "T")]
    nodes = GeoDataFrame(
        {
            "dave_name": names,
            "node_type": "road_junction",
            "feeder_id": [n[:2] for n in names],
            "segment_id": [seg[n] for n in names],
        },
        geometry=GeoSeries([Point(pos[n]) for n in names], crs="EPSG:3035").to_crs("EPSG:4326"),
    )
    stations = GeoDataFrame(
        {"dave_name": ["S", "T"], "segment_id": [0, 1]},
        geometry=GeoSeries([Point(pos["S"]), Point(pos["T"])], crs="EPSG:3035").to_crs("EPSG:4326"),
    )
    grid_data = SimpleNamespace(
        lv_operation="radial",
        lv_data=SimpleNamespace(
            lv_nodes=nodes,
            lv_lines=lines,
            lv_switches=pd.DataFrame(columns=["dave_name", "bus", "line", "closed"]),
        ),
        components_power=SimpleNamespace(substations=SimpleNamespace(mv_lv=stations)),
    )
    lv_meshing.add_tie_cables(grid_data, orig)
    ties = grid_data.lv_data.lv_lines
    ties = ties[ties.tie_cable.fillna(False).astype(bool)]
    assert {"a2", "b1"} in [{a, b} for a, b in zip(ties.from_bus, ties.to_bus, strict=True)]
    switches = grid_data.lv_data.lv_switches
    assert set(switches.loc[~switches.closed.astype(bool), "line"]) == set(ties.dave_name)


def test_a_tie_avoids_a_street_a_split_feeder_occupies():
    # S's split feeder starts at A_abg12, a copy of junction A, and runs along street A-B; T's
    # feeder ends at A. The tie from T to S takes the free street A-C-B, not the occupied A-B
    from shapely.geometry import LineString

    pos = {"A": (X0, Y0), "A_abg12": (X0, Y0), "B": (X0 + 20, Y0), "C": (X0 + 10, Y0 + 30)}
    pos |= {"X": (X0 - 40, Y0), "S": (X0 + 40, Y0 - 50), "T": (X0 - 80, Y0 - 50)}
    seg = {"A_abg12": 0, "B": 0, "A": 1, "X": 1}
    cables = [
        ("c_s", "S", "A_abg12", 0.06, "substation_connection"),
        ("c_ab", "A_abg12", "B", 0.02, "line_connections"),
        ("c_t", "T", "X", 0.06, "substation_connection"),
        ("c_xa", "X", "A", 0.04, "line_connections"),
    ]
    streets = [("s_ab", "A", "B", 0.02), ("s_ac", "A", "C", 0.032), ("s_cb", "C", "B", 0.032)]

    def frame(rows):
        return GeoDataFrame(
            {
                "dave_name": [r[0] for r in rows],
                "from_bus": [r[1] for r in rows],
                "to_bus": [r[2] for r in rows],
                "length_km": [r[3] for r in rows],
                "line_type": [r[4] for r in rows],
            },
            geometry=GeoSeries(
                [LineString([pos[r[1]], pos[r[2]]]) for r in rows], crs="EPSG:3035"
            ).to_crs("EPSG:4326"),
        )

    roads = [(n, a, b, km, "line_connections") for n, a, b, km in streets]
    roads += [(n, a.replace("_abg12", ""), b, km, t) for n, a, b, km, t in cables]
    names = list(seg)
    nodes = GeoDataFrame(
        {
            "dave_name": names,
            "node_type": "road_junction",
            "feeder_id": [f"{seg[n]}_0" for n in names],
            "segment_id": [seg[n] for n in names],
        },
        geometry=GeoSeries([Point(pos[n]) for n in names], crs="EPSG:3035").to_crs("EPSG:4326"),
    )
    stations = GeoDataFrame(
        {"dave_name": ["S", "T"], "segment_id": [0, 1]},
        geometry=GeoSeries([Point(pos["S"]), Point(pos["T"])], crs="EPSG:3035").to_crs("EPSG:4326"),
    )
    grid_data = SimpleNamespace(
        lv_operation="radial",
        lv_data=SimpleNamespace(
            lv_nodes=nodes,
            lv_lines=frame(cables),
            lv_switches=pd.DataFrame(columns=["dave_name", "bus", "line", "closed"]),
        ),
        components_power=SimpleNamespace(substations=SimpleNamespace(mv_lv=stations)),
    )
    lv_meshing.add_tie_cables(grid_data, frame(roads))
    lines = grid_data.lv_data.lv_lines
    (tie,) = lines[lines.tie_cable.fillna(False).astype(bool)].itertuples()
    assert {tie.from_bus, tie.to_bus} == {"A", "B"}
    # along A-C-B, 64 m, not the 20 m of the street the split feeder already takes
    assert tie.length_km == pytest.approx(0.064)
