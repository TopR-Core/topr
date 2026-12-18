# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

from math import acos
from math import ceil
from math import tan
from types import SimpleNamespace

import pandas as pd
import pytest
from geopandas import GeoDataFrame
from geopandas import GeoSeries
from shapely.geometry import LineString
from shapely.geometry import Point

from topr_core.analysis.aggregation import cable_length_km
from topr_core.analysis.aggregation import coincidence_factor
from topr_core.settings import dave_settings
from topr_core.topology.lv_voltage import service_cable
from topr_core.topology.lv_voltage import size_lv_cables
from topr_core.topology.lv_voltage import size_service_lines
from topr_core.topology.lv_voltage import subgrid_voltage_drops
from topr_core.topology.lv_voltage import voltage_relief_stations

X0, Y0 = 4200000.0, 3000000.0


def _lonlat(geoms):
    return GeoSeries(geoms, crs="EPSG:3035").to_crs("EPSG:4326")


def _street(road_m, houses):
    """Station S at x = 0 and a street of junctions every road_m metres, with
    houses[i] single-household houses on a 10 m service line at junction i + 1."""
    junctions = {f"J{i}": (X0 + road_m * i, Y0) for i in range(len(houses) + 1)}
    nodes = [("S", "lv_station", (X0 - 2.5, Y0), 0)]
    nodes += [(n, "road_junction", xy, 0) for n, xy in junctions.items()]
    lines = [("S", "J0", 0.0025, "substation_connection")]
    lines += [(f"J{i}", f"J{i + 1}", road_m / 1000, "line_connections") for i in range(len(houses))]
    for i, n in enumerate(houses):
        jx, jy = junctions[f"J{i + 1}"]
        for k in range(n):
            name = f"B{i + 1}_{k}"
            nodes.append((name, "building_connection", (jx + 3 * k, jy + 10), 30))
            lines.append((name, f"J{i + 1}", 0.010, "line_buildings"))
    pos = {n: xy for n, _, xy, _ in nodes}
    lv_nodes = GeoDataFrame(
        {
            "dave_name": [n[0] for n in nodes],
            "node_type": [n[1] for n in nodes],
            "peak_kw": [n[3] for n in nodes],
            "n_households": [1 if n[1] == "building_connection" else 0 for n in nodes],
            "segment_id": 0,
        },
        geometry=_lonlat([Point(n[2]) for n in nodes]),
    )
    lv_lines = GeoDataFrame(
        {
            "from_bus": [line[0] for line in lines],
            "to_bus": [line[1] for line in lines],
            "length_km": [line[2] for line in lines],
            "line_type": [line[3] for line in lines],
            "segment_id": 0,
        },
        geometry=_lonlat([LineString([pos[line[0]], pos[line[1]]]) for line in lines]),
    )
    stations = GeoDataFrame({"dave_name": ["S"]}, geometry=_lonlat([Point(pos["S"])]))
    return SimpleNamespace(
        lv_data=SimpleNamespace(lv_nodes=lv_nodes, lv_lines=lv_lines),
        components_power=SimpleNamespace(substations=SimpleNamespace(mv_lv=stations)),
    )


@pytest.mark.parametrize(
    ("p_kw", "cable"),
    [
        (30, ("NAYY 4x50 SE", 1)),  # a house: 46 A
        (100, ("NAYY 4x120 SE", 1)),  # 152 A, above 0.7 x 142 A
        (120, ("NAYY 4x150 SE", 1)),  # 182 A, above 0.7 x 242 A
        (180, ("NAYY 4x150 SE", 2)),  # 273 A, above 0.7 x 270 A
    ],
)
def test_service_lines_are_sized_for_their_building(p_kw, cable):
    assert service_cable(p_kw) == cable


def test_size_service_lines_uses_the_buildings_own_peak():
    grid_data = _street(100, [1, 1])
    nodes = grid_data.lv_data.lv_nodes
    # an apartment block of 20 households: 600 kW installed, g(20) of it its own peak
    nodes.loc[nodes.dave_name == "B2_0", ["peak_kw", "n_households"]] = [600, 20]
    size_service_lines(grid_data)
    lines = grid_data.lv_data.lv_lines.set_index("from_bus")
    assert service_cable(600 * coincidence_factor(20)) == ("NAYY 4x120 SE", 1)
    assert lines.loc["B2_0", "std_type"] == "NAYY 4x120 SE"
    assert lines.loc["B1_0", "std_type"] == "NAYY 4x50 SE"
    assert (lines.loc[["B1_0", "B2_0"], "parallel"] == 1).all()


def test_voltage_drop_along_a_feeder():
    # two houses 200 m apart: the first section carries both, the second one
    grid_data = _street(200, [1, 1])
    drops = subgrid_voltage_drops(grid_data)
    p = 30_000 * coincidence_factor(2)  # W, each house at the subgrid's coincidence
    tan_phi = tan(acos(dave_settings["cos_phi_residential"]))

    def section(p_w, r, x, km):
        return p_w * (r * km + tan_phi * x * km) / 400**2

    road = (0.208, 0.080, 0.2)  # NAYY 4x150 SE
    service = (0.642, 0.083, 0.010)  # NAYY 4x50 SE
    station = section(2 * p, 0.208, 0.080, 0.0025)  # the station's cable to its junction
    first = station + section(2 * p, *road) + section(p, *service)
    second = station + section(2 * p, *road) + section(p, *road) + section(p, *service)
    # corrected for the higher current at the lower voltage
    assert drops["B1_0"] == pytest.approx(first / (1 - first), rel=1e-3)
    assert drops["B2_0"] == pytest.approx(second / (1 - second), rel=1e-3)


def test_a_remote_hamlet_gets_a_relief_station():
    # five houses 1.5 km down the road lose about 11 %
    grid_data = _street(1500, [5])
    relief, drops = voltage_relief_stations(grid_data)
    assert min(drops.values()) > dave_settings["lv_max_voltage_drop"]
    assert len(relief) == 1
    hamlet = Point(X0 + 1500, Y0)
    at = relief.to_crs("EPSG:3035").geometry.iloc[0]
    # next to the hamlet's junction, stood off it as other stations are
    assert at.distance(hamlet) == pytest.approx(dave_settings["lv_substation_shift_m"], abs=0.01)
    # a short street needs none
    relief, _ = voltage_relief_stations(_street(100, [5]))
    assert relief.empty


def test_cable_sections_are_laid_in_parallel_for_their_load():
    # three shops of 150 kW at the first junction: commercial load keeps most of its peak
    # (g_inf 0.5), more than one NAYY 4x150 carries within lv_cable_max_loading
    grid_data = _street(100, [3])
    nodes, lines = grid_data.lv_data.lv_nodes, grid_data.lv_data.lv_lines
    shops = nodes.node_type == "building_connection"
    nodes.loc[shops, ["peak_kw", "n_households"]] = [150, 0]
    nodes.loc[shops, "building"] = "retail"
    lines["dave_name"] = [f"L{i}" for i in range(len(lines))]
    lines["std_type"] = dave_settings["lv_line_std_type"]
    size_lv_cables(grid_data)
    p_w = 3 * 150_000 * coincidence_factor(3, "commercial")
    i_ka = p_w / (3**0.5 * 400 * dave_settings["cos_phi_residential"]) / 1000
    rated = 0.27  # NAYY 4x150 SE
    expected = ceil(i_ka / (dave_settings["lv_cable_max_loading"] * rated))
    assert expected > 1
    feeder = lines.line_type != "line_buildings"
    # the linearised current is within a few per cent of the power-flow one
    assert lines.loc[feeder, "parallel"].tolist() == [expected] * int(feeder.sum())
    assert lines.loc[~feeder, "parallel"].isna().all()


def _two_station_mesh(area_type):
    """Stations S and T, each with a 150 m feeder to a junction with shops (six of 150 kW at
    S, three of 120 kW at T), the two junctions joined by a closed 10 m tie."""
    pos = {"S": (X0, Y0), "J0": (X0 + 2.5, Y0), "J1": (X0 + 152.5, Y0)}
    pos |= {
        "T": (X0 + 162.5, Y0 + 300),
        "K0": (X0 + 162.5, Y0 + 297.5),
        "K1": (X0 + 162.5, Y0 + 10),
    }
    nodes = [("J0", "road_junction", 0, 0, ""), ("J1", "road_junction", 0, 0, "")]
    nodes += [("K0", "road_junction", 0, 1, ""), ("K1", "road_junction", 0, 1, "")]
    lines = [
        ("S_J0", "S", "J0", 0.0025, "substation_connection", 0),
        ("J0_J1", "J0", "J1", 0.15, "line_connections", 0),
        ("T_K0", "T", "K0", 0.0025, "substation_connection", 1),
        ("K0_K1", "K0", "K1", 0.15, "line_connections", 1),
        ("tie", "J1", "K1", 0.01, "line_connections", None),
    ]
    for at, n, kw, seg in (("J1", 6, 150, 0), ("K1", 3, 120, 1)):
        for k in range(n):
            name = f"{at}_shop{k}"
            pos[name] = (pos[at][0] + 3 * k, pos[at][1] + 10)
            nodes.append((name, "building_connection", kw, seg, "retail"))
            lines.append((f"svc_{name}", name, at, 0.010, "line_buildings", seg))
    lv_nodes = GeoDataFrame(
        {
            "dave_name": [n[0] for n in nodes],
            "node_type": [n[1] for n in nodes],
            "peak_kw": [n[2] for n in nodes],
            "segment_id": [n[3] for n in nodes],
            "building": [n[4] for n in nodes],
            "n_households": 0,
        },
        geometry=_lonlat([Point(pos[n[0]]) for n in nodes]),
    )
    lv_lines = GeoDataFrame(
        {
            "dave_name": [x[0] for x in lines],
            "from_bus": [x[1] for x in lines],
            "to_bus": [x[2] for x in lines],
            "length_km": [x[3] for x in lines],
            "line_type": [x[4] for x in lines],
            "segment_id": [x[5] for x in lines],
            "std_type": [
                dave_settings["lv_line_std_type"] if x[4] != "line_buildings" else None
                for x in lines
            ],
            "parallel": None,
        },
        geometry=_lonlat([LineString([pos[x[1]], pos[x[2]]]) for x in lines]),
    )
    stations = GeoDataFrame(
        {"dave_name": ["S", "T"], "segment_id": [0, 1]},
        geometry=_lonlat([Point(pos["S"]), Point(pos["T"])]),
    )
    return SimpleNamespace(
        area_type=area_type,
        lv_data=SimpleNamespace(lv_nodes=lv_nodes, lv_lines=lv_lines),
        components_power=SimpleNamespace(substations=SimpleNamespace(mv_lv=stations)),
    )


def test_cable_sizing_uses_the_transformers_of_the_grids_area_type():
    # S's 597 kVA gets two 630 kVA units in an urban grid, one in a semi-urban one; with
    # half the impedance S takes more of the mesh's load, so its feeder needs more cables
    from topr_core.components.transformers import _pick_mvlv_trafo

    assert _pick_mvlv_trafo(597, "urban")[1] == 2
    assert _pick_mvlv_trafo(597, "semi-urban")[1] == 1
    feeder = {}
    for area_type in ("semi-urban", "urban"):
        grid_data = _two_station_mesh(area_type)
        size_lv_cables(grid_data)
        lines = grid_data.lv_data.lv_lines.set_index("dave_name")
        feeder[area_type] = int(lines.at["J0_J1", "parallel"])
    assert feeder["urban"] > feeder["semi-urban"] >= 2


def test_a_section_laid_in_parallel_counts_once_per_cable():
    # DSO reference lengths count each physical cable, so two cables of 100 m are 200 m
    lines = pd.DataFrame({"length_km": [0.1, 0.1, 0.05], "parallel": [2, None, 1]})
    assert cable_length_km(lines).tolist() == pytest.approx([0.2, 0.1, 0.05])
    assert cable_length_km(lines[["length_km"]]).sum() == pytest.approx(0.25)
