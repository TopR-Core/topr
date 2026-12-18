# Copyright (c) 2022-2024 by Fraunhofer Institute for Energy Economics and Energy System Technology (IEE)
# Kassel and individual contributors (see AUTHORS file for details).
# All rights reserved.
# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

from pathlib import Path
from types import SimpleNamespace

import pytest
from geopandas import GeoDataFrame
from geopandas import read_file
from shapely.geometry import LineString
from shapely.geometry import Point

from topr_core import create_grid
from topr_core.topology.low_voltage import drop_duplicate_lv_lines


@pytest.mark.usefixtures("offline_osm")
def test_lv_topo():
    """
    This test checks the low voltage topology generation based on an own polygon
    for the grid area. OSM data comes from tests/fixtures/osm_cache (see offline_osm).
    """
    """
    # load example dave dataset
    grid_data = from_json(Path(__file__).resolve().parents[1] / "dave_dataset.json")
    # save lv data for validation
    lv_nodes_len = len(grid_data.lv_data.lv_nodes)
    lv_lines_len = len(grid_data.lv_data.lv_lines)
    # delete disturbing data
    grid_data.lv_data.lv_nodes = GeoDataFrame()
    grid_data.lv_data.lv_lines = GeoDataFrame()
    grid_data.mv_data.mv_nodes = GeoDataFrame()
    grid_data.components_power.transformers.mv_lv = GeoDataFrame()
    # calculated lv_data
    create_lv_topology(grid_data)
    # compare size of the original lv data and the new calculated
    # Es kommen falsche Anzahlen für knoten und leitungen raus
    """
    # test own polygon
    # Hertingshausen is a part from the Town Baunatal. (ca. 500 relevant Buildings)
    own_area_path = Path(__file__).resolve().parents[2] / "examples" / "example_geodata.gpkg"
    own_area_polygon = read_file(own_area_path, layer="hertingshausen").iloc[0].geometry
    # run topology generation
    grid_data = create_grid(
        own_area=own_area_polygon,
        # grid level parameters
        power_levels=["lv"],
        # power grid components
        transformers=False,
        loads=False,
        save_data=False,
    )
    # check results
    assert not grid_data.area.empty, "No area was defined."
    assert not grid_data.buildings.commercial.empty, "No commercial building data were collected."
    assert not grid_data.buildings.residential.empty, "No residential building data were collected."
    assert not grid_data.roads.roads.empty, "No road data data were collected."
    assert not grid_data.roads.road_junctions.empty, (
        "No road junctions was calculated and returned."
    )
    assert not grid_data.landuse.empty, "No landuse data data were collected."
    assert not grid_data.lv_data.lv_nodes.empty, "No low voltage nodes were generated."
    assert not grid_data.lv_data.lv_lines.empty, "No low voltage lines were generated."
    assert not grid_data.components_power.substations.mv_lv.empty, (
        "No mv/lv substation data were collected."
    )


def _cables_and_switches(cables, switches):
    """lv_lines of cables (name, from, to, feeder, km) and lv_switches (name, bus, target, line)."""
    lines = GeoDataFrame(
        [
            {
                "dave_name": name,
                "from_bus": a,
                "to_bus": b,
                "feeder_id": feeder,
                "length_km": km,
                "geometry": LineString([(0, 0), (km, 0)]),
            }
            for name, a, b, feeder, km in cables
        ],
        crs="EPSG:4326",
    )
    rows = GeoDataFrame(
        [
            {"dave_name": n, "bus": a, "target_bus": b, "line": line, "geometry": Point(0, 0)}
            for n, a, b, line in switches
        ],
        crs="EPSG:4326",
    )
    return SimpleNamespace(lv_data=SimpleNamespace(lv_lines=lines, lv_switches=rows))


def test_each_switch_stays_on_its_cable_when_the_lines_are_named_afresh():
    # a crossroads distributor x with a feeder's cable to y and, laid beside it, the parallel
    # cable of the feeder's second branch, each with a switch of its own at x; and a road that
    # OSM draws twice within one feeder, from x to z, with a switch on the longer copy
    grid_data = _cables_and_switches(
        [
            ("cable", "x", "y", "f", 0.008),
            ("cable_par", "x", "y", "f_b0", 0.013),
            ("road", "x", "z", "f", 0.010),
            ("road_again", "z", "x", "f", 0.012),
        ],
        [
            ("sw_cable", "x", "y", "cable"),
            ("sw_par", "x", "y", "cable_par"),
            ("sw_road", "x", "z", "road_again"),
        ],
    )
    drop_duplicate_lv_lines(grid_data)
    lines = grid_data.lv_data.lv_lines.set_index("dave_name")
    # the road's copy goes, the parallel cable stays, and every line is named afresh
    assert sorted(lines.length_km) == [0.008, 0.010, 0.013]
    assert all(name.startswith("line_7_") for name in lines.index)
    on = grid_data.lv_data.lv_switches.set_index("dave_name").line
    km = {switch: lines.length_km[line] for switch, line in on.items()}
    # each switch on its own cable; the one on the copy on the road kept for it
    assert km == {"sw_cable": 0.008, "sw_par": 0.013, "sw_road": 0.010}


if __name__ == "__main__":
    pytest.main([__file__, "-xs"])
