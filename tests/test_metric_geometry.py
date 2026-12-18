# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

"""
Nearest-neighbour and distance computations must work on the ground, not on lon/lat.

At 50.6 deg N a degree of longitude is about 0.64 of a degree of latitude, so the
fixtures below place a bus 0.009 deg north (about 1.0 km) and one 0.012 deg east (about
0.85 km) of the origin: by lon/lat the north one is nearer, on the ground the east one.
"""

import pytest
from geopandas import GeoDataFrame
from shapely.geometry import Point

from topr_core.components.substations import create_hv_mv_substations
from topr_core.components.transformers import _nearest_bus
from topr_core.dave_structure import create_empty_dataset
from topr_core.toolbox import voronoi
from topr_core.topology.lv_subgrid_clustering import _distance_km

ORIGIN = Point(7.0, 50.6)
NORTH = Point(7.0, 50.609)
EAST = Point(7.012, 50.6)


def _buses():
    return GeoDataFrame(
        {"dave_name": ["north", "east"], "node_type": "road_junction"},
        geometry=[NORTH, EAST],
        crs="EPSG:4326",
    )


def test_nearest_bus_is_nearest_on_the_ground():
    assert _nearest_bus(ORIGIN, _buses()) == "east"


def test_voronoi_cells_are_equidistant_on_the_ground():
    cells = voronoi(_buses()[["dave_name", "geometry"]])
    assert cells.crs == "EPSG:4326"
    assert cells[cells.contains(ORIGIN)].dave_name.tolist() == ["east"]


def test_distance_km():
    assert _distance_km(ORIGIN, NORTH) == pytest.approx(1.0, abs=0.01)
    assert _distance_km(ORIGIN, EAST) == pytest.approx(0.848, abs=0.01)


def test_substation_file_is_reprojected(tmp_path):
    # a file in a projected CRS used to be relabelled as lon/lat, keeping metre coordinates
    path = tmp_path / "hvmv.geojson"
    GeoDataFrame({"id": [1]}, geometry=[ORIGIN], crs="EPSG:4326").to_crs("EPSG:25832").to_file(path)
    grid_data = create_empty_dataset()
    grid_data.hvmv_substation_file = path
    subs = create_hv_mv_substations(grid_data)
    assert subs.crs == "EPSG:4326"
    assert subs.geometry.iloc[0].distance(ORIGIN) < 1e-6


def test_snap_to_lines_lands_exactly_on_a_long_road():
    # a point found on a long road in metres drifts off the lon/lat road when projected
    # back, beyond the 1e-8 deg tolerance used to split roads at nodes
    from geopandas import GeoSeries
    from shapely.geometry import LineString

    from topr_core.geography.geo_utils import snap_to_lines

    road = GeoSeries([LineString([(7.0, 50.6), (7.007, 50.603)])], crs="EPSG:4326")
    road_m = road.to_crs("EPSG:3035").iloc[0]
    midpoint = GeoSeries([road_m.interpolate(0.5, normalized=True)], crs="EPSG:3035")
    drifted = midpoint.to_crs("EPSG:4326")
    assert drifted.iloc[0].distance(road.iloc[0]) > 1e-8
    snapped = snap_to_lines(drifted, road)
    assert snapped.iloc[0].distance(road.iloc[0]) < 1e-12
    assert snapped.iloc[0].distance(drifted.iloc[0]) < 1e-7
