# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

from types import SimpleNamespace

import pytest
from geopandas import GeoDataFrame
from geopandas import GeoSeries
from shapely.geometry import LineString
from shapely.geometry import Point

from topr_core.topology.lv_subgrid_clustering import split_station_feeders


def _feeder(station_cable_m):
    """A station, its cable to the tap, a 160 m street, a large customer at the end of it and
    a house at the tap. Built in metres, handed over in lon/lat like the pipeline does."""
    x0, y0 = 4200000.0, 3000000.0
    pts = {
        "S": (x0, y0),
        "tap": (x0 + station_cable_m, y0),
        "a": (x0 + station_cable_m + 160, y0),
        "big": (x0 + station_cable_m + 160, y0 + 10),
        "house": (x0 + station_cable_m, y0 + 10),
    }

    def lonlat(geoms):
        return list(GeoSeries(geoms, crs="EPSG:3035").to_crs("EPSG:4326"))

    names = ["tap", "a", "big", "house"]
    nodes = GeoDataFrame(
        {
            "dave_name": names,
            "node_type": ["road_junction", "service_node"] + ["building_connection"] * 2,
            "peak_kw": [None, None, 300.0, 30.0],
            "n_households": [None, None, 10, 1],
            "feeder_id": "0.0_0",
            "segment_id": 0.0,
        },
        geometry=lonlat([Point(pts[n]) for n in names]),
        crs="EPSG:4326",
    )
    ends = [("S", "tap"), ("tap", "a"), ("big", "a"), ("house", "tap")]
    lines = GeoDataFrame(
        {
            "dave_name": ["sc", "road", "svc_big", "svc_house"],
            "line_type": [
                "substation_connection",
                "line_connections",
                "line_buildings",
                "line_buildings",
            ],
            "from_bus": [f for f, _ in ends],
            "to_bus": [t for _, t in ends],
            "length_km": [LineString([pts[f], pts[t]]).length / 1000 for f, t in ends],
            "feeder_id": "0.0_0",
            "segment_id": 0.0,
        },
        geometry=lonlat([LineString([pts[f], pts[t]]) for f, t in ends]),
        crs="EPSG:4326",
    )
    return SimpleNamespace(lv_data=SimpleNamespace(lv_lines=lines, lv_nodes=nodes))


@pytest.mark.parametrize(("station_cable_m", "dedicated"), [(10, 1), (200, 0)])
def test_dedicated_distance_counts_from_the_busbar(station_cable_m, dedicated):
    # the customer is 170 m beyond the tap; with a 200 m station cable it is 370 m from the
    # busbar, beyond lv_dedicated_feeder_max_m (250 m), and keeps sharing the street cable
    grid_data = _feeder(station_cable_m)
    counts = split_station_feeders(grid_data)
    assert counts["dedicated"] == dedicated
