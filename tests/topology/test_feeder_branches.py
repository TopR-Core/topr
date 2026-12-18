# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

from types import SimpleNamespace

from geopandas import GeoDataFrame
from geopandas import GeoSeries
from shapely.geometry import LineString
from shapely.geometry import Point

from topr_core.topology.lv_subgrid_clustering import create_feeder_branches


def _station_with_two_streets():
    """A station S 4 m from its road node C, a 40 m street east of C and a 2 m street north of
    it, shorter than the tap distance, each of its own cable type. Built in metres, handed over
    in lon/lat like the pipeline does."""
    x0, y0 = 4200000.0, 3000000.0
    pts = {"S": (x0 - 4, y0), "C": (x0, y0), "east": (x0 + 40, y0), "north": (x0, y0 + 2)}

    def lonlat(geoms):
        return list(GeoSeries(geoms, crs="EPSG:3035").to_crs("EPSG:4326"))

    names = ["C", "east", "north"]
    nodes = GeoDataFrame(
        {"dave_name": names, "node_type": "road_junction", "segment_id": 0.0},
        geometry=lonlat([Point(pts[n]) for n in names]),
        crs="EPSG:4326",
    )
    ends = [("S", "C"), ("C", "east"), ("C", "north")]
    lines = GeoDataFrame(
        {
            "dave_name": ["line_substation_0.0", "road_east", "road_north"],
            "line_type": ["substation_connection", "line_connections", "line_connections"],
            "from_bus": [f for f, _ in ends],
            "to_bus": [t for _, t in ends],
            "length_km": [LineString([pts[f], pts[t]]).length / 1000 for f, t in ends],
            "std_type": [None, "NAYY 4x150 SE", "NAYY 4x240 SE"],
            "segment_id": 0.0,
        },
        geometry=lonlat([LineString([pts[f], pts[t]]) for f, t in ends]),
        crs="EPSG:4326",
    )
    stations = GeoDataFrame(
        {"dave_name": ["S"]}, geometry=lonlat([Point(pts["S"])]), crs="EPSG:4326"
    )
    return SimpleNamespace(
        lv_data=SimpleNamespace(lv_lines=lines, lv_nodes=nodes),
        components_power=SimpleNamespace(substations=SimpleNamespace(mv_lv=stations)),
    )


def test_a_station_cable_is_laid_like_the_street_cable_it_leads_into():
    # the station's cable to each tap is the first metres of that street's feeder: the 40 m
    # street is tapped 2.5 m along, the 2 m one is reached directly
    grid_data = _station_with_two_streets()
    create_feeder_branches(grid_data)
    lines = grid_data.lv_data.lv_lines
    station = lines[lines["line_type"] == "substation_connection"].set_index("to_bus")
    assert set(station.index) == {"C_t0", "north"}
    assert station.loc["C_t0", "std_type"] == "NAYY 4x150 SE"
    assert station.loc["north", "std_type"] == "NAYY 4x240 SE"
