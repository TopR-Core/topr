# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

from types import SimpleNamespace

import numpy as np
from geopandas import GeoDataFrame
from geopandas import GeoSeries
from shapely.geometry import LineString
from shapely.geometry import Point

from topr_core.topology.lv_subgrid_clustering import add_busbar_terminals

X0, Y0 = 4200000.0, 3000000.0


def _lonlat(geoms):
    return GeoSeries(geoms, crs="EPSG:3035").to_crs("EPSG:4326")


def _station():
    """Station S with three cables: two east along one street, the second drawn 0.35 m to its
    left as in a shared trench, and one north-east to a distributor K. From K a cable goes on
    east behind an open switch, and one north."""
    pts = {
        "S": (X0, Y0),
        "a": (X0 + 100, Y0),
        "b": (X0 + 200, Y0),
        "K": (X0 + 60, Y0 + 60),
        "c": (X0 + 160, Y0 + 60),
        "d": (X0 + 60, Y0 + 160),
    }
    cables = [
        ("east", "substation_connection", "S", "a", [pts["S"], pts["a"]]),
        (
            "east_2",
            "substation_connection",
            "S",
            "b",
            [pts["S"], (X0, Y0 + 0.35), (X0 + 100, Y0 + 0.35), pts["b"]],
        ),
        ("north_east", "substation_connection", "S", "K", [pts["S"], pts["K"]]),
        ("k_east", "line_connections", "K", "c", [pts["K"], pts["c"]]),
        ("k_north", "line_connections", "K", "d", [pts["K"], pts["d"]]),
    ]
    lines = GeoDataFrame(
        {
            "dave_name": [c[0] for c in cables],
            "line_type": [c[1] for c in cables],
            "from_bus": [c[2] for c in cables],
            "to_bus": [c[3] for c in cables],
            "length_km": [LineString(c[4]).length / 1000 for c in cables],
        },
        geometry=_lonlat([LineString(c[4]) for c in cables]),
        crs="EPSG:4326",
    )
    names = ["a", "b", "K", "c", "d"]
    nodes = GeoDataFrame(
        {
            "dave_name": names,
            "node_type": ["road_junction"] * 2 + ["cable_distributor"] + ["road_junction"] * 2,
            "cable_dist_type": [None, None, "open_point", None, None],
        },
        geometry=_lonlat([Point(pts[n]) for n in names]),
        crs="EPSG:4326",
    )
    stations = GeoDataFrame(
        {"dave_name": ["S"]}, geometry=_lonlat([Point(pts["S"])]), crs="EPSG:4326"
    )
    switches = GeoDataFrame(
        {"dave_name": ["sw"], "bus": ["K"], "target_bus": ["c"], "line": ["k_east"]},
        geometry=_lonlat([Point(pts["K"])]),
        crs="EPSG:4326",
    )
    switches["closed"] = False
    return SimpleNamespace(
        lv_data=SimpleNamespace(lv_lines=lines, lv_nodes=nodes, lv_switches=switches),
        components_power=SimpleNamespace(substations=SimpleNamespace(mv_lv=stations)),
    )


def test_cables_enter_the_busbar_side_by_side():
    grid_data = _station()
    before = grid_data.lv_data.lv_lines.copy()
    assert add_busbar_terminals(grid_data) == 2
    lines = grid_data.lv_data.lv_lines
    busbars = grid_data.lv_data.lv_busbars.set_index("bus")
    assert busbars.n_cables.to_dict() == {"S": 3, "K": 3}

    metric = lines.set_index("dave_name").geometry.to_crs("EPSG:3035")
    bar = busbars.geometry.to_crs("EPSG:3035")["S"]
    starts = {n: Point(metric[n].coords[0]) for n in ("east", "east_2", "north_east")}
    # every cable ends on the busbar, 0.35 m from its neighbour, in the order it leaves in:
    # east, then its trench neighbour on the left, then north-east
    assert all(bar.distance(p) < 1e-6 for p in starts.values())
    along = [bar.project(starts[n]) for n in ("east", "east_2", "north_east")]
    assert np.allclose(np.diff(sorted(along)), 0.35, atol=1e-3)
    assert along == sorted(along) or along == sorted(along, reverse=True)
    # the busbar lies across the cables' main direction, centred on the station point (up to
    # the projection round trip, which older PROJ versions do to about a millimetre)
    assert abs(bar.length - 0.7) < 1e-3
    assert bar.centroid.distance(Point(X0, Y0)) < 1e-2
    assert len({tuple(np.round(p.coords[0], 6)) for p in starts.values()}) == 3
    assert not any(
        metric[a].intersects(metric[b])
        for a, b in [("east", "east_2"), ("east", "north_east"), ("east_2", "north_east")]
    )

    # the open switch at K sits on its cable's terminal there
    k_east_end = Point(lines.set_index("dave_name").geometry["k_east"].coords[0])
    assert grid_data.lv_data.lv_switches.geometry.iloc[0].distance(k_east_end) < 1e-12

    # only the drawing changes
    assert lines[["from_bus", "to_bus", "length_km"]].equals(
        before[["from_bus", "to_bus", "length_km"]]
    )
    for (_, old), (_, new) in zip(before.iterrows(), lines.iterrows(), strict=True):
        if new.to_bus not in ("K",):
            assert new.geometry.coords[-1] == old.geometry.coords[-1]
