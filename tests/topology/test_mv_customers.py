# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

from types import SimpleNamespace

import pytest
from geopandas import GeoDataFrame
from geopandas import GeoSeries
from shapely.geometry import LineString
from shapely.geometry import Point
from shapely.geometry import box

from topr_core.components.substations import create_mv_customer_stations
from topr_core.settings import dave_settings

X0, Y0 = 4200000.0, 3000000.0


def _lonlat(geoms):
    return GeoSeries(geoms, crs="EPSG:3035").to_crs("EPSG:4326")


def _area():
    """Four buildings on one street, each with a service line to its own point on the street:
    two apartment blocks of 80 and 40 households and two shops of 250 and 150 kW."""
    names = ["flats_80", "flats_40", "market", "shop"]
    walls = [Point(X0 + 50 * i, Y0 + 10) for i in range(4)]
    street = [Point(X0 + 50 * i, Y0) for i in range(4)]
    nodes = GeoDataFrame(
        {
            "dave_name": names + [f"s{i}" for i in range(4)],
            "node_type": ["building_connection"] * 4 + ["service_node"] * 4,
            "building": ["apartments", "apartments", "retail", "retail"] + [None] * 4,
            "n_households": [80, 40, 0, 0] + [0] * 4,
            "peak_kw": [80 * 30, 40 * 30, 250, 150] + [0] * 4,
        },
        geometry=_lonlat(walls + street),
    )
    lines = GeoDataFrame(
        {
            "dave_name": [f"svc_{n}" for n in names] + ["road"],
            "line_type": ["line_buildings"] * 4 + ["line_connections"],
            "from_bus": [*names, "s0"],
            "to_bus": [f"s{i}" for i in range(4)] + ["s3"],
        },
        geometry=_lonlat(
            [LineString([w, s]) for w, s in zip(walls, street, strict=True)]
            + [LineString([street[0], street[3]])]
        ),
    )
    shops = GeoDataFrame(
        {"name": ["Markt", None]},
        geometry=_lonlat(
            [box(X0 + 90, Y0 + 10, X0 + 110, Y0 + 30), box(X0 + 140, Y0 + 10, X0 + 160, Y0 + 30)]
        ),
    )
    flats = GeoDataFrame(
        {"name": [None, None]},
        geometry=_lonlat(
            [box(X0 - 10, Y0 + 10, X0 + 10, Y0 + 30), box(X0 + 40, Y0 + 10, X0 + 60, Y0 + 30)]
        ),
    )
    return SimpleNamespace(
        lv_data=SimpleNamespace(lv_nodes=nodes, lv_lines=lines),
        buildings=SimpleNamespace(residential=flats, commercial=shops),
        components_power=SimpleNamespace(substations=SimpleNamespace(mv_customer=GeoDataFrame([]))),
    )


def test_large_customers_leave_the_lv_grid():
    grid_data = _area()
    wall = grid_data.lv_data.lv_nodes.geometry.iloc[2]
    create_mv_customer_stations(grid_data)
    customers = grid_data.components_power.substations.mv_customer
    # the threshold is on a building's own coincident peak: 80 households at 30 kW installed
    # each come to about 250 kW, 40 households to about 150 kW and stay on LV
    assert list(customers.building_node) == ["flats_80", "market"]
    assert list(customers.dave_name) == ["mv_customer_0", "mv_customer_1"]
    assert customers.sim_kw.tolist() == pytest.approx([252, 250], abs=1)
    assert customers.name.tolist()[1] == "Markt"
    # the station sits where the building was connected
    assert customers.geometry.iloc[1].equals(wall)
    lv_nodes, lv_lines = grid_data.lv_data.lv_nodes, grid_data.lv_data.lv_lines
    assert set(lv_nodes.dave_name) == {"flats_40", "shop", "s0", "s1", "s2", "s3"}
    assert set(lv_lines.dave_name) == {"svc_flats_40", "svc_shop", "road"}


@pytest.mark.parametrize(("threshold", "moved"), [(150, 3), (None, 0)])
def test_mv_customer_threshold_is_a_setting(monkeypatch, threshold, moved):
    monkeypatch.setitem(dave_settings, "mv_customer_min_kw", threshold)
    grid_data = _area()
    create_mv_customer_stations(grid_data)
    assert len(grid_data.components_power.substations.mv_customer) == moved
    assert len(grid_data.lv_data.lv_nodes) == 8 - moved
