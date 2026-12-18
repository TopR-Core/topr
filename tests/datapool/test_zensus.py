"""The Zensus 2022 household grid: reading it, and sharing a cell's households among the
residential buildings in it."""

import io
import pathlib
import zipfile
from types import SimpleNamespace

import geopandas as gpd
import pandas as pd
import pytest
import requests
from shapely.geometry import Point
from shapely.geometry import box

from topr_core.analysis import aggregation
from topr_core.analysis.aggregation import estimate_building_peaks
from topr_core.analysis.aggregation import households_from_census
from topr_core.components.substations import create_mv_customer_stations
from topr_core.datapool import zensus
from topr_core.settings import dave_settings

X, Y = 4200000, 3000000  # a census cell's lower left corner, EPSG:3035
CELL = (X + 50, Y + 50)  # and its centre, as the census gives it


def _points(*xy):
    return gpd.GeoSeries([Point(p) for p in xy], crs="EPSG:3035")


def _cells(*rows):
    return pd.DataFrame(rows, columns=["x", "y", "households"])


def test_a_cells_households_are_shared_by_floor_area():
    points = _points((X + 10, Y + 10), (X + 60, Y + 60), (X + 90, Y + 20))
    held = households_from_census(points, pd.Series([300.0, 100.0, 100.0]), _cells((*CELL, 10)))
    assert held.tolist() == [6, 2, 2]


def test_the_buildings_of_a_cell_hold_exactly_its_households():
    # 10 over three equal buildings: 3.33 each, and the remaining one goes to the first
    points = _points((X + 10, Y + 10), (X + 60, Y + 60), (X + 90, Y + 20))
    held = households_from_census(points, pd.Series([100.0] * 3), _cells((*CELL, 10)))
    assert held.tolist() == [4, 3, 3]


def test_each_building_shares_in_its_own_cell():
    points = _points((X + 10, Y + 10), (X + 110, Y + 10), (X + 150, Y + 90))
    cells = _cells((*CELL, 5), (CELL[0] + 100, CELL[1], 9))
    held = households_from_census(points, pd.Series([100.0, 100.0, 200.0]), cells)
    assert held.tolist() == [5, 3, 6]


def test_a_building_in_a_cell_without_households_holds_none():
    held = households_from_census(
        _points((X + 150, Y + 50)), pd.Series([500.0]), _cells((*CELL, 10))
    )
    assert held.tolist() == [0]


def test_a_residential_building_gets_its_share_of_the_cell(monkeypatch):
    # a house of 20 x 20 m (building=yes) and apartments of 20 x 40 m, floors unmapped (2)
    monkeypatch.setattr(aggregation, "read_zensus_households", lambda: _cells((*CELL, 12)))
    buildings = gpd.GeoDataFrame(
        {"building": ["yes", "apartments"], "building:levels": [None, None]},
        geometry=[box(X + 10, Y + 10, X + 30, Y + 30), box(X + 50, Y + 10, X + 70, Y + 50)],
        crs="EPSG:3035",
    ).to_crs(dave_settings["crs_main"])
    nodes = gpd.GeoDataFrame(
        {
            "dave_name": ["a", "b"],
            "node_type": "building_connection",
            "building": ["yes", "apartments"],
        },
        geometry=[Point(X + 20, Y + 10), Point(X + 60, Y + 10)],  # on the walls facing the road
        crs="EPSG:3035",
    ).to_crs(dave_settings["crs_main"])
    grid_data = SimpleNamespace(
        buildings=SimpleNamespace(residential=buildings, commercial=gpd.GeoDataFrame()),
        households="zensus",
    )
    census = aggregation._estimate_building_peaks(grid_data, nodes)
    assert census.n_households.tolist() == [4, 8]
    assert census.peak_kw.tolist() == [4 * 14.5, 8 * 14.5]
    # from the buildings alone: building=yes is one household, the apartments 1600 m2 / 80 m2
    grid_data.households = "osm"
    assert aggregation._estimate_building_peaks(grid_data, nodes).n_households.tolist() == [1, 20]


def _archive(rows):
    csv = "GITTER_ID_100m;x_mp_100m;y_mp_100m;Insgesamt_Haushalte;1_Person\r\n" + rows
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(zensus._CSV, csv.encode("utf-8"))
    return buffer.getvalue()


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setitem(dave_settings, "zensus_cache_dir", tmp_path)
    return tmp_path


def test_the_grid_is_downloaded_once_and_kept(cache, monkeypatch):
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        rows = "CRS3035RES100mN3000000E4200000;4200050;3000050;7;7\r\n"
        rows += "CRS3035RES100mN3000000E4200100;4200150;3000050;–;–\r\n"  # –: zero, or set to it
        return SimpleNamespace(content=_archive(rows), raise_for_status=lambda: None)

    monkeypatch.setattr(requests, "get", get)
    first = zensus.read_zensus_households()
    assert first.to_dict("list") == {
        "x": [4200050, 4200150],
        "y": [3000050, 3000050],
        "households": [7, 0],
    }
    assert zensus.read_zensus_households().equals(first)
    assert len(calls) == 1


def test_an_unreachable_host_falls_back_with_a_warning(cache, monkeypatch):
    def get(url, **kwargs):
        raise requests.ConnectionError("unreachable")

    monkeypatch.setattr(requests, "get", get)
    with pytest.warns(UserWarning, match="estimated from the buildings"):
        assert zensus.read_zensus_households() is None
    assert not list(cache.iterdir())  # nothing half written to be taken for the grid later


def test_a_corrupt_copy_falls_back_with_a_warning(cache):
    (cache / zensus._PARQUET).write_bytes(b"not parquet")
    with pytest.warns(UserWarning, match="delete the file"):
        assert zensus.read_zensus_households() is None


def test_a_building_counts_in_the_cell_it_stands_in(monkeypatch):
    # most of it in the cell above, its wall facing the road in the cell below
    monkeypatch.setattr(
        aggregation, "read_zensus_households", lambda: _cells((CELL[0], CELL[1] + 100, 6))
    )
    buildings = gpd.GeoDataFrame(
        {"building": ["apartments"], "building:levels": [None]},
        geometry=[box(X + 50, Y + 80, X + 70, Y + 160)],
        crs="EPSG:3035",
    ).to_crs(dave_settings["crs_main"])
    nodes = gpd.GeoDataFrame(
        {"dave_name": ["a"], "node_type": "building_connection", "building": ["apartments"]},
        geometry=[Point(X + 60, Y + 80)],
        crs="EPSG:3035",
    ).to_crs(dave_settings["crs_main"])
    grid_data = SimpleNamespace(
        buildings=SimpleNamespace(residential=buildings, commercial=gpd.GeoDataFrame()),
        households="zensus",
    )
    assert aggregation._estimate_building_peaks(grid_data, nodes).n_households.tolist() == [6]


def test_an_interrupted_write_leaves_no_grid_behind(cache, monkeypatch):
    def get(url, **kwargs):
        rows = "CRS3035RES100mN3000000E4200000;4200050;3000050;7;7\r\n"
        return SimpleNamespace(content=_archive(rows), raise_for_status=lambda: None)

    def write_and_fail(self, path, *args, **kwargs):
        pathlib.Path(path).write_bytes(b"PAR1 half a file")
        raise OSError("disk full")

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(pd.DataFrame, "to_parquet", write_and_fail)
    with pytest.warns(UserWarning, match="estimated from the buildings"):
        assert zensus.read_zensus_households() is None
    assert not (cache / zensus._PARQUET).exists()


@pytest.mark.parametrize(
    "content",
    [
        b"<html>an error page served with status 200</html>",
        "zip without the CSV",
        "unparseable count",
    ],
    ids=["not a ZIP", "renamed CSV", "unparseable count"],
)
def test_a_changed_download_falls_back_with_a_warning(cache, monkeypatch, content):
    if content == "zip without the CSV":
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("Zensus2022_renamed.csv", "x")
        content = buffer.getvalue()
    elif content == "unparseable count":
        content = _archive("CRS3035RES100mN3000000E4200000;4200050;3000050;sieben;7\r\n")

    def get(url, **kwargs):
        return SimpleNamespace(content=content, raise_for_status=lambda: None)

    monkeypatch.setattr(requests, "get", get)
    with pytest.warns(UserWarning, match="estimated from the buildings"):
        assert zensus.read_zensus_households() is None


def test_a_cell_cut_by_the_area_counts_with_its_share_inside():
    # the area ends 30 m into the cell: its buildings outside are not in the grid, and the
    # cell's households are taken as spread evenly over it, so the inside holds 30 % of them
    points = _points((X + 10, Y + 50))
    area = box(X - 1000, Y - 1000, X + 30, Y + 1000)
    held = households_from_census(points, pd.Series([100.0]), _cells((*CELL, 20)), area=area)
    assert held.tolist() == [6]


def test_the_target_area_cuts_the_census_cells(monkeypatch):
    # the area ends halfway across the cell: half of its 12 households are the area's
    monkeypatch.setattr(aggregation, "read_zensus_households", lambda: _cells((*CELL, 12)))
    buildings = gpd.GeoDataFrame(
        {"building": ["apartments"], "building:levels": [None]},
        geometry=[box(X + 10, Y + 10, X + 40, Y + 40)],
        crs="EPSG:3035",
    ).to_crs(dave_settings["crs_main"])
    nodes = gpd.GeoDataFrame(
        {"dave_name": ["a"], "node_type": "building_connection", "building": ["apartments"]},
        geometry=[Point(X + 20, Y + 10)],
        crs="EPSG:3035",
    ).to_crs(dave_settings["crs_main"])
    area = gpd.GeoDataFrame(geometry=[box(X - 500, Y - 500, X + 50, Y + 500)], crs="EPSG:3035")
    grid_data = SimpleNamespace(
        buildings=SimpleNamespace(residential=buildings, commercial=gpd.GeoDataFrame()),
        households="zensus",
        area=area.to_crs(dave_settings["crs_main"]),
    )
    assert aggregation._estimate_building_peaks(grid_data, nodes).n_households.tolist() == [6]


def test_a_building_keeps_its_households_when_a_neighbour_leaves_for_mv(monkeypatch):
    # one cell of 200 households: apartments of 2,000 m2 floor area hold 182 of them and become
    # an MV customer, a house of 200 m2 holds 18 and keeps them when the LV grid is estimated
    # again after clustering, instead of taking all 200
    monkeypatch.setattr(aggregation, "read_zensus_households", lambda: _cells((*CELL, 200)))
    monkeypatch.setitem(dave_settings, "mv_customer_min_kw", 200)
    buildings = gpd.GeoDataFrame(
        {"building": ["apartments", "house"], "building:levels": ["2", "2"]},
        geometry=[box(X + 10, Y + 10, X + 30, Y + 60), box(X + 60, Y + 10, X + 70, Y + 20)],
        crs="EPSG:3035",
    ).to_crs(dave_settings["crs_main"])
    nodes = gpd.GeoDataFrame(
        {
            "dave_name": ["a", "b"],
            "node_type": "building_connection",
            "building": ["apartments", "house"],
        },
        geometry=[Point(X + 20, Y + 10), Point(X + 65, Y + 10)],
        crs="EPSG:3035",
    ).to_crs(dave_settings["crs_main"])
    grid_data = SimpleNamespace(
        buildings=SimpleNamespace(residential=buildings, commercial=gpd.GeoDataFrame()),
        lv_data=SimpleNamespace(
            lv_nodes=nodes, lv_lines=pd.DataFrame(columns=["from_bus", "to_bus"])
        ),
        components_power=SimpleNamespace(substations=SimpleNamespace()),
        households="zensus",
    )
    estimate_building_peaks(grid_data)
    create_mv_customer_stations(grid_data)
    estimate_building_peaks(grid_data)
    assert grid_data.components_power.substations.mv_customer.n_households.tolist() == [182]
    assert grid_data.lv_data.lv_nodes.n_households.tolist() == [18]
