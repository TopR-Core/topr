"""Where the MV level takes its MV/LV substations from."""

import geopandas as gpd
import pytest
from pandas import DataFrame
from shapely.geometry import Point

from topr_core.components.substations import create_mv_lv_substations
from topr_core.dave_structure import create_empty_dataset


def _grid_data(power_levels):
    grid_data = create_empty_dataset()
    grid_data.target_input = DataFrame(
        {"typ": "postalcode", "data": [["53604"]], "power_levels": [power_levels]}
    )
    return grid_data


def test_an_mv_only_run_without_a_station_file_asks_for_the_lv_level():
    with pytest.raises(ValueError, match="mvlv_substation_file"):
        create_mv_lv_substations(_grid_data(["mv"]))


def test_an_lv_level_that_placed_no_station_leaves_the_mv_level_without_one():
    with pytest.warns(UserWarning, match="placed no MV/LV substation"):
        stations = create_mv_lv_substations(_grid_data(["lv", "mv"]))
    assert stations.empty


def test_the_lv_runs_stations_are_read_from_the_file(tmp_path):
    path = tmp_path / "substations_mv_lv.geojson"
    gpd.GeoDataFrame(
        {"dave_name": ["substation_6_0"]}, geometry=[Point(7.2, 50.6)], crs="EPSG:4326"
    ).to_file(path)
    grid_data = _grid_data(["mv"])
    grid_data.mvlv_substation_file = path

    stations = create_mv_lv_substations(grid_data)

    assert list(stations["dave_name"]) == ["substation_6_0"]
    assert list(grid_data.components_power.substations.mv_lv["dave_name"]) == ["substation_6_0"]
