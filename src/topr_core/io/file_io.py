# Copyright (c) 2022-2024 by Fraunhofer Institute for Energy Economics and Energy System Technology (IEE)
# Kassel and individual contributors (see AUTHORS file for details).
# All rights reserved.
# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.


import json
from copy import deepcopy
from functools import partial
from json import dumps as json_dumps
from json import loads as json_loads
from pathlib import Path

import pandapower.file_io as pp_io
from geopandas import GeoDataFrame
from geopandas import GeoSeries
from pandapower.file_io import from_json as from_json_pp
from pandas import DataFrame
from pandas import HDFStore
from pandas import concat
from shapely.geometry import LineString
from shapely.geometry import MultiLineString
from shapely.geometry import Point
from shapely.geometry import Polygon
from shapely.wkb import dumps
from shapely.wkb import loads

from topr_core.dave_structure import create_empty_dataset
from topr_core.dave_structure import davestructure
from topr_core.io.convert_format import change_empty_gpd
from topr_core.io.convert_format import wkb_to_wkt
from topr_core.io.convert_format import wkt_to_wkb
from topr_core.io.io_utils import DAVEJSONDecoder
from topr_core.io.io_utils import DAVEJSONEncoder
from topr_core.io.io_utils import FromSerializableRegistry
from topr_core.io.io_utils import dave_hook
from topr_core.io.io_utils import decrypt_string
from topr_core.io.io_utils import encrypt_string
from topr_core.io.io_utils import isinstance_partial
from topr_core.settings import dave_settings


def safe_to_json(net, filename, encryption_key=None, store_index_names=True):
    # identisch zu Original, aber indent als String
    json_string = json.dumps(net, cls=pp_io.PPJSONEncoder, indent="  ")
    if encryption_key is not None:
        json_string = pp_io.encrypt_string(json_string, encryption_key)
    if filename is None:
        return json_string
    if hasattr(filename, "write"):
        filename.write(json_string)
    else:
        with Path(filename).open("w") as f:
            f.write(json_string)


pp_io.to_json = safe_to_json


# --- JSON
def from_json(file_path, encryption_key=None):
    """
    Load a dave dataset from a JSON file.

    INPUT:
        **file_path** (str ) - absoulut path where the JSON file will be stored. If None is given \
            the function returns only a JSON string
        **encrytion_key** (string, None) - If given, the DAVE dataset is stored as an encrypted \
            json string
    OUTPUT:
        **file** (json) - the DAVE dataset in JSON format

    """
    if hasattr(file_path, "read"):
        json_string = file_path.read()
    elif not Path(file_path).is_file():
        raise UserWarning(f"File {file_path} does not exist!!")
    else:
        with Path(file_path).open("r") as file:
            json_string = file.read()
    # check if it is a json string in DAVE structure
    json_type = json_loads(json_string)["_module"]
    if json_type in [
        "topr_core.dave_structure",
    ]:
        return from_json_string(json_string, encryption_key=encryption_key)
    elif json_type == "pandapower.auxiliary":
        print("A pandapower network is given as input and will be convertert in pandapower format")
        return from_json_pp(file_path)
    else:
        raise UserWarning("The given json file is not a DAVE dataset")


def from_json_string(json_string, encryption_key=None):
    """
    Load a dave dataset from a JSON string.

    INPUT:
        **json_string** (str ) - json string
        **encrytion_key** (string, None) - If given, the DAVE dataset is stored as an encrypted \
            json string
    OUTPUT:
        **test** (json) - the DAVE dataset in JSON format
    """
    if encryption_key is not None:
        json_string = decrypt_string(json_string, encryption_key)

    dataset = json_loads(
        json_string,
        cls=DAVEJSONDecoder,
        object_hook=partial(dave_hook, registry_class=FromSerializableRegistry),
    )
    return dataset


def to_json(grid_data, file_path=None, encryption_key=None):
    """
    This function saves a DAVE dataset in JSON format.

    INPUT:
        **grid_data** (attr Dict) - DAVE Dataset
        **file_path** (str , None) - absoulut path where the JSON file will be stored. If None is \
            given the function returns only a JSON string
        **encrytion_key** (string, None) - If given, the DaVe dataset is stored as an encrypted \
            json string
    OUTPUT:
        **json_string** (Str) - The Data converted to a json string

    """
    # convert all empty geopandas objects to empty pandas objects
    grid_data = change_empty_gpd(grid_data)
    # convert DaVe dataset into a json string with custom encoder
    json_string = json_dumps(
        grid_data,
        cls=DAVEJSONEncoder,
        indent="  ",  # TODO hand over a int will throw an issue
        isinstance_func=isinstance_partial,
    )
    # encrypt json string
    if encryption_key is not None:
        json_string = encrypt_string(json_string, encryption_key)
    # only return json string
    if file_path is None:
        return json_string
    if hasattr(file_path, "write"):
        file_path.write(json_string)
    else:
        with Path(file_path).open("w") as file:
            file.write(json_string)


# --- HDF5
def from_hdf(file_path):
    """
    This functions reads a dave dataset given in HDF5 format from a user given path

    INPUT:
        **file_path** (str ) - absoulut path where the HDF5 file will be stored.

    OUTPUT:
        **grid_data** (attr Dict) - DAVE Dataset

    Example  grid_data = from_hdf(file_path)
    """
    crs = dave_settings["crs_main"]
    # check if path exist
    if Path(file_path).exists():
        # create empty dave dataset
        grid_data = create_empty_dataset()
        # open hdf file
        file = HDFStore(file_path)
        # --- create dave dataset from archiv file
        for key in file.keys():
            # read data from file and convert geometry
            data = file.get(key)
            if "geometry" in data.keys():
                data = wkb_to_wkt(data, crs)
            if not data.empty:
                # seperate the keys
                key_parts = key[1:].split("/")
                # assign data to the dave dataset
                if len(key_parts) == 1:
                    if key_parts[0] == "dave_version":
                        grid_data.dave_version = data["dave_version"][0]
                    else:
                        grid_data[key_parts[0]] = concat([grid_data[key_parts[0]], data])
                elif len(key_parts) == 2:
                    # data road junctions has to convert into series object
                    if key_parts[1] == "road_junctions":
                        data = data.geometry
                    grid_data[key_parts[0]][key_parts[1]] = concat(
                        [grid_data[key_parts[0]][key_parts[1]], data]
                    )
                elif len(key_parts) == 3:
                    grid_data[key_parts[0]][key_parts[1]][key_parts[2]] = concat(
                        [grid_data[key_parts[0]][key_parts[1]][key_parts[2]], data]
                    )
        # close file
        file.close()
        return grid_data
    else:
        print("Their is no suitable file at the given path")


def to_hdf(grid_data, file_path):
    """
    This functions stores a dave dataset at a given path in the HDF5 format

    INPUT:
        **grid_data** (attr Dict) - DAVE Dataset
        **file_path** (str) - absoulut path where the HDF5 file will be stored.
    """
    # create hdf file
    file = HDFStore(file_path)
    # go trough the dave dataset keys and save each data in the hdf5 file
    for key in grid_data.keys():
        if isinstance(grid_data[key], davestructure):
            for key_sec in grid_data[key].keys():
                if isinstance(grid_data[key][key_sec], davestructure):
                    for key_trd in grid_data[key][key_sec].keys():
                        if isinstance(grid_data[key][key_sec][key_trd], GeoDataFrame):
                            file.put(
                                f"/{key}/{key_sec}/{key_trd}",
                                wkt_to_wkb(grid_data[key][key_sec][key_trd]),
                            )
                elif isinstance(grid_data[key][key_sec], GeoDataFrame):
                    file.put(
                        f"/{key}/{key_sec}",
                        wkt_to_wkb(grid_data[key][key_sec]),
                    )
                elif (
                    isinstance(grid_data[key][key_sec], GeoSeries)
                    and not grid_data[key][key_sec].empty
                ):
                    data = DataFrame({"geometry": grid_data[key][key_sec]})
                    data["geometry"] = data.geometry.apply(dumps)
                    file.put(f"/{key}/{key_sec}", data)
                elif isinstance(grid_data[key][key_sec], DataFrame):
                    file.put(f"/{key}/{key_sec}", grid_data[key][key_sec])
        elif isinstance(grid_data[key], GeoDataFrame):
            file.put(f"/{key}", wkt_to_wkb(grid_data[key]))
        elif isinstance(grid_data[key], DataFrame):
            file.put(f"/{key}", grid_data[key])
        elif isinstance(grid_data[key], str):
            file.put(f"/{key}", DataFrame({key: grid_data[key]}, index=[0]))
    # close file
    file.close()


# --- geopackage (GPKG)
def df_lists_to_str(data_df):
    """
    This function checks dataframes if there are any lists included and in the case convert them
    to strings. This is necessary for converting into geopackage format.

    INPUT:
        **data_df** (DataFrame) - Data which includes lists

    Output:
        **data_df** (DataFrame) - Data without including lists

    """
    for col in data_df.columns:
        if any(isinstance(val, list) for val in data_df[col]):
            data_df[col] = data_df[col].apply(lambda x: str(x))
    return data_df


def to_gpkg(grid_data, file_path):
    """
    This functions stores a dave dataset at a given path in the geopackage format

    INPUT:
        **grid_data** (attr Dict) - DAVE Dataset
        **file_path** (str) - absoulut path where the gpkg file will be stored.
    """
    # go trough the dave dataset keys and save each data in the gpkg file
    for key in grid_data.keys():
        # if isinstance(type(grid_data[key]), davestructure):  # TODO: isinstance does not work
        if str(type(grid_data[key])) == str(davestructure):
            for key_sec in grid_data[key].keys():
                # case davestructure
                # if isinstance(grid_data[key][key_sec], davestructure):
                if str(type(grid_data[key][key_sec])) == str(davestructure):
                    for key_trd in grid_data[key][key_sec].keys():
                        if (
                            isinstance(grid_data[key][key_sec][key_trd], GeoDataFrame)
                            and not grid_data[key][key_sec][key_trd].empty
                        ):
                            data = df_lists_to_str(grid_data[key][key_sec][key_trd])
                            data.to_file(
                                file_path,
                                layer=f"{key}/{key_sec}/{key_trd}",
                                driver="GPKG",
                            )
                # case GeoDataFrame
                elif (
                    isinstance(grid_data[key][key_sec], GeoDataFrame)
                    and not grid_data[key][key_sec].empty
                ):
                    data = df_lists_to_str(grid_data[key][key_sec])
                    data.to_file(file_path, layer=f"{key}/{key_sec}", driver="GPKG")
                # case GeoSeries
                elif (
                    isinstance(grid_data[key][key_sec], GeoSeries)
                    and not grid_data[key][key_sec].empty
                ):
                    data = GeoDataFrame({"geometry": grid_data[key][key_sec]})
                    data = df_lists_to_str(data)
                    data.to_file(file_path, layer=f"{key}/{key_sec}", driver="GPKG")
        elif isinstance(grid_data[key], GeoDataFrame) and not grid_data[key].empty:
            data = df_lists_to_str(grid_data[key])
            data.to_file(file_path, layer=f"{key}", driver="GPKG")


# --- GeoJSON
def to_geojson(grid_data, file_path):
    """
    Export all non-empty geographic layers from a DAVE dataset as individual GeoJSON files.

    INPUT:
        **grid_data** (attr Dict) - DAVE Dataset
        **file_path** (str) - output directory; created if it does not exist.
            Each layer is written as <file_path>/<layer_name>.geojson
    """
    output_dir = Path(file_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    def _export(gdf, name):
        if gdf is not None and hasattr(gdf, "empty") and not gdf.empty:
            try:
                gdf.to_file(str(output_dir / f"{name}.geojson"), driver="GeoJSON")
            except Exception:  # noqa: S110
                pass

    def _get(obj, *attrs):
        for attr in attrs:
            obj = getattr(obj, attr, None)
            if obj is None:
                return None
        return obj

    _export(_get(grid_data, "area"), "area_boundary")
    _export(_get(grid_data, "landuse"), "landuse")
    _export(_get(grid_data, "buildings", "residential"), "buildings_residential")
    _export(_get(grid_data, "buildings", "commercial"), "buildings_commercial")
    _export(_get(grid_data, "buildings", "other"), "buildings_other")
    _export(_get(grid_data, "roads", "roads"), "roads")
    _export(_get(grid_data, "roads", "road_junctions"), "road_junctions")
    # Filter hvmv_substation nodes before export — they are exported via substations_hv_mv
    _mv_nodes = _get(grid_data, "mv_data", "mv_nodes")
    if _mv_nodes is not None and not _mv_nodes.empty and "node_type" in _mv_nodes.columns:
        _mv_nodes = _mv_nodes[_mv_nodes["node_type"] != "hvmv_substation"].reset_index(drop=True)
    _export(_mv_nodes, "mv_nodes")
    _export(_get(grid_data, "mv_data", "mv_lines"), "mv_lines")
    _mv_knots = _get(grid_data, "mv_data", "mv_knots")
    if _mv_knots is not None and not _mv_knots.empty and "node_type" in _mv_knots.columns:
        _mv_knots = _mv_knots[_mv_knots["node_type"] != "hvmv_substation"].reset_index(drop=True)
    _export(_mv_knots, "mv_knots")
    _export(_get(grid_data, "mv_data", "mv_switches"), "mv_switches")
    _export(_get(grid_data, "lv_data", "lv_nodes"), "lv_nodes")
    _export(_get(grid_data, "lv_data", "lv_lines"), "lv_lines")
    _export(_get(grid_data, "lv_data", "lv_knots"), "lv_knots")
    _export(_get(grid_data, "lv_data", "lv_grid_connections"), "lv_grid_connections")
    _export(_get(grid_data, "lv_data", "lv_switches"), "lv_switches")
    _export(_get(grid_data, "lv_data", "lv_busbars"), "lv_busbars")
    _cd = _get(grid_data, "lv_data", "lv_nodes")
    if _cd is not None and not _cd.empty and "node_type" in _cd.columns:
        _cd_cols = [
            c
            for c in [
                "dave_name",
                "node_type",
                "cable_dist_type",
                "voltage_level",
                "voltage_kv",
                "source",
                "segment_id",
                "feeder_id",
                "geometry",
            ]
            if c in _cd.columns
        ]
        _export(
            _cd[_cd["node_type"] == "cable_distributor"][_cd_cols].reset_index(drop=True),
            "lv_cable_distributors",
        )
    _export(_get(grid_data, "components_power", "loads"), "loads")
    _export(_get(grid_data, "components_power", "renewable_powerplants"), "renewable_powerplants")
    _export(
        _get(grid_data, "components_power", "conventional_powerplants"), "conventional_powerplants"
    )
    _export(_get(grid_data, "components_power", "transformers", "mv_lv"), "transformers_mv_lv")
    _export(_get(grid_data, "components_power", "transformers", "hv_mv"), "transformers_hv_mv")
    _export(_get(grid_data, "components_power", "substations", "mv_lv"), "substations_mv_lv")
    _export(_get(grid_data, "components_power", "substations", "hv_mv"), "substations_hv_mv")
    _export(
        _get(grid_data, "components_power", "substations", "mv_customer"), "substations_mv_customer"
    )
    _export(_get(grid_data, "analysis", "lv_feeder_summary"), "lv_feeder_summary")
    _export(_get(grid_data, "analysis", "lv_station_summary"), "lv_station_summary")


# --- pandapower
def pp_to_json(net, file_path):
    """
    This functions converts a pandapower model into a json file in consideration of converting \
    geometry objects to strings

    INPUT:
        **net** (attr Dict) - pandapower network
        **file_path** (str) - absoulut path where the pandapower file will be stored in json format
    """
    # copy network to keep the geometries in object form in the network return
    net_conv = deepcopy(net)
    # convert geometry
    if (
        not net_conv.bus.empty
        and "geometry" in net_conv.bus.keys()
        and all(isinstance(x, Point) for x in net_conv.bus.geometry)
    ):
        net_conv.bus["geometry"] = net_conv.bus.geometry.apply(lambda x: dumps(x, hex=True))
    if (
        not net_conv.line.empty
        and "geometry" in net_conv.line.keys()
        and all(isinstance(x, (LineString, MultiLineString)) for x in net_conv.line.geometry)
    ):
        net_conv.line["geometry"] = net_conv.line.geometry.apply(lambda x: dumps(x, hex=True))
    if (
        not net_conv.trafo.empty
        and "geometry" in net_conv.trafo.keys()
        and all(isinstance(x, Point) for x in net_conv.trafo.geometry)
    ):
        net_conv.trafo["geometry"] = net_conv.trafo.geometry.apply(lambda x: dumps(x, hex=True))
    if (
        not net_conv.gen.empty
        and "geometry" in net_conv.gen.keys()
        and all(isinstance(x, Point) for x in net_conv.gen.geometry)
    ):
        net_conv.gen["geometry"] = net_conv.gen.geometry.apply(lambda x: dumps(x, hex=True))
    if (
        not net_conv.sgen.empty
        and "geometry" in net_conv.sgen.keys()
        and all(isinstance(x, Point) for x in net_conv.sgen.geometry)
    ):
        net_conv.sgen["geometry"] = net_conv.sgen.geometry.apply(lambda x: dumps(x, hex=True))
    if (
        not net_conv.substations.empty
        and "geometry" in net_conv.substations.keys()
        and all(isinstance(x, Polygon) for x in net_conv.substations.geometry)
    ):
        net_conv.substations["geometry"] = net_conv.substations.geometry.apply(
            lambda x: dumps(x, hex=True)
        )
    if (
        not net_conv.buildings.empty
        and "geometry" in net_conv.buildings.keys()
        and all(isinstance(x, LineString) for x in net_conv.buildings.geometry)
    ):
        net_conv.buildings["geometry"] = net_conv.buildings.geometry.apply(
            lambda x: dumps(x, hex=True)
        )
    if (
        not net_conv.roads.empty
        and "geometry" in net_conv.roads.keys()
        and all(isinstance(x, LineString) for x in net_conv.roads.geometry)
    ):
        net_conv.roads["geometry"] = net_conv.roads.geometry.apply(lambda x: dumps(x, hex=True))
    if (
        not net_conv.road_junctions.empty
        and "geometry" in net_conv.road_junctions.keys()
        and all(isinstance(x, Point) for x in net_conv.road_junctions.geometry)
    ):
        net_conv.road_junctions["geometry"] = net_conv.road_junctions.geometry.apply(
            lambda x: dumps(x, hex=True)
        )
    if (
        not net_conv.railways.empty
        and "geometry" in net_conv.railways.keys()
        and all(isinstance(x, LineString) for x in net_conv.railways.geometry)
    ):
        net_conv.railways["geometry"] = net_conv.railways.geometry.apply(
            lambda x: dumps(x, hex=True)
        )
    if (
        not net_conv.waterways.empty
        and "geometry" in net_conv.waterways.keys()
        and all(isinstance(x, LineString) for x in net_conv.waterways.geometry)
    ):
        net_conv.waterways["geometry"] = net_conv.waterways.geometry.apply(
            lambda x: dumps(x, hex=True)
        )
    if (
        not net_conv.landuse.empty
        and "geometry" in net_conv.landuse.keys()
        and all(isinstance(x, Polygon) for x in net_conv.landuse.geometry)
    ):
        net_conv.landuse["geometry"] = net_conv.landuse.geometry.apply(lambda x: dumps(x, hex=True))
    # convert pp model to json and save the file
    pp_io.to_json(net_conv, filename=file_path)


def json_to_pp(file_path):
    """
    This functions converts a json file into a pandapower model in consideration of converting \
    geometry as strings to geometry objects

    INPUT:
        **file_path** (str) - absoulut path where the pandapower file is stored in json format

    OUTPUT:
        **net** (attr Dict) - pandapower network
    """
    # read json file and convert to pp model
    net = from_json_pp(file_path)
    # convert geometry
    for element in [
        "bus",
        "line",
        "trafo",
        "gen",
        "sgen",
        "buildings",
        "roads",
        "road_junctions",
        "railways",
        "waterways",
        "landuse",
    ]:
        if not net[element].empty and all(isinstance(x, str) for x in net[element].geometry):
            net[element]["geometry"] = net[element].geometry.apply(lambda x: loads(x, hex=True))
    return net
