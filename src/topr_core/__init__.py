# Copyright (c) 2022-2024 by Fraunhofer Institute for Energy Economics and Energy System Technology (IEE)
# Kassel and individual contributors (see AUTHORS file for details).
# All rights reserved.
# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version

# The version comes from the git tag the package was built from (setuptools-scm)
try:
    __version__ = _version("topr_core")
except PackageNotFoundError:  # a source tree that was never installed
    __version__ = "0.0.0+unknown"

# modules in src folder
from .archiv_io import archiv_inventory
from .archiv_io import from_archiv
from .archiv_io import to_archiv

# components
from .components.loads import create_loads
from .components.loads import get_household_power
from .components.transformers import create_transformers

# converter
from .converter.create_pandapower import create_pandapower
from .converter.create_pandapower import create_pp_buses
from .converter.create_pandapower import create_pp_ext_grid
from .converter.create_pandapower import create_pp_gens
from .converter.create_pandapower import create_pp_loads
from .converter.create_pandapower import create_pp_mvlv_lines
from .converter.create_pandapower import create_pp_sgens
from .converter.create_pandapower import create_pp_trafos
from .converter.create_pandapower import power_processing
from .converter.extend_panda import add_geodata
from .converter.extend_panda import get_grid_area
from .converter.extend_panda import reduce_network
from .converter.extend_panda import request_geo_data
from .create import create_grid
from .create import format_input_levels
from .create import geo_info_needs
from .create import save_dataset_to_archiv
from .create import save_dataset_to_user_folder

# datapool
from .datapool.oep_request import oep_request
from .datapool.oep_request import request_to_df
from .datapool.osm_request import osm_request
from .datapool.read_data import download_data
from .datapool.read_data import read_federal_states
from .datapool.read_data import read_household_consumption
from .datapool.read_data import read_nuts_regions
from .datapool.read_data import read_postal
from .dave_structure import create_empty_dataset
from .geography.geo_utils import nearest_road_points

# geography
from .geography.osm_data import from_osm
from .geography.osm_data import get_osm_data
from .geography.osm_data import road_junctions
from .geography.target_area import target_area

# io
from .io.convert_format import change_empty_gpd
from .io.convert_format import wkb_to_wkt
from .io.convert_format import wkt_to_wkb
from .io.convert_format import wkt_to_wkb_dataset
from .io.file_io import df_lists_to_str
from .io.file_io import from_hdf
from .io.file_io import from_json
from .io.file_io import from_json_string
from .io.file_io import json_to_pp
from .io.file_io import pp_to_json
from .io.file_io import to_gpkg
from .io.file_io import to_hdf
from .io.file_io import to_json
from .io.io_utils import DAVEJSONDecoder
from .io.io_utils import DAVEJSONEncoder
from .io.io_utils import FromSerializable
from .io.io_utils import FromSerializableRegistry
from .io.io_utils import JSONSerializableClass
from .io.io_utils import dave_hook
from .io.io_utils import decrypt_string
from .io.io_utils import encrypt_string
from .io.io_utils import isinstance_partial
from .io.io_utils import with_signature
from .model_utils import clean_disconnected_elements_power
from .model_utils import clean_up_data
from .model_utils import clean_wrong_lines
from .model_utils import disconnected_nodes

# plotting
from .plotting.plot import plot_geographical_data
from .plotting.plot import plot_land
from .plotting.plot import plot_landuse
from .progressbar import create_tqdm
from .progressbar import create_tqdm_dask
from .settings import dave_settings
from .settings import set_dave_settings
from .toolbox import adress_to_coords
from .toolbox import create_interim_area
from .toolbox import get_data_path
from .toolbox import intersection_with_area
from .toolbox import multiline_coords
from .toolbox import related_sub
from .toolbox import voronoi
from .topology.low_voltage import create_lv_topology
from .topology.low_voltage import line_connections
from .topology.medium_voltage import create_mv_topology

__all__ = [
    "DAVEJSONDecoder",
    "DAVEJSONEncoder",
    "FromSerializable",
    "FromSerializableRegistry",
    "JSONSerializableClass",
    "add_geodata",
    "adress_to_coords",
    # modules
    "archiv_inventory",
    "change_empty_gpd",
    "clean_disconnected_elements_power",
    "clean_up_data",
    "clean_wrong_lines",
    "create_empty_dataset",
    "create_grid",
    "create_interim_area",
    "create_loads",
    "create_lv_topology",
    "create_mv_topology",
    "create_pandapower",
    # converter
    "create_pp_buses",
    "create_pp_ext_grid",
    "create_pp_gens",
    "create_pp_loads",
    "create_pp_mvlv_lines",
    "create_pp_sgens",
    "create_pp_trafos",
    # main
    "create_tqdm",
    "create_tqdm_dask",
    "create_transformers",
    "dave_hook",
    "dave_settings",
    "decrypt_string",
    "df_lists_to_str",
    "disconnected_nodes",
    "download_data",
    "encrypt_string",
    "format_input_levels",
    "from_archiv",
    "from_hdf",
    "from_json",
    "from_json_string",
    "from_osm",
    "geo_info_needs",
    "get_data_path",
    "get_grid_area",
    # components
    "get_household_power",
    "get_osm_data",
    "intersection_with_area",
    "isinstance_partial",
    "json_to_pp",
    # topology
    "line_connections",
    "multiline_coords",
    "nearest_road_points",
    "oep_request",
    "osm_request",
    "plot_geographical_data",
    # plotting
    "plot_land",
    "plot_landuse",
    "power_processing",
    "pp_to_json",
    "read_federal_states",
    "read_household_consumption",
    "read_nuts_regions",
    "read_postal",
    "reduce_network",
    "related_sub",
    "request_geo_data",
    # datapool
    "request_to_df",
    "road_junctions",
    "save_dataset_to_archiv",
    "save_dataset_to_user_folder",
    "set_dave_settings",
    # geography
    "target_area",
    "to_archiv",
    "to_gpkg",
    "to_hdf",
    "to_json",
    "voronoi",
    "with_signature",
    # io
    "wkb_to_wkt",
    "wkt_to_wkb",
    "wkt_to_wkb_dataset",
]
