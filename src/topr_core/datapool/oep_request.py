# Copyright (c) 2022-2024 by Fraunhofer Institute for Energy Economics and Energy System Technology (IEE)
# Kassel and individual contributors (see AUTHORS file for details).
# All rights reserved.
# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.


import json
from pathlib import Path

from geopandas import GeoDataFrame
from geopandas import read_file as gpd_read_file
from pandas import DataFrame
from pandas import read_json
from requests import RequestException
from requests import get
from shapely.geometry import Point
from shapely.wkb import loads

from topr_core.settings import dave_settings


def _cache_paths(table, effective_where, is_geo):
    cache_dir = Path(dave_settings["oep_cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = table
    if effective_where:
        key += "__" + effective_where.replace("=", "_").replace(" ", "_").replace(",", "_")
    ext = "geojson" if is_geo else "json"
    return cache_dir / f"{key}.{ext}", cache_dir / f"{key}_meta.json"


def _load_meta(meta_file):
    with open(meta_file) as f:  # noqa: PTH123
        raw = json.load(f)
    return {k: DataFrame(v) if isinstance(v, list) else v for k, v in raw.items()}


def _save_meta(meta_data, meta_file):
    serializable = {}
    for k, v in meta_data.items():
        serializable[k] = json.loads(v.to_json(orient="records")) if hasattr(v, "to_json") else v
    with open(meta_file, "w") as f:  # noqa: PTH123
        json.dump(serializable, f)


oep_url = "https://openenergyplatform.org"


class OEPRequestError(RuntimeError):
    """Raised when the Open Energy Platform cannot be reached or does not return data."""


def _get(url):
    try:
        return get(url, timeout=300, verify=False)
    except RequestException as error:
        raise OEPRequestError(
            f"Could not reach the Open Energy Platform at {url}: {error}"
        ) from error


def request_to_df(request):
    """
    This function converts requested data into a DataFrame

    A failed request raises OEPRequestError instead of returning an empty table, which
    callers could not tell apart from a filter that matched nothing.
    """
    if request.status_code != 200:  # 200 is the code of a successful request
        raise OEPRequestError(
            f"The Open Energy Platform answered {request.status_code} for {request.url}"
        )
    try:
        return DataFrame(request.json())
    except ValueError as error:
        raise OEPRequestError(
            f"The Open Energy Platform returned no readable data for {request.url}: {error}"
        ) from error


def oep_request(table, schema=None, where=None, geometry=None, db_update=False):
    """
    This function is to requesting data from the open energy platform.\
    The available data is to find on https://openenergy-platform.org/dataedit/schemas

    INPUT:
        **table** (string) - table name of the searched data

    OPTIONAL:
        **schema** (string, default None) - schema name of the searched data. By default DAVE \
            search for the schema in the settings file via table name example: 'postcode=34225'
        **where** (string, default None) - filter the table of the searched \
            data. example: 'postcode=34225'
        **geometry** (string, default None) - name of the geometry parameter in the OEP dataset to \
            transform it from WKB to WKT
        **db_update** (boolean, default False) - If True, bypasses the local cache and always \
            fetches fresh data from the OEP, then overwrites the cached file. Set to True when \
            the remote dataset has been updated and you need the latest version.

    OUTPUT:
        **requested_data** (DataFrame) - table of the requested data
    """

    if schema is None:
        schema = dave_settings["oep_tables"][table][0]

    # determine effective where clause and whether this table has geometry
    effective_where = where if where else dave_settings["oep_tables"][table][2]
    effective_geometry = geometry if geometry is not None else dave_settings["oep_tables"][table][1]
    is_geo = effective_geometry is not None

    # check cache
    data_file, meta_file = _cache_paths(table, effective_where, is_geo)
    if not db_update and data_file.exists() and meta_file.exists():
        print(f"[OEP cache] Loading '{table}' from {data_file}")
        request_data = gpd_read_file(data_file) if is_geo else read_json(data_file)
        return request_data, _load_meta(meta_file)

    # request data directly from oep
    if where:
        request = _get(
            "".join(
                [
                    oep_url,
                    "/api/v0/schema/",
                    schema,
                    "/tables/",
                    table,
                    "/rows/?where=",
                    where,
                ]
            )
        )
    elif dave_settings["oep_tables"][table][2] is not None:
        request = _get(
            "".join(
                [
                    oep_url,
                    "/api/v0/schema/",
                    schema,
                    "/tables/",
                    table,
                    "/rows/?where=",
                    dave_settings["oep_tables"][table][2],
                ]
            )
        )
    else:
        request = _get(
            "".join(
                [
                    oep_url,
                    "/api/v0/schema/",
                    schema,
                    "/tables/",
                    table,
                    "/rows/",
                ]
            )
        )
    # convert data to dataframe
    request_data = request_to_df(request)
    # check for geometry parameter
    if geometry is None:
        geometry = dave_settings["oep_tables"][table][1]
    if geometry is not None and request_data.empty:
        request_data = GeoDataFrame(geometry=[], crs=dave_settings["crs_main"])
    elif geometry is not None:
        # --- convert into geopandas DataFrame with right crs
        # transform WKB to WKT / Geometry
        request_data["geometry"] = request_data[geometry].apply(lambda x: loads(x, hex=True))
        # create geoDataFrame
        request_data = GeoDataFrame(
            request_data,
            crs=dave_settings["crs_main"],
            geometry=request_data.geometry,
        )
    # fix some mistakes in the oep data
    if table == "ego_pf_hv_transformer":
        # change geometry to point because in original data the geometry was lines with length 0
        request_data["geometry"] = request_data.geometry.apply(
            lambda x: Point(x.geoms[0].coords[:][0][0], x.geoms[0].coords[:][0][1])
        )
    if table == "ego_dp_mvlv_substation":
        # change wrong crs from oep
        request_data.crs = dave_settings["crs_meter"]
        request_data = request_data.to_crs(dave_settings["crs_main"])

    # --- request meta informations for a dataset
    # !!! Todo: seperate option for getting data from DB. When there are no meta data in DB then check OEP Url
    try:
        request = _get("".join([oep_url, "/api/v0/schema/", schema, "/tables/", table, "/meta/"]))
    except OEPRequestError as error:
        print(f"[OEP] Could not fetch meta data for '{table}': {error}")
        request = None
    # convert data to meta dict  # !!! When getting data from database the meta informations should also came from db
    if request is not None and request.status_code == 200:  # 200 is a successful request
        request_meta = request.json()
        # create dict
        meta_data = {
            "Main": DataFrame(
                {
                    "Titel": request_meta["title"],
                    "Description": request_meta["description"],
                    "Spatial": request_meta["resources"][0]["spatial"],
                    "Licenses": request_meta["metaMetadata"]["metadataLicense"],
                    "metadata_version": request_meta["metaMetadata"]["metadataVersion"],
                },
                index=[0],
            ),
            "Sources": DataFrame(request_meta["resources"][0]["sources"]),
            "Data": DataFrame(request_meta["resources"][0]["schema"]["fields"]),
        }
    else:
        meta_data = {}
    # save to cache for future runs. An empty table or missing meta data is not cached, so
    # a transient problem on the OEP side is not frozen into every later run
    if request_data.empty or not meta_data:
        return request_data, meta_data
    if is_geo:
        request_data.to_file(data_file, driver="GeoJSON")
    else:
        request_data.to_json(data_file)
    _save_meta(meta_data, meta_file)

    return request_data, meta_data
