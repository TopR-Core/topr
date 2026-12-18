# Copyright (c) 2022-2024 by Fraunhofer Institute for Energy Economics and Energy System Technology (IEE)
# Kassel and individual contributors (see AUTHORS file for details).
# All rights reserved.
# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.


import os
from contextlib import suppress
from pathlib import Path
from warnings import warn

import requests
from geopandas import GeoDataFrame
from geopandas import read_parquet
from pandas import HDFStore
from pandas import read_excel
from pandas import read_hdf
from pandas import read_parquet as read_table
from shapely.wkb import loads

from topr_core.settings import dave_settings
from topr_core.toolbox import get_data_path


class DatapoolDownloadError(RuntimeError):
    """Raised when a datapool file could not be fetched from the upstream host."""


def _read_vendored(filename):
    """
    Locate a datapool file that ships with the package.

    The datasets on TopR's critical path are committed to the repository as a
    fallback, so a missing one means a broken install rather than a network
    problem.
    """
    file_path = Path(get_data_path(filename, "data"))
    if not file_path.is_file():
        raise FileNotFoundError(
            f"The datapool file '{filename}' is missing from the installation at "
            f"{file_path}. It ships with TopR, so this usually means the package data "
            "was not installed. Reinstall TopR, or regenerate the file with "
            "tools/convert_datapool.py."
        )
    return file_path


def _load_datapool(remote_filename, read_remote, read_vendored):
    """
    Resolve a datapool dataset, preferring the upstream copy.

    The ownCloud share remains the source of truth, but it has been observed to
    go down for hours at a time, which used to leave TopR unusable. So each
    dataset on the critical path also ships with the package:

    1. an already downloaded copy is reused, so this costs one download at most;
    2. otherwise the upstream copy is fetched;
    3. if that fails for any reason, the copy shipped with TopR is used.

    An unreachable host is therefore never fatal, only a warning. Note that the
    shipped geometries are simplified to roughly a metre (see
    ``tools/convert_datapool.py``), so results can differ marginally between the
    two sources.
    """
    remote_path = Path(get_data_path(remote_filename, "data"))
    if not remote_path.is_file():
        try:
            download_data(remote_filename)
        except DatapoolDownloadError as error:
            warn(
                f"{error} Falling back to the copy of '{remote_filename}' shipped with TopR.",
                stacklevel=3,
            )
    if remote_path.is_file():
        try:
            return read_remote(remote_path)
        except Exception as error:  # a corrupt or truncated cache must not be fatal either
            warn(
                f"Could not read the downloaded datapool file at {remote_path}: {error}. "
                f"Falling back to the copy shipped with TopR. Delete the file to re-download it.",
                stacklevel=3,
            )
    return read_vendored()


def _read_wkb_hdf(file_path):
    """Read one of the upstream HDF5 files, which store geometry as WKB bytes."""
    frame = read_hdf(file_path)
    frame["geometry"] = frame.geometry.apply(loads)
    return GeoDataFrame(frame, crs=dave_settings["crs_main"])


def _to_main_crs(frame):
    if frame.crs == dave_settings["crs_main"]:
        return frame
    return frame.to_crs(dave_settings["crs_main"])


def _read_household_hdf(file_path):
    """Read the two household tables the upstream file keeps in one HDF5 store."""
    with HDFStore(file_path, mode="r") as store:
        return {
            "household_consumptions": store.get("/household_consumptions"),
            "household_sizes": store.get("/household_sizes"),
        }


def _read_household_vendored():
    """Parquet holds one table per file, so the shipped copy is two files."""
    return {
        "household_consumptions": read_table(_read_vendored("household_consumptions.parquet")),
        "household_sizes": read_table(_read_vendored("household_sizes.parquet")),
    }


def download_data(filename):
    """
    Download a datapool file from the DAVE ownCloud storage.

    Failures raise rather than print, so that callers can fall back to the copy
    shipped with TopR instead of the problem surfacing later as a confusing read
    error.
    """
    url = f"{dave_settings['fhg_oc_url']}/download?path=%2F&files={filename}"
    file_path = os.path.join(get_data_path(dirname="data"), filename)
    hint = (
        f"Download the file manually and place it at {file_path}. "
        f"Source and licence are documented in the matching *_meta.xlsx file."
    )
    try:
        # Short connect timeout so an unreachable host fails in seconds; the
        # read timeout stays generous because these files are large.
        r = requests.get(url, stream=True, timeout=(10, 300))
    except requests.RequestException as error:
        raise DatapoolDownloadError(
            f"Could not reach the datapool host while downloading '{filename}': {error}. {hint}"
        ) from error
    if not r.ok:
        raise DatapoolDownloadError(
            f"Download of '{filename}' failed with status code {r.status_code}. {hint}"
        )
    # Stream into a side file and rename it into place only once complete, so a
    # connection dropped mid-transfer cannot leave a truncated file that later runs
    # would pick up as a valid download.
    part_path = Path(f"{file_path}.part")
    try:
        with part_path.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 8):
                if chunk:
                    f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
        part_path.replace(file_path)
    except (requests.RequestException, OSError) as error:
        # best effort: in a read-only directory the cleanup fails too, and that must not
        # replace the download error, which is what triggers the bundled-copy fallback
        with suppress(OSError):
            part_path.unlink(missing_ok=True)
        raise DatapoolDownloadError(
            f"Download of '{filename}' was interrupted: {error}. {hint}"
        ) from error


def read_postal():
    """
    This data includes the town name, the area, the population and the
    geometry for all german postalcode areas

    OUTPUT:
         **postal areas** (GeodataFrame) - all german postalcode areas

    EXAMPLE:
         import dave.datapool as data

         postal = data.read_postal()
    """
    # get data from datapool, preferring the upstream copy over the shipped one
    postalger = _load_datapool(
        "postalcodesger.h5",
        _read_wkb_hdf,
        lambda: read_parquet(_read_vendored("postalcodesger.parquet")),
    )
    # read meta data
    meta_data = read_excel(_read_vendored("postalcodesger_meta.xlsx"), sheet_name=None)
    return _to_main_crs(postalger), meta_data


def read_federal_states():
    """
    This data includes the name, the length, the area, the population and the
    geometry for all german federal states

    OUTPUT:
         **federal_statess** (GeodataFrame) - all german federal states

    EXAMPLE:
         import dave.datapool as data

         federal = data.read_federal_states()
    """
    # get data from datapool, preferring the upstream copy over the shipped one
    federalstatesger = _load_datapool(
        "federalstatesger.h5",
        _read_wkb_hdf,
        lambda: read_parquet(_read_vendored("federalstatesger.parquet")),
    )
    # read meta data
    meta_data = read_excel(_read_vendored("federalstatesger_meta.xlsx"), sheet_name=None)
    return _to_main_crs(federalstatesger), meta_data


def read_nuts_regions(year):
    """
    This data includes the name and the geometry for the nuts regions of the years 2013, 2016 and 2021

    OUTPUT:
         **nuts_regions** (GeodataFrame) - nuts regions of the years 2013, 2016 and 2021

    EXAMPLE:
         import dave.datapool as data

         nuts = data.read_nuts_regions()
    """
    # check if data is existing in datapool otherwise download it
    filename = "nuts_regions.h5"
    if not Path(get_data_path(filename, "data")).is_file():
        download_data(filename)
    # get data from datapool
    if year == "2013":
        nuts_regions = read_hdf(get_data_path(filename, "data"), key="/nuts_2013")
        nuts_regions["geometry"] = nuts_regions.geometry.apply(loads)
        nuts_regions = GeoDataFrame(nuts_regions, crs=dave_settings["crs_main"])
    elif year == "2016":
        nuts_regions = read_hdf(get_data_path(filename, "data"), key="/nuts_2016")
        nuts_regions["geometry"] = nuts_regions.geometry.apply(loads)
        nuts_regions = GeoDataFrame(nuts_regions, crs=dave_settings["crs_main"])
    elif year == "2021":
        nuts_regions = read_hdf(get_data_path(filename, "data"), key="/nuts_2021")
        nuts_regions["geometry"] = nuts_regions.geometry.apply(loads)
        nuts_regions = GeoDataFrame(nuts_regions, crs=dave_settings["crs_main"])
    # read meta data
    filename = "nuts_regions_meta.xlsx"
    if not Path(get_data_path(filename, "data")).is_file():
        download_data(filename)
    meta_data = read_excel(get_data_path(filename, "data"), sheet_name=None)
    return nuts_regions, meta_data


def read_household_consumption():
    """
    This data includes informations for the german avarage houshold consumption and the avarage
    houshold sizes per federal state

    OUTPUT:
         **houshold consumption data** (dict) - average consumption and household sizes

    EXAMPLE:
         import topr_core.datapool as data

         household_consumption = data.read_household_consumption()
    """
    # --- get data from datapool, preferring the upstream copy over the shipped one
    consumption_data = _load_datapool(
        "household_power_consumption.h5",
        _read_household_hdf,
        _read_household_vendored,
    )
    # read meta data
    meta_data = read_excel(
        _read_vendored("household_power_consumption_meta.xlsx"),
        sheet_name=None,
    )
    return consumption_data, meta_data
