# Copyright (c) 2025-2026 enersis suisse AG and TopR contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

"""
Zensus 2022 grid data: the private households in each 100 m cell.

(c) Statistische Aemter des Bundes und der Laender, Zensus 2022. Datenlizenz Deutschland -
Namensnennung - Version 2.0 (dl-de/by-2-0, https://www.govdata.de/dl-de/by-2-0).
"""

import io
import os
import zipfile
from pathlib import Path
from warnings import warn

import pandas as pd
import requests

from topr_core.settings import dave_settings

_CSV = "Zensus2022_Groesse_des_privaten_Haushalts_100m-Gitter.csv"
_PARQUET = "zensus2022_households_100m.parquet"


def read_zensus_households() -> pd.DataFrame | None:
    """
    The private households of each 100 m census cell that has any: columns x and y, the
    cell's centre in EPSG:3035, and households.

    Downloaded from Destatis on first use and kept in zensus_cache_dir. Like the datapool,
    an unreachable host is never fatal: None comes back, with a warning, and households are
    then estimated from the buildings.
    """
    path = Path(dave_settings["zensus_cache_dir"]) / _PARQUET
    if not path.is_file():
        try:
            _download(path)
        # requests raises OSErrors too, so this covers the network as well as the disk
        except (OSError, KeyError, ValueError, zipfile.BadZipFile) as error:
            warn(
                f"Could not get the Zensus 2022 household grid ({error}). Households are "
                "estimated from the buildings instead (households='osm').",
                stacklevel=2,
            )
            return None
    try:
        return pd.read_parquet(path)
    except Exception as error:  # a corrupt cache must not be fatal either
        warn(
            f"Could not read the Zensus 2022 household grid at {path} ({error}). Households "
            "are estimated from the buildings instead; delete the file to download it again.",
            stacklevel=2,
        )
        return None


def _download(path: Path) -> None:
    response = requests.get(dave_settings["zensus_households_url"], timeout=(10, 300))
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive, archive.open(_CSV) as f:
        table = pd.read_csv(
            f, sep=";", usecols=["x_mp_100m", "y_mp_100m", "Insgesamt_Haushalte"], dtype=str
        )
    cells = pd.DataFrame(
        {
            "x": table["x_mp_100m"].astype("int32"),
            "y": table["y_mp_100m"].astype("int32"),
            # "–": exactly zero, or set to zero to keep the data confidential
            "households": table["Insgesamt_Haushalte"].replace("–", "0").astype("int32"),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    # written beside and renamed into place, so an interrupted run leaves no partial file; one
    # side file per process, so runs downloading at the same time cannot write into each other
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    cells.to_parquet(part)
    part.replace(path)
