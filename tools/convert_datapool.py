"""Convert the downloaded datapool HDF5 files into vendored Parquet files.

The datapool files used to be fetched on first use from a Fraunhofer ownCloud
share (see ``read_data.download_data``). That share is a single point of failure
and is unreachable from some networks, which made a fresh clone unusable. The
three files on TopR's critical path are now committed to the repository instead.

HDF5 stored the geometry as an uncompressed WKB object column, so
``postalcodesger`` was 85 MB. Written as zstd-compressed GeoParquet with a ~1 m
simplification tolerance it is roughly 20 MB, which git handles without LFS.

Run this only to regenerate the vendored files from a fresh set of ``.h5``
downloads::

    python tools/convert_datapool.py path/to/dir/with/h5/files

Source data and licences are documented in the ``*_meta.xlsx`` files next to the
outputs, and summarised in ``NOTICE``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely import wkb

# ~1e-5 degrees is on the order of a metre, far below the resolution that
# matters when intersecting these areas with OSM landuse. Measured against the
# unsimplified geometries in EPSG:3035 this costs at most 0.36 % of area.
SIMPLIFY_TOLERANCE = 1e-5
CRS = "EPSG:4326"
COMPRESSION = {"compression": "zstd", "compression_level": 19}

DEST = Path(__file__).resolve().parent.parent / "src" / "topr_core" / "datapool" / "data"


def _to_geoframe(frame: pd.DataFrame) -> gpd.GeoDataFrame:
    """Decode the WKB geometry column the HDF5 files store as bytes."""
    return gpd.GeoDataFrame(frame.assign(geometry=frame.geometry.map(wkb.loads)), crs=CRS)


def convert_postalcodes(source: Path) -> None:
    frame = _to_geoframe(pd.read_hdf(source / "postalcodesger.h5"))
    frame["geometry"] = frame.geometry.simplify(SIMPLIFY_TOLERANCE, preserve_topology=True)
    frame.to_parquet(DEST / "postalcodesger.parquet", **COMPRESSION)


def convert_federal_states(source: Path) -> None:
    # Small enough that there is nothing to gain from simplifying it.
    frame = _to_geoframe(pd.read_hdf(source / "federalstatesger.h5"))
    frame.to_parquet(DEST / "federalstatesger.parquet", **COMPRESSION)


def convert_household_consumption(source: Path) -> None:
    # Two unrelated tables shared one HDF5 store; Parquet holds one table per
    # file, so they become two.
    with pd.HDFStore(source / "household_power_consumption.h5", mode="r") as store:
        store.get("/household_consumptions").to_parquet(
            DEST / "household_consumptions.parquet", **COMPRESSION
        )
        store.get("/household_sizes").to_parquet(DEST / "household_sizes.parquet", **COMPRESSION)


def main() -> None:
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else DEST
    for convert in (convert_postalcodes, convert_federal_states, convert_household_consumption):
        convert(source)
        print(f"{convert.__name__} done")


if __name__ == "__main__":
    main()
