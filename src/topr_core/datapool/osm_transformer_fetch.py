# Copyright (c) 2022-2024 by Fraunhofer Institute for Energy Economics and Energy System Technology (IEE)
# Kassel and individual contributors (see AUTHORS file for details).
# All rights reserved.
# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

from __future__ import annotations

import re
import warnings
from pathlib import Path
from time import sleep

import numpy as np
from geopandas import GeoDataFrame
from pandas import Series
from pandas import concat
from shapely import union_all

from topr_core.datapool.osm_request import OSMRequestError
from topr_core.settings import dave_settings


def fetch_osm_substations(area_polygon, crs_main: str) -> GeoDataFrame:
    """Fetch MV/LV transformer positions from OpenStreetMap via OSMnx.

    Applies four cleaning steps adapted from Pylovo:
      1. Remove point features that fall inside large (>= 60 m²) polygon substations.
      2. Remove polygon features with area >= 60 m² (HV/EHV yards).
      3. Remove features with voltage tag >= 110 000 V.
      4. Deduplicate pairs closer than 8 m — keep the first encountered.

    Returns GeoDataFrame with columns [dave_name, voltage_level, geometry] in crs_main, empty
    when OSM has no substations in the area. A failed query raises OSMRequestError: falling
    back to greenfield-only placement would silently produce a different grid.
    """
    try:
        import osmnx as ox
    except ImportError:
        warnings.warn(
            "osmnx is not installed; the OSM substation fetch returns an empty set.",
            stacklevel=2,
        )
        return _empty_gdf(crs_main)

    # keep osmnx's response cache next to TopR's own Overpass cache rather than in ./cache,
    # which depends on the working directory the run was started from
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(Path(dave_settings["osm_cache_dir"]) / "osmnx")
    tags: dict[str, bool | str | list[str]] = {"power": ["transformer", "substation"]}
    # The two steps of ox.features_from_polygon, run separately: osmnx raises the same
    # InsufficientResponseError for an undecodable answer (an HTML error page), for an
    # empty answer with a runtime-error remark, and for a valid answer with no matching
    # feature. Only the last means the area has no substations; the others are failed
    # queries and must not silently switch the run to greenfield-only placement.
    responses = _download_with_retries(ox, area_polygon, tags)
    try:
        features = ox.features._create_gdf(responses, area_polygon, tags)
    except ox._errors.InsufficientResponseError:
        return _empty_gdf(crs_main)  # every answer was valid and none matched

    if features is None or features.empty:
        return _empty_gdf(crs_main)

    features = features.copy().to_crs(crs_main)

    # OSM returns a mix of point nodes (standalone street transformers) and polygon ways
    # (substation compound footprints). We need to separate them before filtering.
    poly_mask = features.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
    polygon_features = features[poly_mask].copy()
    point_features = features[~poly_mask].copy()

    # Classify polygon substations as large (HV/EHV yards, area >= 60 m²) or small
    # (MV/LV transformer houses, typically a few m²). Large ones must be dropped entirely;
    # small ones represent real MV/LV substations and will be kept as centroids.
    large_polygons_3035 = GeoDataFrame()
    small_polygons = GeoDataFrame()
    if not polygon_features.empty:
        poly_3035 = polygon_features.to_crs("EPSG:3035")
        large_mask = poly_3035.geometry.area >= 60
        large_polygons_3035 = poly_3035[large_mask]
        small_polygons = polygon_features[~large_mask].copy()

    # Step 1: drop point nodes that lie geometrically inside an HV/EHV compound polygon.
    # OSM mappers sometimes add individual transformer points inside a large substation yard
    # in addition to the compound polygon itself. Those points are HV equipment, not MV/LV
    # street transformers, so we remove them by checking containment in the merged large polygon.
    if not large_polygons_3035.empty and not point_features.empty:
        large_union = union_all(large_polygons_3035.geometry)
        pt_3035 = point_features.to_crs("EPSG:3035")
        inside_mask = pt_3035.geometry.within(large_union)
        point_features = point_features[~inside_mask]

    # Step 2: convert small polygon footprints to centroid points so that every feature
    # in the combined output is a Point geometry (required for substation placement).
    if not small_polygons.empty:
        small_polygons = small_polygons.copy()
        small_polygons["geometry"] = small_polygons.geometry.centroid

    # All surviving features are now points: standalone transformer nodes + polygon centroids.
    combined = GeoDataFrame(
        concat([point_features, small_polygons], ignore_index=True),
        crs=crs_main,
    )

    if combined.empty:
        return _empty_gdf(crs_main)

    # Step 3: safety net — drop any feature whose voltage tag explicitly marks it as HV/EHV
    # (>= 110 000 V). This catches cases where a large substation was not filtered by area
    # (e.g. if mapped as a very small polygon) but carries an unambiguous voltage tag.
    if "voltage" in combined.columns:
        volt_vals = combined["voltage"].apply(_parse_voltage)
        combined = combined[volt_vals < 110_000].copy()

    if combined.empty:
        return _empty_gdf(crs_main)

    # Step 4: remove near-duplicate points (< 8 m apart). OSM occasionally has two nodes
    # representing the same physical transformer, e.g. one from a survey and one imported.
    combined_3035 = combined.to_crs("EPSG:3035")
    keep_mask = _deduplicate_by_distance(combined_3035, min_dist_m=8.0)
    combined = combined[keep_mask].reset_index(drop=True)

    if combined.empty:
        return _empty_gdf(crs_main)

    # build output schema
    result = GeoDataFrame({"geometry": combined.geometry}, crs=crs_main)
    result["voltage_level"] = 6
    result["source"] = "osm"
    result.insert(
        0,
        "dave_name",
        Series([f"substation_6_{i}" for i in result.index]),
    )

    print(f"[osm_fetch] {len(result)} real MV/LV substations loaded from OSM.")
    return result


def _download_with_retries(ox, area_polygon, tags):
    """
    The osmnx Overpass answers for area_polygon, retried as TopR's own queries are
    (osm_request._fetch_osm): attempts rotate through dave_settings["osm_overpass_urls"] and
    back off from osm_retry_base_delay up to osm_time_delay, for at most osm_max_retries
    attempts. osmnx alone asks one server once, so a single overloaded answer used to end
    the run.

    osmnx caches every complete answer, keyed on the server's URL, so the part of a
    subdivided area already answered is not asked again on the next attempt. A 4xx other
    than 429 means the query itself is wrong and is raised at once.
    """
    endpoints = [url.removesuffix("/interpreter") for url in dave_settings["osm_overpass_urls"]]
    max_retries = dave_settings["osm_max_retries"]
    default_url = ox.settings.overpass_url
    last_error = None
    try:
        for attempt in range(1, max_retries + 1):
            endpoint = endpoints[(attempt - 1) % len(endpoints)]
            ox.settings.overpass_url = endpoint
            try:
                return [
                    _checked_overpass_json(r)
                    for r in ox._overpass._download_overpass_features(area_polygon, tags)
                ]
            except ox._errors.ResponseStatusCodeError as error:
                status = re.search(r"responded: (\d{3})", str(error))
                code = int(status.group(1)) if status else 500
                if 400 <= code < 500 and code != 429:
                    raise OSMRequestError(
                        f"OSM substation fetch failed: Overpass rejected the query: {error}"
                    ) from error
                last_error = error
            except (OSError, ox._errors.InsufficientResponseError, OSMRequestError) as error:
                # requests' connection errors and timeouts are OSErrors
                last_error = error
            reason = str(last_error).splitlines()[0] if str(last_error) else repr(last_error)
            print(
                f"\n Retry OSM substation query ({attempt}/{max_retries}) because of "
                f'"{reason}" ({endpoint})'
            )
            if attempt < max_retries:
                round_no = (attempt - 1) // len(endpoints)
                sleep(
                    min(
                        dave_settings["osm_time_delay"],
                        dave_settings["osm_retry_base_delay"] * 2**round_no,
                    )
                )
    finally:
        ox.settings.overpass_url = default_url
    raise OSMRequestError(
        f"OSM substation fetch failed: Overpass did not answer after {max_retries} attempts, "
        f"last error: {last_error}"
    )


def _checked_overpass_json(response):
    """
    Pass an osmnx Overpass answer through if it is a complete result, raise otherwise.

    Overpass reports a timeout or memory exhaustion as a "remark" next to whatever partial
    data it collected, with HTTP 200; osmnx logs such remarks and refuses to cache them,
    and the same rule applies here.
    """
    if not isinstance(response, dict) or "elements" not in response:
        raise OSMRequestError(f"Overpass answered without elements: {str(response)[:200]}")
    if response.get("remark"):
        raise OSMRequestError(f"Overpass answered with a remark: {response['remark']!r}")
    return response


def _empty_gdf(crs_main: str) -> GeoDataFrame:
    return GeoDataFrame(columns=["dave_name", "voltage_level", "geometry"], crs=crs_main)


def _parse_voltage(value) -> float:
    """Parse OSM voltage tag string to float; returns 0.0 on failure or missing value."""
    try:
        import math

        result = float(str(value).split(";")[0].strip())
        return 0.0 if math.isnan(result) else result
    except (ValueError, TypeError):
        return 0.0


def _deduplicate_by_distance(gdf_3035: GeoDataFrame, min_dist_m: float) -> list[bool]:
    """Return boolean mask keeping one representative per near-duplicate cluster."""
    from scipy.spatial import cKDTree

    coords = np.array([[geom.x, geom.y] for geom in gdf_3035.geometry])
    if len(coords) == 0:
        return []

    tree = cKDTree(coords)
    pairs = tree.query_pairs(r=min_dist_m)

    drop: set[int] = set()
    for i, j in pairs:
        if i not in drop:
            drop.add(j)

    return [i not in drop for i in range(len(gdf_3035))]
