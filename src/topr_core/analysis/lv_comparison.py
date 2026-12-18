# Copyright (c) 2022-2024 by Fraunhofer Institute for Energy Economics and Energy System Technology (IEE)
# Kassel and individual contributors (see AUTHORS file for details).
# All rights reserved.
# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

from __future__ import annotations

import warnings

import networkx as nx
import numpy as np
import pandas as pd
from geopandas import GeoDataFrame

from topr_core.analysis.aggregation import cable_length_km


def compare_lv_grids(
    grid_1: dict,
    grid_2: dict,
    label_1: str = "Grid 1",
    label_2: str = "Grid 2",
) -> pd.DataFrame:
    """Compare two LV grid datasets and return a structured metrics table.

    Parameters
    ----------
    grid_1 / grid_2
        Dicts with keys ``"lines"``, ``"knots"``, ``"hc"``, ``"substations"``,
        each a GeoDataFrame loaded from the corresponding TopR GeoJSON output.
    label_1 / label_2
        Column headers in the returned DataFrame.

    Returns
    -------
    pd.DataFrame
        Metric names as index, ``label_1`` and ``label_2`` as columns.
    """
    metrics_1 = _compute_metrics(
        grid_1["lines"], grid_1["knots"], grid_1["hc"], grid_1["substations"]
    )
    metrics_2 = _compute_metrics(
        grid_2["lines"], grid_2["knots"], grid_2["hc"], grid_2["substations"]
    )

    return pd.DataFrame(
        {label_1: metrics_1, label_2: metrics_2},
        index=list(metrics_1.keys()),
    )


# ---------------------------------------------------------------------------
# Core metric computation
# ---------------------------------------------------------------------------


def _compute_metrics(
    lines: GeoDataFrame,
    knots: GeoDataFrame,
    hc: GeoDataFrame,
    substations: GeoDataFrame,
) -> dict:
    G = _build_graph(lines)

    hc_per_seg = hc.groupby("segment_id").size()
    cable_km = cable_length_km(lines)
    cable_per_seg = cable_km.groupby(lines["segment_id"]).sum()

    path_lengths = _substation_to_hc_paths(G, knots, hc)

    return {
        "Total house connections": len(hc),
        "Total MV/LV substations": len(substations),
        "Total cable length [km]": round(cable_km.sum(), 3),
        "Avg HCs per subgrid": round(hc_per_seg.mean(), 1),
        "Median HCs per subgrid": round(hc_per_seg.median(), 1),
        "Min HCs per subgrid": int(hc_per_seg.min()),
        "Max HCs per subgrid": int(hc_per_seg.max()),
        "Avg cable length per subgrid [km]": round(cable_per_seg.mean(), 3),
        "Min cable length per subgrid [km]": round(cable_per_seg.min(), 3),
        "Max cable length per subgrid [km]": round(cable_per_seg.max(), 3),
        "Avg cable length: substation → HC [km]": (
            round(float(np.mean(path_lengths)), 3) if path_lengths else float("nan")
        ),
        "Max cable length: substation → HC [km]": (
            round(float(np.max(path_lengths)), 3) if path_lengths else float("nan")
        ),
    }


# ---------------------------------------------------------------------------
# Graph helpers
# ---------------------------------------------------------------------------


def _build_graph(lines: GeoDataFrame) -> nx.Graph:
    G = nx.Graph()
    for _, row in lines.iterrows():
        fb = row.get("from_bus")
        tb = row.get("to_bus")
        w = row.get("length_km", 0.0) or 0.0
        if pd.notna(fb) and pd.notna(tb):
            G.add_edge(fb, tb, weight=w)
    return G


def _substation_to_hc_paths(
    G: nx.Graph,
    knots: GeoDataFrame,
    hc: GeoDataFrame,
) -> list[float]:
    """Return path lengths (km) from each substation to all its building connections."""
    lv_stations = knots[knots["node_type"] == "lv_station"][["dave_name", "segment_id", "geometry"]]
    seg_to_station: dict = lv_stations.set_index("segment_id")["dave_name"].to_dict()

    hc_3035 = hc.to_crs("EPSG:3035") if hc.crs and str(hc.crs) != "EPSG:3035" else hc.copy()
    station_geoms_3035 = (
        lv_stations.to_crs("EPSG:3035").set_index("segment_id")["geometry"].to_dict()
    )

    all_lengths: list[float] = []
    fallback_count = 0

    for seg_id, group in hc.groupby("segment_id"):
        station_name = seg_to_station.get(seg_id)
        if station_name is None or station_name not in G:
            # no lv_station node found in graph — use Euclidean fallback for whole subgrid
            station_geom_3035 = station_geoms_3035.get(seg_id)
            if station_geom_3035 is None:
                continue
            hc_seg_3035 = hc_3035[hc_3035["segment_id"] == seg_id]
            for _, hc_row in hc_seg_3035.iterrows():
                dist_m = station_geom_3035.distance(hc_row.geometry)
                all_lengths.append(dist_m / 1000.0)
            fallback_count += len(group)
            continue

        try:
            dist_map = nx.single_source_dijkstra_path_length(G, station_name, weight="weight")
        except nx.NetworkXError:
            continue

        building_names = set(group["dave_name"].tolist())
        for name in building_names:
            if name in dist_map:
                all_lengths.append(dist_map[name])
            else:
                # building not reachable in graph — Euclidean fallback for this node
                station_geom_3035 = station_geoms_3035.get(seg_id)
                hc_match = hc_3035[hc_3035["dave_name"] == name]
                if station_geom_3035 is not None and not hc_match.empty:
                    dist_m = station_geom_3035.distance(hc_match.iloc[0].geometry)
                    all_lengths.append(dist_m / 1000.0)
                    fallback_count += 1

    if fallback_count > 0:
        warnings.warn(
            f"{fallback_count} building connections used Euclidean distance fallback "
            "(not reachable in graph).",
            stacklevel=3,
        )

    return all_lengths
