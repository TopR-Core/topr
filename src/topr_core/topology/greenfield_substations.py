# Copyright (c) 2022-2024 by Fraunhofer Institute for Energy Economics and Energy System Technology (IEE)
# Kassel and individual contributors (see AUTHORS file for details).
# All rights reserved.
# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

from __future__ import annotations

import numpy as np
from geopandas import GeoDataFrame
from pandas import Series
from shapely.geometry import Point

from topr_core.settings import dave_settings


def fill_substation_gaps(
    grid_data,
    area_type: str | None,
    radius_m: float | None = None,
    hc_min: float | None = None,
    hc_max: float | None = None,
) -> GeoDataFrame:
    """Synthesise the substations needed so that every subgrid can be served.

    Service nodes are handled in two groups, and both are held to the same limits:

      - **Beyond r of every existing substation** — no substation serves them yet, so a
        density pass (Mean Shift with bandwidth r) proposes clusters, and each is bisected
        until it can be served.
      - **Within r of an existing substation** — provisionally assigned to the nearest
        one, forming its territory. That territory is bisected the same way; the observed
        substation stays where it is and only the extra centroids are added.

    Testing the covered group matters because an existing substation's subgrid is not
    chosen by TopR — it is the Dijkstra cell, bounded by wherever its neighbours fall, so
    it can carry any load at all. Skipping it would apply the load ceiling to the
    greenfield part of the network only.

    A cluster is servable when some rating in the area type's catalogue carries its
    coincident load at or below the Belastungsgrad and it holds at most hc_max building
    connections.

    Note that the provisional territory is a Euclidean nearest-substation cell, while the
    real subgrid is a Dijkstra cell, so the test is approximate — the same approximation
    the density pass already makes. ``validate_lv_subgrids`` reports whatever the
    approximation misses rather than silently absorbing it.

    Returns GeoDataFrame with columns [dave_name, voltage_level, source, geometry], empty
    when no additional substation is required.
    """
    existing = grid_data.components_power.substations.mv_lv
    lv_nodes = grid_data.lv_data.lv_nodes

    service_nodes = lv_nodes[lv_nodes["node_type"] == "service_node"].copy()
    if service_nodes.empty:
        return _empty_gdf()

    if area_type is None:
        area_type = dave_settings["area_type"]

    params = dave_settings["area_type_params"][area_type]
    r = radius_m if radius_m is not None else params["radius_m"]
    hc_max = hc_max if hc_max is not None else params["max"]
    hc_min = hc_min if hc_min is not None else params["min"]

    from topr_core.components.transformers import mvlv_trafo_ceiling_kva

    max_kva = mvlv_trafo_ceiling_kva(area_type)

    service_3035 = service_nodes.to_crs(dave_settings["crs_meter"])
    weights, counts, units = _load_per_service_node(lv_nodes, service_3035)

    all_coords = np.array([[g.x, g.y] for g in service_3035.geometry])

    if existing.empty:
        uncovered_mask = np.ones(len(all_coords), dtype=bool)
        nearest_existing = np.zeros(len(all_coords), dtype=int)
    else:
        from scipy.spatial import cKDTree

        existing_3035 = existing.to_crs(dave_settings["crs_meter"])
        existing_coords = np.array([[g.x, g.y] for g in existing_3035.geometry])
        dists, nearest_existing = cKDTree(existing_coords).query(all_coords, k=1)
        uncovered_mask = dists > r

    centroids_3035: list[tuple[float, float]] = []

    # Group 1 — no substation within r: propose new ones with the density pass.
    if uncovered_mask.any():
        centroids_3035.extend(
            _cluster_with_refinement(
                all_coords[uncovered_mask],
                weights[uncovered_mask],
                counts[uncovered_mask],
                r,
                hc_max,
                max_kva,
                units=units[uncovered_mask],
            )
        )

    # Group 2 — covered by an existing substation: test that substation's territory and
    # add substations only where it cannot serve the load on its own. The observed
    # position is kept, so the centroid closest to it is dropped rather than duplicated.
    n_relieved = 0
    if not existing.empty and (~uncovered_mask).any():
        existing_3035 = existing.to_crs(dave_settings["crs_meter"])
        for sub_idx in np.unique(nearest_existing[~uncovered_mask]):
            terr = (~uncovered_mask) & (nearest_existing == sub_idx)
            if terr.sum() == 0:
                continue
            sub_centroids, _ = bisect_until_servable(
                all_coords[terr], weights[terr], counts[terr], hc_max, max_kva, units=units[terr]
            )
            if len(sub_centroids) < 2:
                continue  # the existing substation can serve its territory alone
            origin = existing_3035.iloc[int(sub_idx)].geometry
            keep = min(
                range(len(sub_centroids)),
                key=lambda i: (
                    (sub_centroids[i][0] - origin.x) ** 2 + (sub_centroids[i][1] - origin.y) ** 2
                ),
            )
            centroids_3035.extend(c for i, c in enumerate(sub_centroids) if i != keep)
            n_relieved += 1
        if n_relieved:
            print(
                f"[gap_fill] {n_relieved} existing substation(s) could not serve their "
                f"territory within {max_kva:.0f} kVA / {hc_max:g} HCs — added relief substations"
            )

    if not centroids_3035:
        return _empty_gdf()

    centroids_gdf = GeoDataFrame(
        {"geometry": [Point(cx, cy) for cx, cy in centroids_3035]},
        crs=dave_settings["crs_meter"],
    ).to_crs(dave_settings["crs_main"])

    offset = len(existing)
    synthetic = GeoDataFrame(
        {
            "dave_name": Series([f"substation_6_{offset + i}" for i in range(len(centroids_gdf))]),
            "voltage_level": 6,
            "source": "greenfield",
            "geometry": centroids_gdf.geometry.values,
        },
        crs=dave_settings["crs_main"],
    )

    return synthetic


# ---------------------------------------------------------------------------
# Two-stage clustering
# ---------------------------------------------------------------------------


def _cluster_with_refinement(
    coords: np.ndarray,
    weights: np.ndarray,
    counts: np.ndarray,
    radius: float,
    hc_max: float,
    max_kva: float,
    max_depth: int = 8,
    units: np.ndarray | None = None,
) -> list[tuple[float, float]]:
    """Cluster coords with a density algorithm, then bisect clusters no substation can serve.

    Stage 1 — density pass (Mean Shift): groups buildings into spatial clusters
    that reflect the local street/building layout.

    Stage 2 — recursive k-means refinement: a cluster is accepted when its coincident
    load is at most ``max_kva`` — the capacity of a fully populated substation at the
    planned Belastungsgrad — and it holds at most ``hc_max`` buildings. Otherwise it is
    bisected and each half re-tested, so a cluster is cut only as far as it takes for a
    permitted substation to serve it.

    Bisecting rather than cutting straight to ceil(n / target) matters: k-means splits on
    position, so the halves come out uneven, and re-testing each one lets a dense half
    split again while a sparse half stops early. Splitting to a fixed target instead
    drives every resulting subgrid to the same size, which is not what real networks look
    like.

    Note that splitting *raises* total load: a group of n connections is diversified by
    the Kerber factor g(n), and two halves are each less diversified than the whole. Two
    cuts therefore buy less relief than the arithmetic suggests.

    ``weights`` holds per-point installed peak kW, ``counts`` the number of building
    connections and ``units`` the number of households behind each point (see
    aggregation.coincidence_units), or the buildings' summed load vectors per point
    (aggregation.load_vectors), all parallel to ``coords``. Several buildings can
    share one service node: hc_max is defined over building connections and the
    coincidence factor over households, neither over service nodes. Without ``units``
    the coincidence factor falls back to ``counts``.

    Returns a flat list of (x, y) centroid tuples in EPSG:3035.
    """
    labels = _cluster_meanshift(coords, radius)

    centroids: list[tuple[float, float]] = []
    n_forced = 0
    for label in np.unique(labels):
        mask = labels == label
        sub, forced = bisect_until_servable(
            coords[mask],
            weights[mask],
            counts[mask],
            hc_max,
            max_kva,
            max_depth,
            units=None if units is None else units[mask],
        )
        centroids.extend(sub)
        n_forced += forced

    print(
        f"[gap_fill] load gate: ceiling {max_kva:.0f} kVA, hc_max {hc_max:g} "
        f"-> {len(centroids)} cluster(s) from {len(np.unique(labels))} density cluster(s)"
        + (f"; {n_forced} accepted oversized (no further split possible)" if n_forced else "")
    )
    return centroids


def bisect_until_servable(
    coords: np.ndarray,
    weights: np.ndarray,
    counts: np.ndarray,
    hc_max: float,
    max_kva: float,
    max_depth: int = 8,
    units: np.ndarray | None = None,
) -> tuple[list[tuple[float, float]], int]:
    """Recursively bisect a point set until every part can be served by one substation.

    A part is accepted when its coincident load is at most ``max_kva`` and it holds at
    most ``hc_max`` building connections; otherwise it is cut in two with k-means and
    each half re-tested.

    Bisecting rather than cutting straight to ceil(n / target) matters: k-means splits on
    position, so the halves come out uneven, and re-testing each one lets a dense half
    split again while a sparse half stops early. Splitting to a fixed target instead
    drives every resulting subgrid to the same size, which is not what real networks look
    like.

    Note that splitting *raises* total load: a group of n connections is diversified by
    the Kerber factor g(n), and two halves are each less diversified than the whole. Two
    cuts therefore buy less relief than the arithmetic suggests.

    Shared by greenfield placement and by the post-clustering oversized split, so both
    apply exactly the same rule.

    Returns ``(centroids, n_forced)`` where ``n_forced`` counts parts accepted while still
    oversized because their geometry admits no further split — coincident points, or the
    depth limit.
    """
    from topr_core.analysis.aggregation import coincident_kva
    from topr_core.analysis.aggregation import coincident_load_kva

    ceiling = max_kva if max_kva > 0 else float("inf")
    centroids: list[tuple[float, float]] = []
    n_forced = 0

    if units is None:
        units = counts

    def _accept_or_split(
        pts: np.ndarray, w: np.ndarray, c: np.ndarray, u: np.ndarray, depth: int
    ) -> None:
        nonlocal n_forced
        if len(pts) == 0:
            return
        n_conn = int(c.sum())
        if u.ndim == 2:
            load_kva = coincident_load_kva(u.sum(axis=0))
        else:
            load_kva = coincident_kva(float(w.sum()), int(u.sum()))

        if (load_kva <= ceiling and n_conn <= hc_max) or len(pts) == 1:
            centroids.append(tuple(pts.mean(axis=0)))
            return
        if depth >= max_depth:
            # Degenerate geometry (many coincident points) can defeat k-means; accept
            # rather than recurse forever, and report it so it is not silently absorbed.
            n_forced += 1
            centroids.append(tuple(pts.mean(axis=0)))
            return

        sub_labels = _cluster_kmeans(pts, 2)
        groups = np.unique(sub_labels)
        if len(groups) < 2:
            # k-means collapsed to one group — no split is possible, so accept.
            n_forced += 1
            centroids.append(tuple(pts.mean(axis=0)))
            return
        for sub_label in groups:
            mask = sub_labels == sub_label
            _accept_or_split(pts[mask], w[mask], c[mask], u[mask], depth + 1)

    _accept_or_split(coords, weights, counts, units, 0)
    return centroids, n_forced


# ---------------------------------------------------------------------------
# Algorithm implementations
# ---------------------------------------------------------------------------


def _load_per_service_node(lv_nodes, service_3035) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Installed peak kW, building count and summed load vectors per service node.

    All three are aligned with ``service_3035``; the load vectors (aggregation.load_vectors)
    carry installed kW and units per load category, one row per service node.

    ``peak_kw`` sits on building_connection nodes, but clustering runs on service nodes
    (the road-side end of each service line). The two are linked geometrically rather
    than by bus name — ``line_buildings`` carries no from_bus/to_bus — so each building
    is assigned to its nearest service node and the loads summed where several buildings
    share one.

    The building count feeds hc_max and the units the coincidence factor of each load
    category (see aggregation.coincidence_units); using service nodes instead would undercount
    both and overstate the coincident load.

    Falls back to zero load with one connection per node when ``peak_kw`` has not been
    estimated, which leaves the load gate inactive rather than wrong.
    """
    n_service = len(service_3035)
    if n_service == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    if "peak_kw" not in lv_nodes.columns or "node_type" not in lv_nodes.columns:
        return np.zeros(n_service), np.ones(n_service), np.ones(n_service)

    buildings = lv_nodes[lv_nodes["node_type"] == "building_connection"]
    if buildings.empty:
        return np.zeros(n_service), np.ones(n_service), np.ones(n_service)

    from scipy.spatial import cKDTree

    from topr_core.analysis.aggregation import load_vectors

    b_3035 = buildings.to_crs(dave_settings["crs_meter"])
    b_coords = np.array([[g.x, g.y] for g in b_3035.geometry])
    s_coords = np.array([[g.x, g.y] for g in service_3035.geometry])

    _, nearest = cKDTree(s_coords).query(b_coords, k=1)
    weights = np.zeros(n_service)
    counts = np.zeros(n_service)
    np.add.at(weights, nearest, b_3035["peak_kw"].fillna(0.0).to_numpy(dtype=float))
    np.add.at(counts, nearest, 1.0)
    vectors = load_vectors(b_3035)
    units = np.zeros((n_service, vectors.shape[1]))
    np.add.at(units, nearest, vectors)
    return weights, counts, units


def _cluster_meanshift(coords: np.ndarray, bandwidth: float) -> np.ndarray:
    from sklearn.cluster import MeanShift

    return MeanShift(bandwidth=bandwidth, bin_seeding=True).fit_predict(coords)


def _cluster_kmeans(coords: np.ndarray, n_clusters: int) -> np.ndarray:
    from sklearn.cluster import KMeans

    return KMeans(n_clusters=n_clusters, n_init="auto", random_state=0).fit_predict(coords)


def _empty_gdf() -> GeoDataFrame:
    return GeoDataFrame(
        columns=["dave_name", "voltage_level", "source", "geometry"],
        crs=dave_settings["crs_main"],
    )
