# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

from collections import Counter
from collections import deque
from itertools import pairwise

import networkx as nx
import numpy as np
from geopandas import GeoDataFrame
from geopandas import GeoSeries
from pandas import concat
from pyproj import Transformer
from shapely.geometry import LineString
from shapely.geometry import Point
from shapely.ops import substring
from shapely.strtree import STRtree

from topr_core.settings import dave_settings

_TO_METRE = Transformer.from_crs(
    dave_settings["crs_main"], dave_settings["crs_meter"], always_xy=True
)


def _distance_km(p1, p2):
    """Ground distance in km between two lon/lat points."""
    x1, y1 = _TO_METRE.transform(p1.x, p1.y)
    x2, y2 = _TO_METRE.transform(p2.x, p2.y)
    return float(np.hypot(x2 - x1, y2 - y1)) / 1000


try:
    from sklearn.cluster import KMeans  # noqa: F401
    from sklearn.cluster import SpectralClustering  # noqa: F401
    from sklearn.preprocessing import StandardScaler  # noqa: F401
except ImportError:
    pass

try:
    from scipy.spatial.distance import cdist  # noqa: F401
except ImportError:
    pass


class LVSubgridCreator:
    def __init__(self, nodes_file, lines_file, substations_file):
        self.nodes_file = nodes_file
        self.lines_file = lines_file
        self.substations_file = substations_file

        self.lv_nodes = None
        self.lv_lines = None
        self.substation_locations = None
        self.network_graph = None
        self.substations = None
        self.modified_lines = None

    def build_network_graph(self):
        """Build NetworkX graph from LV nodes and lines."""
        print("\n🔄 Building network graph (nodes + lines)...")

        self.network_graph = nx.Graph()

        for _idx, node in self.lv_nodes.iterrows():
            node_id = node["dave_name"]
            coords = (node.geometry.x, node.geometry.y)
            self.network_graph.add_node(
                node_id,
                coords=coords,
                geometry=node.geometry,
                node_type=node.get("node_type", ""),
            )

        added_edges = 0
        skipped_edges = 0
        for _idx, line in self.lv_lines.iterrows():
            from_bus = line["from_bus"]
            to_bus = line["to_bus"]
            length = line["length_km"]
            if from_bus in self.network_graph and to_bus in self.network_graph:
                self.network_graph.add_edge(
                    from_bus, to_bus, weight=length, line_data=line.to_dict()
                )
                added_edges += 1
            else:
                skipped_edges += 1

        print(
            f"  ✅ Graph: {self.network_graph.number_of_nodes():,} nodes, "
            f"{self.network_graph.number_of_edges():,} edges "
            f"(added: {added_edges}, skipped: {skipped_edges})"
        )
        return True

    def connect_substations_to_network(self):
        """Connect MV/LV substation locations to the LV network at suitable connection points."""
        print(f"\n🔄 Connecting {len(self.substation_locations)} substations to network...")

        suitable_nodes = []
        for _idx, node in self.lv_nodes.iterrows():
            node_type = str(node.get("node_type", "")).lower()
            if node_type in ["road_junction", "grid_connection"]:
                suitable_nodes.append(
                    {
                        "node_id": node["dave_name"],
                        "coords": (node.geometry.x, node.geometry.y),
                        "node_type": node_type,
                    }
                )

        if len(suitable_nodes) == 0:
            print("  ⚠️  No suitable connection nodes — using all nodes as fallback...")
            for _idx, node in self.lv_nodes.iterrows():
                suitable_nodes.append(
                    {
                        "node_id": node["dave_name"],
                        "coords": (node.geometry.x, node.geometry.y),
                        "node_type": "fallback",
                    }
                )

        substation_connections = []
        connected_substations = []

        # nearest node and edge weight in metres: Euclid on lon/lat overweights east-west
        # distances, and the graph's other edges are weighted in km
        node_xy_m = np.array([_TO_METRE.transform(*n["coords"]) for n in suitable_nodes])
        # a relief station placed for the voltage drop sits beside the point of the street
        # where its buildings are supplied, which need not be a junction: an industrial
        # estate's service road may have none for hundreds of metres
        service_nodes = [
            {
                "node_id": node["dave_name"],
                "coords": (node.geometry.x, node.geometry.y),
                "node_type": "service_node",
            }
            for _idx, node in self.lv_nodes.iterrows()
            if str(node.get("node_type", "")).lower() == "service_node"
            and node["dave_name"] in self.network_graph
        ]
        relief_nodes = suitable_nodes + service_nodes
        relief_xy_m = np.array([_TO_METRE.transform(*n["coords"]) for n in relief_nodes])

        for _idx, substation in self.substation_locations.iterrows():
            substation_coords = (substation.geometry.x, substation.geometry.y)
            substation_id = substation["dave_name"]

            min_distance = float("inf")
            best_connection = None
            if substation.get("placed_for") == "voltage" and len(relief_xy_m):
                distances_m = np.hypot(*(relief_xy_m - _TO_METRE.transform(*substation_coords)).T)
                nearest = int(np.argmin(distances_m))
                min_distance = float(distances_m[nearest]) / 1000  # km
                best_connection = relief_nodes[nearest]
            elif len(node_xy_m):
                distances_m = np.hypot(*(node_xy_m - _TO_METRE.transform(*substation_coords)).T)
                nearest = int(np.argmin(distances_m))
                min_distance = float(distances_m[nearest]) / 1000  # km
                best_connection = suitable_nodes[nearest]

            if best_connection:
                self.network_graph.add_node(
                    substation_id,
                    coords=substation_coords,
                    geometry=substation.geometry,
                    node_type="lv_station",
                )
                self.network_graph.add_edge(
                    substation_id,
                    best_connection["node_id"],
                    weight=min_distance,
                    line_type="substation_connection",
                )
                connected_substations.append(
                    {
                        "substation_id": substation_id,
                        "connected_node": best_connection["node_id"],
                        "distance_m": min_distance * 1000,
                        "connection_type": best_connection["node_type"],
                        "geometry": substation.geometry,
                    }
                )
                substation_connections.append(
                    {
                        "from_bus": substation_id,
                        "to_bus": best_connection["node_id"],
                        "length_km": min_distance,
                        "line_type": "substation_connection",
                        "geometry": LineString([substation_coords, best_connection["coords"]]),
                    }
                )

        self.connected_substations = connected_substations
        self.substation_connection_lines = substation_connections
        print(f"  ✅ Connected {len(connected_substations)} substations to network")
        return True

    def segment_network(self, target_buildings_per_subnetwork=250, tolerance=0.3):
        """Assign each node to closest substation via network shortest path (Dijkstra)."""
        print("\n🔄 Segmenting network by substation assignment...")

        if not hasattr(self, "connected_substations") or not self.connected_substations:
            raise ValueError(
                "No substations connected. Run connect_substations_to_network() first."
            )

        substation_nodes = [t["substation_id"] for t in self.connected_substations]
        n_subnetworks = len(substation_nodes)

        building_connection_nodes = [
            n
            for n in self.network_graph.nodes()
            if str(self.network_graph.nodes[n].get("node_type", "")).lower()
            not in ["road_junction", "grid_connection", "lv_station"]
        ]

        total_bc = len(building_connection_nodes)
        target_buildings_per_subnetwork = max(1, total_bc // n_subnetworks)
        print(
            f"  📊 {total_bc} building connections across {n_subnetworks} substations "
            f"(target {target_buildings_per_subnetwork}/segment)"
        )

        initial_segments = self._assign_nodes_by_network_distance(substation_nodes)

        self.network_segments = {}
        self.node_to_segment = {}

        n_empty = 0
        for segment_id, node_set in initial_segments.items():
            # A substation can win no nodes at all when another one is closer to every
            # node — most often because two substations snapped to the same or adjacent
            # road junctions. _assign_nodes_by_network_distance pre-creates one entry per
            # substation, so that arrives here as an empty set. nx.is_connected raises
            # NetworkXPointlessConcept on the resulting null graph, so the emptiness has
            # to be tested before connectivity, not alongside it.
            if not node_set:
                n_empty += 1
                self.network_segments[segment_id] = {
                    "nodes": set(),
                    "is_connected": False,
                    "subgraph": self.network_graph.subgraph([]),
                    "num_nodes": 0,
                    "building_connections": 0,
                    "building_connection_nodes": [],
                    "infrastructure_nodes": 0,
                }
                continue

            subgraph = self.network_graph.subgraph(node_set)
            if len(node_set) > 1 and not nx.is_connected(subgraph):
                # keep the part the substation itself sits in; the largest part can be a
                # piece the substation has no path to within its own territory
                station = substation_nodes[segment_id]
                components = list(nx.connected_components(subgraph))
                node_set = next((c for c in components if station in c), max(components, key=len))
                subgraph = self.network_graph.subgraph(node_set)

            seg_buildings = [n for n in node_set if n in building_connection_nodes]
            self.network_segments[segment_id] = {
                "nodes": node_set,
                "is_connected": nx.is_connected(subgraph),
                "subgraph": subgraph,
                "num_nodes": len(node_set),
                "building_connections": len(seg_buildings),
                "building_connection_nodes": seg_buildings,
                "infrastructure_nodes": len(node_set) - len(seg_buildings),
            }
            for node in node_set:
                self.node_to_segment[node] = segment_id

        if n_empty:
            print(
                f"  ⚠️  {n_empty} substation(s) won no nodes (a closer substation took "
                f"them all) — their segments are empty"
            )

        counts = [s["building_connections"] for s in self.network_segments.values()]
        print(
            f"  ✅ {len(self.network_segments)} segments — buildings/segment: "
            f"min {min(counts)}, max {max(counts)}, avg {np.mean(counts):.1f}"
        )
        self.building_connection_stats = {
            "total_building_connections": total_bc,
            "building_connections_per_subnetwork": counts,
            "target_buildings_per_subnetwork": target_buildings_per_subnetwork,
            "min_buildings_achieved": min(counts) if counts else 0,
            "max_buildings_achieved": max(counts) if counts else 0,
            "avg_buildings_achieved": float(np.mean(counts)) if counts else 0,
            "std_buildings_achieved": float(np.std(counts)) if counts else 0,
        }
        return True

    def _assign_nodes_by_network_distance(self, substation_nodes):
        """Assign each network node to the closest substation via Dijkstra."""
        segments = {i: set() for i in range(len(substation_nodes))}
        substation_distances = {}
        for i, substation_node in enumerate(substation_nodes):
            try:
                substation_distances[i] = nx.single_source_dijkstra_path_length(
                    self.network_graph, substation_node, weight="weight"
                )
            except nx.NetworkXError:
                substation_distances[i] = {}

        unassigned = []
        for node in self.network_graph.nodes():
            closest = None
            min_dist = float("inf")
            for s_id, distances in substation_distances.items():
                if node in distances and distances[node] < min_dist:
                    min_dist = distances[node]
                    closest = s_id
            if closest is not None:
                segments[closest].add(node)
            else:
                unassigned.append(node)

        if unassigned:
            # Not merged into any segment: they have no road path to any substation, and
            # adding them to the largest segment let segment_network keep the island instead
            # of the substation's own territory whenever the island was the bigger piece.
            n_bc = sum(
                1
                for n in unassigned
                if self.network_graph.nodes[n].get("node_type") == "building_connection"
            )
            print(
                f"  ⚠️  {len(unassigned)} node(s) ({n_bc} building(s)) are not reachable "
                f"from any substation and stay unassigned"
            )

        return segments

    def _path_to_line_geometry(self, path):
        """Build a LineString following graph edge geometries along a node path."""
        if len(path) < 2:
            return None
        coords = []
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            edge_data = self.network_graph.edges[u, v]
            line_data = edge_data.get("line_data") or {}
            geom = line_data.get("geometry")
            if geom and hasattr(geom, "coords") and len(geom.coords) >= 2:
                ec = list(geom.coords)
                u_c = self.network_graph.nodes[u].get("coords")
                if u_c and abs(ec[0][0] - u_c[0]) > abs(ec[-1][0] - u_c[0]):
                    ec = ec[::-1]
                coords.extend(ec[1:] if coords else ec)
            else:
                u_c = self.network_graph.nodes[u].get("coords")
                v_c = self.network_graph.nodes[v].get("coords")
                if u_c and v_c:
                    coords.extend([v_c] if coords else [u_c, v_c])
        return LineString(coords) if len(coords) >= 2 else None

    def identify_boundary_distributors(self):
        """Cluster boundary junctions (temp_dists) and snap each cluster to a CD road junction.

        Algorithm:
        1. Collect every inter-segment edge endpoint as a temp_dist (deduped by node_id).
        2. Cluster with DBSCAN (eps = lv_cd_snap_radius_m metres).
        3. For each cluster: snap to the best-scoring road junction near the centroid.
        4. For each temp_dist: compute the road-network shortest path to the CD.
        5. Store all path nodes in all_protected_nodes for optimize_subnetwork_paths().
        """

        try:
            from sklearn.cluster import DBSCAN as _DBSCAN
        except ImportError:
            print("  ⚠️  scikit-learn not available — CD clustering skipped")
            self.distributor_candidates = []
            self.all_protected_nodes = set()
            return True

        try:
            from pyproj import Transformer
        except ImportError:
            print("  ⚠️  pyproj not available — CD clustering skipped")
            self.distributor_candidates = []
            self.all_protected_nodes = set()
            return True

        snap_radius_m = dave_settings["lv_cd_snap_radius_m"]
        min_road_deg = dave_settings["lv_distributor_min_degree"]

        # Pre-compute main_cable_count and road_degree per node
        main_cable_count: dict = {}
        for _, line in self.lv_lines.iterrows():
            if line.get("line_type") == "line_connections":
                for bus_col in ("from_bus", "to_bus"):
                    bus = line.get(bus_col)
                    if bus:
                        main_cable_count[bus] = main_cable_count.get(bus, 0) + 1

        def _road_degree(node):
            return sum(
                1
                for nb in self.network_graph.neighbors(node)
                if self.network_graph.nodes[nb].get("node_type") == "road_junction"
            )

        # Step 1: collect all inter-segment edge endpoints as temp_dists (dedup by node_id)
        temp_dist_map: dict = {}
        for u, v, _ in self.network_graph.edges(data=True):
            seg_u = self.node_to_segment.get(u)
            seg_v = self.node_to_segment.get(v)
            if seg_u is None or seg_v is None or seg_u == seg_v:
                continue
            for node, seg in [(u, seg_u), (v, seg_v)]:
                if node not in temp_dist_map:
                    nd = self.network_graph.nodes[node]
                    geom = nd.get("geometry")
                    if geom is None:
                        c = nd.get("coords")
                        if c is None:
                            continue
                        geom = Point(c[0], c[1])
                    temp_dist_map[node] = {
                        "node_id": node,
                        "segment_id": seg,
                        "geometry": geom,
                    }

        if not temp_dist_map:
            self.distributor_candidates = []
            self.all_protected_nodes = set()
            print("  🔌 No inter-segment boundaries found")
            return True

        temp_dists = list(temp_dist_map.values())

        # Step 2: project to EPSG:3035 and DBSCAN cluster
        to_3035 = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
        from_3035 = Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)
        coords_3035 = np.array(
            [to_3035.transform(td["geometry"].x, td["geometry"].y) for td in temp_dists]
        )
        labels = _DBSCAN(eps=snap_radius_m, min_samples=1).fit(coords_3035).labels_

        # Step 3 & 4: for each cluster find CD junction and compute paths
        self.distributor_candidates = []
        self.all_protected_nodes = set()

        cluster_ids = set(labels)
        for cluster_label in cluster_ids:
            member_indices = [i for i, lbl in enumerate(labels) if lbl == cluster_label]
            members = [temp_dists[i] for i in member_indices]
            member_segments = {m["segment_id"] for m in members}

            # Cluster centroid in EPSG:4326
            cx = float(np.mean(coords_3035[member_indices, 0]))
            cy = float(np.mean(coords_3035[member_indices, 1]))
            centroid_lon, centroid_lat = from_3035.transform(cx, cy)
            centroid_geom = Point(centroid_lon, centroid_lat)

            # Find best road junction in any member segment
            candidates = []
            for node in self.network_graph.nodes():
                nd = self.network_graph.nodes[node]
                if nd.get("node_type") != "road_junction":
                    continue
                if self.node_to_segment.get(node) not in member_segments:
                    continue
                geom = nd.get("geometry")
                if geom is None:
                    c = nd.get("coords")
                    if c is None:
                        continue
                    geom = Point(c[0], c[1])
                candidates.append(
                    {
                        "node_id": node,
                        "geometry": geom,
                        "road_degree": _road_degree(node),
                        "main_cable_count": main_cable_count.get(node, 0),
                        "distance": centroid_geom.distance(geom),
                    }
                )

            # Apply min-degree filter, fall back to nearest if nothing qualifies
            qualified = [c for c in candidates if c["road_degree"] >= min_road_deg]
            if not qualified:
                qualified = candidates
            if not qualified:
                continue

            max_dist = max(c["distance"] for c in qualified) or 1e-9
            for c in qualified:
                c["score"] = (
                    c["main_cable_count"] * 100
                    + (1 - c["distance"] / max_dist) * 50
                    + c["road_degree"] * 10
                )
            best_cd = max(qualified, key=lambda c: c["score"])
            cd_id = best_cd["node_id"]
            cd_seg = self.node_to_segment.get(cd_id)
            cd_geom = best_cd["geometry"]

            # Compute road-network path from each temp_dist to CD
            member_paths = []
            for member in members:
                td_id = member["node_id"]
                if td_id == cd_id:
                    continue  # trivial — temp_dist IS the CD
                try:
                    path = nx.shortest_path(self.network_graph, td_id, cd_id, weight="weight")
                except nx.NetworkXNoPath:
                    continue
                path_geom = self._path_to_line_geometry(path)
                if path_geom is None:
                    continue
                path_len = sum(
                    self.network_graph.edges[path[i], path[i + 1]].get("weight", 0.001)
                    for i in range(len(path) - 1)
                )
                self.all_protected_nodes.update(path)
                member_paths.append(
                    {
                        "td_id": td_id,
                        "td_segment": member["segment_id"],
                        "path": path,
                        "path_geom": path_geom,
                        "path_len_km": path_len,
                        "is_switch": member["segment_id"] != cd_seg,
                    }
                )

            if not member_paths:
                continue

            self.distributor_candidates.append(
                {
                    "cd_id": cd_id,
                    "cd_geometry": cd_geom,
                    "cd_segment": cd_seg,
                    "members": member_paths,
                }
            )

        print(
            f"  🔌 {len(self.distributor_candidates)} CD cluster(s) from "
            f"{len(temp_dist_map)} boundary junction(s)"
        )
        return True

    # ---------------------------------------------------------------------------
    # COMMENTED OUT: midpoint CD placement (v1 approach).
    # ---------------------------------------------------------------------------
    # def identify_boundary_distributors_midpoint(self):
    #     """Place a cable distributor at the geometric midpoint of each inter-segment edge."""
    #     self.distributor_candidates = {}
    #     processed_pairs = set()
    #     for u, v, edge_data in self.network_graph.edges(data=True):
    #         seg_u = self.node_to_segment.get(u)
    #         seg_v = self.node_to_segment.get(v)
    #         if seg_u is None or seg_v is None or seg_u == seg_v:
    #             continue
    #         pair = frozenset({seg_u, seg_v})
    #         if pair in processed_pairs:
    #             continue
    #         line_data = edge_data.get("line_data", {})
    #         length_km = line_data.get("length_km", 0.001)
    #         geom = line_data.get("geometry")
    #         if geom is not None and hasattr(geom, "interpolate"):
    #             midpoint = geom.interpolate(0.5, normalized=True)
    #         else:
    #             coords_u = self.network_graph.nodes[u].get("coords")
    #             coords_v = self.network_graph.nodes[v].get("coords")
    #             if coords_u is None or coords_v is None:
    #                 continue
    #             midpoint = Point(
    #                 (coords_u[0] + coords_v[0]) / 2.0,
    #                 (coords_u[1] + coords_v[1]) / 2.0,
    #             )
    #         self.distributor_candidates[pair] = {
    #             "cd_geometry": midpoint, "seg_A": seg_u, "seg_B": seg_v,
    #             "junc_A": u, "junc_B": v, "length_km": length_km,
    #         }
    #         processed_pairs.add(pair)
    #     print(f"  🔌 {len(self.distributor_candidates)} cable distributor candidate(s) identified")
    #     return True

    # ---------------------------------------------------------------------------
    # COMMENTED OUT: junction-snapping CD placement (v2 approach).
    # Kept for reference — reverted to midpoint approach above.
    # ---------------------------------------------------------------------------
    # def identify_boundary_distributors_junction_snap(self):
    #     """Select one road_junction per adjacent segment pair to become a cable distributor.
    #
    #     Uses cable distance (network shortest path) from each candidate junction to the
    #     midpoint of the inter-segment edge, scored by:
    #       (1 - cable_dist/max_dist) * 10  +  main_cable_count * 5  +  degree * 1
    #     Hard minimum: junction degree >= lv_distributor_min_degree.
    #     Falls back to the closest qualifying junction anywhere in both segments when none
    #     is found within lv_cd_snap_radius_m.
    #
    #     After selecting the CD, computes the shortest path from CD to the boundary
    #     junction in CD's own segment. Path nodes excluding CD are stored as
    #     nodes_to_reassign and will be moved to the opposite segment by
    #     apply_cd_segment_reassignment(). The first edge leaving CD toward that path
    #     becomes the switch line (no synthetic lines are created).
    #     """
    #     import math
    #
    #     min_deg = dave_settings["lv_distributor_min_degree"]
    #     snap_radius_km = dave_settings["lv_cd_snap_radius_m"] / 1000.0
    #     self.distributor_candidates = {}
    #     processed_pairs = set()
    #     used_cd_nodes: set = set()  # graph node IDs already claimed as CDs
    #
    #     # Pre-compute main_cable_count (line_connections lines) per node from lv_lines.
    #     main_cable_count: dict = {}
    #     for _, line in self.lv_lines.iterrows():
    #         if line.get("line_type") == "line_connections":
    #             for bus_col in ("from_bus", "to_bus"):
    #                 bus = line.get(bus_col)
    #                 if bus:
    #                     main_cable_count[bus] = main_cable_count.get(bus, 0) + 1
    #
    #     def _edge_weight(a, b, d):
    #         return d.get("line_data", {}).get("length_km", 0.001)
    #
    #     def _road_degree(node):
    #         """Count only edges to other road_junction nodes (excludes service stubs)."""
    #         return sum(
    #             1 for nb in self.network_graph.neighbors(node)
    #             if self.network_graph.nodes[nb].get("node_type") == "road_junction"
    #         )
    #
    #     for u, v, edge_data in self.network_graph.edges(data=True):
    #         seg_u = self.node_to_segment.get(u)
    #         seg_v = self.node_to_segment.get(v)
    #         if seg_u is None or seg_v is None or seg_u == seg_v:
    #             continue
    #
    #         pair = frozenset({seg_u, seg_v})
    #         if pair in processed_pairs:
    #             continue
    #
    #         # Get line geometry and length
    #         line_data = edge_data.get("line_data", {})
    #         length_km = line_data.get("length_km", 0.001)
    #         half_km = length_km / 2.0
    #
    #         # Cable distances from both endpoints with cutoff = 3× snap radius
    #         cutoff = snap_radius_km * 3
    #         dist_from_u = nx.single_source_dijkstra_path_length(
    #             self.network_graph, u, weight=_edge_weight, cutoff=cutoff
    #         )
    #         dist_from_v = nx.single_source_dijkstra_path_length(
    #             self.network_graph, v, weight=_edge_weight, cutoff=cutoff
    #         )
    #         reachable = set(dist_from_u) | set(dist_from_v)
    #
    #         def _cable_dist(node, _dfu=dist_from_u, _dfv=dist_from_v, _hkm=half_km):
    #             return min(_dfu.get(node, math.inf), _dfv.get(node, math.inf)) + _hkm
    #
    #         def _is_qualifying(node):
    #             nd = self.network_graph.nodes[node]
    #             return (
    #                 nd.get("node_type") == "road_junction"
    #                 and self.node_to_segment.get(node) in (seg_u, seg_v)
    #                 and _road_degree(node) >= min_deg
    #             )
    #
    #         # Primary pool: qualifying junctions within snap radius
    #         candidates = [
    #             n for n in reachable if _is_qualifying(n) and _cable_dist(n) <= snap_radius_km
    #         ]
    #
    #         # Fallback: all qualifying junctions in both segments, no distance cutoff
    #         if not candidates:
    #             candidates = [n for n in self.network_graph.nodes() if _is_qualifying(n)]
    #
    #         if not candidates:
    #             continue
    #
    #         # Score all candidates descending; pick first not already claimed
    #         max_dist = max(_cable_dist(n) for n in candidates) or 1e-9
    #         scored = sorted(
    #             candidates,
    #             key=lambda n: (
    #                 (1 - _cable_dist(n) / max_dist) * 10
    #                 + main_cable_count.get(
    #                     self.network_graph.nodes[n].get("dave_name", ""), 0
    #                 ) * 5
    #                 + _road_degree(n) * 1
    #             ),
    #             reverse=True,
    #         )
    #
    #         best_node = next((n for n in scored if n not in used_cd_nodes), None)
    #         if best_node is None:
    #             continue  # all qualifying junctions already claimed
    #
    #         best_data = self.network_graph.nodes[best_node]
    #         cd_geom = best_data.get("geometry")
    #         if cd_geom is None:
    #             coords = best_data.get("coords")
    #             if coords is None:
    #                 continue
    #             cd_geom = Point(coords[0], coords[1])
    #
    #         cd_seg = self.node_to_segment[best_node]
    #         target_seg = seg_v if cd_seg == seg_u else seg_u
    #         # Boundary junction is the inter-segment edge endpoint in CD's own segment
    #         boundary_junc_id = u if cd_seg == seg_u else v
    #         other_junc_id = v if cd_seg == seg_u else u
    #
    #         # Shortest path from CD to the boundary junction in CD's segment
    #         try:
    #             path = nx.shortest_path(
    #                 self.network_graph, best_node, boundary_junc_id, weight="weight"
    #             )
    #         except nx.NetworkXNoPath:
    #             continue
    #
    #         if len(path) < 2:
    #             # CD IS the boundary junction — switch line is the inter-segment edge itself
    #             nodes_to_reassign = set()
    #             switch_from_id = best_node
    #             switch_to_id = other_junc_id
    #         else:
    #             # nodes_to_reassign: all path nodes excluding CD itself
    #             nodes_to_reassign = set(path[1:])
    #             switch_from_id = path[0]   # CD
    #             switch_to_id = path[1]     # first node after CD
    #
    #         switch_from_data = self.network_graph.nodes[switch_from_id]
    #         switch_to_data = self.network_graph.nodes[switch_to_id]
    #
    #         self.distributor_candidates[pair] = {
    #             "cd_node":           best_data.get("dave_name", str(best_node)),
    #             "cd_node_id":        best_node,
    #             "cd_geometry":       cd_geom,
    #             "cd_seg":            cd_seg,
    #             "target_seg":        target_seg,
    #             "nodes_to_reassign": nodes_to_reassign,
    #             "switch_from_id":    switch_from_id,
    #             "switch_to_id":      switch_to_id,
    #             "switch_from":       switch_from_data.get("dave_name", str(switch_from_id)),
    #             "switch_to":         switch_to_data.get("dave_name", str(switch_to_id)),
    #             "seg_A":             seg_u,
    #             "seg_B":             seg_v,
    #             "junc_A_id":         u,
    #             "junc_B_id":         v,
    #         }
    #         used_cd_nodes.add(best_node)
    #         processed_pairs.add(pair)
    #
    #     print(f"  🔌 {len(self.distributor_candidates)} cable distributor candidate(s) identified")
    #     return True

    # ---------------------------------------------------------------------------
    # COMMENTED OUT: segment reassignment (part of junction-snapping v2 approach).
    # ---------------------------------------------------------------------------
    # def apply_cd_segment_reassignment(self):
    #     """Reassign path nodes (and their building connections) to the target segment.
    #
    #     For each distributor candidate, the nodes on the shortest path from CD to
    #     the boundary junction (path[1:], excluding CD itself) are moved from their
    #     original segment to target_seg. Their building connection neighbours follow.
    #     Both node_to_segment and network_segments["nodes"] sets are updated so that
    #     optimize_subnetwork_paths() and create_subgrid_lines() see the new assignments.
    #     """
    #     if not getattr(self, "distributor_candidates", None):
    #         return True
    #
    #     junction_types = {"road_junction", "grid_connection", "lv_station"}
    #     total_reassigned = 0
    #
    #     def _reassign(node_id, target_seg):
    #         old_seg = self.node_to_segment.get(node_id)
    #         if old_seg == target_seg:
    #             return
    #         self.node_to_segment[node_id] = target_seg
    #         if hasattr(self, "network_segments"):
    #             if old_seg is not None and old_seg in self.network_segments:
    #                 self.network_segments[old_seg]["nodes"].discard(node_id)
    #             if target_seg in self.network_segments:
    #                 self.network_segments[target_seg]["nodes"].add(node_id)
    #
    #     for cand in self.distributor_candidates.values():
    #         target_seg = cand["target_seg"]
    #         for node_id in cand["nodes_to_reassign"]:
    #             _reassign(node_id, target_seg)
    #             total_reassigned += 1
    #             # Building connections (non-junction leaves) follow their junction
    #             for neighbor in self.network_graph.neighbors(node_id):
    #                 if self.network_graph.nodes[neighbor].get("node_type", "") not in junction_types:
    #                     _reassign(neighbor, target_seg)
    #
    #     print(f"  🔀 Segment reassignment: {total_reassigned} path node(s) moved to target segments")
    #     return True

    def optimize_subnetwork_paths(self):
        """Keep only essential paths from each substation to its building connections."""
        print("\n🔄 Optimizing subnetwork paths...")

        building_connections = [
            n
            for n in self.network_graph.nodes()
            if str(self.network_graph.nodes[n].get("node_type", "")).lower()
            not in ["road_junction", "grid_connection", "lv_station"]
        ]

        optimized_segments = {}
        total_removed = 0

        for segment_id, segment_data in self.network_segments.items():
            substation_node = next(
                (
                    n
                    for n in segment_data["nodes"]
                    if self.network_graph.nodes.get(n, {}).get("node_type") == "lv_station"
                ),
                None,
            )
            if not substation_node:
                optimized_segments[segment_id] = segment_data
                continue

            segment_buildings = [n for n in segment_data["nodes"] if n in building_connections]

            if len(segment_buildings) == 0:
                essential_nodes = {substation_node}
                for neighbor in self.network_graph.neighbors(substation_node):
                    if neighbor in segment_data["nodes"]:
                        essential_nodes.add(neighbor)
            else:
                essential_nodes = set()
                for building in segment_buildings:
                    try:
                        path = nx.shortest_path(
                            self.network_graph, substation_node, building, weight="weight"
                        )
                        essential_nodes.update(path)
                    except nx.NetworkXNoPath:
                        essential_nodes.add(building)

            for node in list(essential_nodes):
                if (
                    str(self.network_graph.nodes.get(node, {}).get("node_type", "")).lower()
                    == "grid_connection"
                ):
                    for nb in self.network_graph.neighbors(node):
                        if (
                            str(self.network_graph.nodes.get(nb, {}).get("node_type", "")).lower()
                            == "road_junction"
                        ):
                            essential_nodes.add(nb)

            # Protect all nodes on CD paths (temp_dists, CDs, and intermediate road nodes)
            for node_id in getattr(self, "all_protected_nodes", set()):
                if node_id in segment_data["nodes"]:
                    essential_nodes.add(node_id)

            nodes_removed = len(segment_data["nodes"]) - len(essential_nodes)
            total_removed += nodes_removed

            optimized_segments[segment_id] = {
                "nodes": essential_nodes,
                "is_connected": segment_data["is_connected"],
                "subgraph": self.network_graph.subgraph(essential_nodes),
                "num_nodes": len(essential_nodes),
                "substation_node": substation_node,
                "building_connections": segment_buildings,
                "optimization_removed": nodes_removed,
            }
            for node in essential_nodes:
                self.node_to_segment[node] = segment_id
            for node in [
                n
                for n, s in list(self.node_to_segment.items())
                if s == segment_id and n not in essential_nodes
            ]:
                del self.node_to_segment[node]

        self.network_segments = optimized_segments
        print(f"  ✅ Optimization complete: {total_removed:,} nodes removed")
        return True

    def format_substation_data(self):
        """Format substation metadata for later use."""
        print("\n🔄 Formatting substation data...")

        self.substations = []
        for segment_id, segment_data in self.network_segments.items():
            substation_in_segment = next(
                (
                    n
                    for n in segment_data["nodes"]
                    if self.network_graph.nodes.get(n, {}).get("node_type") == "lv_station"
                ),
                None,
            )
            if not substation_in_segment:
                continue
            substation_info = next(
                (
                    s
                    for s in self.connected_substations
                    if s["substation_id"] == substation_in_segment
                ),
                None,
            )
            if not substation_info:
                continue
            self.substations.append(
                {
                    "segment_id": segment_id,
                    "dave_name": substation_in_segment,
                    "voltage_kv_hv": 20.0,
                    "voltage_kv_lv": 0.4,
                    "connection_node": substation_info["connected_node"],
                    "subnetwork_nodes": segment_data["num_nodes"],
                    "is_connected": segment_data["is_connected"],
                    "substation_id": substation_in_segment,
                    "connection_type": substation_info["connection_type"],
                    "distance_to_grid_m": substation_info["distance_m"],
                    "geometry": substation_info["geometry"],
                }
            )

        print(f"  ✅ {len(self.substations)} substations formatted")
        return True

    def create_subgrid_lines(self):
        """Build final line set: intra-segment kept, inter-segment cut, substation connections added."""
        print("\n🔄 Creating subgrid lines...")

        connected_nodes = set(self.node_to_segment.keys())

        # --- Build modified_lines ---
        # Keep ALL lines — intra-segment and inter-segment — tagging each with
        # intersegment=True/False. Inter-segment lines survive to assign_feeder_segments()
        # where they get interfeeder=True, then add_interfeeder_cable_distributors()
        # places a CD at their geometric midpoint and splits them.
        # Loop pruning happens per feeder in prune_feeder_loops() after feeder assignment.
        self.modified_lines = []
        intra = inter = unconnected = 0

        for _idx, line in self.lv_lines.iterrows():
            fb, tb = line["from_bus"], line["to_bus"]
            if fb not in connected_nodes or tb not in connected_nodes:
                unconnected += 1
                continue
            fs, ts = self.node_to_segment.get(fb), self.node_to_segment.get(tb)
            d = line.to_dict()
            if fs is not None and ts is not None and fs == ts:
                d["intersegment"] = False
                d["segment_id"] = fs
                self.modified_lines.append(d)
                intra += 1
            elif fs is not None and ts is not None:
                # Inter-segment: keep and tag — CD placed at midpoint later
                d["intersegment"] = True
                d["segment_id"] = None  # crosses two segments, belongs to neither
                self.modified_lines.append(d)
                inter += 1
            else:
                unconnected += 1

        substation_connections = 0
        for substation in self.substations:
            seg_id = substation["segment_id"]
            conn_node = substation["connection_node"]
            s_point = substation["geometry"]
            if conn_node and conn_node in self.network_graph:
                node_coords = self.network_graph.nodes[conn_node]["coords"]
                node_point = Point(node_coords)
                conn_line = LineString([[s_point.x, s_point.y], [node_point.x, node_point.y]])
                conn_length = max(_distance_km(s_point, node_point), 0.001)
                self.modified_lines.append(
                    {
                        "dave_name": f"line_substation_{seg_id}",
                        "from_bus": substation["dave_name"],
                        "to_bus": conn_node,
                        "line_type": "substation_connection",
                        "intersegment": False,
                        "segment_id": seg_id,
                        "length_km": conn_length,
                        "voltage_kv": 0.4,
                        "voltage_level": 7,
                        "source": "network_segmentation_algorithm",
                        "geometry": conn_line,
                    }
                )
                substation_connections += 1

        print(
            f"  ✅ Lines: {intra} intra-segment, {inter} inter-segment (tagged), "
            f"{unconnected} unconnected removed, "
            f"{substation_connections} substation connections "
            f"→ {len(self.modified_lines)} total"
        )
        return True

    def create_cable_distributors(self):
        """Create road-following feeder lines from temp_dists to their cluster's CD junction.

        For each cluster:
        - The CD road junction gets node_type updated to "cable_distributor" in-place.
        - Each temp_dist gets a road-following line to the CD (distributor_feeder).
        - Lines where temp_dist.segment ≠ CD.segment get a NO switch at the CD.
        """
        self.cd_node_updates: dict = {}  # dave_name → "cable_distributor"
        self.cd_lines: list = []
        self.lv_switch_records: list = []

        if not getattr(self, "distributor_candidates", None):
            return True

        offset_deg = dave_settings.get("lv_cd_feeder_offset_deg", 5e-6)

        def _offset_geom(geom, n):
            """Apply a perpendicular offset of n * offset_deg to a LineString."""
            if geom is None or n == 0:
                return geom
            try:
                return geom.offset_curve(n * offset_deg)
            except (AttributeError, Exception):
                try:
                    return geom.parallel_offset(n * offset_deg, side="left")
                except Exception:
                    return geom

        for cluster_idx, cluster in enumerate(self.distributor_candidates):
            cd_id = cluster["cd_id"]
            cd_geom = cluster["cd_geometry"]
            cd_seg = cluster["cd_segment"]

            self.cd_node_updates[cd_id] = "cable_distributor"

            for td_idx, mp in enumerate(cluster["members"]):
                line_name = f"line_cd_{cluster_idx}_{td_idx}"
                display_geom = _offset_geom(mp["path_geom"], td_idx + 1)
                self.cd_lines.append(
                    {
                        "dave_name": line_name,
                        "from_bus": mp["td_id"],
                        "to_bus": cd_id,
                        "line_type": "distributor_feeder",
                        "segment_id": cd_seg,
                        "intra_segment": True,
                        "length_km": mp["path_len_km"],
                        "voltage_kv": 0.4,
                        "voltage_level": 7,
                        "source": "lv_subgrid_clustering",
                        "geometry": display_geom,
                    }
                )

                if mp["is_switch"]:
                    self.lv_switch_records.append(
                        {
                            "dave_name": f"switch_7_{cluster_idx}_{td_idx}",
                            "bus": cd_id,
                            "line": line_name,
                            "target_bus": mp["td_id"],
                            "segment_id_from": cd_seg,
                            "segment_id_to": mp["td_segment"],
                            "switch_type": dave_settings["lv_switch_type"],
                            "closed": False,
                            "voltage_kv": 0.4,
                            "voltage_level": 7,
                            "geometry": cd_geom,
                        }
                    )

        print(
            f"  🔌 {len(self.cd_node_updates)} CD(s) promoted, "
            f"{len(self.cd_lines)} feeder line(s), "
            f"{len(self.lv_switch_records)} NO switch(es)"
        )
        return True

    # ---------------------------------------------------------------------------
    # COMMENTED OUT: midpoint virtual-node CD creation (v1 approach).
    # ---------------------------------------------------------------------------
    # def create_cable_distributors_midpoint(self):
    #     ... (inserts cd_7_N virtual nodes + 2 synthetic lines per pair)

    # ---------------------------------------------------------------------------
    # COMMENTED OUT: no-synthetic-line CD creation (v2 junction-snapping approach).
    # ---------------------------------------------------------------------------
    # def create_cable_distributors_junction_snap(self):
    #     """Mark CD junctions in-place and create NO switch records.
    #
    #     No synthetic lines are created. The switch line is an existing line in
    #     modified_lines (CD → first_path_node) flagged with switch_line=True by
    #     create_subgrid_lines(). We look it up by matching (from_bus, to_bus) to
    #     (switch_from, switch_to) in either direction.
    #     """
    #     self.cd_node_updates: dict = {}   # dave_name → "cable_distributor"
    #     self.cd_lines = []                # kept for backward-compat; always empty now
    #     self.lv_switch_records = []
    #
    #     if not getattr(self, "distributor_candidates", None):
    #         return True
    #
    #     # Build (from_bus, to_bus) → dave_name lookup for switch lines only
    #     switch_line_lookup: dict = {}
    #     for line in self.modified_lines:
    #         if line.get("switch_line"):
    #             fb, tb, dn = line.get("from_bus"), line.get("to_bus"), line.get("dave_name")
    #             if fb and tb and dn:
    #                 switch_line_lookup[(fb, tb)] = dn
    #                 switch_line_lookup[(tb, fb)] = dn
    #
    #     for cd_idx, (_pair, cand) in enumerate(self.distributor_candidates.items()):
    #         cd_name  = cand["cd_node"]
    #         cd_geom  = cand["cd_geometry"]
    #         sw_from  = cand["switch_from"]   # CD dave_name
    #         sw_to    = cand["switch_to"]     # first path node dave_name
    #
    #         # Mark CD for in-place node_type update
    #         self.cd_node_updates[cd_name] = "cable_distributor"
    #
    #         # Resolve switch line dave_name from modified_lines
    #         switch_line_name = switch_line_lookup.get((sw_from, sw_to)) or \
    #                            switch_line_lookup.get((sw_to, sw_from))
    #         if switch_line_name is None:
    #             continue  # switch line missing — skip switch record
    #
    #         self.lv_switch_records.append(
    #             {
    #                 "dave_name":       f"switch_7_{cd_idx}",
    #                 "bus":             cd_name,
    #                 "line":            switch_line_name,
    #                 "target_bus":      sw_to,
    #                 "segment_id_from": cand["cd_seg"],
    #                 "segment_id_to":   cand["target_seg"],
    #                 "switch_type":     dave_settings["lv_switch_type"],
    #                 "closed":          False,
    #                 "voltage_kv":      0.4,
    #                 "voltage_level":   7,
    #                 "geometry":        cd_geom,
    #             }
    #         )
    #
    #     print(
    #         f"  🔌 {len(self.cd_node_updates)} CD junction(s) promoted, "
    #         f"{len(self.lv_switch_records)} NO switch(es) created"
    #     )
    #     return True


def cluster_lv_subgrids(grid_data):
    """
    Run LV subgrid clustering on grid_data in-place.

    Assigns each LV node to its nearest MV/LV substation via Dijkstra, prunes redundant
    infrastructure, and writes results back:
    - lv_nodes["segment_id"]: subgrid assignment
    - lv_data.lv_knots: infrastructure nodes (road_junction, grid_connection) with segment_id
    - lv_data.lv_grid_connections: building connection nodes with segment_id
    - lv_data.lv_lines: replaced with pruned intra-segment + substation-connection lines
    """
    from topr_core.settings import dave_settings

    substations = grid_data.components_power.substations.mv_lv
    lv_nodes = grid_data.lv_data.lv_nodes
    lv_lines = grid_data.lv_data.lv_lines

    if substations.empty or lv_nodes.empty or lv_lines.empty:
        return

    creator = LVSubgridCreator(None, None, None)
    creator.lv_nodes = lv_nodes.reset_index(drop=True).copy()
    creator.lv_lines = lv_lines.reset_index(drop=True).copy()
    creator.substation_locations = substations.reset_index(drop=True).copy()

    creator.build_network_graph()
    creator.connect_substations_to_network()
    creator.segment_network()
    # creator.identify_boundary_distributors()
    creator.optimize_subnetwork_paths()
    creator.format_substation_data()
    creator.create_subgrid_lines()
    # creator.create_cable_distributors()

    if not hasattr(creator, "node_to_segment"):
        return

    # Add substation nodes to lv_nodes FIRST so they appear in segment_id mapping and lv_knots
    if creator.substations:
        crs = lv_nodes.crs or dave_settings["crs_main"]
        substation_node_rows = [
            {
                "dave_name": s["dave_name"],
                "node_type": "lv_station",
                "voltage_kv": s["voltage_kv_lv"],
                "source": "network_segmentation_algorithm",
                "geometry": s["geometry"],
            }
            for s in creator.substations
        ]
        substation_nodes_gdf = GeoDataFrame(substation_node_rows, crs=crs)
        substation_nodes_gdf.set_geometry("geometry", inplace=True)
        grid_data.lv_data.lv_nodes = concat(
            [grid_data.lv_data.lv_nodes, substation_nodes_gdf], ignore_index=True
        )

    # Write segment_id to lv_nodes (now includes substations)
    grid_data.lv_data.lv_nodes["segment_id"] = grid_data.lv_data.lv_nodes["dave_name"].map(
        creator.node_to_segment
    )

    # Substation dave_names are not in node_to_segment — fill from creator.substations directly
    if creator.substations:
        sub_seg_map = {s["dave_name"]: s["segment_id"] for s in creator.substations}
        sub_mask = grid_data.lv_data.lv_nodes["dave_name"].isin(sub_seg_map)
        grid_data.lv_data.lv_nodes.loc[sub_mask, "segment_id"] = grid_data.lv_data.lv_nodes.loc[
            sub_mask, "dave_name"
        ].map(sub_seg_map)
        # Also add substations to node_to_segment so connected_ids includes them
        creator.node_to_segment.update(sub_seg_map)
        # Stamp segment_id on substations.mv_lv so create_transformers() can size trafos
        # per subgrid load and aggregate_lv_loads can join utilisation back.
        mv_lv_subs = grid_data.components_power.substations.mv_lv
        if not mv_lv_subs.empty and "dave_name" in mv_lv_subs.columns:
            mv_lv_subs["segment_id"] = mv_lv_subs["dave_name"].map(sub_seg_map)
            grid_data.components_power.substations.mv_lv = mv_lv_subs

    # Build connected subset
    connected_ids = set(creator.node_to_segment.keys())
    connected_nodes = grid_data.lv_data.lv_nodes[
        grid_data.lv_data.lv_nodes["dave_name"].isin(connected_ids)
    ].copy()

    # lv_knots — infrastructure nodes including lv_station
    grid_data.lv_data.lv_knots = connected_nodes[
        connected_nodes["node_type"] != "building_connection"
    ].reset_index(drop=True)

    # lv_grid_connections — building connection nodes
    grid_data.lv_data.lv_grid_connections = connected_nodes[
        connected_nodes["node_type"] == "building_connection"
    ].reset_index(drop=True)

    # prune lv_nodes to only the connected subset so disconnected nodes are not exported
    grid_data.lv_data.lv_nodes = connected_nodes.reset_index(drop=True)

    # Replace lv_lines with pruned/segmented lines first so the merge step sees the
    # correct substation_connection lines.
    if creator.modified_lines:
        crs = lv_lines.crs or dave_settings["crs_main"]
        gdf = GeoDataFrame(creator.modified_lines, crs=crs)
        gdf.set_geometry("geometry", inplace=True)
        grid_data.lv_data.lv_lines = gdf

    # # Promote CD junctions in-place, append feeder lines, write switch records
    # crs = lv_lines.crs or dave_settings["crs_main"]
    # if getattr(creator, "cd_node_updates", None):
    #     updates = creator.cd_node_updates
    #     for gdf_attr in ("lv_nodes", "lv_knots"):
    #         gdf = getattr(grid_data.lv_data, gdf_attr, None)
    #         if gdf is not None and not gdf.empty and "dave_name" in gdf.columns:
    #             mask = gdf["dave_name"].isin(updates)
    #             gdf.loc[mask, "node_type"] = gdf.loc[mask, "dave_name"].map(updates)
    #             setattr(grid_data.lv_data, gdf_attr, gdf)
    # if getattr(creator, "cd_lines", None):
    #     cd_lines_gdf = GeoDataFrame(creator.cd_lines, crs=crs).set_geometry("geometry")
    #     grid_data.lv_data.lv_lines = concat(
    #         [grid_data.lv_data.lv_lines, cd_lines_gdf], ignore_index=True
    #     )
    # if getattr(creator, "lv_switch_records", None):
    #     sw_gdf = GeoDataFrame(creator.lv_switch_records, crs=crs).set_geometry("geometry")
    #     grid_data.lv_data.lv_switches = sw_gdf

    # Merge substations that are collocated with a road junction (e.g. after relocation).
    # Must run while lv_station nodes are still in lv_nodes so coordinates can be matched.
    merged_station_names = _merge_collocated_stations(grid_data)

    # Remove only the lv_station nodes that were NOT merged into the road network.
    # Merged stations are now real topology nodes (they replaced their collocated junction)
    # and must stay in lv_nodes so lv_lines can reference them.
    # Non-merged stations live in components_power.substations.mv_lv and are only
    # referenced via substation_connection lines, so they are dropped here.
    if not grid_data.components_power.substations.mv_lv.empty:
        registered_sub_names = set(grid_data.components_power.substations.mv_lv["dave_name"])
        non_merged = registered_sub_names - merged_station_names
        drop_mask = grid_data.lv_data.lv_nodes["dave_name"].isin(non_merged)
        grid_data.lv_data.lv_nodes = grid_data.lv_data.lv_nodes[~drop_mask].reset_index(drop=True)
        grid_data.lv_data.lv_knots = grid_data.lv_data.lv_knots[
            ~grid_data.lv_data.lv_knots["dave_name"].isin(non_merged)
        ].reset_index(drop=True)


# ---------------------------------------------------------------------------
# LV subgrid post-processing helpers
# ---------------------------------------------------------------------------


def _merge_collocated_stations(grid_data, tolerance=1e-8):
    """
    When a substation is collocated with a road junction (e.g. after relocation),
    replace the junction with the substation in lv_lines and remove the junction
    from lv_nodes/lv_knots. The zero-length substation_connection line (from_bus
    == to_bus after replacement) is also dropped.

    Returns the set of station dave_names that were successfully merged.
    """
    lv_nodes = grid_data.lv_data.lv_nodes
    lv_lines = grid_data.lv_data.lv_lines

    stations = lv_nodes[lv_nodes["node_type"] == "lv_station"]
    if stations.empty:
        return set()

    junction_types = {"road_junction", "grid_connection"}
    junctions = lv_nodes[lv_nodes["node_type"].isin(junction_types)]
    if junctions.empty:
        return set()

    to_replace = {}  # junction_dave_name → station_dave_name
    for _, station in stations.iterrows():
        sx, sy = station.geometry.x, station.geometry.y
        for _, junc in junctions.iterrows():
            if abs(junc.geometry.x - sx) < tolerance and abs(junc.geometry.y - sy) < tolerance:
                to_replace[junc["dave_name"]] = station["dave_name"]

    if not to_replace:
        return set()

    # Update lv_lines: replace collocated junction refs, drop self-loops
    if "from_bus" in lv_lines.columns and "to_bus" in lv_lines.columns:
        lv_lines = lv_lines.copy()
        lv_lines["from_bus"] = lv_lines["from_bus"].replace(to_replace)
        lv_lines["to_bus"] = lv_lines["to_bus"].replace(to_replace)
        lv_lines = lv_lines[lv_lines["from_bus"] != lv_lines["to_bus"]].reset_index(drop=True)
        grid_data.lv_data.lv_lines = lv_lines

    # Remove collocated junctions from lv_nodes and lv_knots
    junctions_to_remove = set(to_replace.keys())
    grid_data.lv_data.lv_nodes = lv_nodes[
        ~lv_nodes["dave_name"].isin(junctions_to_remove)
    ].reset_index(drop=True)

    if hasattr(grid_data.lv_data, "lv_knots") and not grid_data.lv_data.lv_knots.empty:
        lv_knots = grid_data.lv_data.lv_knots
        grid_data.lv_data.lv_knots = lv_knots[
            ~lv_knots["dave_name"].isin(junctions_to_remove)
        ].reset_index(drop=True)

    return set(to_replace.values())


# ---------------------------------------------------------------------------
# LV subgrid validation helpers
# ---------------------------------------------------------------------------


def _buildings_per_segment(grid_data):
    """Return {segment_id (int): building_connection_count (int)} from lv_grid_connections."""
    gc = getattr(grid_data.lv_data, "lv_grid_connections", None)
    if gc is None or gc.empty or "segment_id" not in gc.columns:
        return {}
    counts = gc.groupby("segment_id").size()
    return {int(k): int(v) for k, v in counts.items()}


def _load_per_segment(grid_data):
    """Return {segment_id (int): coincident_kva (float)} for each LV subgrid.

    Mirrors :func:`_buildings_per_segment` but weights each connection by its estimated
    peak load, applying the coincidence factor once per segment — a transformer sees all
    of its load diversified together.

    Returns {} when peak_kw has not been estimated, which leaves callers reporting on
    building counts alone.
    """
    from topr_core.analysis.aggregation import coincident_load_kva
    from topr_core.analysis.aggregation import load_vectors

    gc = getattr(grid_data.lv_data, "lv_grid_connections", None)
    if gc is None or gc.empty or "segment_id" not in gc.columns:
        return {}

    lv_nodes = grid_data.lv_data.lv_nodes
    if lv_nodes.empty or "peak_kw" not in lv_nodes.columns or "dave_name" not in gc.columns:
        return {}

    vector_by_name = dict(zip(lv_nodes["dave_name"], load_vectors(lv_nodes), strict=False))
    one_unit = np.zeros(len(next(iter(vector_by_name.values()))))
    one_unit[1] = 1.0  # a connection without a node: one household of no load
    out = {}
    for seg_id, group in gc.groupby("segment_id"):
        vector = sum((vector_by_name.get(name, one_unit) for name in group["dave_name"]), 0.0)
        out[int(seg_id)] = coincident_load_kva(vector)
    return out


def _substations_in_radius(substations_3035, center_geom_3035, radius_m):
    """Return list of positional indices of substations within radius_m of center_geom."""
    return [
        i
        for i, geom in enumerate(substations_3035.geometry)
        if center_geom_3035.distance(geom) <= radius_m
    ]


def add_relief_stations(grid_data, points):
    """Append greenfield stations placed for the voltage drop, named after the highest yet."""
    subs = grid_data.components_power.substations.mv_lv
    taken = subs["dave_name"].str.extract(r"_(\d+)$")[0].astype(float)
    first = int(taken.max()) + 1 if taken.notna().any() else len(subs)
    new = GeoDataFrame(
        {
            "dave_name": [f"substation_6_{first + i}" for i in range(len(points))],
            "voltage_level": 6,
            "source": "greenfield",
            "placed_for": "voltage",
        },
        geometry=points.geometry.to_crs(subs.crs).values,
        crs=subs.crs,
    )
    grid_data.components_power.substations.mv_lv = concat([subs, new], ignore_index=True)


def _remove_substation(grid_data, positional_idx):
    """Drop one substation by positional index and reset the index."""
    subs = grid_data.components_power.substations.mv_lv
    subs.drop(index=subs.index[positional_idx], inplace=True)
    subs.reset_index(drop=True, inplace=True)
    grid_data.components_power.substations.mv_lv = subs


def _restore_nodes_lines(grid_data, lv_nodes_orig, lv_lines_orig):
    """Reset lv_nodes/lv_lines to pre-clustering state and clear derived fields."""
    crs = dave_settings["crs_main"]
    grid_data.lv_data.lv_nodes = lv_nodes_orig.copy()
    grid_data.lv_data.lv_lines = lv_lines_orig.copy()
    if hasattr(grid_data.lv_data, "lv_knots"):
        grid_data.lv_data.lv_knots = GeoDataFrame(geometry=GeoSeries([], crs=crs))
    if hasattr(grid_data.lv_data, "lv_grid_connections"):
        grid_data.lv_data.lv_grid_connections = GeoDataFrame(geometry=GeoSeries([], crs=crs))
    if hasattr(grid_data.lv_data, "lv_switches"):
        grid_data.lv_data.lv_switches = GeoDataFrame(geometry=GeoSeries([], crs=crs))


def _sync_segment_ids(grid_data, gc_updated):
    """Propagate segment_id changes from lv_grid_connections back to lv_nodes and lv_lines."""
    if "dave_name" not in gc_updated.columns or "segment_id" not in gc_updated.columns:
        return
    id_map = gc_updated.set_index("dave_name")["segment_id"].to_dict()

    # update only the building_connection nodes whose segment_id changed
    nodes = grid_data.lv_data.lv_nodes
    if "segment_id" in nodes.columns and "dave_name" in nodes.columns:
        mask = nodes["dave_name"].isin(id_map)
        nodes.loc[mask, "segment_id"] = nodes.loc[mask, "dave_name"].map(id_map)

    # update lv_lines: reassign segment_id for lines whose from_bus changed segment
    lines = grid_data.lv_data.lv_lines
    if "segment_id" in lines.columns and "from_bus" in lines.columns:
        mask_lines = lines["from_bus"].isin(id_map)
        lines.loc[mask_lines, "segment_id"] = lines.loc[mask_lines, "from_bus"].map(id_map)
        grid_data.lv_data.lv_lines = lines


def _rebalance_oversized_subgrids(grid_data, y):
    """
    For each subgrid with more than y building connections, reassign the most
    peripheral buildings (furthest from their own substation) to the closest
    non-overloaded substation.
    """
    counts = _buildings_per_segment(grid_data)
    if not counts:
        return

    substations = grid_data.components_power.substations.mv_lv.reset_index(drop=True)
    if substations.empty:
        return

    gc = grid_data.lv_data.lv_grid_connections.copy()
    gc_3035 = gc.to_crs(dave_settings["crs_meter"])
    subs_3035 = substations.to_crs(dave_settings["crs_meter"])

    changed = False
    for seg_id, a in list(counts.items()):
        if a <= y:
            continue

        seg_id = int(seg_id)
        good_subs = {int(sid) for sid, cnt in counts.items() if cnt <= y and sid != seg_id}
        if not good_subs:
            continue

        if seg_id >= len(subs_3035):
            continue
        own_geom = subs_3035.iloc[seg_id].geometry

        seg_mask = gc_3035["segment_id"] == seg_id
        seg_buildings = gc_3035[seg_mask].copy()
        _own = own_geom
        seg_buildings["_dist_own"] = seg_buildings.geometry.apply(
            lambda g, _ref=_own: g.distance(_ref)
        )
        seg_buildings = seg_buildings.sort_values("_dist_own", ascending=False)

        excess = int(a - y)
        for iloc_pos, (idx, row) in enumerate(seg_buildings.iterrows()):
            if iloc_pos >= excess:
                break
            geom = row.geometry
            new_seg = min(
                good_subs,
                key=lambda s: (
                    geom.distance(subs_3035.iloc[int(s)].geometry)
                    if int(s) < len(subs_3035)
                    else float("inf")
                ),
            )
            gc.at[idx, "segment_id"] = new_seg
            counts[seg_id] -= 1
            counts[new_seg] = counts.get(new_seg, 0) + 1
            changed = True

    if changed:
        grid_data.lv_data.lv_grid_connections = gc
        _sync_segment_ids(grid_data, gc)


def validate_lv_subgrids(
    grid_data,
    lv_nodes_orig,
    lv_lines_orig,
    area_type=None,
    radius_m=None,
    hc_min=None,
    hc_max=None,
):
    """
    Iteratively enforce the minimum subgrid size, and report subgrids above y buildings.

    A subgrid is undersized when its coincident load is below that of x single-household
    buildings (building count x when no load estimate exists).
    Undersized: remove a substation to merge the undersized subgrid into a neighbour,
               then re-run clustering from scratch.
    Above y buildings, or above the load ceiling: reported, not changed (see the end of
               this function for why).
    Relief stations placed for the voltage drop (create_lv_topology), like OSM ones, are
               never removed for being small: a remote hamlet is supplied by a small station
               of its own rather than by a long cable.

    area_type : str, optional
        Settlement type: 'rural', 'semi-urban', or 'urban'. When provided, thresholds
        are taken from dave_settings["area_type_params"] (Table II in Step 4 of the paper, Kerber 2011).
        Falls back to scalar dave_settings keys if omitted.
    """
    _params = dave_settings["area_type_params"]
    if area_type and area_type in _params:
        x = hc_min if hc_min is not None else _params[area_type]["min"]
        y = hc_max if hc_max is not None else _params[area_type]["max"]
        b = radius_m if radius_m is not None else _params[area_type]["radius_m"]
        print(
            f"[LV subgrid config] area_type='{area_type}' → min={x}, max={y}, radius={b} m (Table II)"
        )
    else:
        x = hc_min if hc_min is not None else dave_settings["min_lv_subgrid_buildings"]
        y = hc_max if hc_max is not None else dave_settings["max_lv_subgrid_buildings"]
        b = radius_m if radius_m is not None else dave_settings["lv_subgrid_radius_m"]

    # A subgrid is undersized when its coincident load is below that of x single-household
    # buildings, the Kerber minimum expressed as load. Counting buildings instead removed
    # stations serving a few large apartment blocks, whose load then overloaded the
    # neighbour that absorbed them.
    from topr_core.analysis.aggregation import coincident_kva

    min_kva = coincident_kva(x * dave_settings["peak_load_household_kw"], x)

    max_iter = 20
    for iteration in range(max_iter):
        counts = _buildings_per_segment(grid_data)
        if not counts:
            break

        substations = grid_data.components_power.substations.mv_lv.reset_index(drop=True)
        if len(substations) <= 1:
            break
        # segment_id indexes the substation table; a substation serving no building does
        # not appear in the groupby at all, so the a == 0 branch below could never run
        counts = {i: counts.get(i, 0) for i in range(len(substations))}
        loads = _load_per_segment(grid_data)
        if loads:
            # size measure and threshold in kVA; building counts only without load estimates
            size = {i: loads.get(i, 0.0) for i in range(len(substations))}
            size_min = min_kva
        else:
            size, size_min = counts, x

        subs_3035 = substations.to_crs(dave_settings["crs_meter"])
        # OSM-sourced substations are canonical (real, hand-mapped locations) and
        # must never be removed by the undersized-subgrid loop, nor must relief stations
        # placed for the voltage drop, which would otherwise be merged straight back.
        is_osm = (
            substations["source"].eq("osm").tolist()
            if "source" in substations.columns
            else [False] * len(substations)
        )
        if "placed_for" in substations.columns:
            # ... unless clustering left one without any load
            is_osm = [
                o or (p == "voltage" and size.get(i, 0) > 0)
                for i, (o, p) in enumerate(zip(is_osm, substations["placed_for"], strict=True))
            ]

        # collect all indices to remove this round (largest index first to preserve others)
        to_remove_set = set()
        for seg_id, a in sorted(size.items(), key=lambda kv: kv[1]):
            if a >= size_min:
                continue
            if len(substations) - len(to_remove_set) <= 1:
                break

            seg_id = int(seg_id)
            if seg_id in to_remove_set or seg_id >= len(subs_3035):
                continue

            if a == 0:
                # no buildings at all → remove self immediately, no neighbour check needed
                if is_osm[seg_id]:
                    continue  # OSM subs are protected even when empty
                to_remove_set.add(seg_id)
            else:
                # 0 < a < x → check neighbours
                center_geom = subs_3035.iloc[seg_id].geometry
                neighbor_ids = _substations_in_radius(subs_3035, center_geom, b)
                neighbor_ids = [n for n in neighbor_ids if n != seg_id and n not in to_remove_set]
                # OSM subs never eligible as removal candidates ("sacrificed" merges)
                small_neighbors = [
                    n for n in neighbor_ids if size.get(n, 0) < size_min and not is_osm[n]
                ]

                if small_neighbors:
                    # remove the closest small neighbour (not yet queued)
                    candidate = int(
                        min(
                            small_neighbors,
                            key=lambda n: center_geom.distance(subs_3035.iloc[n].geometry),
                        )
                    )
                    to_remove_set.add(candidate)
                elif not is_osm[seg_id]:
                    # all neighbours are healthy → remove current undersized substation
                    to_remove_set.add(seg_id)
                # else: current sub is OSM and no valid target → leave as-is

        if not to_remove_set:
            _final_subs = grid_data.components_power.substations.mv_lv
            if "source" in _final_subs.columns:
                _n_osm = int(_final_subs["source"].eq("osm").sum())
                _n_gf = int(_final_subs["source"].eq("greenfield").sum())
                print(
                    f"[validate_lv_subgrids] converged after {iteration} iteration(s) "
                    f"— {_n_osm} OSM preserved, {_n_gf} greenfield remaining"
                )
            else:
                print(f"[validate_lv_subgrids] converged after {iteration} iteration(s)")
            break

        # remove in descending index order so earlier indices stay valid
        for idx in sorted(to_remove_set, reverse=True):
            _remove_substation(grid_data, idx)

        print(
            f"[validate_lv_subgrids] iter {iteration + 1}: removed {len(to_remove_set)} substations "
            f"({len(substations) - len(to_remove_set)} remaining)"
        )

        _restore_nodes_lines(grid_data, lv_nodes_orig, lv_lines_orig)
        cluster_lv_subgrids(grid_data)
    else:
        print(f"[validate_lv_subgrids] reached max iterations ({max_iter})")

    # Report the final subgrid sizes. The load ceiling and hc_max are enforced at
    # placement (fill_substation_gaps), for territories around observed substations as
    # well as for greenfield clusters. Two things can still leave a subgrid oversized
    # here, so neither is silently absorbed:
    #   - placement tests a Euclidean nearest-substation territory, while the real
    #     subgrid is the Dijkstra cell, and the two do not coincide exactly;
    #   - the merge loop above folds an undersized subgrid into a neighbour, which adds
    #     load to a subgrid that had already passed the test.
    # Splitting here instead is not an option: reassigning segment_id without moving the
    # wiring is what made the old rebalance unusable.
    from topr_core.components.transformers import mvlv_trafo_ceiling_kva

    counts_final = _buildings_per_segment(grid_data)
    loads_final = _load_per_segment(grid_data)
    ceiling = mvlv_trafo_ceiling_kva(area_type)
    over_count = {sid: c for sid, c in counts_final.items() if c > y}
    over_load = {sid: kva for sid, kva in loads_final.items() if kva > ceiling}
    if loads_final:
        median_kva = sorted(loads_final.values())[len(loads_final) // 2]
        print(
            f"[validate_lv_subgrids] final: {len(counts_final)} subgrid(s), load median "
            f"{median_kva:.0f} kVA, max {max(loads_final.values()):.0f} kVA, "
            f"ceiling {ceiling:.0f} kVA, hc_max {y}"
        )
    if over_count or over_load:
        print(
            f"[validate_lv_subgrids] {len(over_load)} segment(s) over the load ceiling, "
            f"{len(over_count)} over hc_max — transformer utilisation will exceed "
            f"{100 * dave_settings['lv_subgrid_max_utilisation']:.0f}% for those"
        )


# ---------------------------------------------------------------------------
# Parallel feeder branches from substations
# ---------------------------------------------------------------------------


def shift_substations_toward_junctions(grid_data):
    """
    Move each substation point from its cluster centroid to a position that is
    lv_substation_shift_m away from its conn_node (road junction), along the
    substation → junction direction.  Updates both the substation geometry and
    the substation_connection line geometry.  No topology change.
    """
    lv_lines = grid_data.lv_data.lv_lines
    substations = grid_data.components_power.substations.mv_lv
    if substations.empty:
        return

    sub_conn_lines = lv_lines[lv_lines["line_type"] == "substation_connection"]
    if sub_conn_lines.empty:
        return

    node_geom = grid_data.lv_data.lv_nodes.set_index("dave_name")["geometry"].to_dict()
    shift_km = dave_settings["lv_substation_shift_m"] / 1000

    sub_name_to_idx = {row["dave_name"]: idx for idx, row in substations.iterrows()}

    updated_lines = lv_lines.copy()
    updated_subs = substations.copy()
    n_shifted = 0

    for _, sc in sub_conn_lines.iterrows():
        sub_name = sc["from_bus"]
        conn_node = sc["to_bus"]

        sub_idx = sub_name_to_idx.get(sub_name)
        conn_pt = node_geom.get(conn_node)
        if sub_idx is None or conn_pt is None:
            continue

        sub_pt = updated_subs.at[sub_idx, "geometry"]
        dx = conn_pt.x - sub_pt.x
        dy = conn_pt.y - sub_pt.y
        # measured on the ground; a stand-off in degrees is a third shorter east-west
        dist_km = _distance_km(sub_pt, conn_pt)

        if dist_km <= shift_km:
            continue

        scale = (dist_km - shift_km) / dist_km
        new_pt = Point(sub_pt.x + dx * scale, sub_pt.y + dy * scale)

        updated_subs.at[sub_idx, "geometry"] = new_pt

        line_mask = updated_lines["dave_name"] == sc["dave_name"]
        updated_lines.loc[line_mask, "geometry"] = LineString(
            [(new_pt.x, new_pt.y), (conn_pt.x, conn_pt.y)]
        )
        updated_lines.loc[line_mask, "length_km"] = _distance_km(new_pt, conn_pt)
        n_shifted += 1

    grid_data.components_power.substations.mv_lv = updated_subs
    grid_data.lv_data.lv_lines = updated_lines
    print(f"[shift_substations] {n_shifted} substations shifted toward their road junction")


def create_feeder_branches(grid_data):
    """
    For each MV/LV substation S with conn_node C and N road-segment neighbors:
    1. For each neighbor Ni, find the line_connection segment C → Ni.
    2. Place a feeder tap node tap_i 2.5 m from C along that segment.
    3. Replace segment C → Ni with tap_i → Ni.
    4. Create substation_connection S → tap_i, of the cable type of C → Ni.
    5. Remove original S → C connection, all remaining stubs at C, and C itself.

    If a segment is shorter than 2.5 m, the substation connects directly to Ni.
    Writes back lv_lines, lv_nodes, and lv_knots in place.
    """
    from shapely.ops import substring as _substring

    lv_lines = grid_data.lv_data.lv_lines.copy()
    lv_nodes = grid_data.lv_data.lv_nodes.copy()
    crs = lv_lines.crs
    crs_m = dave_settings["crs_meter"]
    tap_dist = 2.5  # metres

    node_geom: dict = lv_nodes.set_index("dave_name")["geometry"].to_dict()
    for _, sub in grid_data.components_power.substations.mv_lv.iterrows():
        node_geom.setdefault(sub["dave_name"], sub.geometry)

    sub_conn = lv_lines[lv_lines["line_type"] == "substation_connection"].copy()
    if sub_conn.empty:
        return

    drop_line_names: set = set()
    new_line_rows: list = []
    new_node_rows: list = []
    nodes_to_remove: set = set()
    endpoint_remaps: dict = {}  # b_name → ("from"|"to", new_node_name)
    geom_remaps: dict = {}  # b_name → new LineString (4326)
    length_remaps: dict = {}  # b_name → new length_km

    for _, sc_line in sub_conn.iterrows():
        sub_name = sc_line["from_bus"]
        conn_node = sc_line["to_bus"]
        seg_id = sc_line.get("segment_id")

        sub_pt = node_geom.get(sub_name)
        conn_pt = node_geom.get(conn_node)
        if sub_pt is None or conn_pt is None:
            continue

        branch_mask = ((lv_lines["from_bus"] == conn_node) | (lv_lines["to_bus"] == conn_node)) & (
            lv_lines["line_type"] == "line_connections"
        )
        if seg_id is not None and "segment_id" in lv_lines.columns:
            branch_mask = branch_mask & (lv_lines["segment_id"] == seg_id)
        branch_lines = lv_lines[branch_mask]

        neighbor_to_branches: dict = {}
        for _, bl in branch_lines.iterrows():
            other = bl["to_bus"] if bl["from_bus"] == conn_node else bl["from_bus"]
            neighbor_to_branches.setdefault(other, []).append(bl)

        if not neighbor_to_branches:
            continue

        drop_line_names.add(sc_line["dave_name"])
        nodes_to_remove.add(conn_node)

        conn_row_df = lv_nodes[lv_nodes["dave_name"] == conn_node]
        conn_row_template = conn_row_df.iloc[0].to_dict() if not conn_row_df.empty else None

        for n, (neighbor, branches) in enumerate(neighbor_to_branches.items()):
            branch_row = branches[0]
            b_name = branch_row["dave_name"]

            # Normalise segment to start from conn_node.
            # Use geometry endpoint proximity, not from_bus/to_bus, because OSM
            # geometry direction is not guaranteed to match the attribute order.
            geom_3035 = GeoSeries([branch_row.geometry], crs=crs).to_crs(crs_m).iloc[0]
            coords_3035 = list(geom_3035.coords)
            conn_3035 = GeoSeries([conn_pt], crs=crs).to_crs(crs_m).iloc[0]
            if Point(coords_3035[0]).distance(conn_3035) > Point(coords_3035[-1]).distance(
                conn_3035
            ):
                coords_3035 = coords_3035[::-1]
            seg_3035 = LineString(coords_3035)

            if seg_3035.length <= tap_dist:
                # Segment too short — connect substation directly to Ni
                tap_name = neighbor
                tap_pt = node_geom.get(neighbor, Point(coords_3035[-1]))
            else:
                tap_3035 = seg_3035.interpolate(tap_dist)
                tap_pt = GeoSeries([tap_3035], crs=crs_m).to_crs(crs).iloc[0]
                tap_name = f"{conn_node}_t{n}"
                node_geom[tap_name] = tap_pt

                if conn_row_template is not None:
                    new_node = dict(conn_row_template)
                    new_node["dave_name"] = tap_name
                    new_node["geometry"] = tap_pt
                    new_node_rows.append(new_node)

                remaining_3035 = _substring(seg_3035, tap_dist, seg_3035.length)
                remaining_4326 = GeoSeries([remaining_3035], crs=crs_m).to_crs(crs).iloc[0]

                if branch_row["from_bus"] == conn_node:
                    endpoint_remaps[b_name] = ("from", tap_name)
                else:
                    endpoint_remaps[b_name] = ("to", tap_name)
                geom_remaps[b_name] = remaining_4326
                length_remaps[b_name] = remaining_3035.length / 1000

            # Drop any duplicate branches for this neighbor
            for dup in branches[1:]:
                drop_line_names.add(dup["dave_name"])

            # New substation_connection S → tap_i
            sub_3035 = GeoSeries([sub_pt], crs=crs).to_crs(crs_m).iloc[0]
            tap_3035_ = GeoSeries([tap_pt], crs=crs).to_crs(crs_m).iloc[0]
            sc_dict = sc_line.to_dict()
            sc_dict["dave_name"] = f"line_substation_{seg_id}_t{n}"
            sc_dict["to_bus"] = tap_name
            sc_dict["geometry"] = LineString([sub_pt.coords[0], tap_pt.coords[0]])
            sc_dict["length_km"] = max(sub_3035.distance(tap_3035_) / 1000, 0.001)
            # the first metres of the street's feeder: laid like the street cable after the tap
            sc_dict["std_type"] = branch_row.get("std_type")
            new_line_rows.append(sc_dict)

    if not new_line_rows:
        return

    # Apply endpoint, geometry, and length remaps to branch lines
    for b_name, (which, new_name) in endpoint_remaps.items():
        mask = lv_lines["dave_name"] == b_name
        lv_lines.loc[mask, "from_bus" if which == "from" else "to_bus"] = new_name
    for b_name, new_geom in geom_remaps.items():
        lv_lines.loc[lv_lines["dave_name"] == b_name, "geometry"] = new_geom
    for b_name, new_len in length_remaps.items():
        lv_lines.loc[lv_lines["dave_name"] == b_name, "length_km"] = new_len

    # Drop original sub_conn lines + any stubs still touching removed conn_nodes
    stub_mask = (
        lv_lines["from_bus"].isin(nodes_to_remove) | lv_lines["to_bus"].isin(nodes_to_remove)
    ) & (lv_lines["line_type"] == "line_connections")
    drop_line_names.update(lv_lines[stub_mask]["dave_name"].tolist())

    lv_lines = lv_lines[~lv_lines["dave_name"].isin(drop_line_names)].reset_index(drop=True)
    new_lines_gdf = GeoDataFrame(new_line_rows, crs=crs).set_geometry("geometry")
    lv_lines = concat([lv_lines, new_lines_gdf], ignore_index=True)
    grid_data.lv_data.lv_lines = lv_lines

    lv_knots = getattr(grid_data.lv_data, "lv_knots", None)

    if new_node_rows:
        new_nodes_gdf = GeoDataFrame(new_node_rows, crs=crs).set_geometry("geometry")
        lv_nodes = concat([lv_nodes, new_nodes_gdf], ignore_index=True)

        if lv_knots is not None and not lv_knots.empty:
            knot_types = {"road_junction", "grid_connection", "lv_station", "cable_distributor"}
            knot_rows = [r for r in new_node_rows if r.get("node_type") in knot_types]
            if knot_rows:
                new_knots_gdf = GeoDataFrame(knot_rows, crs=crs).set_geometry("geometry")
                lv_knots = concat([lv_knots, new_knots_gdf], ignore_index=True)

    if nodes_to_remove:
        lv_nodes = lv_nodes[~lv_nodes["dave_name"].isin(nodes_to_remove)].reset_index(drop=True)
        if lv_knots is not None and not lv_knots.empty:
            lv_knots = lv_knots[~lv_knots["dave_name"].isin(nodes_to_remove)].reset_index(drop=True)

    grid_data.lv_data.lv_nodes = lv_nodes
    if lv_knots is not None:
        grid_data.lv_data.lv_knots = lv_knots

    print(
        f"[feeder_branches] {len(nodes_to_remove)} conn_nodes → "
        f"{len(new_node_rows)} tap nodes, {len(new_line_rows)} feeder connections"
    )


def assign_feeder_segments(grid_data):
    """
    Assign feeder_id to every node and line within each subgrid, then cut
    lines that cross feeder boundaries.

    For each subgrid (segment_id), tap nodes (placed by create_feeder_branches)
    define individual feeders. Nodes are assigned to the nearest tap via weighted
    Dijkstra on the line_connections graph. Feeders with fewer than
    min_feeder_buildings buildings are merged into the nearest neighbouring feeder
    (Euclidean tap-to-tap distance), and their tap node + substation_connection
    are removed.
    """
    lv_nodes = grid_data.lv_data.lv_nodes.copy()
    lv_lines = grid_data.lv_data.lv_lines.copy()
    lv_knots = getattr(grid_data.lv_data, "lv_knots", None)

    min_bld = dave_settings.get("min_feeder_buildings", 4)
    crs_main = dave_settings.get("crs_main", "EPSG:4326")
    crs_meter = dave_settings.get("crs_meter", "EPSG:3035")

    node_geom = lv_nodes.set_index("dave_name")["geometry"].to_dict()
    node_type_map = lv_nodes.set_index("dave_name")["node_type"].to_dict()

    sc_lines = lv_lines[lv_lines["line_type"] == "substation_connection"].copy()
    # Include line_buildings so building_connection nodes are reachable in the Voronoi graph
    non_sc_lines = lv_lines[lv_lines["line_type"] != "substation_connection"].copy()

    drop_node_names = set()
    drop_line_names = set()
    node_feeder_map = {}  # dave_name → feeder_id string

    for seg_id in lv_nodes["segment_id"].dropna().unique():
        seg_node_mask = lv_nodes["segment_id"] == seg_id
        seg_node_names = lv_nodes.loc[seg_node_mask, "dave_name"].tolist()

        sc_seg = sc_lines[sc_lines["segment_id"] == seg_id]
        tap_nodes = sc_seg["to_bus"].tolist()
        # tap → substation_connection dave_name (for deletion when merging)
        tap_to_sc_line = dict(zip(sc_seg["to_bus"], sc_seg["dave_name"], strict=False))

        if not tap_nodes or len(tap_nodes) == 1:
            fid = f"{seg_id}_0"
            for nm in seg_node_names:
                node_feeder_map[nm] = fid
            if tap_nodes:
                node_feeder_map[tap_nodes[0]] = fid
            continue

        # Build undirected graph for this segment — all lines except substation_connection
        # so that building_connection nodes are reachable via line_buildings edges
        lc_seg = non_sc_lines[non_sc_lines["segment_id"] == seg_id]
        G = nx.Graph()
        G.add_nodes_from(seg_node_names)
        for tap in tap_nodes:
            if tap not in G:
                G.add_node(tap)
        for _, row in lc_seg.iterrows():
            fb, tb = row["from_bus"], row["to_bus"]
            w = max(row.get("length_km", 0.001), 1e-6)
            if fb in G.nodes and tb in G.nodes:
                G.add_edge(fb, tb, weight=w)

        # Voronoi: each node → nearest tap by Dijkstra distance
        tap_index = {t: i for i, t in enumerate(tap_nodes)}
        tap_dists = {}
        for tap in tap_nodes:
            try:
                tap_dists[tap] = nx.single_source_dijkstra_path_length(G, tap, weight="weight")
            except Exception:
                tap_dists[tap] = {}

        # tap_dists, tap_index and node_geom are rebuilt once per segment_id, and this
        # helper is consumed by the `assignment` comprehension a few lines below within
        # the same pass. It is never stored, so the late binding B023 warns about cannot
        # occur. (The `t` reports are a false positive - it is the lambda's own parameter.)
        def nearest_tap(node_name, active):
            best_tap, best_d = None, float("inf")
            for tap in active:
                d = tap_dists.get(tap, {}).get(node_name, float("inf"))  # noqa: B023
                if d < best_d or (d == best_d and tap_index[tap] < tap_index.get(best_tap, 999)):  # noqa: B023
                    best_d, best_tap = d, tap
            if best_d == float("inf"):
                # node unreachable via graph — fall back to Euclidean nearest tap
                pt = node_geom.get(node_name)
                if pt is None:
                    return active[0]
                tap_geoms = {t: node_geom[t] for t in active if node_geom.get(t)}
                best_tap = min(
                    active,
                    key=lambda t: (
                        _distance_km(pt, tap_geoms[t]) if t in tap_geoms else float("inf")
                    ),
                )
            return best_tap

        # Initial assignment
        active_taps = list(tap_nodes)
        assignment = {nm: nearest_tap(nm, active_taps) for nm in seg_node_names}
        for tap in active_taps:
            assignment[tap] = tap

        # Merge small feeders iteratively
        merged = True
        while merged:
            merged = False
            counts = {
                tap: sum(
                    1
                    for nm, t in assignment.items()
                    if t == tap and node_type_map.get(nm) == "building_connection"
                )
                for tap in active_taps
            }
            small = [t for t in active_taps if counts[t] < min_bld]
            if not small:
                break
            if len(active_taps) <= 1:
                break
            # Pick the feeder with the fewest buildings
            victim = min(small, key=lambda t: (counts[t], tap_index[t]))
            neighbours = [t for t in active_taps if t != victim]
            if not neighbours:
                break
            victim_pt = node_geom.get(victim)
            target_tap = min(
                neighbours,
                key=lambda t: (
                    _distance_km(victim_pt, node_geom[t])
                    if (victim_pt and node_geom.get(t))
                    else float("inf")
                ),
            )
            # Retarget victim's line_connections to originate from target_tap so the
            # absorbed nodes stay physically connected (update endpoint + geometry).
            # Only the endpoint sitting at the victim is moved; the intermediate road
            # coordinates are kept. OSM geometry direction is not guaranteed to match
            # from_bus/to_bus, so the end to move is chosen by proximity to victim_pt
            # rather than by attribute order — the same approach create_feeder_branches
            # uses. Rebuilding the cable as a straight chord instead would discard the
            # road curve and understate length_km, which feeds the reported main-cable
            # length.
            target_pt = node_geom.get(target_tap)
            victim_touch = ((lv_lines["from_bus"] == victim) | (lv_lines["to_bus"] == victim)) & (
                lv_lines["line_type"] != "substation_connection"
            )
            for idx in lv_lines.index[victim_touch]:
                if lv_lines.at[idx, "from_bus"] == victim:
                    lv_lines.at[idx, "from_bus"] = target_tap
                else:
                    lv_lines.at[idx, "to_bus"] = target_tap

                geom = lv_lines.at[idx, "geometry"]
                if target_pt is None or victim_pt is None or geom is None:
                    continue
                coords = list(geom.coords)
                if len(coords) < 2:
                    continue
                if Point(coords[0]).distance(victim_pt) <= Point(coords[-1]).distance(victim_pt):
                    coords[0] = (target_pt.x, target_pt.y)
                else:
                    coords[-1] = (target_pt.x, target_pt.y)
                new_geom = LineString(coords)
                lv_lines.at[idx, "geometry"] = new_geom
                lv_lines.at[idx, "length_km"] = (
                    GeoSeries([new_geom], crs=crs_main).to_crs(crs_meter).iloc[0].length / 1000
                )
            for nm in list(assignment):
                if assignment[nm] == victim:
                    assignment[nm] = target_tap
            if victim in tap_to_sc_line:
                drop_line_names.add(tap_to_sc_line[victim])
            drop_node_names.add(victim)
            active_taps.remove(victim)
            merged = True

        # Write feeder_id using final active tap ordering
        final_tap_index = {t: i for i, t in enumerate(active_taps)}
        for nm in seg_node_names:
            tap = assignment.get(nm, active_taps[0])
            node_feeder_map[nm] = f"{seg_id}_{final_tap_index.get(tap, 0)}"
        for tap in active_taps:
            node_feeder_map[tap] = f"{seg_id}_{final_tap_index[tap]}"

    # Apply feeder_id to nodes
    lv_nodes["feeder_id"] = lv_nodes["dave_name"].map(node_feeder_map)

    # Apply feeder_id to lines: prefer from_bus, fall back to to_bus
    lv_lines["feeder_id"] = lv_lines.apply(
        lambda r: node_feeder_map.get(r["from_bus"]) or node_feeder_map.get(r["to_bus"]),
        axis=1,
    )

    # Ensure intersegment column exists (set by create_subgrid_lines; default False for others)
    if "intersegment" not in lv_lines.columns:
        lv_lines["intersegment"] = False
    lv_lines["intersegment"] = lv_lines["intersegment"].fillna(False)

    # Tag lines whose endpoints belong to different feeders with interfeeder=True
    def _is_interfeeder(row):
        if row["line_type"] != "line_connections":
            return False
        f1 = node_feeder_map.get(row["from_bus"])
        f2 = node_feeder_map.get(row["to_bus"])
        return f1 is not None and f2 is not None and f1 != f2

    lv_lines["interfeeder"] = lv_lines.apply(_is_interfeeder, axis=1)

    # Apply all drops
    lv_lines = lv_lines[~lv_lines["dave_name"].isin(drop_line_names)].reset_index(drop=True)
    lv_nodes = lv_nodes[~lv_nodes["dave_name"].isin(drop_node_names)].reset_index(drop=True)

    grid_data.lv_data.lv_lines = lv_lines
    grid_data.lv_data.lv_nodes = lv_nodes

    if lv_knots is not None and not lv_knots.empty:
        lv_knots = lv_knots[~lv_knots["dave_name"].isin(drop_node_names)].reset_index(drop=True)
        lv_knots["feeder_id"] = lv_knots["dave_name"].map(node_feeder_map)
        grid_data.lv_data.lv_knots = lv_knots

    lv_gc = getattr(grid_data.lv_data, "lv_grid_connections", None)
    if lv_gc is not None and not lv_gc.empty:
        lv_gc = lv_gc[~lv_gc["dave_name"].isin(drop_node_names)].copy()
        lv_gc["feeder_id"] = lv_gc["dave_name"].map(node_feeder_map)
        grid_data.lv_data.lv_grid_connections = lv_gc.reset_index(drop=True)

    n_feeders = len(set(node_feeder_map.values()))
    n_merged = len(drop_node_names)
    n_tagged = int(lv_lines["interfeeder"].sum())
    print(
        f"[feeder_segments] {n_feeders} feeders across "
        f"{lv_nodes['segment_id'].nunique()} subgrids — "
        f"{n_merged} tap(s) merged, {n_tagged} inter-feeder line(s) tagged"
    )


def _default_peak_kw():
    return dave_settings.get("peak_load_household_kw", 30)


def _default_load_vector():
    """The load vector (aggregation.load_vectors) of a building without an estimate: one
    household at the flat household peak."""
    from topr_core.analysis.aggregation import LOAD_CATEGORIES

    vector = np.zeros(2 * len(LOAD_CATEGORIES))
    vector[0], vector[1] = _default_peak_kw(), 1.0
    return vector


def _building_loads(lv_nodes):
    """Installed peak (kW) and load vector (aggregation.load_vectors) of every building
    connection, by name.

    The peaks are written by estimate_building_peaks() earlier in the pipeline. A building
    without an estimate falls back to the flat household peak.
    """
    from topr_core.analysis.aggregation import load_vectors

    if "peak_kw" not in lv_nodes.columns:
        return {}, {}
    bc = lv_nodes[lv_nodes["node_type"] == "building_connection"]
    peaks = dict(zip(bc["dave_name"], bc["peak_kw"].fillna(_default_peak_kw()), strict=False))
    vectors = dict(zip(bc["dave_name"], load_vectors(bc, _default_peak_kw()), strict=False))
    return peaks, vectors


def _coincident_current_ka(vector):
    """Coincident current (kA) of buildings whose load vectors add up to ``vector``.

    Kerber: installed power is summed per building and the coincidence factor of each load
    category is taken over its units behind the cable (aggregation.coincident_load_kw).
    """
    from topr_core.analysis.aggregation import coincident_load_kw

    pf = dave_settings.get("cos_phi_residential", 0.95)
    return coincident_load_kw(vector) / (3.0**0.5 * 400.0 * pf)


def reroute_service_lines_to_nearest_knot(grid_data):
    """
    Wire each service line (`line_buildings`) to its geographically closest
    `service_node` in the same segment (original or `_par`).

    Cable distributors (`cd_xrd_*`, `cd_if_*`) and road intersections
    (`road_junction`) are never valid targets — only per-building tap
    points on the road (`service_node`) are.

    Updates `to_bus`, geometry, `length_km`, and syncs `feeder_id` on the line,
    the building node, `lv_knots`, and `lv_grid_connections`.
    """
    lv_nodes = grid_data.lv_data.lv_nodes.copy()
    lv_lines = grid_data.lv_data.lv_lines.copy()
    crs_meter = dave_settings["crs_meter"]
    crs_main = dave_settings["crs_main"]

    svc_mask = lv_lines["line_type"] == "line_buildings"
    if not svc_mask.any():
        return

    # Eligible targets: service_node only.
    knot_mask = lv_nodes["node_type"] == "service_node"
    knots = lv_nodes.loc[knot_mask, ["dave_name", "segment_id", "feeder_id", "geometry"]].copy()
    if knots.empty:
        return
    if knots.crs is None:
        knots = knots.set_crs(crs_main)
    knots_3035 = knots.to_crs(crs_meter)
    knot_pos = {
        r["dave_name"]: np.array([r.geometry.x, r.geometry.y]) for _, r in knots_3035.iterrows()
    }
    knot_seg = knots.set_index("dave_name")["segment_id"].to_dict()
    knot_fid = knots.set_index("dave_name")["feeder_id"].to_dict()
    knot_geom = knots.set_index("dave_name")["geometry"].to_dict()

    bld_mask = lv_nodes["node_type"] == "building_connection"
    blds = lv_nodes.loc[bld_mask, ["dave_name", "segment_id", "geometry"]].copy()
    if blds.crs is None:
        blds = blds.set_crs(crs_main)
    blds_3035 = blds.to_crs(crs_meter)
    bld_pos_3035 = {
        r["dave_name"]: np.array([r.geometry.x, r.geometry.y]) for _, r in blds_3035.iterrows()
    }
    bld_seg = blds.set_index("dave_name")["segment_id"].to_dict()
    bld_geom = blds.set_index("dave_name")["geometry"].to_dict()

    # Group knots by segment for fast lookup.
    seg_to_knots: dict = {}
    for name, seg in knot_seg.items():
        seg_to_knots.setdefault(seg, []).append(name)

    # a building on a cable of its own (split_station_feeders) stays on it, and no other
    # building is moved onto that cable
    pinned = getattr(grid_data, "_pinned_service_nodes", set())
    for seg, knots in seg_to_knots.items():
        seg_to_knots[seg] = [k for k in knots if k not in pinned]

    reassigned = 0
    for idx in lv_lines.index[svc_mask]:
        bld = lv_lines.at[idx, "from_bus"]
        if bld not in bld_pos_3035 or lv_lines.at[idx, "to_bus"] in pinned:
            continue
        seg = bld_seg.get(bld)
        candidates = seg_to_knots.get(seg, [])
        if not candidates:
            continue
        bp = bld_pos_3035[bld]
        closest = min(candidates, key=lambda k, _bp=bp: np.linalg.norm(_bp - knot_pos[k]))
        if closest == lv_lines.at[idx, "to_bus"]:
            continue
        lv_lines.at[idx, "to_bus"] = closest
        lv_lines.at[idx, "geometry"] = LineString([bld_geom[bld], knot_geom[closest]])
        lv_lines.at[idx, "length_km"] = float(np.linalg.norm(bp - knot_pos[closest])) / 1000.0
        lv_lines.at[idx, "feeder_id"] = knot_fid.get(closest)
        reassigned += 1

    # Sync each building's feeder_id to its (possibly new) service line.
    if reassigned:
        svc_now = lv_lines[svc_mask]
        bld_to_fid = dict(zip(svc_now["from_bus"], svc_now["feeder_id"], strict=False))
        upd_mask = lv_nodes["dave_name"].isin(bld_to_fid)
        lv_nodes.loc[upd_mask, "feeder_id"] = lv_nodes.loc[upd_mask, "dave_name"].map(bld_to_fid)
        lv_knots = getattr(grid_data.lv_data, "lv_knots", None)
        lv_gc = getattr(grid_data.lv_data, "lv_grid_connections", None)
        if lv_knots is not None and "feeder_id" in lv_knots.columns:
            m = lv_knots["dave_name"].isin(bld_to_fid)
            lv_knots.loc[m, "feeder_id"] = lv_knots.loc[m, "dave_name"].map(bld_to_fid)
            grid_data.lv_data.lv_knots = lv_knots
        if lv_gc is not None and not lv_gc.empty and "feeder_id" in lv_gc.columns:
            m = lv_gc["dave_name"].isin(bld_to_fid)
            lv_gc.loc[m, "feeder_id"] = lv_gc.loc[m, "dave_name"].map(bld_to_fid)
            grid_data.lv_data.lv_grid_connections = lv_gc

    grid_data.lv_data.lv_lines = lv_lines
    grid_data.lv_data.lv_nodes = lv_nodes
    print(f"[nearest_knot] {reassigned} service line(s) rewired to closest service_node")


def prune_feeder_loops(grid_data):
    """
    Prune road cable loops within each feeder's spanning tree.

    Must be called AFTER assign_feeder_segments() so feeder_id is set, and
    AFTER add_interfeeder_cable_distributors() so intra-segment inter-feeder edges
    have been dropped and inter-segment ones split at a midpoint CD.

    Only 'line_connections' lines are pruned; all other types are left untouched.
    For each feeder the shortest-path spanning tree is rooted at the feeder's tap
    node (to_bus of its substation_connection line).
    """
    lv_lines = grid_data.lv_data.lv_lines.copy()

    sc_lines = lv_lines[lv_lines["line_type"] == "substation_connection"]
    road_lines = lv_lines[lv_lines["line_type"] == "line_connections"]

    feeder_to_tap = sc_lines.groupby("feeder_id")["to_bus"].first().to_dict()

    drop_names: set = set()
    loops_removed = 0

    for fid, f_lines in road_lines.groupby("feeder_id"):
        tap = feeder_to_tap.get(fid)

        G = nx.Graph()
        for _, row in f_lines.iterrows():
            fb, tb = row["from_bus"], row["to_bus"]
            G.add_edge(
                fb, tb, dave_name=row["dave_name"], weight=max(row.get("length_km", 0.001), 1e-6)
            )

        if tap and tap in G:
            paths = nx.single_source_dijkstra_path(G, tap, weight="weight")
            tree_edges = set()
            for path in paths.values():
                for u, v in pairwise(path):
                    tree_edges.add(frozenset((u, v)))
        else:
            mst = nx.minimum_spanning_tree(G, weight="weight")
            tree_edges = {frozenset(e[:2]) for e in mst.edges()}

        for _, row in f_lines.iterrows():
            if frozenset((row["from_bus"], row["to_bus"])) not in tree_edges:
                drop_names.add(row["dave_name"])
                loops_removed += 1

    # kept for close_rings_and_place_open_points, which closes some of them again as rings
    grid_data._pruned_loop_lines = lv_lines[lv_lines["dave_name"].isin(drop_names)].copy()
    lv_lines = lv_lines[~lv_lines["dave_name"].isin(drop_names)].reset_index(drop=True)
    grid_data.lv_data.lv_lines = lv_lines
    print(f"[prune_feeder_loops] {loops_removed} intra-feeder loop edge(s) removed")


class _FeederTree:
    """One feeder as a tree rooted at its tap, for split_station_feeders.

    ``head`` is the course of the feeder's cable from the station busbar to the root, in
    EPSG:3035 coordinates; a branch split off further down shares it up to the fork.
    """

    def __init__(self, fid, station, root, head):
        self.fid, self.station, self.root, self.head = fid, station, root, head
        # cable length from the busbar to the root; dist below is measured from the root
        self.head_m = LineString(head).length if len(head) > 1 else 0.0
        self.parent = {root: None}  # node -> (parent node, line index)
        self.children = {root: []}
        self.dist = {root: 0.0}

    def attach(self, parent, child, line_idx, length_m):
        self.parent[child] = (parent, line_idx)
        self.children.setdefault(parent, []).append(child)
        self.children.setdefault(child, [])
        self.dist[child] = self.dist[parent] + length_m

    def subtree(self, node):
        out, stack = [], [node]
        while stack:
            n = stack.pop()
            out.append(n)
            stack.extend(self.children.get(n, []))
        return out

    def detach(self, node):
        """Remove node and everything below it; return the removed nodes, top first."""
        parent = self.parent[node][0]
        self.children[parent].remove(node)
        removed = self.subtree(node)
        for n in removed:
            self.parent.pop(n, None)
            self.children.pop(n, None)
            self.dist.pop(n, None)
        return removed

    def path(self, node):
        """Nodes from the root down to node."""
        out = [node]
        while self.parent[out[-1]] is not None:
            out.append(self.parent[out[-1]][0])
        return out[::-1]


def split_station_feeders(grid_data, threshold_fraction=None):
    """Give each MV/LV station the outgoing cables (Abgänge) a DSO would build.

    create_feeder_branches starts one feeder per street leaving the station's road node,
    which gives two to four per station. Reference grids of conventionally operated DSOs
    have a median of five to six (docs/lv_structure.rst): several cables leave the busbar
    side by side and part at the first branching distributors, and large customers get a
    cable of their own. This step adds both:

    - dedicated: a building with at least ``lv_dedicated_feeder_min_kw`` installed, within
      ``lv_dedicated_feeder_max_m`` of the station along the cables, gets its own cable.
    - split: while a feeder holds more than ``lv_feeder_max_buildings`` connections, or its
      coincident current is above the planning limit, the branch that best halves it is
      moved onto a new cable. The branch must leave from a fork in the first half of the
      feeder, and both parts keep at least ``min_feeder_buildings`` connections.

    A new cable is a substation_connection from the station to a new node at the fork (or at
    the building's service node), laid along the existing cable's course in the same trench,
    so the feeder-level steps that follow (crossroads distributors, orientation) treat it as a feeder of its own. Its ``feeder_cable`` is "split" or
    "dedicated". No station gets more than ``lv_max_feeders_per_station`` cables.

    Must run after prune_feeder_loops, so that each feeder is a tree, and before
    add_crossroads_cable_distributors.
    """
    lv_lines = grid_data.lv_data.lv_lines.reset_index(drop=True)
    lv_nodes = grid_data.lv_data.lv_nodes.reset_index(drop=True)
    crs_main = dave_settings["crs_main"]
    crs_meter = dave_settings["crs_meter"]
    min_bld = dave_settings.get("min_feeder_buildings", 4)
    max_bld = dave_settings["lv_feeder_max_buildings"]
    max_cables = dave_settings["lv_max_feeders_per_station"]
    dedicated_kw = dave_settings["lv_dedicated_feeder_min_kw"]
    dedicated_m = dave_settings["lv_dedicated_feeder_max_m"]
    if threshold_fraction is None:
        threshold_fraction = dave_settings["lv_line_threshold_fraction"]
    i_max_ka = dave_settings.get("lv_line_max_i_ka", 0.270) * threshold_fraction

    if lv_lines.empty or "feeder_id" not in lv_lines.columns:
        return {}
    if lv_lines.crs is None:
        lv_lines = lv_lines.set_crs(crs_main)
    if lv_nodes.crs is None:
        lv_nodes = lv_nodes.set_crs(crs_main)
    lines_m = lv_lines.geometry.to_crs(crs_meter)
    nodes_m = lv_nodes.geometry.to_crs(crs_meter)
    pos = {
        n: np.array([g.x, g.y]) for n, g in zip(lv_nodes["dave_name"], nodes_m, strict=False) if g
    }
    node_row = {n: i for i, n in enumerate(lv_nodes["dave_name"])}
    node_type = dict(zip(lv_nodes["dave_name"], lv_nodes["node_type"], strict=False))
    peak, vectors = _building_loads(lv_nodes)
    no_load = np.zeros_like(_default_load_vector())

    def line_m(idx):
        return float(lv_lines.at[idx, "length_km"] or 0.0) * 1000.0

    # --- one tree per feeder, rooted at its tap -------------------------------------------
    sc_mask = lv_lines["line_type"] == "substation_connection"
    tree_mask = lv_lines["line_type"].isin(["line_connections", "line_buildings"])
    adjacency = {}
    for idx, fid, fb, tb in zip(
        lv_lines.index[tree_mask],
        lv_lines.loc[tree_mask, "feeder_id"],
        lv_lines.loc[tree_mask, "from_bus"],
        lv_lines.loc[tree_mask, "to_bus"],
        strict=False,
    ):
        if fid is None or (isinstance(fid, float) and np.isnan(fid)):
            continue
        adj = adjacency.setdefault(fid, {})
        adj.setdefault(fb, []).append((tb, idx))
        adj.setdefault(tb, []).append((fb, idx))

    trees, sc_template = {}, {}
    for idx in lv_lines.index[sc_mask]:
        fid = lv_lines.at[idx, "feeder_id"]
        if fid in trees or fid not in adjacency:
            continue
        root = lv_lines.at[idx, "to_bus"]
        tree = _FeederTree(
            fid, lv_lines.at[idx, "from_bus"], root, [tuple(c[:2]) for c in lines_m[idx].coords]
        )
        queue = deque([root])
        while queue:
            n = queue.popleft()
            for m, line_idx in adjacency[fid].get(n, []):
                if m in tree.parent:
                    continue
                tree.attach(n, m, line_idx, line_m(line_idx))
                # a distributor is a leaf: the cable behind it belongs to the other feeder
                if node_type.get(m) != "cable_distributor":
                    queue.append(m)
        trees[fid] = tree
        sc_template[fid] = idx

    # A road mapped twice gives two cables between the same nodes; the tree holds one. The
    # other is dropped here, as the later duplicate removal would have done, since once its
    # feeder is split it would no longer share the feeder_id of its twin.
    tree_lines = {p[1] for tree in trees.values() for p in tree.parent.values() if p is not None}
    tree_pairs = {
        frozenset((lv_lines.at[i, "from_bus"], lv_lines.at[i, "to_bus"])) for i in tree_lines
    }
    twins = [
        i
        for i in lv_lines.index[tree_mask]
        if i not in tree_lines
        and frozenset((lv_lines.at[i, "from_bus"], lv_lines.at[i, "to_bus"])) in tree_pairs
    ]

    def load(tree):
        """Buildings and summed load vector below every node of the tree."""
        agg = {}
        for n in reversed(tree.subtree(tree.root)):
            own = node_type.get(n) == "building_connection"
            b, v = (1, vectors.get(n, _default_load_vector())) if own else (0, no_load)
            for c in tree.children.get(n, []):
                b, v = b + agg[c][0], v + agg[c][1]
            agg[n] = (b, v)
        return agg

    def course(tree, node):
        """Course of a cable from the station busbar to node, in EPSG:3035."""
        coords = list(tree.head)
        nodes = tree.path(node)
        for parent, child in pairwise(nodes):
            seg = [tuple(c[:2]) for c in lines_m[tree.parent[child][1]].coords]
            at = pos.get(parent)
            if at is not None and np.linalg.norm(seg[-1] - at) < np.linalg.norm(seg[0] - at):
                seg = seg[::-1]
            coords.extend(seg[1:])
        return coords

    by_station = {}
    for fid, tree in trees.items():
        by_station.setdefault(tree.station, []).append(fid)
    seg_prefix = {fid: str(fid).rsplit("_", 1)[0] for fid in trees}
    next_index = {}
    for fid in trees:
        prefix, _, num = str(fid).rpartition("_")
        if num.isdigit():
            next_index[prefix] = max(next_index.get(prefix, 0), int(num) + 1)

    new_nodes, new_lines, endpoint_moves = [], [], {}
    relabel = {}  # node or line index -> new feeder_id
    pinned = set()
    counts = {"dedicated": 0, "split": 0}

    def move_branch(tree, fork, child, kind):
        """Move child's branch below fork onto a new cable from the station."""
        prefix = seg_prefix[tree.fid]
        new_fid = f"{prefix}_{next_index.get(prefix, 0)}"
        next_index[prefix] = next_index.get(prefix, 0) + 1
        seg_prefix[new_fid] = prefix
        k = counts["dedicated"] + counts["split"]
        tap = f"{fork}_abg{k}"

        coords = course(tree, fork)
        path = LineString(coords) if len(coords) > 1 else None
        # the cables of one trench are drawn a little apart, alternating sides
        side = (1 if k % 2 else -1) * (0.6 + 0.3 * (k % 3))
        shifted = path.offset_curve(side) if path is not None and path.length > 0 else None
        if shifted is not None and shifted.geom_type == "LineString" and not shifted.is_empty:
            coords = list(shifted.coords)
            coords[0] = tree.head[0]
        tap_pos = np.array(coords[-1])
        coords = coords if len(coords) > 1 else [tree.head[0], tuple(tap_pos)]

        line_idx = tree.parent[child][1]
        parents = {n: tree.parent[n] for n in tree.subtree(child)}
        moved = tree.detach(child)
        new_tree = _FeederTree(new_fid, tree.station, tap, coords)
        parents[child] = (tap, line_idx)
        for n in moved:
            parent, idx = parents[n]
            new_tree.attach(parent, n, idx, line_m(idx))
        trees[new_fid] = new_tree
        by_station[tree.station].append(new_fid)
        sc_template[new_fid] = sc_template[tree.fid]

        for n in moved:
            relabel[("node", n)] = new_fid
            relabel[("line", new_tree.parent[n][1])] = new_fid
        endpoint_moves[line_idx] = (fork, tap)
        pos[tap] = tap_pos
        new_nodes.append((tap, fork, new_fid, tap_pos, kind))
        new_lines.append((tree.fid, new_fid, tap, coords, kind))
        if kind == "dedicated":
            pinned.add(tap)
        counts[kind] += 1
        return new_tree

    # --- dedicated cables for large customers ---------------------------------------------
    for _station, fids in by_station.items():
        candidates = []
        for fid in fids:
            tree = trees[fid]
            for n, d in tree.dist.items():
                # along the cables from the busbar, including the station's cable to the tap
                if node_type.get(n) != "building_connection" or tree.head_m + d > dedicated_m:
                    continue
                if peak.get(n, 0.0) >= dedicated_kw:
                    candidates.append((-peak[n], n, fid))
        for _, bld, fid in sorted(candidates):
            if len(fids) >= max_cables:
                break
            tree = trees[fid]
            if load(tree)[tree.root][0] <= 1:
                continue  # already the only customer on its cable
            move_branch(tree, tree.parent[bld][0], bld, "dedicated")

    # --- split feeders that are too large -------------------------------------------------
    for _station, fids in by_station.items():
        while len(fids) < max_cables:
            best = None
            for fid in fids:
                tree = trees[fid]
                agg = load(tree)
                n_bld, vector = agg[tree.root]
                excess = max(n_bld / max_bld, _coincident_current_ka(vector) / i_max_ka)
                if excess <= 1.0:
                    continue
                reach = max(
                    (d for n, d in tree.dist.items() if node_type.get(n) == "building_connection"),
                    default=0.0,
                )
                for fork, kids in tree.children.items():
                    # a fork of the street network, not a service node with one onward cable
                    streets = [c for c in kids if node_type.get(c) != "building_connection"]
                    if len(streets) < 2 or tree.dist[fork] > 0.5 * reach:
                        continue
                    for child in streets:
                        moved = agg[child][0]
                        if moved < min_bld or n_bld - moved < min_bld:
                            continue
                        key = (excess, min(moved, n_bld - moved), -tree.dist[fork])
                        if best is None or key > best[0]:
                            best = (key, tree, fork, child)
            if best is None:
                break
            move_branch(best[1], best[2], best[3], "split")

    if not new_lines:
        print("[station_feeders] no feeder split, no dedicated cable")
        return counts

    # --- write back -------------------------------------------------------------------------
    to_main = lambda geoms: GeoSeries(geoms, crs=crs_meter).to_crs(crs_main)  # noqa: E731

    for line_idx, (old, new) in endpoint_moves.items():
        end = "from_bus" if lv_lines.at[line_idx, "from_bus"] == old else "to_bus"
        lv_lines.at[line_idx, end] = new
    moved_geoms = {}
    for line_idx, (old, new) in endpoint_moves.items():
        geom_m = _move_endpoint(lines_m[line_idx], Point(pos[old]), Point(pos[new]))
        moved_geoms[line_idx] = geom_m
    if moved_geoms:
        idxs = list(moved_geoms)
        mains = to_main([moved_geoms[i] for i in idxs])
        for i, g_main, g_m in zip(idxs, mains, [moved_geoms[i] for i in idxs], strict=False):
            lv_lines.at[i, "geometry"] = g_main
            lv_lines.at[i, "length_km"] = g_m.length / 1000.0

    line_fid = {key[1]: fid for key, fid in relabel.items() if key[0] == "line"}
    node_fid = {key[1]: fid for key, fid in relabel.items() if key[0] == "node"}
    for line_idx, fid in line_fid.items():
        lv_lines.at[line_idx, "feeder_id"] = fid
    node_fid = {n: f for n, f in node_fid.items() if node_type.get(n) != "cable_distributor"}

    node_rows = []
    tap_points = to_main([Point(p) for _, _, _, p, _ in new_nodes])
    for (tap, fork, fid, _, _), point in zip(new_nodes, tap_points, strict=False):
        row = lv_nodes.iloc[node_row[fork]].to_dict() if fork in node_row else {}
        row.update(
            {"dave_name": tap, "geometry": point, "node_type": "road_junction", "feeder_id": fid}
        )
        node_rows.append(row)

    line_rows = []
    std_type = dave_settings["lv_line_std_type"]
    courses = [LineString(c) for _, _, _, c, _ in new_lines]
    for (old_fid, fid, tap, _, kind), geom_m, geom_main in zip(
        new_lines, courses, to_main(courses), strict=False
    ):
        row = lv_lines.loc[sc_template[old_fid]].to_dict()
        row.update(
            {
                "dave_name": f"{row['dave_name']}_{tap}",
                "to_bus": tap,
                "geometry": geom_main,
                "length_km": max(geom_m.length / 1000.0, 0.001),
                "feeder_id": fid,
                "std_type": std_type,
                "feeder_cable": kind,
            }
        )
        line_rows.append(row)

    lv_lines = concat(
        [lv_lines.drop(index=twins), GeoDataFrame(line_rows, crs=crs_main)], ignore_index=True
    )
    new_nodes_gdf = GeoDataFrame(node_rows, crs=crs_main)
    lv_nodes = concat([lv_nodes, new_nodes_gdf], ignore_index=True)
    mask = lv_nodes["dave_name"].isin(node_fid)
    lv_nodes.loc[mask, "feeder_id"] = lv_nodes.loc[mask, "dave_name"].map(node_fid)
    grid_data.lv_data.lv_lines = lv_lines
    grid_data.lv_data.lv_nodes = lv_nodes

    for table_name in ("lv_knots", "lv_grid_connections"):
        table = getattr(grid_data.lv_data, table_name, None)
        if table is None or table.empty or "dave_name" not in table.columns:
            continue
        if table_name == "lv_knots":
            table = concat([table, new_nodes_gdf], ignore_index=True)
        if "feeder_id" in table.columns:
            m = table["dave_name"].isin(node_fid)
            table.loc[m, "feeder_id"] = table.loc[m, "dave_name"].map(node_fid)
        setattr(grid_data.lv_data, table_name, table)

    # reroute_service_lines_to_nearest_knot must leave a dedicated customer on its cable
    grid_data._pinned_service_nodes = getattr(grid_data, "_pinned_service_nodes", set()) | pinned

    per_station = [len(f) for f in by_station.values()]
    print(
        f"[station_feeders] {counts['dedicated']} dedicated and {counts['split']} split "
        f"cable(s) added: {sum(per_station)} outgoing cables at {len(per_station)} stations, "
        f"median {float(np.median(per_station)):g}"
    )
    return counts


def lv_setting(grid_data, key):
    """A setting under the run's LV operating mode: in a meshed run, lv_meshed_settings
    replaces the setting of the same name."""
    if getattr(grid_data, "lv_operation", dave_settings["lv_operation"]) == "meshed":
        return dave_settings["lv_meshed_settings"].get(key, dave_settings.get(key))
    return dave_settings.get(key)


def close_rings_and_place_open_points(grid_data):
    """Build rings within each station's area, close a few, and move open points into junctions.

    Calibrated against two DSOs' LV statistics (docs/lv_structure.rst). By default the grid is
    operated radially, as DSO-B's: rings are built but opened near their middle, and only a
    few are closed.

    - Rings closed at the busbar. Two outgoing cables of the same station whose areas meet,
      at an inter-feeder crossing or at a street loop that prune_feeder_loops cut, are joined
      by a closed cable until ``lv_ring_share`` of the outgoing cables are in such rings.
      Loops through the busbar of ``lv_ring_min_m`` to ``lv_ring_max_m`` qualify, those
      closest to ``lv_ring_target_m`` first. Each cable joins at most one ring, and a cable to
      a single customer joins none. A ring never joins two stations: every station keeps an
      island of its own, as DSOs operate their LV grids.
    - Loops away from the busbar. In ``lv_internal_loop_share`` of the stations, one street
      loop that prune_feeder_loops cut within the area of a single cable is closed again.
    - Open rings. Every other such meeting stays a ring opened near its middle: a crossing
      keeps its open point, and a street loop cut between two cables of the same station is
      kept as a cable with a normally-open switch at the junction it meets. The loop was cut
      where the cable distances from the station meet, so the switch sits near the middle.
    - Open points in junctions. An inter-feeder open point sat in a cabinet of its own at the
      midpoint of the crossing cable, a box with two cables. DSO open points sit in branching
      cabinets at street junctions. Each is moved along the cable to the nearer junction
      within ``lv_open_point_snap_max_m``, whose node becomes a distributor
      (``cable_dist_type = "open_point"``) holding the switch; the stretch in between is then
      fed from the other side.

    Closing cables carry ``ring_closure = True``; the crossroads distributors, which are
    built on feeder trees, leave them out. Must run after
    split_station_feeders and before add_crossroads_cable_distributors.
    """
    lv_lines = grid_data.lv_data.lv_lines.reset_index(drop=True)
    lv_nodes = grid_data.lv_data.lv_nodes.reset_index(drop=True)
    switches = getattr(grid_data.lv_data, "lv_switches", None)
    if switches is None or switches.empty:
        switches = GeoDataFrame(columns=["dave_name", "bus", "target_bus", "line", "closed"])
    pruned = getattr(grid_data, "_pruned_loop_lines", None)
    crs_main = dave_settings["crs_main"]
    crs_meter = dave_settings["crs_meter"]
    ring_min, ring_max = (
        lv_setting(grid_data, "lv_ring_min_m"),
        lv_setting(grid_data, "lv_ring_max_m"),
    )
    ring_target_m = lv_setting(grid_data, "lv_ring_target_m")
    loops_per_station = lv_setting(grid_data, "lv_internal_loops_per_station")
    snap_max = lv_setting(grid_data, "lv_open_point_snap_max_m")
    switch_type = dave_settings["lv_switch_type"]

    lines = lv_lines.to_dict("index")
    for row in lines.values():
        row["ring_closure"] = bool(row.get("ring_closure") is True)
    next_line = len(lines)
    node_feeder = dict(zip(lv_nodes["dave_name"], lv_nodes["feeder_id"], strict=False))
    node_seg = dict(zip(lv_nodes["dave_name"], lv_nodes["segment_id"], strict=False))
    node_type = dict(zip(lv_nodes["dave_name"], lv_nodes["node_type"], strict=False))
    dist_type = (
        dict(zip(lv_nodes["dave_name"], lv_nodes["cable_dist_type"], strict=False))
        if "cable_dist_type" in lv_nodes.columns
        else {}
    )

    sc = lv_lines[lv_lines["line_type"] == "substation_connection"]
    feeder_station = dict(zip(sc["feeder_id"], sc["from_bus"], strict=False))
    stations = set(sc["from_bus"])
    taps = set(sc["to_bus"])
    dedicated = (
        set(sc.loc[sc["feeder_cable"] == "dedicated", "feeder_id"])
        if "feeder_cable" in sc.columns
        else set()
    )

    def length_m(row):
        return float(row.get("length_km") or 0.0) * 1000.0

    # --- cable distance from the station, open points open ----------------------------------
    open_sw = switches[~switches["closed"].astype(bool)]
    open_lines = set(open_sw["line"])
    graph = nx.Graph()
    for row in lines.values():
        if row["dave_name"] in open_lines:
            continue
        u, v, w = row["from_bus"], row["to_bus"], length_m(row)
        if not graph.has_edge(u, v) or graph[u][v]["m"] > w:
            graph.add_edge(u, v, m=w)
    dist = nx.multi_source_dijkstra_path_length(graph, stations & set(graph), weight="m")

    # --- candidates: crossings and cut street loops between cables of one station ----------
    line_at = {}
    for i, row in lines.items():
        line_at.setdefault(row["from_bus"], []).append(i)
        line_at.setdefault(row["to_bus"], []).append(i)
    index_of = {row["dave_name"]: i for i, row in lines.items()}

    crossings = []  # (cd, A index, B index, u, v, switch name)
    for name, cd, line, target in open_sw[["dave_name", "bus", "line", "target_bus"]].values:
        if dist_type.get(cd) != "interfeeder" or line not in index_of:
            continue
        b_idx = index_of[line]
        others = [i for i in line_at.get(cd, []) if i != b_idx]
        if len(others) != 1:
            continue
        a_row = lines[others[0]]
        u = a_row["to_bus"] if a_row["from_bus"] == cd else a_row["from_bus"]
        crossings.append((cd, others[0], b_idx, u, target, name))

    candidates = []  # (loop m, kind, key, u, v, feeder u, feeder v)
    for cd, a_idx, b_idx, u, v, _ in crossings:
        fa, fb = node_feeder.get(u), node_feeder.get(v)
        if fa == fb or feeder_station.get(fa) is None:
            continue
        if feeder_station.get(fa) != feeder_station.get(fb):
            continue
        loop = dist.get(u, np.inf) + length_m(lines[a_idx]) + length_m(lines[b_idx])
        candidates.append((loop + dist.get(v, np.inf), "crossing", cd, u, v, fa, fb))
    pruned_rows = {}
    if pruned is not None:
        for row in pruned.to_dict("records"):
            u, v = row["from_bus"], row["to_bus"]
            if u not in node_type or v not in node_type or u == v:
                continue
            fa, fb = node_feeder.get(u), node_feeder.get(v)
            if feeder_station.get(fa) is None or feeder_station.get(fa) != feeder_station.get(fb):
                continue
            if fa == fb:
                try:
                    loop = nx.shortest_path_length(graph, u, v, weight="m") + length_m(row)
                except nx.NetworkXNoPath:
                    continue
            else:
                loop = dist.get(u, np.inf) + length_m(row) + dist.get(v, np.inf)
            pruned_rows[row["dave_name"]] = row
            candidates.append((loop, "pruned", row["dave_name"], u, v, fa, fb))
    candidates.sort(key=lambda c: (abs(c[0] - ring_target_m), c[2]))

    # --- choose rings through the busbar, then loops within one cable's area -------------
    # Most reference rings have two cables, about one in six has three. A third cable may join
    # an existing ring; two rings are never merged.
    ring_quota = lv_setting(grid_data, "lv_ring_share") * len(sc)
    ring_of, ring_size, rings = {}, {}, []
    for cand in candidates:
        loop, _, _, _, _, fa, fb = cand
        if sum(ring_size.values()) >= ring_quota:
            break
        if fa == fb or not ring_min <= loop <= ring_max or {fa, fb} & dedicated:
            continue
        joined = [ring_of[f] for f in (fa, fb) if f in ring_of]
        if len(joined) == 2 or (joined and ring_size[joined[0]] >= 3):
            continue
        ring = joined[0] if joined else len(rings)
        for f in (fa, fb):
            if f not in ring_of:
                ring_of[f] = ring
                ring_size[ring] = ring_size.get(ring, 0) + 1
        rings.append(cand)
    loop_quota = lv_setting(grid_data, "lv_internal_loop_share") * len(stations)
    looped, internal = Counter(), []
    # one loop each in lv_internal_loop_share of the stations; in meshed operation further
    # loops follow, up to lv_internal_loops_per_station in an area
    for rounds in range(1, loops_per_station + 1):
        for cand in candidates:
            loop, kind, _, _, _, fa, fb = cand
            if rounds == 1 and len(internal) >= loop_quota:
                break
            station = feeder_station.get(fa)
            if kind != "pruned" or fa != fb or fa in dedicated or looped[station] >= rounds:
                continue
            if cand in internal or (rounds > 1 and looped[station] == 0):
                continue
            if ring_min <= loop <= ring_max:
                internal.append(cand)
                looped[station] += 1

    drop_lines, drop_nodes, drop_switches = set(), set(), set()
    merged_names = set()  # cables rebuilt from two halves, whose length is measured again
    new_switches = []
    node_updates = {}  # name -> {column: value}

    def merge_crossing(cd, a_idx, b_idx, feeder, seg, closure):
        """Replace the two halves at a midpoint cabinet by one cable and drop the cabinet."""
        nonlocal next_line
        a, b = lines[a_idx], lines[b_idx]
        a_coords = list(a["geometry"].coords)
        b_coords = list(b["geometry"].coords)
        if a["from_bus"] == cd:
            a_coords = a_coords[::-1]
        if b["to_bus"] == cd:
            b_coords = b_coords[::-1]
        u = a["to_bus"] if a["from_bus"] == cd else a["from_bus"]
        v = b["to_bus"] if b["from_bus"] == cd else b["from_bus"]
        merged = dict(a)
        merged.update(
            {
                "dave_name": str(a["dave_name"]).removesuffix("_A"),
                "from_bus": u,
                "to_bus": v,
                "geometry": LineString(a_coords[:-1] + b_coords[1:]),
                "feeder_id": feeder,
                "segment_id": seg,
                "interfeeder": False,
                "intersegment": False,
                "ring_closure": closure,
            }
        )
        for i in (a_idx, b_idx):
            drop_lines.add(i)
            for end in ("from_bus", "to_bus"):
                line_at[lines[i][end]].remove(i)
        lines[next_line] = merged
        merged_names.add(merged["dave_name"])
        line_at.setdefault(u, []).append(next_line)
        line_at.setdefault(v, []).append(next_line)
        drop_nodes.add(cd)
        next_line += 1
        return next_line - 1

    def add_cable(row, feeder, closure):
        nonlocal next_line
        row = dict(row)
        row.update({"feeder_id": feeder, "ring_closure": closure, "interfeeder": False})
        lines[next_line] = row
        line_at.setdefault(row["from_bus"], []).append(next_line)
        line_at.setdefault(row["to_bus"], []).append(next_line)
        next_line += 1
        return next_line - 1

    crossing_by_cd = {c[0]: c for c in crossings}
    for _, kind, key, u, _, fa, _ in rings + internal:
        if kind == "crossing":
            cd, a_idx, b_idx, *_rest, sw_name = crossing_by_cd[key]
            merge_crossing(cd, a_idx, b_idx, fa, node_seg.get(u), True)
            drop_switches.add(sw_name)
        else:
            add_cable(pruned_rows[key], fa, True)

    def road_lines(node):
        return [i for i in line_at.get(node, []) if lines[i]["line_type"] == "line_connections"]

    def is_junction(node):
        return (
            len(road_lines(node)) >= 3
            and node not in taps
            and node not in stations
            and (node_type.get(node) != "cable_distributor" or dist_type.get(node) == "open_point")
        )

    def open_switch_at(node, line_idx):
        row = lines[line_idx]
        target = row["to_bus"] if row["from_bus"] == node else row["from_bus"]
        new_switches.append(
            {
                "dave_name": f"sw_op_{len(new_switches)}",
                "bus": node,
                "target_bus": target,
                "line": row["dave_name"],
                "closed": False,
                "switch_type": switch_type,
                "geometry": None,
                "_node": node,
            }
        )
        node_type[node] = "cable_distributor"
        dist_type[node] = "open_point"
        node_updates.setdefault(node, {}).update(
            {"node_type": "cable_distributor", "cable_dist_type": "open_point"}
        )

    # --- open rings: cut loops between two cables of a station that stay open -------------
    chosen = {c[2] for c in rings + internal}
    n_open_rings = 0
    for _, kind, key, u, v, fa, fb in candidates:
        if kind != "pruned" or key in chosen or fa == fb:
            continue
        # the switch goes where the cable meets a junction (counting the cable itself)
        ends = [n for n in (u, v) if len(road_lines(n)) >= 2 and n not in taps | stations]
        if not ends:
            continue
        at = max(ends, key=lambda n: (len(road_lines(n)), n == u))
        idx = add_cable(pruned_rows[key], fb if at == u else fa, False)
        open_switch_at(at, idx)
        n_open_rings += 1

    # --- open points from midpoint cabinets to the nearer junction ------------------------
    def walk(start, line_idx):
        """Follow the street from the cabinet through start to the first junction."""
        nodes, path, d, cur = [], [line_idx], length_m(lines[line_idx]), start
        while d <= snap_max:
            if is_junction(cur):
                return cur, d, nodes, path
            onward = [i for i in road_lines(cur) if i != path[-1]]
            if cur in taps or node_type.get(cur) == "cable_distributor" or len(onward) != 1:
                return None
            nodes.append(cur)
            path.append(onward[0])
            row = lines[onward[0]]
            cur = row["to_bus"] if row["from_bus"] == cur else row["from_bus"]
            d += length_m(row)
        return None

    def take_over(nodes, path, feeder, seg):
        """Hand a stretch of street, its cables and its buildings to another feeder."""
        for n in nodes:
            node_feeder[n] = feeder
            node_updates.setdefault(n, {}).update({"feeder_id": feeder, "segment_id": seg})
            for i in line_at.get(n, []):
                row = lines[i]
                if row["line_type"] == "line_buildings":
                    row.update({"feeder_id": feeder, "segment_id": seg})
                    bld = row["from_bus"] if row["to_bus"] == n else row["to_bus"]
                    node_updates.setdefault(bld, {}).update(
                        {"feeder_id": feeder, "segment_id": seg}
                    )
        for i in path:
            lines[i].update({"feeder_id": feeder, "segment_id": seg, "intersegment": False})

    merged_cds = {c[2] for c in rings + internal if c[1] == "crossing"}
    n_snapped = 0
    for cd, a_idx, b_idx, u, v, sw_name in crossings:
        if cd in merged_cds:
            continue
        sides = [
            (walk(u, a_idx), node_feeder.get(v), node_seg.get(v)),
            (walk(v, b_idx), node_feeder.get(u), node_seg.get(u)),
        ]
        sides = [s for s in sides if s[0] is not None]
        if not sides:
            continue
        (junction, _, nodes, path), feeder, seg = min(sides, key=lambda s: s[0][1])
        merged = merge_crossing(cd, a_idx, b_idx, feeder, seg, False)
        drop_switches.add(sw_name)
        path = [merged if i in (a_idx, b_idx) else i for i in path]
        take_over(nodes, path, feeder, seg)
        open_switch_at(junction, path[-1])
        n_snapped += 1

    # --- write back -------------------------------------------------------------------------
    columns = list(dict.fromkeys([*lv_lines.columns, "ring_closure"]))
    lv_lines = GeoDataFrame(
        [row for i, row in lines.items() if i not in drop_lines], columns=columns, crs=crs_main
    )
    remeasure = lv_lines["dave_name"].isin(merged_names)
    if remeasure.any():
        lv_lines.loc[remeasure, "length_km"] = (
            lv_lines.loc[remeasure].geometry.to_crs(crs_meter).length / 1000.0
        ).to_numpy()

    def apply_updates(table):
        if table is None or table.empty or "dave_name" not in table.columns:
            return table
        table = table[~table["dave_name"].isin(drop_nodes)].copy()
        for column in ("node_type", "cable_dist_type", "feeder_id", "segment_id"):
            values = {n: u[column] for n, u in node_updates.items() if column in u}
            if not values:
                continue
            if column not in table.columns:
                table[column] = None
            mask = table["dave_name"].isin(values)
            table.loc[mask, column] = table.loc[mask, "dave_name"].map(values)
        return table.reset_index(drop=True)

    grid_data.lv_data.lv_lines = lv_lines
    grid_data.lv_data.lv_nodes = apply_updates(lv_nodes)
    for name in ("lv_knots", "lv_grid_connections"):
        setattr(grid_data.lv_data, name, apply_updates(getattr(grid_data.lv_data, name, None)))

    switches = switches[~switches["dave_name"].isin(drop_switches)]
    if new_switches:
        node_geom = dict(
            zip(
                grid_data.lv_data.lv_nodes["dave_name"],
                grid_data.lv_data.lv_nodes.geometry,
                strict=False,
            )
        )
        for sw in new_switches:
            sw["geometry"] = node_geom.get(sw.pop("_node"))
        switches = concat([switches, GeoDataFrame(new_switches, crs=crs_main)], ignore_index=True)
    grid_data.lv_data.lv_switches = switches.reset_index(drop=True)

    n_ring_cables = sum(ring_size.values())
    print(
        f"[rings] {len(ring_size)} ring(s) closed at the busbar ({n_ring_cables} of {len(sc)} "
        f"outgoing cables), {len(internal)} loop(s) closed within a cable's area, "
        f"{n_open_rings} open ring(s); {n_snapped} of {len(crossings) - len(merged_cds)} "
        f"open points moved into a junction distributor"
    )
    return {"rings": len(ring_size), "internal": len(internal), "snapped": n_snapped}


def _select_interfeeder_crossings(grid_data, cross_lines, cross_3035, node_feeder):
    """Choose which inter-feeder crossings get a cable distributor.

    The boundary between two feeders is a cut through the cable graph, so it severs every
    cable that crosses it. Placing a distributor on each severed cable puts several
    cabinets within a few tens of metres, which is not how a DSO separates two feeders.

    Crossings are therefore grouped by feeder pair and, within a pair, clustered by
    proximity (DBSCAN over midpoints, eps = ``lv_interfeeder_cd_min_separation_m``). Each
    cluster keeps one crossing and the rest are reported as redundant. Clustering rather
    than one-per-pair preserves the legitimate case of two feeders that meet again far
    away, which is a genuine second tie point.

    The crossing kept is the one furthest from the nearest MV/LV substation. German LV
    networks are operated as open rings with the *Trennstelle* at the feeder extremity,
    where the two feeders are electrically weakest and a tie is most useful for
    restoration.

    Returns ``(keep_idx, redundant_idx)`` as lists of ``cross_lines`` index labels.
    """
    if cross_lines.empty:
        return [], []

    eps = dave_settings["lv_interfeeder_cd_min_separation_m"]

    # Midpoint of every crossing, in metres.
    mids = {}
    for idx in cross_lines.index:
        geom = cross_3035.at[idx, "geometry"]
        if geom is None or geom.is_empty or geom.length < 1e-6:
            continue
        mids[idx] = geom.interpolate(geom.length / 2)
    if not mids:
        return [], []

    # Distance from each midpoint to the nearest substation — larger means closer to the
    # feeder extremity, which is where the tie point belongs.
    subs = grid_data.components_power.substations.mv_lv
    if subs is not None and not subs.empty:
        from scipy.spatial import cKDTree

        subs_3035 = subs.to_crs(dave_settings["crs_meter"])
        tree = cKDTree(np.array([[g.x, g.y] for g in subs_3035.geometry]))
        idx_list = list(mids)
        dists, _ = tree.query(np.array([[mids[i].x, mids[i].y] for i in idx_list]), k=1)
        dist_to_sub = dict(zip(idx_list, dists, strict=False))
    else:
        dist_to_sub = dict.fromkeys(mids, 0.0)

    # Group by unordered feeder pair.
    by_pair = {}
    for idx in mids:
        row = cross_lines.loc[idx]
        f1 = node_feeder.get(row["from_bus"])
        f2 = node_feeder.get(row["to_bus"])
        by_pair.setdefault(tuple(sorted((str(f1), str(f2)))), []).append(idx)

    keep_idx, redundant_idx = [], []
    for _pair, idxs in by_pair.items():
        if len(idxs) == 1:
            keep_idx.append(idxs[0])
            continue

        coords = np.array([[mids[i].x, mids[i].y] for i in idxs])
        labels = _cluster_dbscan_points(coords, eps)
        for label in np.unique(labels):
            group = [idxs[k] for k in range(len(idxs)) if labels[k] == label]
            best = max(group, key=lambda i: dist_to_sub.get(i, 0.0))
            keep_idx.append(best)
            redundant_idx.extend(i for i in group if i != best)

    return keep_idx, redundant_idx


def _cluster_dbscan_points(coords, eps):
    """DBSCAN labels with min_samples=1, so every point joins a cluster (none are noise)."""
    from sklearn.cluster import DBSCAN

    return DBSCAN(eps=eps, min_samples=1).fit_predict(coords)


def add_interfeeder_cable_distributors(grid_data):
    """
    Process lines tagged by assign_feeder_segments with intersegment/interfeeder booleans:

    - interfeeder=True (any intersegment value) → place a CD at the geometric midpoint of the line,
                                                   offset 4 m perpendicular to the local cable direction,
                                                   split the line into two halves each connecting to the CD,
                                                   and add a normally-open (NO) switch at the CD on the B-side.
                                                   Applies to both intra-segment and inter-segment inter-feeder lines.
    """
    from shapely.ops import substring as _substring

    lv_lines = grid_data.lv_data.lv_lines.copy()
    lv_nodes = grid_data.lv_data.lv_nodes.copy()

    if "interfeeder" not in lv_lines.columns:
        print("[interfeeder_cd] interfeeder column missing — skipping")
        return

    if "intersegment" not in lv_lines.columns:
        lv_lines["intersegment"] = False
    lv_lines["intersegment"] = lv_lines["intersegment"].fillna(False)
    lv_lines["interfeeder"] = lv_lines["interfeeder"].fillna(False)

    crs_main = dave_settings["crs_main"]
    crs_meter = dave_settings["crs_meter"]

    node_feeder = (
        lv_nodes.set_index("dave_name")["feeder_id"].to_dict()
        if "feeder_id" in lv_nodes.columns
        else {}
    )
    node_segment = (
        lv_nodes.set_index("dave_name")["segment_id"].to_dict()
        if "segment_id" in lv_nodes.columns
        else {}
    )

    # All inter-feeder lines (intra- or inter-segment) → midpoint CD + split
    cross_mask = lv_lines["interfeeder"].fillna(False)
    cross_lines = lv_lines[cross_mask].copy()
    if not cross_lines.empty and cross_lines.crs is None:
        cross_lines = cross_lines.set_crs(crs_main)
    cross_3035 = cross_lines.to_crs(crs_meter) if not cross_lines.empty else cross_lines

    keep_idx, redundant_idx = _select_interfeeder_crossings(
        grid_data, cross_lines, cross_3035, node_feeder
    )
    # Redundant crossings are removed outright. This cannot disconnect anything: a line
    # is tagged inter-feeder only when its endpoints belong to different feeders, and the
    # feeder assignment is nearest-tap by Dijkstra, so neither endpoint's shortest path to
    # its own tap can run through the crossing (if it did, the tap on the far side would
    # be nearer and the endpoints would share a feeder). Both endpoints therefore stay
    # connected through their own feeder. The assignment is computed on this same graph —
    # add_interfeeder_cable_distributors runs directly after assign_feeder_segments and
    # before prune_feeder_loops — so the property still holds here.
    n_deleted = len(redundant_idx)

    new_nodes = []
    new_lines = []
    new_switches = []
    drop_names = set()
    n_cd = 0

    for row_idx in keep_idx:
        row = cross_lines.loc[row_idx]
        geom_3035 = cross_3035.at[row_idx, "geometry"]
        if geom_3035 is None or geom_3035.is_empty:
            continue
        total_len = geom_3035.length
        if total_len < 1e-6:
            continue

        mid_3035 = geom_3035.interpolate(total_len / 2)

        # Local cable tangent at midpoint → 4 m perpendicular offset for the CD node
        eps = min(0.5, total_len * 0.01)
        p_before = geom_3035.interpolate(total_len / 2 - eps)
        p_after = geom_3035.interpolate(total_len / 2 + eps)
        tangent = np.array([p_after.x - p_before.x, p_after.y - p_before.y])
        t_norm = np.linalg.norm(tangent)
        perp = (
            np.array([-tangent[1], tangent[0]]) / t_norm if t_norm > 1e-9 else np.array([0.0, 1.0])
        )
        cd_pos_3035 = Point(mid_3035.x + perp[0] * 4.0, mid_3035.y + perp[1] * 4.0)
        cd_pt_main = (
            GeoDataFrame({"geometry": [cd_pos_3035]}, crs=crs_meter)
            .to_crs(crs_main)
            .geometry.iloc[0]
        )

        # Split at midpoint; redirect both half-endpoints to the shifted CD position
        coords_A = list(_substring(geom_3035, 0, total_len / 2).coords)
        coords_A[-1] = (cd_pos_3035.x, cd_pos_3035.y)
        first_half_3035 = LineString(coords_A)

        coords_B = list(_substring(geom_3035, total_len / 2, total_len).coords)
        coords_B[0] = (cd_pos_3035.x, cd_pos_3035.y)
        second_half_3035 = LineString(coords_B)

        halves_gdf = GeoDataFrame(
            {"geometry": [first_half_3035, second_half_3035]}, crs=crs_meter
        ).to_crs(crs_main)
        first_main = halves_gdf.geometry.iloc[0]
        second_main = halves_gdf.geometry.iloc[1]

        cd_name = f"cd_if_{n_cd}"
        line_b_name = f"{row['dave_name']}_B"
        n_cd += 1

        fb_seg = node_segment.get(row["from_bus"])
        tb_seg = node_segment.get(row["to_bus"])
        fb_fid = node_feeder.get(row["from_bus"])
        tb_fid = node_feeder.get(row["to_bus"])

        new_nodes.append(
            {
                "dave_name": cd_name,
                "geometry": cd_pt_main,
                "node_type": "cable_distributor",
                "cable_dist_type": "interfeeder",
                "voltage_level": 7,
                "voltage_kv": 0.4,
                "source": "topr internal",
                "feeder_id": None,
                "segment_id": None,
                "intersegment": False,
                "interfeeder": False,
            }
        )

        base = {c: row[c] for c in lv_lines.columns if c in row.index}
        for suffix, fb, tb, geom, length, seg, fid in [
            (
                "A",
                row["from_bus"],
                cd_name,
                first_main,
                first_half_3035.length / 1000,
                fb_seg,
                fb_fid,
            ),
            (
                "B",
                cd_name,
                row["to_bus"],
                second_main,
                second_half_3035.length / 1000,
                tb_seg,
                tb_fid,
            ),
        ]:
            new_lines.append(
                {
                    **base,
                    "dave_name": f"{row['dave_name']}_{suffix}",
                    "from_bus": fb,
                    "to_bus": tb,
                    "geometry": geom,
                    "length_km": length,
                    "line_type": "line_connections",
                    "segment_id": seg,
                    "feeder_id": fid,
                    "intersegment": False,
                    "interfeeder": False,
                }
            )

        # Normally-open switch at the CD on the B-side line (open-ring Trennstelle)
        new_switches.append(
            {
                "dave_name": f"sw_if_{n_cd - 1}",
                "bus": cd_name,
                "target_bus": row["to_bus"],
                "line": line_b_name,
                "closed": False,
                "switch_type": dave_settings["lv_switch_type"],
                "geometry": cd_pt_main,
            }
        )

        drop_names.add(row["dave_name"])

    # Redundant crossings are deleted rather than split: the pair is already separated at
    # the distributor kept for its cluster, and leaving them closed would tie the two
    # feeders together.
    deleted_km = 0.0
    for row_idx in redundant_idx:
        row = cross_lines.loc[row_idx]
        drop_names.add(row["dave_name"])
        deleted_km += float(row.get("length_km", 0.0) or 0.0)

    lv_lines = lv_lines[~lv_lines["dave_name"].isin(drop_names)]
    if new_lines:
        lv_lines = concat([lv_lines, GeoDataFrame(new_lines, crs=crs_main)], ignore_index=True)
    if new_nodes:
        new_nodes_gdf = GeoDataFrame(new_nodes, crs=crs_main)
        lv_nodes = concat([lv_nodes, new_nodes_gdf], ignore_index=True)
        lv_knots = getattr(grid_data.lv_data, "lv_knots", None)
        if lv_knots is not None:
            grid_data.lv_data.lv_knots = concat([lv_knots, new_nodes_gdf], ignore_index=True)
    if new_switches:
        sw_gdf = GeoDataFrame(new_switches, crs=crs_main)
        existing_sw = getattr(grid_data.lv_data, "lv_switches", None)
        if existing_sw is None or (hasattr(existing_sw, "empty") and existing_sw.empty):
            grid_data.lv_data.lv_switches = sw_gdf
        else:
            grid_data.lv_data.lv_switches = concat([existing_sw, sw_gdf], ignore_index=True)

    grid_data.lv_data.lv_lines = lv_lines
    grid_data.lv_data.lv_nodes = lv_nodes
    print(
        f"[interfeeder_cd] {n_cd} interfeeder CD(s) placed "
        f"(4 m perp. offset, NO switch on B-side)"
        + (
            f"; {n_deleted} redundant crossing(s) removed "
            f"({deleted_km:.2f} km) within "
            f"{dave_settings['lv_interfeeder_cd_min_separation_m']:.0f} m of a kept one"
            if n_deleted
            else ""
        )
    )


def _move_endpoint(geom, old_pt, new_pt):
    """Replace whichever end of geom lies at old_pt with new_pt, keeping the course between."""
    coords = list(geom.coords)
    if Point(coords[0]).distance(old_pt) <= Point(coords[-1]).distance(old_pt):
        coords[0] = (new_pt.x, new_pt.y)
    else:
        coords[-1] = (new_pt.x, new_pt.y)
    return LineString(coords)


def add_crossroads_cable_distributors(grid_data):
    """
    Place a cable distributor (CD) at branching junctions of the feeder road graph.

    Placement is decided by topology and connection counts, not by loading. A CD is
    created at a BFS junction when all of the following hold:

      - the feeder has at least ``2 * min_feeder_buildings`` building connections
      - the junction has >=2 BFS children, i.e. it is a genuine fork
      - the smallest child subtree holds at least ``min_feeder_buildings`` building
        connections; smaller spurs connect directly via Muffe instead
      - the junction is not a substation tap
      - no other feeder has already claimed the junction, in which case that CD is
        reused rather than duplicated

    No thermal check is applied here, so a lightly loaded feeder still receives CDs at
    its forks. Cable overload is handled afterwards by size_lv_cables(), which lays
    overloaded sections in parallel.

    CDs are offset by a fixed [0, offset_m] vector in EPSG:3035 (northward) —
    purely for visual separation from the road centerline; the side is irrelevant
    for grid modelling.
    """
    lv_nodes = grid_data.lv_data.lv_nodes.copy()
    lv_lines = grid_data.lv_data.lv_lines.copy()

    min_bld = dave_settings.get("min_feeder_buildings", 4)
    offset_m = dave_settings.get("lv_crossroads_cd_offset_m", 3.0)
    crs_meter = dave_settings.get("crs_meter", "EPSG:3035")
    crs_main = dave_settings.get("crs_main", "EPSG:4326")

    road_mask = lv_lines["line_type"] == "line_connections"
    if not road_mask.any():
        return

    # cables closing a ring are not part of any feeder tree (close_rings_and_place_open_points)
    closure = lv_lines.get("ring_closure", False)
    closure = closure.fillna(False).astype(bool) if hasattr(closure, "fillna") else False
    road_cables = lv_lines[road_mask & ~closure].copy()
    sc_lines = lv_lines[lv_lines["line_type"] == "substation_connection"]
    existing_cds = set(lv_nodes.loc[lv_nodes["node_type"] == "cable_distributor", "dave_name"])

    nodes_gdf = lv_nodes.copy()
    if nodes_gdf.crs is None:
        nodes_gdf = nodes_gdf.set_crs(crs_main)
    nodes_3035 = nodes_gdf.to_crs(crs_meter)
    node_pos = {
        row["dave_name"]: np.array([row.geometry.x, row.geometry.y])
        for _, row in nodes_3035.iterrows()
        if row.geometry is not None
    }

    orig_nodes_idx = lv_nodes.set_index("dave_name")
    perp = np.array([0.0, 1.0])  # fixed northward offset — side does not affect grid model

    new_cd_nodes = []
    new_switches = []
    cd_for_junction = {}  # junction_name → (cd_name, cd_geom_main)
    cd_bfs_parent = {}  # cd_name → BFS parent junction of the junction where CD was placed
    cd_pos_3035_map = {}  # cd_name → np.array position in EPSG:3035
    n_cd = 0
    n_reused = 0

    for fid in lv_nodes["feeder_id"].dropna().unique():
        bld_mask = (lv_nodes["feeder_id"] == fid) & (lv_nodes["node_type"] == "building_connection")
        n_bld = int(bld_mask.sum())
        if n_bld < 2 * min_bld:
            continue

        f_lc_orig = road_cables[road_cables["feeder_id"] == fid]
        if f_lc_orig.empty:
            continue

        tap_nodes_fid = set(sc_lines.loc[sc_lines["feeder_id"] == fid, "to_bus"].dropna())

        G_feeder = nx.Graph()
        for idx in f_lc_orig.index:
            fb = f_lc_orig.at[idx, "from_bus"]
            tb = f_lc_orig.at[idx, "to_bus"]
            if fb and tb:
                G_feeder.add_edge(fb, tb)

        tap_in_graph = [n for n in tap_nodes_fid if n in G_feeder]
        if not tap_in_graph:
            continue
        tap_root = tap_in_graph[0]

        bfs_edges = list(nx.bfs_edges(G_feeder, tap_root))
        if not bfs_edges:
            continue

        bfs_parent: dict = {tap_root: None}
        bfs_children: dict = {tap_root: []}
        for u, v in bfs_edges:
            bfs_parent[v] = u
            bfs_children.setdefault(u, []).append(v)
            bfs_children.setdefault(v, [])

        # Count buildings reachable from each road junction (subtree building count).
        # Direct connections come from service lines; then accumulate up the BFS tree.
        # A CD is only warranted where the smaller branch has >= min_bld buildings —
        # side streets with fewer buildings connect via Muffe (Kerber §5.1.2.3).
        f_svc_cd = lv_lines[
            (lv_lines["feeder_id"] == fid) & (lv_lines["line_type"] == "line_buildings")
        ]
        direct_bld: dict[str, int] = {}
        for _, srow in f_svc_cd.iterrows():
            junc = srow.get("to_bus")
            if junc:
                direct_bld[junc] = direct_bld.get(junc, 0) + 1

        subtree_bld: dict[str, int] = dict(direct_bld)
        for u, v in reversed(bfs_edges):
            subtree_bld[u] = subtree_bld.get(u, 0) + subtree_bld.get(v, 0)

        for n, children in bfs_children.items():
            if n in tap_nodes_fid or len(children) < 2 or n not in node_pos:
                continue
            # Skip if the smallest child subtree lacks enough buildings — those
            # consumers connect directly via Muffe, not through a CD.
            if min(subtree_bld.get(c, 0) for c in children) < min_bld:
                continue
            if n in cd_for_junction:
                continue  # junction already claimed by another feeder — reuse that CD
            if n in existing_cds:
                # a junction that already holds an open point is that distributor
                cd_for_junction[n] = (n, orig_nodes_idx.at[n, "geometry"])
                cd_bfs_parent[n] = bfs_parent.get(n)
                cd_pos_3035_map[n] = node_pos[n]
                n_reused += 1
                continue

            cd_name = f"cd_xrd_{n_cd}"
            n_cd += 1

            cd_pos_3035 = node_pos[n] + perp * offset_m
            cd_pt_gdf = GeoDataFrame({"geometry": [Point(cd_pos_3035)]}, crs=crs_meter).to_crs(
                crs_main
            )
            cd_pt_main = cd_pt_gdf.geometry.iloc[0]

            base = orig_nodes_idx.loc[n].to_dict() if n in orig_nodes_idx.index else {}
            new_cd_nodes.append(
                {
                    **base,
                    "dave_name": cd_name,
                    "geometry": cd_pt_main,
                    "node_type": "cable_distributor",
                    "cable_dist_type": "crossroads",
                    "voltage_level": base.get("voltage_level", 7),
                    "voltage_kv": base.get("voltage_kv", 0.4),
                    "source": "topr internal",
                    "feeder_id": fid,
                }
            )
            cd_for_junction[n] = (cd_name, cd_pt_main)
            cd_bfs_parent[cd_name] = bfs_parent.get(n)
            cd_pos_3035_map[cd_name] = cd_pos_3035

    # Remap cable endpoints: branching junction → CD node. Service lines are moved too:
    # left on the junction, which no longer carries any road cable, their buildings would be
    # cut off. Only the endpoint at the junction moves, so a road cable keeps its course
    # (and stays consistent with its length_km); OSM geometries are not guaranteed to run
    # from_bus→to_bus, so the end to move is found by proximity, not attribute order.
    if cd_for_junction:
        junction_geom = orig_nodes_idx["geometry"].to_dict()
        remap_mask = lv_lines["line_type"].isin({"line_connections", "line_buildings"})
        for idx in lv_lines.index[remap_mask]:
            geom = lv_lines.at[idx, "geometry"]
            for end in ("from_bus", "to_bus"):
                jn = lv_lines.at[idx, end]
                if jn not in cd_for_junction:
                    continue
                cdn, cdp = cd_for_junction[jn]
                lv_lines.at[idx, end] = cdn
                if geom is not None and junction_geom.get(jn) is not None:
                    geom = _move_endpoint(geom, junction_geom[jn], cdp)
            lv_lines.at[idx, "geometry"] = geom
        # the switches at those junctions move with their cables: left on the junction, a
        # switch no longer sits at an end of its cable, and the line resync drops it, which
        # closes an open point
        lv_sw = getattr(grid_data.lv_data, "lv_switches", None)
        if lv_sw is not None and not lv_sw.empty:
            to_cd = {jn: cdn for jn, (cdn, _) in cd_for_junction.items()}
            for col in ("bus", "target_bus"):
                if col in lv_sw.columns:
                    lv_sw[col] = lv_sw[col].map(lambda n, to_cd=to_cd: to_cd.get(n, n))

        # a junction whose every line now ends at its CD is no longer part of the grid
        still_used = set(lv_lines["from_bus"]) | set(lv_lines["to_bus"])
        orphaned = set(cd_for_junction) - still_used
        if orphaned:
            lv_nodes = lv_nodes[~lv_nodes["dave_name"].isin(orphaned)].reset_index(drop=True)
            lv_knots = getattr(grid_data.lv_data, "lv_knots", None)
            if lv_knots is not None and "dave_name" in lv_knots.columns:
                grid_data.lv_data.lv_knots = lv_knots[
                    ~lv_knots["dave_name"].isin(orphaned)
                ].reset_index(drop=True)

    if new_cd_nodes:
        new_cd_gdf = GeoDataFrame(new_cd_nodes, crs=crs_main)
        lv_nodes = concat([lv_nodes, new_cd_gdf], ignore_index=True)
        lv_knots = getattr(grid_data.lv_data, "lv_knots", None)
        if lv_knots is not None:
            grid_data.lv_data.lv_knots = concat([lv_knots, new_cd_gdf], ignore_index=True)

    # NC switches on each outgoing cable at each crossroads CD.
    # CD positions are added to node_pos so switch geometry can reference them.
    for cdn, pos_arr in cd_pos_3035_map.items():
        node_pos[cdn] = pos_arr

    sw_idx = 0
    old_sw = getattr(grid_data.lv_data, "lv_switches", None)
    switched = (
        set(zip(old_sw["bus"], old_sw["line"], strict=False))
        if old_sw is not None and not old_sw.empty
        else set()
    )
    for cdn, parent_junc in cd_bfs_parent.items():
        # Resolve parent junction to its CD name if it was also converted
        parent_endpoint = (
            cd_for_junction.get(parent_junc, (parent_junc, None))[0] if parent_junc else None
        )
        cd_pos = node_pos.get(cdn)
        if cd_pos is None:
            continue

        for idx in lv_lines.index[road_mask]:
            fb = lv_lines.at[idx, "from_bus"]
            tb = lv_lines.at[idx, "to_bus"]
            if fb == cdn:
                other = tb
            elif tb == cdn:
                other = fb
            else:
                continue

            # Incoming cable (toward substation / BFS parent): no switch
            if other == parent_endpoint:
                continue
            # already switched there, e.g. an open point
            if (cdn, lv_lines.at[idx, "dave_name"]) in switched:
                continue

            # Outgoing cable: NC switch 1.5 m along cable direction from the CD
            other_pos = node_pos.get(other)
            if other_pos is None:
                continue
            direction = other_pos - cd_pos
            d_norm = np.linalg.norm(direction)
            if d_norm < 1e-6:
                continue
            sw_pos_arr = cd_pos + direction / d_norm * 1.5
            sw_pt_main = (
                GeoDataFrame({"geometry": [Point(sw_pos_arr)]}, crs=crs_meter)
                .to_crs(crs_main)
                .geometry.iloc[0]
            )

            new_switches.append(
                {
                    "dave_name": f"sw_xrd_{sw_idx}",
                    "bus": cdn,
                    "target_bus": other,
                    "line": lv_lines.at[idx, "dave_name"],
                    "closed": True,
                    "switch_type": dave_settings["lv_switch_type"],
                    "geometry": sw_pt_main,
                }
            )
            sw_idx += 1

    if new_switches:
        sw_gdf = GeoDataFrame(new_switches, crs=crs_main)
        existing_sw = getattr(grid_data.lv_data, "lv_switches", None)
        if existing_sw is None or (hasattr(existing_sw, "empty") and existing_sw.empty):
            grid_data.lv_data.lv_switches = sw_gdf
        else:
            grid_data.lv_data.lv_switches = concat([existing_sw, sw_gdf], ignore_index=True)

    grid_data.lv_data.lv_lines = lv_lines
    grid_data.lv_data.lv_nodes = lv_nodes
    print(
        f"[crossroads_cd] {n_cd} crossroads CD(s) placed"
        + (f", {n_reused} open-point distributor(s) reused" if n_reused else "")
        + f", {sw_idx} NC switch(es) on outgoing cables"
    )


def _trench_rank(row):
    """Which cables keep their course when several share a trench: street cables first."""

    def flag(value):
        return isinstance(value, bool | np.bool_) and bool(value)

    added = flag(row.get("ring_closure"))
    if row.get("line_type") == "line_connections":
        return 1 if added else 0
    if row.get("line_type") == "substation_connection":
        return 3 if added or isinstance(row.get("feeder_cable"), str) else 1
    return 2


def _offset_line(coords, d):
    """Shift a polyline sideways by d (left of its direction if positive), keeping its
    vertices: unlike a buffer-based offset this never splits on repeated or reversing
    vertices."""
    pts = np.asarray(coords, dtype=float)[:, :2]
    keep = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-6]
    pts = pts[keep]
    if len(pts) < 2:
        return None
    # centimetre zigzags from snapping would fold the shifted line back onto its neighbour
    pts = np.asarray(LineString(pts).simplify(0.05).coords)
    seg = np.diff(pts, axis=0)
    normals = np.c_[-seg[:, 1], seg[:, 0]] / np.linalg.norm(seg, axis=1)[:, None]
    out = [pts[0] + d * normals[0]]
    for k in range(1, len(pts) - 1):
        n_in, n_out = normals[k - 1], normals[k]
        bisector = n_in + n_out
        size = np.linalg.norm(bisector)
        if size > 1e-6 and float(bisector @ n_out) / size >= 0.5:
            out.append(pts[k] + d * bisector / size / (float(bisector @ n_out) / size))
        else:  # a sharp turn: bevel, so that both legs stay a full d from the original
            out.extend([pts[k] + d * n_in, pts[k] + d * n_out])
    out.append(pts[-1] + d * normals[-1])
    return LineString(out)


def separate_shared_trenches(grid_data):
    """Draw cables that share a trench side by side instead of on top of each other.

    Several cables can follow the same street: a cable from the busbar to a fork or a large
    customer runs over the street cables of the feeder it was split from, and a service line
    to a rear building runs over the one to the building in front. With identical geometry
    they cannot be selected apart. Like a DSO's GIS, each cable lying on one already drawn is
    shifted sideways by a multiple of ``lv_trench_cable_spacing_m``, alternating sides, with
    a short jog at each end so that it still starts and ends at its nodes. Street cables keep
    their course; cables added later move first. Only the drawing changes: ``length_km`` and
    the topology stay as they are.
    """
    n = draw_shared_trenches_apart(grid_data.lv_data.lv_lines, _trench_rank)
    print(f"[trenches] {n} cable(s) drawn beside a cable in the same trench")
    return n


def draw_shared_trenches_apart(lv_lines, rank, max_lanes=12):
    """The drawing step of separate_shared_trenches for any table of lines, in place: lines
    are placed in the order of rank(row), each one lying on a line already placed shifted to
    the first of max_lanes positions where it lies on none. Returns the number shifted."""
    if lv_lines.empty:
        return 0
    spacing = dave_settings["lv_trench_cable_spacing_m"]
    # closer than half the spacing over a few metres counts as drawn on top of each other;
    # for LV up to six positions on either side, enough for every cable of a station in
    # one street
    tol, min_overlap = spacing / 2, 2.0
    crs_meter = dave_settings["crs_meter"]

    valid = lv_lines.geometry.notna() & ~lv_lines.geometry.is_empty
    valid &= lv_lines.geometry.geom_type == "LineString"
    metric = lv_lines.geometry[valid].to_crs(crs_meter)
    geoms = dict(zip(metric.index, metric.values, strict=False))
    tree_index = list(geoms)
    tree = STRtree([geoms[i] for i in tree_index])
    rows = lv_lines.loc[tree_index].drop(columns="geometry").to_dict("index")
    ranks = {i: rank(rows[i]) for i in tree_index}
    order = sorted(tree_index, key=lambda i: ranks[i])

    placed = {}  # index -> geometry as drawn, in metres

    def overlap(geom, reach):
        total = 0.0
        for k in tree.query(geom.buffer(reach)):
            j = tree_index[k]
            if j in placed:
                shared = geom.intersection(placed[j].buffer(tol, cap_style="flat"))
                # stretches along each other; the short bits where two cables cross don't count
                total += sum(p.length for p in getattr(shared, "geoms", [shared]) if p.length >= 1)
        return total

    reach = tol + spacing * (max_lanes // 2 + 1)
    shifted = {}
    for i in order:
        geom = geoms[i]
        if geom.length < min_overlap or overlap(geom, reach) < min_overlap:
            placed[i] = geom
            continue
        best = None
        for lane in range(1, max_lanes + 1):
            d = spacing * ((lane + 1) // 2) * (1 if lane % 2 else -1)
            moved = _offset_line(geom.coords, d)
            if moved is None:
                continue
            moved = LineString([geom.coords[0], *moved.coords, geom.coords[-1]])
            score = overlap(moved, reach)
            if best is None or score < best[0]:
                best = (score, moved)
            if score < min_overlap:
                break
        placed[i] = geom if best is None else best[1]
        if best is not None:
            shifted[i] = best[1]

    if shifted:
        drawn = GeoSeries(list(shifted.values()), index=list(shifted), crs=crs_meter)
        drawn = drawn.to_crs(lv_lines.crs)
        for i, geom in drawn.items():
            # the ends stay exactly on their nodes, untouched by the projection round trip
            orig = lv_lines.geometry[i].coords
            lv_lines.at[i, "geometry"] = LineString([orig[0], *geom.coords[1:-1], orig[-1]])
    return len(shifted)


def _leave_circle(geom, centre, radius, end):
    """Where a cable's course, followed from one end, first gets radius from centre: the
    distance along the course and the point. A course that never does is cut in half (or at
    its far end when that lies inside the circle)."""
    pts = np.asarray(geom.coords)[:, :2]
    if end != 0:
        pts = pts[::-1]
    total = 0.0
    for u, v in pairwise(pts):
        seg = v - u
        size = float(np.hypot(*seg))
        if size > 0 and np.hypot(*(v - centre)) >= radius:
            # solve |u + t seg - centre| = radius for the first t in [0, 1]
            w = u - centre
            a, b, c = seg @ seg, 2 * (w @ seg), w @ w - radius**2
            t = (-b + np.sqrt(max(b * b - 4 * a * c, 0.0))) / (2 * a)
            t = min(max(t, 0.0), 1.0)
            return total + t * size, u + t * seg
        total += size
    if np.hypot(*(pts[-1] - centre)) < radius:
        return geom.length, pts[-1]
    half = geom.length / 2
    q = geom.interpolate(half if end == 0 else geom.length - half)
    return half, np.asarray(q.coords[0])


def add_busbar_terminals(grid_data):
    """Draw a busbar at every station and cable distributor, with each cable on a terminal.

    Up to here every cable at a station or distributor ends on the same point. As in a DSO's
    GIS, each now gets a short busbar line through that point with the cables ending on it
    side by side, ``lv_trench_cable_spacing_m`` apart. The busbar runs across the direction
    in which the cables leave, and the terminals are in the order of their departure: each
    cable runs straight from its terminal to where its course first gets 5 m from the node,
    so the cables fan out without crossing. A cable drawn beside another in the same
    trench ends on the terminal on its side. The busbars are kept in ``lv_data.lv_busbars`` (``bus`` is
    the node they belong to), and a switch at a distributor moves onto its cable's terminal.
    Only the drawing changes: ``from_bus``/``to_bus``, ``length_km`` and the node points stay
    as they are. Must run after separate_shared_trenches.
    """
    lv_lines = grid_data.lv_data.lv_lines
    lv_nodes = grid_data.lv_data.lv_nodes
    if lv_lines.empty:
        return 0
    spacing = dave_settings["lv_trench_cable_spacing_m"]
    crs_meter = dave_settings["crs_meter"]
    # a cable runs straight from its terminal to where its course first gets this far from the
    # node: past the busbar's end, and past the stub that leads from a crossroads distributor
    # beside a junction to the junction itself
    lead_in = 5.0

    # repeated vertices left by snapping and the trench jogs give zero-length first segments
    lv_lines["geometry"] = lv_lines.geometry.remove_repeated_points()

    sc = lv_lines[lv_lines["line_type"] == "substation_connection"]
    stations = grid_data.components_power.substations.mv_lv
    kind = dict.fromkeys(sc["from_bus"], "mvlv_substation")
    has_type = "node_type" in lv_nodes.columns
    if has_type:
        for name, node_type in lv_nodes[["dave_name", "node_type"]].values:
            if node_type in ("lv_station", "cable_distributor"):
                kind.setdefault(name, node_type)
    point = dict(zip(lv_nodes["dave_name"], lv_nodes.geometry, strict=False))
    if not stations.empty:
        point.update(zip(stations["dave_name"], stations.geometry, strict=False))
    kind = {n: k for n, k in kind.items() if point.get(n) is not None}
    if not kind:
        return 0
    dist_type = (
        dict(zip(lv_nodes["dave_name"], lv_nodes["cable_dist_type"], strict=False))
        if "cable_dist_type" in lv_nodes.columns
        else {}
    )

    names = list(kind)
    at = GeoSeries([point[n] for n in names], crs=lv_lines.crs).to_crs(crs_meter)
    at = dict(zip(names, at.values, strict=True))
    metric = lv_lines.geometry.to_crs(crs_meter)
    attached = {}  # busbar node -> [(line index, which end)] drawn to the node point
    for i, (fb, tb) in enumerate(lv_lines[["from_bus", "to_bus"]].values):
        geom = metric.iloc[i]
        if geom is None or geom.is_empty or geom.length <= 0:
            continue
        for end, node in ((0, fb), (-1, tb)):
            p = at[node].coords[0] if node in kind else None
            if p is not None and np.hypot(*np.subtract(geom.coords[end], p)) <= spacing:
                attached.setdefault(node, []).append((i, end))

    ends = {}  # busbar node -> [(line index, which end, departure direction)]
    cut = {}  # (line index, which end) -> length of course replaced by the straight run
    for node, cables in attached.items():
        p = np.asarray(at[node].coords[0])
        radius = max(lead_in, max(len(cables) - 1, 1) / 2 * spacing + 1.0)
        for i, end in cables:
            along, q = _leave_circle(metric.iloc[i], p, radius, end)
            d = q - p
            if np.hypot(*d) > 1e-9:
                ends.setdefault(node, []).append((i, end, d / np.hypot(*d)))
                cut[(i, end)] = along

    terminals = {}  # (line index, end) -> terminal point in metres
    busbars = []
    for node in names:
        cables = ends.get(node, [])
        p = np.asarray(at[node].coords[0])
        dirs = np.array([c[2] for c in cables]) if cables else np.zeros((0, 2))
        resultant = dirs.sum(axis=0) if len(dirs) else np.zeros(2)
        if len(dirs) and np.hypot(*resultant) >= 0.25 * len(dirs):
            main = resultant / np.hypot(*resultant)
        elif len(dirs):  # cables leave to all sides: lay the busbar across their main axis
            theta = np.arctan2(dirs[:, 1], dirs[:, 0])
            axis = 0.5 * np.arctan2(np.sin(2 * theta).sum(), np.cos(2 * theta).sum())
            main = np.array([np.cos(axis), np.sin(axis)])
        else:
            main = np.array([1.0, 0.0])
        left = np.array([-main[1], main[0]])
        # terminals in the order in which the cables' straight runs reach along the busbar, so
        # that runs on the same side of it never cross, whether they leave ahead or behind
        side = [float(d @ left) for _, _, d in cables]
        order = sorted(range(len(cables)), key=lambda k: (side[k], cables[k][0]))
        n = len(cables)
        for slot, k in enumerate(order):
            i, end, _ = cables[k]
            terminals[(i, end)] = p + left * (slot - (n - 1) / 2) * spacing
        half = max((n - 1) / 2, 0.5) * spacing
        busbars.append(
            {
                "dave_name": f"{node}_busbar",
                "bus": node,
                "node_type": kind[node],
                "cable_dist_type": dist_type.get(node),
                "n_cables": n,
                "geometry": LineString([p - left * half, p + left * half]),
            }
        )

    redrawn = sorted({i for i, _ in terminals})
    shapes = []
    for i in redrawn:
        geom = metric.iloc[i]
        a, b = cut.get((i, 0), 0.0), cut.get((i, -1), 0.0)
        core = list(substring(geom, a, geom.length - b).coords) if a + b < geom.length else []
        coords = [
            terminals.get((i, 0), geom.coords[0]),
            *core,
            terminals.get((i, -1), geom.coords[-1]),
        ]
        shapes.append(LineString(coords).simplify(0))
    drawn = GeoSeries(shapes, index=redrawn, crs=crs_meter).to_crs(lv_lines.crs)
    terminal_at = {}
    for i in redrawn:
        coords = list(drawn[i].coords)
        orig = lv_lines.geometry.iloc[i].coords
        # an end not on a busbar stays exactly on its node, untouched by the round trip
        for end in (0, -1):
            if (i, end) in terminals:
                terminal_at[(i, end)] = Point(coords[end])
            else:
                coords[end] = orig[end]
        lv_lines.iat[i, lv_lines.columns.get_loc("geometry")] = LineString(coords)
    drawn = terminal_at

    switches = getattr(grid_data.lv_data, "lv_switches", None)
    if switches is not None and not switches.empty and "line" in switches.columns:
        position = {name: i for i, name in enumerate(lv_lines["dave_name"])}
        ends_of = dict(
            zip(lv_lines["dave_name"], lv_lines[["from_bus", "to_bus"]].values, strict=False)
        )
        geoms = list(switches.geometry)
        for k, (bus, line) in enumerate(switches[["bus", "line"]].values):
            if line not in position:
                continue
            fb, tb = ends_of[line]
            end = 0 if bus == fb else -1 if bus == tb else None
            if end is not None and (position[line], end) in drawn:
                geoms[k] = drawn[(position[line], end)]
        switches = switches.copy()
        switches["geometry"] = geoms
        grid_data.lv_data.lv_switches = switches.set_geometry("geometry", crs=lv_lines.crs)

    grid_data.lv_data.lv_busbars = GeoDataFrame(busbars, crs=crs_meter).to_crs(lv_lines.crs)
    print(f"[busbars] {len(busbars)} busbar(s) drawn with {len(terminals)} cable terminal(s)")
    return len(busbars)
