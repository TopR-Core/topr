# Copyright (c) 2022-2024 by Fraunhofer Institute for Energy Economics and Energy System Technology (IEE)
# Kassel and individual contributors (see AUTHORS file for details).
# All rights reserved.
# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.


import functools
import operator
import warnings
from collections import Counter
from collections import deque

from dask_geopandas import from_geopandas
from geopandas import GeoDataFrame
from geopandas import GeoSeries
from pandas import Series
from pandas import concat
from shapely import STRtree
from shapely import union_all
from shapely.geometry import LineString
from shapely.geometry import Point
from shapely.geometry import Polygon
from shapely.ops import nearest_points

from topr_core.analysis.aggregation import estimate_building_peaks
from topr_core.components.substations import create_mv_customer_stations
from topr_core.geography.geo_utils import nearest_road_points
from topr_core.geography.geo_utils import search_line_connections
from topr_core.geography.geo_utils import snap_to_lines
from topr_core.geography.geo_utils import snap_to_points
from topr_core.model_utils import remove_lv_dangling_stubs
from topr_core.progressbar import create_tqdm
from topr_core.settings import dave_settings
from topr_core.topology.lv_meshing import add_branching_distributors
from topr_core.topology.lv_meshing import add_tie_cables
from topr_core.topology.lv_meshing import mark_inline_switches
from topr_core.topology.lv_meshing import mesh_neighbouring_stations
from topr_core.topology.lv_meshing import place_tie_open_points_in_cabinets
from topr_core.topology.lv_subgrid_clustering import _restore_nodes_lines
from topr_core.topology.lv_subgrid_clustering import add_busbar_terminals
from topr_core.topology.lv_subgrid_clustering import add_crossroads_cable_distributors
from topr_core.topology.lv_subgrid_clustering import add_interfeeder_cable_distributors
from topr_core.topology.lv_subgrid_clustering import add_relief_stations
from topr_core.topology.lv_subgrid_clustering import assign_feeder_segments
from topr_core.topology.lv_subgrid_clustering import close_rings_and_place_open_points
from topr_core.topology.lv_subgrid_clustering import cluster_lv_subgrids
from topr_core.topology.lv_subgrid_clustering import create_feeder_branches
from topr_core.topology.lv_subgrid_clustering import prune_feeder_loops
from topr_core.topology.lv_subgrid_clustering import reroute_service_lines_to_nearest_knot
from topr_core.topology.lv_subgrid_clustering import separate_shared_trenches
from topr_core.topology.lv_subgrid_clustering import shift_substations_toward_junctions
from topr_core.topology.lv_subgrid_clustering import split_station_feeders
from topr_core.topology.lv_subgrid_clustering import validate_lv_subgrids
from topr_core.topology.lv_voltage import size_lv_cables
from topr_core.topology.lv_voltage import size_service_lines
from topr_core.topology.lv_voltage import voltage_relief_stations


def _node_roads(road_geoms, junction_geoms, tolerance=1e-8):
    """
    Return a GeoSeries of road segments noded at all intersections and at all
    road-junction positions that lie on a segment's interior.

    Step 1 — union_all: splits segments wherever two ways geometrically cross.
    Step 2 — junction-on-interior: for each segment, finds road junction points
              whose distance to the segment is < tolerance and whose normalised
              projection is strictly between 0 and 1 (i.e. not an endpoint).
              Those points are inserted into the segment's coordinate sequence
              and used as split boundaries.
    """
    # Step 1: crossing noding
    noded = union_all(road_geoms)
    if noded.geom_type == "MultiLineString":
        segments = list(noded.geoms)
    elif noded.geom_type == "LineString":
        segments = [noded]
    else:
        segments = [g for g in noded.geoms if g.geom_type == "LineString"]

    # Step 2: junction-on-interior splitting
    junction_list = list(junction_geoms.geometry)
    if not junction_list:
        return GeoSeries(segments, crs=road_geoms.crs)

    tree = STRtree(junction_list)
    result = []

    for seg in segments:
        candidate_idxs = tree.query(seg.buffer(tolerance))
        interior = []
        for idx in candidate_idxs:
            pt = junction_list[idx]
            if seg.distance(pt) < tolerance:
                proj = seg.project(pt, normalized=True)
                if tolerance < proj < 1.0 - tolerance:
                    interior.append((proj, pt))

        if not interior:
            result.append(seg)
            continue

        interior.sort(key=lambda x: x[0])
        coords = list(seg.coords)

        # Insert each interior junction into the coordinate sequence
        for _, pt in interior:
            pc = (pt.x, pt.y)
            if pc in coords:
                continue
            best = min(
                range(len(coords) - 1),
                key=lambda k: LineString([coords[k], coords[k + 1]]).distance(pt),
            )
            coords.insert(best + 1, pc)

        # Split the (now-augmented) coordinate list at the inserted points
        split_set = {(pt.x, pt.y) for _, pt in interior}
        cur = [coords[0]]
        for c in coords[1:]:
            cur.append(c)
            if c in split_set and len(cur) >= 2:
                result.append(LineString(cur))
                cur = [c]
        if len(cur) >= 2:
            result.append(LineString(cur))

    return GeoSeries(result, crs=road_geoms.crs)


def _inset_into_footprint(wall_point, building_geom, inset_m):
    """
    Move a point on a building outline a short distance into the footprint.

    Shrinking the footprint and snapping to it keeps the result inside for any shape. Moving
    straight towards an interior point does not: on an L-shaped or U-shaped building the
    straight line from an outer corner leaves the polygon again, and the ring centroid can
    sit outside the footprint entirely.

    INPUT:
        **wall_point** (Point) - point on the building outline \n
        **building_geom** (LineString) - the closed outline \n
        **inset_m** (float) - distance to move inwards, in the geometry's own unit

    OUTPUT:
        **point** (Point) - the inset point, or wall_point if the footprint is unusable
    """
    try:
        footprint = Polygon(building_geom.coords)
        if not footprint.is_valid:
            footprint = footprint.buffer(0)
        shrunk = footprint.buffer(-inset_m)
        if shrunk.is_empty:
            # building thinner than twice the inset — any interior point will do
            return footprint.representative_point()
        return nearest_points(wall_point, shrunk)[1]
    except (ValueError, AttributeError, TypeError):
        # degenerate ring (fewer than three distinct vertices) — leave the point on the wall
        return wall_point


def line_connections(grid_data, roads_filter=None):
    """
    This function creates the line connections between the service_node and the road junctions
    """
    if roads_filter is None:
        roads_filter = grid_data.roads.roads

    # define relevant nodes
    nearest_building_point = GeoSeries(
        grid_data.lv_data.lv_nodes[grid_data.lv_data.lv_nodes.node_type == "service_node"].geometry
    )

    all_nodes = concat([nearest_building_point, grid_data.roads.road_junctions]).drop_duplicates()

    # Node the road network: split ways at crossings and at all node positions
    # (both road_junctions AND service_nodes) that lie on a way's interior.
    # Without service_nodes here, a way spanning A→C would skip intermediate
    # service_node B (which was snapped to a different adjacent OSM way), creating
    # a shortcut A→C edge that bypasses B and inflates the branch count at A.
    all_split_points = GeoDataFrame(
        geometry=concat(
            [nearest_building_point, grid_data.roads.road_junctions.geometry],
            ignore_index=True,
        ).drop_duplicates(),
        crs=dave_settings["crs_main"],
    )
    roads_noded = _node_roads(roads_filter.geometry, all_split_points)

    # search line connections
    line_connect = GeoSeries(
        functools.reduce(
            operator.iadd,
            roads_noded.apply(lambda x: search_line_connections(x, all_nodes)).to_list(),
            [],
        ),
        crs=dave_settings["crs_main"],
    )

    # Drop degenerate segments: a service_node snapped to the same position as
    # a road_junction (within floating-point precision) creates near-zero-length
    # edges from every road sub-segment starting at that junction.
    # 1e-8 degrees ≈ 1 mm — well below the shortest meaningful cable segment.
    line_connect = GeoSeries(
        [g for g in line_connect if Point(g.coords[0]).distance(Point(g.coords[-1])) > 1e-8],
        crs=dave_settings["crs_main"],
    )

    # calculate line length
    line_connections_3035 = line_connect.to_crs(dave_settings["crs_meter"])
    lines_gdf = GeoDataFrame(
        {
            "geometry": line_connect,
            "line_type": "line_connections",
            "std_type": dave_settings["lv_line_std_type"],
            "length_km": line_connections_3035.length / 1000,
            "voltage_kv": 0.4,
            "voltage_level": 7,
            "source": "topr internal",
        },
        crs=dave_settings["crs_main"],
    )

    grid_data.lv_data.lv_lines = concat([grid_data.lv_data.lv_lines, lines_gdf], ignore_index=True)


def create_lv_topology(
    grid_data,
    threshold_fraction=None,
    radius_m=None,
    hc_min=None,
    hc_max=None,
):
    """
    This function creates a dictonary with all relevant geographical
    informations for the target area

    INPUT:
        **grid_data** (attrdict) - all Informations about the grid

    OUTPUT:
        Writes data in the DaVe dataset
    """
    # set progress bar for lv topology
    pbar = create_tqdm(desc="create low voltage topology")

    # --- create substations
    # MV/LV substations mapped in OSM; fill_substation_gaps adds synthetic ones where none are
    # mapped
    from topr_core.datapool.osm_transformer_fetch import fetch_osm_substations

    area_polygon = union_all(grid_data.area.to_crs(dave_settings["crs_main"]).geometry)
    mvlv_substations = fetch_osm_substations(area_polygon, dave_settings["crs_main"])
    grid_data.components_power.substations.mv_lv = mvlv_substations
    # update progress
    pbar.update(5)

    # --- create lv nodes

    # Get buildings centroids
    buildings_rel = concat(
        [grid_data.buildings.residential, grid_data.buildings.commercial],
        ignore_index=True,
    )
    if buildings_rel.empty or "geometry" not in buildings_rel:
        raise ValueError(
            "No residential or commercial buildings in the target area. "
            "LV topology needs buildings as house connection points - check that the "
            "target area is not empty and that OSM returned building data."
        )
    buildings_rel_3035 = buildings_rel.to_crs(dave_settings["crs_meter"])
    n_before = len(buildings_rel_3035)
    footprint_area = buildings_rel_3035.geometry.convex_hull.area
    min_area = dave_settings.get("min_building_area_m2", 30)
    min_area_yes = dave_settings.get("min_building_area_yes_m2", 60)

    # Pass 1: explicitly-tagged buildings (anything other than building=yes)
    is_yes = buildings_rel_3035.get("building", "") == "yes"
    explicit = buildings_rel_3035[~is_yes & (footprint_area >= min_area)]

    # Pass 2: building=yes — keep only if area >= stricter threshold
    yes_buildings = buildings_rel_3035[is_yes & (footprint_area >= min_area_yes)]

    buildings_rel_3035 = concat([explicit, yes_buildings]).sort_index().reset_index(drop=True)

    print(
        f"[building filter] {len(explicit)} explicit-tag + {len(yes_buildings)} building=yes "
        f"(≥{min_area_yes} m²) = {len(buildings_rel_3035)} kept / {n_before} total"
    )
    buildings_rel_3035 = buildings_rel_3035.reset_index(drop=True)

    # filter by allowed highway types, then drop roads not connected to any junction
    roads = grid_data.roads.roads
    if "highway" in roads.columns:
        roads = roads[roads["highway"].isin(dave_settings["roads_lv"])]
    roads_geom_dask = from_geopandas(roads.geometry, npartitions=dave_settings["cpu_number"])
    roads_filter = roads[
        roads_geom_dask.distance(union_all(grid_data.roads.road_junctions.geometry)).compute()
        < 1e-8
    ]

    # Find the shortest way between the building and the road. Allows to get the service node.
    service_from = dave_settings.get("lv_service_line_from", "edge")
    if service_from == "edge":
        # Work in metres so "nearest" means nearest on the ground and the inset below is a
        # real distance. Both results are converted back together, so the connection point
        # used for the node is the same value used as the service line's first vertex —
        # _resolve_bus() matches them by rounded coordinate and would drop the line otherwise.
        roads_3035 = roads_filter.geometry.to_crs(dave_settings["crs_meter"])
        road_points_3035, wall_points_3035 = nearest_road_points(
            points=buildings_rel_3035.geometry,
            roads=roads_3035,
            return_source_points=True,
        )
        connection_points_3035 = GeoSeries(
            [
                _inset_into_footprint(
                    wall, geom, dave_settings.get("lv_service_point_inset_m", 0.5)
                )
                for wall, geom in zip(wall_points_3035, buildings_rel_3035.geometry, strict=False)
            ],
            crs=dave_settings["crs_meter"],
        )
        building_points = connection_points_3035.to_crs(dave_settings["crs_main"])
        nearest_building_points = snap_to_lines(
            GeoSeries(road_points_3035, crs=dave_settings["crs_meter"]).to_crs(
                dave_settings["crs_main"]
            ),
            roads_filter.geometry,
        )
        # a service node at a junction (within 1e-6 deg, about 10 cm) is that junction
        nearest_building_points = snap_to_points(
            nearest_building_points, grid_data.roads.road_junctions.geometry, 1e-6
        )
    else:
        # legacy behaviour — measures from the building centroid, which overstates the
        # connection length by roughly half the building depth
        building_points = buildings_rel_3035.centroid.to_crs(dave_settings["crs_main"])
        nearest_building_points = nearest_road_points(
            points=building_points,
            roads=roads_filter.geometry,
        )

    # Create the dataframe for the house connections and their corresponding service nodes on the road.
    building_connections = concat(
        [building_points.reset_index(drop=True), nearest_building_points.reset_index(drop=True)],
        axis=1,
    )
    building_connections.columns = ["building_centroid", "nearest_point"]
    # delet duplicates in nearest road points
    building_nearest = GeoSeries(building_connections.nearest_point)
    building_nearest.drop_duplicates(inplace=True)
    # add lv nodes to grid data
    building_tag = (
        buildings_rel_3035["building"].values if "building" in buildings_rel_3035.columns else None
    )
    building_nodes_df = GeoDataFrame(
        {
            "geometry": building_connections.building_centroid,
            "node_type": "building_connection",
            "building": building_tag,
            "voltage_level": 7,
            "voltage_kv": 0.4,
            "source": "topr internal",
        }
    )
    building_nodes_df = concat(
        [
            building_nodes_df,
            GeoDataFrame(
                {
                    "geometry": building_nearest,
                    "node_type": "service_node",
                    "voltage_level": 7,
                    "voltage_kv": 0.4,
                    "source": "topr internal",
                }
            ),
        ],
        ignore_index=True,
    )

    # update progress
    pbar.update(5)

    # add dave name
    building_nodes_df.reset_index(drop=True, inplace=True)
    building_nodes_df.insert(
        0,
        "dave_name",
        Series([f"node_7_{x}" for x in building_nodes_df.index]),
    )

    # add the nodes to grid data
    grid_data.lv_data.lv_nodes = concat(
        [grid_data.lv_data.lv_nodes, building_nodes_df], ignore_index=True
    )
    grid_data.lv_data.lv_nodes.crs = dave_settings["crs_main"]
    # update progress
    pbar.update(5)

    # Creating service nodes for MV/LV substations
    if not mvlv_substations.empty:
        # in metres, like the building projection above, so "nearest" is nearest on the ground
        sub_nearest_pts = snap_to_lines(
            GeoSeries(
                nearest_road_points(
                    points=mvlv_substations.geometry.reset_index(drop=True).to_crs(
                        dave_settings["crs_meter"]
                    ),
                    roads=roads_filter.geometry.to_crs(dave_settings["crs_meter"]),
                ),
                crs=dave_settings["crs_meter"],
            ).to_crs(dave_settings["crs_main"]),
            roads_filter.geometry,
        )
        existing_gc = grid_data.lv_data.lv_nodes[
            grid_data.lv_data.lv_nodes.node_type == "service_node"
        ]
        existing_gc_coords = set(
            zip(existing_gc.geometry.x.round(8), existing_gc.geometry.y.round(8), strict=False)
        )
        sub_road_rows = []
        for rpt in sub_nearest_pts:
            coord = (round(rpt.x, 8), round(rpt.y, 8))
            if coord not in existing_gc_coords:
                sub_road_rows.append(
                    {
                        "geometry": rpt,
                        "node_type": "service_node",
                        "voltage_level": 7,
                        "voltage_kv": 0.4,
                        "source": "topr internal",
                    }
                )
                existing_gc_coords.add(coord)
        if sub_road_rows:
            last_num = int(
                grid_data.lv_data.lv_nodes.dave_name.tail(1).iloc[0].replace("node_7_", "")
            )
            sub_road_df = GeoDataFrame(sub_road_rows, crs=dave_settings["crs_main"])
            sub_road_df.reset_index(drop=True, inplace=True)
            sub_road_df.insert(
                0,
                "dave_name",
                Series([f"node_7_{last_num + 1 + x}" for x in sub_road_df.index]),
            )
            grid_data.lv_data.lv_nodes = concat(
                [grid_data.lv_data.lv_nodes, sub_road_df], ignore_index=True
            )
            grid_data.lv_data.lv_nodes.crs = dave_settings["crs_main"]

    # Up to now, we have building connections and their service nodes, and also MV/LV substations with their snapped service nodes, all as points in lv_nodes.

    # Now we create lines between each building connection and its service node
    line_buildings = GeoSeries(
        list(
            map(
                lambda x, y: LineString([x, y]),
                building_connections["building_centroid"],
                building_connections["nearest_point"],
            )
        ),
        crs=dave_settings["crs_main"],
    )
    # calculate line length
    line_buildings = line_buildings.set_crs(dave_settings["crs_main"])
    line_buildings_3035 = line_buildings.to_crs(dave_settings["crs_meter"])
    line_gdf = GeoDataFrame(
        {
            "geometry": line_buildings,
            "line_type": "line_buildings",
            "std_type": dave_settings["lv_service_std_type"],
            "length_km": line_buildings_3035.length / 1000,
            "voltage_kv": 0.4,
            "voltage_level": 7,
            "source": "topr internal",
        }
    )
    # drop service lines that are too long — corresponding building nodes pruned in clustering
    max_service_km = dave_settings.get("max_lv_service_line_km", 0.025)
    n_before_filter = len(line_gdf)
    line_gdf = line_gdf[line_gdf["length_km"] <= max_service_km].reset_index(drop=True)
    print(
        f"[service line filter] dropped {n_before_filter - len(line_gdf)} lines "
        f"> {max_service_km * 1000:.0f} m, {len(line_gdf)} kept"
    )

    # write line informations into grid data
    grid_data.lv_data.lv_lines = concat([grid_data.lv_data.lv_lines, line_gdf], ignore_index=True)
    # set crs
    grid_data.lv_data.lv_lines.crs = dave_settings["crs_main"]

    # create line connections to connect lines for buildings and road junctions with each other
    line_connections(grid_data, roads_filter=roads_filter)

    # add dave name for lv_lines
    grid_data.lv_data.lv_lines.reset_index(drop=True, inplace=True)
    grid_data.lv_data.lv_lines.insert(
        0,
        "dave_name",
        Series([f"line_7_{x}" for x in grid_data.lv_data.lv_lines.index]),
    )
    # update progress
    pbar.update(5)

    # --- create missing road junctions to connect the lines with each other
    # Resolve every line endpoint to a node, keyed by rounded coordinate.
    #
    # The lookup is deliberately type-agnostic. It used to match exactly (x == x and
    # y == y) against all nodes, and on a miss fall back to searching only
    # node_type == "road_junction". A service_node sitting on the very same coordinate
    # was therefore invisible to the fallback, so a second node - a road_junction - was
    # created on top of it, with no edge between the two. That silently cut the road
    # network at that point: in Bad Honnef it happened 18 times, split the backbone into
    # 34 components, and left 75 of 116 MV/LV substations unreachable downstream.
    #
    # Rounding to 9 decimal degrees (~0.1 mm here) absorbs the float drift introduced by
    # noding the roads, which is what made the exact comparison miss in the first place,
    # while staying far below any real cable length.
    _COORD_ROUND = 9

    def _coord_key(x, y):
        return (round(x, _COORD_ROUND), round(y, _COORD_ROUND))

    # Built once and maintained in place: the previous code captured lv_nodes before the
    # loop and never refreshed it, so nodes created during the loop were invisible to the
    # exact match and could be duplicated again.
    node_index = {}
    for _name, _geom in zip(
        grid_data.lv_data.lv_nodes.dave_name,
        grid_data.lv_data.lv_nodes.geometry,
        strict=False,
    ):
        node_index.setdefault(_coord_key(_geom.x, _geom.y), _name)

    road_junctions_origin = grid_data.roads.road_junctions
    new_junctions = []
    _next_number = (
        int(grid_data.lv_data.lv_nodes.dave_name.iloc[-1].replace("node_7_", "")) + 1
        if len(grid_data.lv_data.lv_nodes)
        else 0
    )

    def _resolve_bus(coords):
        """Name of the node at `coords`, creating a road junction only if none is there."""
        nonlocal _next_number
        key = _coord_key(coords[0], coords[1])
        existing = node_index.get(key)
        if existing is not None:
            return existing
        # Nothing of any type sits here yet. Only create a junction if this endpoint
        # really is one in the source road data.
        point = Point(coords)
        distance = road_junctions_origin.geometry.apply(lambda g: point.distance(g))
        if distance.empty or distance.min() >= 1e-04:
            return None
        junction_geom = road_junctions_origin.loc[distance.idxmin()].geometry
        # The junction geometry can sit slightly off the endpoint (up to the 1e-04
        # tolerance above), so check its own coordinate too before creating anything:
        # a node may already stand there under a key the endpoint does not hash to.
        # Skipping this check would create a second node on top of an existing junction -
        # the exact duplication this function is being fixed to prevent.
        junction_key = _coord_key(junction_geom.x, junction_geom.y)
        existing = node_index.get(junction_key)
        if existing is not None:
            node_index.setdefault(key, existing)
            return existing
        # Register both keys so later lines resolve to this same node either way.
        # A snapping pass below pulls the line geometry onto the node.
        name = f"node_7_{_next_number}"
        _next_number += 1
        new_junctions.append(
            {
                "geometry": junction_geom,
                "dave_name": name,
                "node_type": "road_junction",
                "voltage_level": 7,
                "voltage_kv": 0.4,
                "source": "topr internal",
            }
        )
        node_index.setdefault(junction_key, name)
        node_index.setdefault(key, name)
        return name

    for _, line in grid_data.lv_data.lv_lines.iterrows():
        coords = line.geometry.coords[:]
        from_name = _resolve_bus(coords[0])
        if from_name is not None:
            grid_data.lv_data.lv_lines.at[line.name, "from_bus"] = from_name
        to_name = _resolve_bus(coords[-1])
        if to_name is not None:
            grid_data.lv_data.lv_lines.at[line.name, "to_bus"] = to_name
        # update progress
        pbar.update(80 / len(grid_data.lv_data.lv_lines))

    if new_junctions:
        grid_data.lv_data.lv_nodes = concat(
            [
                grid_data.lv_data.lv_nodes,
                GeoDataFrame(new_junctions, crs=dave_settings["crs_main"]),
            ],
            ignore_index=True,
        )
    grid_data.lv_data.lv_nodes.reset_index(drop=True, inplace=True)
    # set crs
    grid_data.lv_data.lv_nodes.set_crs(dave_settings["crs_main"], inplace=True)

    # Two nodes on one coordinate are never connected to each other, so each one silently
    # severs the network there. Report rather than raise: duplicates that predate this
    # loop (service_node pairs, for instance) may be harmless if a path routes around them.
    _seen = {}
    for _name, _geom, _type in zip(
        grid_data.lv_data.lv_nodes.dave_name,
        grid_data.lv_data.lv_nodes.geometry,
        grid_data.lv_data.lv_nodes.node_type,
        strict=False,
    ):
        _seen.setdefault(_coord_key(_geom.x, _geom.y), []).append((_name, _type))
    _collisions = {k: v for k, v in _seen.items() if len(v) > 1}
    if _collisions:
        _kinds = Counter(tuple(sorted(t for _, t in v)) for v in _collisions.values())
        warnings.warn(
            f"{len(_collisions)} coordinates carry more than one LV node. Nothing connects "
            f"co-located nodes to each other, so each one cuts the network at that point. "
            f"Type pairs: {dict(_kinds)}",
            stacklevel=2,
        )
    # Snap each line's endpoint coordinates to the exact geometry of its assigned node.
    # The from_bus/to_bus loop above uses fuzzy distance matching as a fallback, which
    # assigns the correct node but leaves the line geometry at its original (offset) position.
    node_geom = grid_data.lv_data.lv_nodes.set_index("dave_name")["geometry"].to_dict()

    def _snap_endpoints(row):
        if not hasattr(row.geometry, "coords"):
            return row.geometry
        coords = list(row.geometry.coords)
        fb_geom = node_geom.get(row.get("from_bus"))
        tb_geom = node_geom.get(row.get("to_bus"))
        if fb_geom is not None:
            coords[0] = (fb_geom.x, fb_geom.y)
        if tb_geom is not None:
            coords[-1] = (tb_geom.x, tb_geom.y)
        return LineString(coords)

    grid_data.lv_data.lv_lines["geometry"] = grid_data.lv_data.lv_lines.apply(
        _snap_endpoints, axis=1
    )
    grid_data.lv_data.lv_lines = grid_data.lv_data.lv_lines.set_geometry("geometry")

    # Estimate a peak load per building connection before any substation is placed, so
    # that greenfield clustering can size subgrids by load rather than by building count
    # alone. Only building nodes and building polygons are needed, so this does not
    # depend on clustering and introduces no circularity. It must also precede the
    # lv_nodes_orig snapshot below, which _restore_nodes_lines replays on every
    # validation iteration — estimating later would drop peak_kw on the first merge.
    estimate_building_peaks(grid_data)
    # the largest customers are supplied from MV through a station of their own, so they
    # leave the LV grid before any LV station is placed or sized
    create_mv_customer_stations(grid_data)

    # run subgrid clustering, then validate and fix subgrid sizes
    lv_nodes_orig = grid_data.lv_data.lv_nodes.copy()
    lv_lines_orig = grid_data.lv_data.lv_lines.copy()
    from topr_core.topology.greenfield_substations import fill_substation_gaps

    area_type_gap = getattr(grid_data, "area_type", dave_settings["area_type"])
    synthetic = fill_substation_gaps(
        grid_data,
        area_type_gap,
        radius_m=radius_m,
        hc_min=hc_min,
        hc_max=hc_max,
    )
    if not synthetic.empty:
        n_osm = len(grid_data.components_power.substations.mv_lv)
        grid_data.components_power.substations.mv_lv = concat(
            [grid_data.components_power.substations.mv_lv, synthetic],
            ignore_index=True,
        )
        print(
            f"[gap_fill] {n_osm} OSM + {len(synthetic)} synthetic = {n_osm + len(synthetic)} total substations."
        )
    # Design the LV grid from the station positions; where a building would then lose more
    # than lv_max_voltage_drop at peak load, add a relief station among those buildings and
    # design again from the clustering on. Measured on the finished grid, with its split
    # feeders and rings, which carry much of the load off long trunks.
    limit = dave_settings["lv_max_voltage_drop"]
    for relief_round in range(dave_settings["lv_voltage_relief_rounds"] + 1):
        _design_lv_grid(
            grid_data, lv_nodes_orig, lv_lines_orig, threshold_fraction, radius_m, hc_min, hc_max
        )
        # every cable section within its rating at peak load, then the voltage drop
        size_lv_cables(grid_data)
        relief, drops = voltage_relief_stations(grid_data, limit)
        worst = max(drops.values(), default=0.0)
        n_over = sum(d > limit for d in drops.values())
        if relief.empty or relief_round == dave_settings["lv_voltage_relief_rounds"]:
            print(
                f"[voltage] largest LV voltage drop {100 * worst:.1f}%, {n_over} building(s) "
                f"above {100 * limit:.0f}%",
                flush=True,
            )
            break
        print(
            f"[voltage] round {relief_round + 1}: {n_over} building(s) above {100 * limit:.0f}% "
            f"(largest {100 * worst:.1f}%), {len(relief)} relief station(s) added",
            flush=True,
        )
        add_relief_stations(grid_data, relief)
        _restore_nodes_lines(grid_data, lv_nodes_orig, lv_lines_orig)

    # Cables sharing a trench are drawn side by side so that each can be selected
    separate_shared_trenches(grid_data)

    # ... and enter the busbar of a station or cable distributor side by side. Moving the
    # cable ends onto their terminals can bring two courses together near a busbar; a second
    # pass, which keeps every cable's ends, draws those apart again.
    add_busbar_terminals(grid_data)
    separate_shared_trenches(grid_data)
    _sync_lv_knots(grid_data)

    # close progress bar
    pbar.close()


def _sync_lv_knots(grid_data):
    """lv_knots, the cable nodes without the buildings, rebuilt from the final lv_nodes:
    nodes added in a later design round, such as the taps of relief stations, are otherwise
    missing from it, and a cable ending there has no node in the exported knots."""
    nodes = grid_data.lv_data.lv_nodes
    if nodes.empty or "node_type" not in nodes.columns:
        return
    knots = getattr(grid_data.lv_data, "lv_knots", None)
    columns = nodes.columns if knots is None or knots.empty else knots.columns
    columns = [c for c in columns if c in nodes.columns]
    grid_data.lv_data.lv_knots = nodes.loc[
        nodes["node_type"] != "building_connection", columns
    ].reset_index(drop=True)


def drop_duplicate_lv_lines(grid_data):
    """
    Remove duplicate cables connecting the same two nodes within the same feeder (generated
    when OSM encodes one physical road as multiple parallel ways), and name the LV lines
    line_7_<k> afresh. The key includes feeder_id so intentional parallel cables (different
    feeder_id) are never treated as duplicates. Each switch stays on its cable under the cable's
    new name, one on a duplicate on the cable kept for it: a parallel cable joins the same two
    nodes as the cable beside it, so the nodes cannot tell them apart.
    """
    lines = grid_data.lv_data.lv_lines.copy()
    lines["_key"] = lines.apply(
        lambda r: (
            tuple(sorted([str(r["from_bus"]), str(r["to_bus"])])),
            str(r.get("feeder_id") or ""),
        ),
        axis=1,
    )
    kept = lines.sort_values("length_km").drop_duplicates(subset="_key", keep="first")
    kept = kept.reset_index(drop=True)
    kept["dave_name"] = [f"line_7_{x}" for x in kept.index]
    name_of = dict(zip(kept["_key"], kept["dave_name"], strict=True))
    renamed = {
        old: name_of[key] for old, key in zip(lines["dave_name"], lines["_key"], strict=True)
    }
    grid_data.lv_data.lv_lines = kept.drop(columns=["_key"])

    lv_sw = getattr(grid_data.lv_data, "lv_switches", None)
    if lv_sw is not None and not lv_sw.empty:
        updated = lv_sw.assign(line=lv_sw["line"].map(renamed))
        grid_data.lv_data.lv_switches = updated[updated["line"].notna()].reset_index(drop=True)


def _design_lv_grid(
    grid_data, lv_nodes_orig, lv_lines_orig, threshold_fraction, radius_m, hc_min, hc_max
):
    """
    Cluster the buildings onto the stations and design each subgrid: feeders, outgoing
    cables, rings and open points, distributors and service lines, with every line
    oriented away from its station. Starts from lv_nodes_orig / lv_lines_orig as
    restored, so that create_lv_topology can run it again with more stations.
    """
    cluster_lv_subgrids(grid_data)
    remove_lv_dangling_stubs(grid_data)

    area_type = getattr(grid_data, "area_type", None)
    validate_lv_subgrids(
        grid_data,
        lv_nodes_orig,
        lv_lines_orig,
        area_type=area_type,
        radius_m=radius_m,
        hc_min=hc_min,
        hc_max=hc_max,
    )
    # Move each substation point close to its road junction (geometry only, no re-cluster)
    shift_substations_toward_junctions(grid_data)

    remove_lv_dangling_stubs(grid_data)

    # Drop self-loop lines produced by ring roads (from_bus == to_bus after snapping)
    _lv_sl = grid_data.lv_data.lv_lines
    _sl_mask = _lv_sl["from_bus"] == _lv_sl["to_bus"]
    if _sl_mask.any():
        print(f"[debug] dropping {_sl_mask.sum()} self-loop line(s)")
        grid_data.lv_data.lv_lines = _lv_sl[~_sl_mask].reset_index(drop=True)

    # Re-estimate after clustering: validate_lv_subgrids restores lv_nodes from the
    # pre-clustering snapshot, and downstream sizing steps (parallel cables, transformer
    # rating) need peak_kw on whatever node set survived.
    estimate_building_peaks(grid_data)

    # Split each multi-branch substation into N parallel feeder connections
    create_feeder_branches(grid_data)

    # Partition each subgrid into feeder-level segments; merge small feeders
    assign_feeder_segments(grid_data)

    # Drop intra-segment inter-feeder lines; split inter-segment inter-feeder lines
    # at a midpoint CD. Must run before prune_feeder_loops.
    add_interfeeder_cable_distributors(grid_data)

    # Prune road cable loops within each feeder's spanning tree.
    # By this point all inter-feeder lines have been removed or split, so only
    # intra-feeder line_connections remain eligible for pruning.
    prune_feeder_loops(grid_data)

    # Several outgoing cables per station: split large feeders at their first forks and give
    # large customers a cable of their own. Before the crossroads distributors and parallel
    # cables, which then see the final feeders.
    split_station_feeders(grid_data, threshold_fraction=threshold_fraction)

    # Close rings within each station's area and move open points into junction distributors
    close_rings_and_place_open_points(grid_data)
    # tie cables between feeders; in meshed operation, join neighbouring stations by closing
    # the open points between them
    add_tie_cables(grid_data, lv_lines_orig)
    if getattr(grid_data, "lv_operation", dave_settings["lv_operation"]) == "meshed":
        mesh_neighbouring_stations(grid_data)

    # Place cable distributor nodes at the forks of each feeder
    add_crossroads_cable_distributors(grid_data)

    # Wire each service line to its geographically closest road-junction service node.
    # Never terminates at a cable_distributor.
    reroute_service_lines_to_nearest_knot(grid_data)
    # a service line carries its building's own peak: an apartment block needs more than
    # the NAYY 4x50 of a house
    size_service_lines(grid_data)

    drop_duplicate_lv_lines(grid_data)

    # prune dangling stubs before clustering so the clusterer sees a clean topology
    remove_lv_dangling_stubs(grid_data)

    # Drop switch records whose half-line was removed by dangling-stub pruning
    lv_sw = getattr(grid_data.lv_data, "lv_switches", None)
    if lv_sw is not None and not lv_sw.empty and not grid_data.lv_data.lv_lines.empty:
        live_lines = set(grid_data.lv_data.lv_lines["dave_name"])
        grid_data.lv_data.lv_switches = lv_sw[lv_sw["line"].isin(live_lines)].reset_index(drop=True)

    # in meshed operation the switches between subgrids sit in the cables, not in cabinets
    if getattr(grid_data, "lv_operation", dave_settings["lv_operation"]) == "meshed":
        mark_inline_switches(grid_data)
        add_branching_distributors(grid_data)
    else:
        place_tie_open_points_in_cabinets(grid_data)

    # Assign subst_dave_name from clustering result (segment_id → substation dave_name)
    substations_final = grid_data.components_power.substations.mv_lv.reset_index(drop=True)
    if not substations_final.empty and "segment_id" in grid_data.lv_data.lv_nodes.columns:
        grid_data.lv_data.lv_nodes["subst_dave_name"] = grid_data.lv_data.lv_nodes[
            "segment_id"
        ].map(substations_final["dave_name"].to_dict())

    # Orient LV lines: from_bus = upstream (toward mvlv substation), to_bus = downstream.
    # Merged lv_station nodes (substation relocated onto a road junction) are in lv_nodes
    # and used directly as BFS roots.  Non-merged substations are not in lv_nodes; their
    # substation_connection line's to_bus (nearest road junction) is used as the root instead.
    # substation_connection lines already have from_bus="substation_6_X" set correctly and
    # are left untouched; only the remaining (intra_segment=True) lines are re-oriented.
    lv_nodes = grid_data.lv_data.lv_nodes
    lv_lines = grid_data.lv_data.lv_lines
    if not lv_nodes.empty and not lv_lines.empty:
        station_roots = set(lv_nodes.loc[lv_nodes["node_type"] == "lv_station", "dave_name"])
        if "line_type" in lv_lines.columns:
            sub_conn = lv_lines[lv_lines["line_type"] == "substation_connection"]
            conn_roots = set(sub_conn["to_bus"].dropna())
            other_lines = lv_lines[lv_lines["line_type"] != "substation_connection"]
        else:
            conn_roots = set()
            other_lines = lv_lines
        root_names = station_roots | conn_roots
        if root_names:
            # a line behind a normally-open switch belongs to the neighbouring feeder, so
            # the search must not run through it and orient it from the wrong side
            open_lines = set()
            lv_sw = getattr(grid_data.lv_data, "lv_switches", None)
            if lv_sw is not None and not lv_sw.empty and "closed" in lv_sw.columns:
                open_lines = set(lv_sw.loc[~lv_sw["closed"].astype(bool), "line"])
            all_names = set(lv_nodes["dave_name"])
            adj = {n: [] for n in all_names}
            for idx, line in other_lines.iterrows():
                fb, tb = line.get("from_bus"), line.get("to_bus")
                if line.get("dave_name") in open_lines:
                    continue
                if fb and tb and fb in adj and tb in adj:
                    adj[fb].append((tb, idx))
                    adj[tb].append((fb, idx))
            visited = set(root_names)
            queue = deque(sorted(root_names))  # sorted: set order changes between processes
            new_from, new_to = {}, {}
            while queue:
                node = queue.popleft()
                for neighbor, line_idx in adj.get(node, []):
                    if neighbor not in visited:
                        new_from[line_idx] = node
                        new_to[line_idx] = neighbor
                        visited.add(neighbor)
                        queue.append(neighbor)
            node_geom = lv_nodes.set_index("dave_name")["geometry"].to_dict()
            for idx, fb in new_from.items():
                grid_data.lv_data.lv_lines.at[idx, "from_bus"] = fb
                grid_data.lv_data.lv_lines.at[idx, "to_bus"] = new_to[idx]
                # keep the vertex order consistent with from_bus -> to_bus
                geom = grid_data.lv_data.lv_lines.at[idx, "geometry"]
                start = node_geom.get(fb)
                if geom is not None and start is not None:
                    first, last = Point(geom.coords[0]), Point(geom.coords[-1])
                    if start.distance(last) < start.distance(first):
                        grid_data.lv_data.lv_lines.at[idx, "geometry"] = LineString(
                            geom.coords[::-1]
                        )
