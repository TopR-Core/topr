# Copyright (c) 2022-2024 by Fraunhofer Institute for Energy Economics and Energy System Technology (IEE)
# Kassel and individual contributors (see AUTHORS file for details).
# All rights reserved.
# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.


from dask_geopandas import from_geopandas
from geopandas import GeoSeries
from shapely import STRtree
from shapely import union_all
from shapely.geometry import LineString
from shapely.geometry import MultiPoint
from shapely.geometry import Point
from shapely.ops import nearest_points

from topr_core.progressbar import create_tqdm_dask
from topr_core.settings import dave_settings


def connect_grid_nodes(road_course, road_points, start_node, end_node):
    """
    Build a LineString connecting two grid nodes along a road course.
    """
    start_point = Point(start_node)
    end_point = Point(end_node)
    start_nearest = nearest_points(start_point, road_points)[1]
    end_nearest = nearest_points(end_point, road_points)[1]
    start_index = road_course.index((start_nearest.x, start_nearest.y))
    end_index = road_course.index((end_nearest.x, end_nearest.y))
    if abs(end_point.distance(start_nearest)) > abs(end_point.distance(start_point)):
        start_index += 1
    if abs(start_point.distance(end_nearest)) > abs(start_point.distance(end_point)):
        end_index -= 1
    line_points = (
        [start_node] + [road_course[k] for k in range(start_index, end_index + 1)] + [end_node]
    )
    return LineString(line_points)


def search_line_connections(road_geometry, all_nodes):
    """
    For a road, find all grid nodes on it and connect them sequentially along the road.
    """
    road_course = road_geometry.coords[:]
    if road_course[0] > road_course[len(road_course) - 1]:
        road_course = road_course[::-1]
    road_points = MultiPoint(road_course)
    grid_nodes = [
        node.coords[:][0] for node in all_nodes.geometry if road_geometry.distance(node) < 1e-10
    ]
    if grid_nodes:
        grid_nodes_sort = sorted(
            grid_nodes,
            key=lambda n: min(
                range(len(road_course)), key=lambda i: Point(road_course[i]).distance(Point(n))
            ),
        )
        return [
            connect_grid_nodes(
                road_course,
                road_points,
                start_node=grid_nodes_sort[j],
                end_node=grid_nodes_sort[j + 1],
            )
            for j in range(len(grid_nodes_sort) - 1)
            if grid_nodes_sort[j] != grid_nodes_sort[j + 1]
        ]
    else:
        return []


def nearest_road_points(points, roads, return_source_points=False):
    """
    This function finds the shortest way between points (e.g. building centroids and a road

    INPUT:
        **points** (GeoDataSeries) - series of point geometrys
        **roads** (GeoSeries) - relevant road geometries

    OPTIONAL:
        **return_source_points** (bool, default False) - if True, also return the nearest point \
            on each input geometry. For a point input that is the point itself, but for a \
            building outline it is the point on the wall facing the road.

    OUTPUT:
        **near_points** (GeoSeries) - nearest points on road to given points \n
        **source_points** (GeoSeries) - only if return_source_points is True

    """
    # create multistring of relevant roads and intersect radial lines with it
    multiline_roads = union_all(roads)
    # finding nearest connection between the building centroids and the roads
    points_dask = from_geopandas(points, npartitions=dave_settings["cpu_number"])
    with create_tqdm_dask(desc="Nearest building nodes", bar_type="sub_bar"):
        near_points = points_dask.apply(
            lambda x: nearest_points(x, multiline_roads)[1], meta=points_dask
        ).compute()
    if not return_source_points:
        return near_points
    # nearest_points returns the pair, so the geometry-side point costs a second pass only
    with create_tqdm_dask(desc="Nearest building walls", bar_type="sub_bar"):
        source_points = points_dask.apply(
            lambda x: nearest_points(x, multiline_roads)[0], meta=points_dask
        ).compute()
    return near_points, source_points


def snap_to_lines(points, lines):
    """
    Move each point exactly onto its nearest line.

    A point found on a road in metres and projected back to lon/lat lies off the lon/lat
    road by up to a few 1e-8 deg on long straight segments, because a straight line in one
    CRS is slightly curved in the other. That is beyond the 1e-8 deg tolerance _node_roads
    uses to split roads at nodes, so the node would never be connected.

    INPUT:
        **points** (GeoSeries) - points already within a hair of a line, same CRS as lines
        **lines** (GeoSeries) - line geometries

    OUTPUT:
        **snapped** (GeoSeries) - same index and CRS as points
    """
    line_list = list(lines)
    nearest = STRtree(line_list).nearest(list(points))
    snapped = [
        line_list[i].interpolate(line_list[i].project(pt))
        for pt, i in zip(points, nearest, strict=True)
    ]
    return GeoSeries(snapped, index=points.index, crs=points.crs)


def snap_to_points(points, targets, tolerance):
    """
    Move each point lying within tolerance of a target exactly onto that target.

    A service node found in metres sits next to a road junction rather than on it when the
    building's nearest road point is the junction itself. How far off depends on the PROJ
    version doing the round trip (1e-11 to 1e-9 deg), so without snapping one installation
    merges the two nodes and another keeps both, and the grids differ.

    INPUT:
        **points** (GeoSeries) - points to snap \n
        **targets** (GeoSeries) - points to snap to, same CRS \n
        **tolerance** (float) - distance below which a point is moved, in the CRS's unit

    OUTPUT:
        **snapped** (GeoSeries) - same index and CRS as points
    """
    target_list = list(targets)
    if not target_list or len(points) == 0:
        return points
    nearest = STRtree(target_list).nearest(list(points))
    snapped = [
        target_list[i] if pt.distance(target_list[i]) < tolerance else pt
        for pt, i in zip(points, nearest, strict=True)
    ]
    return GeoSeries(snapped, index=points.index, crs=points.crs)
