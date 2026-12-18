# Copyright (c) 2022-2024 by Fraunhofer Institute for Energy Economics and Energy System Technology (IEE)
# Kassel and individual contributors (see AUTHORS file for details).
# All rights reserved.
# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.


from collections import deque
from pathlib import Path

from geopandas import GeoDataFrame
from geopandas import GeoSeries
from pandas import Series
from pandas import concat
from shapely.affinity import translate as _affine_translate
from shapely.geometry import LineString
from shapely.geometry import Point


def _nearest_junction_via_road(sub_geom_3035, road_lines, road_lines_3035, node_geom_3035):
    """Return the nearer endpoint junction of the road line closest to the substation."""
    nearest_idx = road_lines_3035.distance(sub_geom_3035).idxmin()
    line_row = road_lines.loc[nearest_idx]
    fb, tb = line_row["from_bus"], line_row["to_bus"]
    fb_geom = node_geom_3035.get(fb)
    tb_geom = node_geom_3035.get(tb)
    if fb_geom is None:
        return tb
    if tb_geom is None:
        return fb
    return fb if sub_geom_3035.distance(fb_geom) <= sub_geom_3035.distance(tb_geom) else tb


from topr_core.components.substations import create_hv_mv_substations  # noqa: E402
from topr_core.components.substations import create_mv_lv_substations  # noqa: E402
from topr_core.components.substations import mv_customer_nodes  # noqa: E402
from topr_core.components.substations import read_mv_customer_stations  # noqa: E402
from topr_core.model_utils import cluster_mv_feeders  # noqa: E402
from topr_core.model_utils import remove_mv_dangling_stubs  # noqa: E402
from topr_core.progressbar import create_tqdm  # noqa: E402
from topr_core.settings import dave_settings  # noqa: E402
from topr_core.topology.mv_backbone import create_mv_backbone  # noqa: E402
from topr_core.topology.mv_rings import build_mv_rings  # noqa: E402

# MV nodes that are stations the MV grid supplies: MV/LV stations and customer stations
_STATION_TYPES = {"mvlv_substation", "mv_customer"}


def _add_substation_connections(grid_data):
    """Connect each MV/LV and customer station node to its nearest MV road junction."""
    mv_nodes = grid_data.mv_data.mv_nodes
    mv_lines = grid_data.mv_data.mv_lines

    # Only MV/LV and customer stations — HV/MV substations are already part of the road network
    subs = mv_nodes[mv_nodes["node_type"].isin(_STATION_TYPES)].reset_index(drop=True)
    if subs.empty or mv_lines.empty:
        return

    # Road-following lines only (exclude lines whose from_bus is an mvlv_substation), with valid endpoints
    node_type_lkp = mv_nodes.set_index("dave_name")["node_type"].to_dict()
    road_lines = mv_lines[
        ~mv_lines["from_bus"].map(lambda b: node_type_lkp.get(b, "") in _STATION_TYPES)
        & mv_lines["from_bus"].notna()
        & mv_lines["to_bus"].notna()
    ]
    if road_lines.empty:
        return

    road_lines_3035 = road_lines.to_crs(dave_settings["crs_meter"])
    mv_nodes_3035 = mv_nodes.to_crs(dave_settings["crs_meter"])
    node_geom_3035 = mv_nodes_3035.set_index("dave_name")["geometry"].to_dict()
    node_geom_4326 = mv_nodes.set_index("dave_name")["geometry"].to_dict()
    subs_3035 = subs.to_crs(dave_settings["crs_meter"])

    new_lines = []
    for i in range(len(subs)):
        nearest_name = _nearest_junction_via_road(
            subs_3035.geometry.iloc[i], road_lines, road_lines_3035, node_geom_3035
        )
        nearest_geom = node_geom_4326.get(nearest_name)
        if nearest_name is None or nearest_geom is None:
            continue
        new_lines.append(
            {
                "geometry": LineString([nearest_geom, subs.geometry.iloc[i]]),
                "from_bus": nearest_name,
                "to_bus": subs.iloc[i]["dave_name"],
                "line_type": "line_connections",
            }
        )
    print(
        f"[_add_substation_connections] {len(subs)} mvlv subs, {len(road_lines)} road lines, {len(new_lines)} connection lines created",
        flush=True,
    )

    conn_gdf = GeoDataFrame(new_lines, crs=dave_settings["crs_main"])
    conn_3035 = conn_gdf.to_crs(dave_settings["crs_meter"])
    conn_gdf["length_km"] = conn_3035.geometry.length / 1000
    conn_gdf["voltage_kv"] = dave_settings["mv_voltage"]
    conn_gdf["voltage_level"] = 5
    conn_gdf["source"] = "topr internal"
    offset = len(grid_data.mv_data.mv_lines)
    conn_gdf.insert(0, "dave_name", Series([f"line_5_{offset + x}" for x in range(len(conn_gdf))]))
    conn_gdf.set_crs(dave_settings["crs_main"], inplace=True)
    grid_data.mv_data.mv_lines = concat([grid_data.mv_data.mv_lines, conn_gdf], ignore_index=True)


def _orient_mv_tree(grid_data):
    """BFS from every HV/MV substation; re-orient every line so from_bus = upstream, to_bus = downstream."""
    mv_nodes = grid_data.mv_data.mv_nodes
    mv_lines = grid_data.mv_data.mv_lines
    if mv_nodes.empty or mv_lines.empty:
        return

    hvmv_names = set(mv_nodes.loc[mv_nodes["node_type"] == "hvmv_substation", "dave_name"])
    if not hvmv_names:
        return

    adj = {n: [] for n in mv_nodes["dave_name"]}
    for idx, line in mv_lines.iterrows():
        fb, tb = line.get("from_bus"), line.get("to_bus")
        if fb and tb and fb in adj and tb in adj:
            adj[fb].append((tb, idx))
            adj[tb].append((fb, idx))

    visited = set(hvmv_names)
    queue = deque(sorted(hvmv_names))  # sorted: set order changes between processes
    new_from, new_to = {}, {}

    while queue:
        node = queue.popleft()
        for neighbor, line_idx in adj.get(node, []):
            if neighbor not in visited:
                new_from[line_idx] = node
                new_to[line_idx] = neighbor
                visited.add(neighbor)
                queue.append(neighbor)

    node_geom = mv_nodes.set_index("dave_name")["geometry"].to_dict()
    for idx, fb in new_from.items():
        grid_data.mv_data.mv_lines.at[idx, "from_bus"] = fb
        grid_data.mv_data.mv_lines.at[idx, "to_bus"] = new_to[idx]
        # keep the vertex order consistent with from_bus -> to_bus
        geom = grid_data.mv_data.mv_lines.at[idx, "geometry"]
        start = node_geom.get(fb)
        if geom is not None and start is not None:
            first, last = geom.coords[0], geom.coords[-1]
            if start.distance(Point(last)) < start.distance(Point(first)):
                grid_data.mv_data.mv_lines.at[idx, "geometry"] = LineString(geom.coords[::-1])


def _snapshot_mv_lines(grid_data, lines, name):
    """Write `lines` to grid_snapshot/<name>.geojson for inspection, if mv_line_snapshots is on.

    The frame is passed explicitly because the early pruning steps operate on a local
    variable, before the data is handed over to grid_data.mv_data.mv_lines.
    """
    _out = getattr(grid_data, "output_folder", None)
    if not dave_settings["mv_line_snapshots"] or _out is None or lines.empty:
        return
    snapshot_dir = Path(_out) / "grid_snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    path = snapshot_dir / f"{name}.geojson"
    lines.to_file(path, driver="GeoJSON")
    print(f"[MV] snapshot {name}: {len(lines)} lines", flush=True)


def create_mv_topology(grid_data):
    """
    This function creates a dictionary with all relevant parameters for the
    medium voltage level.

    Builds the road backbone from roads_mv (see topology.mv_backbone), inserts the
    HV/MV and MV/LV substations, then runs Dijkstra feeder clustering to keep only
    the shortest-path edges from each HV/MV substation to its assigned MV/LV
    substations.

    INPUT:
        **grid_data** (dict) - all Informations about the target area

    OUTPUT:
        Writes data in the DaVe dataset
    """
    pbar = create_tqdm(desc="create medium voltage topology")

    # --- get substation locations (also writes component data to grid_data)
    hvmv_substations = create_hv_mv_substations(grid_data)
    pbar.update(5)
    create_mv_lv_substations(grid_data)
    read_mv_customer_stations(grid_data)
    pbar.update(5)

    # --- Step 1: build the MV backbone from roads_mv
    print("[MV] Step 1: building MV backbone from roads_mv...", flush=True)
    mv_nodes, mv_lines = create_mv_backbone(grid_data)
    if mv_lines.empty:
        print("[MV] backbone is empty — skipping MV topology.", flush=True)
        pbar.close()
        return
    _snapshot_mv_lines(grid_data, mv_lines, "mv_lines_01_backbone")
    pbar.update(15)

    # --- Step 2: voltage attributes
    mv_nodes["voltage_level"] = 5
    mv_nodes["voltage_kv"] = dave_settings["mv_voltage"]
    mv_lines["voltage_level"] = 5
    mv_lines["voltage_kv"] = dave_settings["mv_voltage"]

    # Transfer mvlv_substation nodes from component data (relocated positions loaded
    # by create_mv_lv_substations above) — the backbone carries only road_junction and
    # service_node, so the substations themselves have to be added here.
    mvlv_comp = grid_data.components_power.substations.mv_lv
    if not mvlv_comp.empty:
        mvlv_extra = mvlv_comp[["dave_name", "geometry"]].copy().to_crs(dave_settings["crs_main"])
        mvlv_extra["node_type"] = "mvlv_substation"
        mvlv_extra["voltage_level"] = 5
        mvlv_extra["voltage_kv"] = dave_settings["mv_voltage"]
        mvlv_extra["source"] = "OEP"
        mv_nodes = concat([mv_nodes, mvlv_extra], ignore_index=True)
        print(
            f"[MV]   added {len(mvlv_extra)} mvlv_substation nodes from component data", flush=True
        )
    customer_nodes = mv_customer_nodes(grid_data)
    if not customer_nodes.empty:
        mv_nodes = concat([mv_nodes, customer_nodes], ignore_index=True)
        print(f"[MV]   added {len(customer_nodes)} customer station nodes", flush=True)

    print(f"[MV]   node types: {mv_nodes['node_type'].value_counts().to_dict()}", flush=True)
    pbar.update(10)

    # --- Step 4: insert HV/MV substations into the MV graph
    if not hvmv_substations.empty:
        print(f"[MV] Step 4: inserting {len(hvmv_substations)} HV/MV substations...", flush=True)
        mv_nodes_3035 = mv_nodes.to_crs(dave_settings["crs_meter"])
        hvmv_3035 = hvmv_substations.to_crs(dave_settings["crs_meter"])

        new_sub_nodes = []
        new_sub_lines = []
        renamed = {}  # old_dave_name → hvmv_dave_name for re-used nodes

        for i in hvmv_substations.index:
            sub_geom_3035 = hvmv_3035.loc[i, "geometry"]
            sub_geom_4326 = hvmv_substations.loc[i, "geometry"]
            hvmv_name = hvmv_substations.loc[i, "dave_name"]

            # road nodes only: attaching to an MV/LV substation node would rename it away
            # (within 1 m) or wire the MV/LV station into a self-loop through its own
            # connection line, cutting the HV/MV substation off from the backbone
            road_node_mask = mv_nodes["node_type"].isin({"road_junction", "service_node"})
            dists = mv_nodes_3035.geometry[road_node_mask].distance(sub_geom_3035)
            nearest_idx = dists.idxmin()
            nearest_dist = dists[nearest_idx]

            if nearest_dist < 1.0:  # within 1 m → reuse and rename existing node
                old_name = mv_nodes.at[nearest_idx, "dave_name"]
                mv_nodes.at[nearest_idx, "node_type"] = "hvmv_substation"
                mv_nodes.at[nearest_idx, "dave_name"] = hvmv_name
                renamed[old_name] = hvmv_name
            else:  # add new node + connection line to nearest existing node
                nearest_name = mv_nodes.at[nearest_idx, "dave_name"]
                nearest_geom_4326 = mv_nodes.at[nearest_idx, "geometry"]
                new_sub_nodes.append(
                    {
                        "geometry": sub_geom_4326,
                        "dave_name": hvmv_name,
                        "node_type": "hvmv_substation",
                        "voltage_level": 5,
                        "voltage_kv": dave_settings["mv_voltage"],
                        "source": "OEP",
                    }
                )
                new_sub_lines.append(
                    {
                        "geometry": LineString([sub_geom_4326, nearest_geom_4326]),
                        "from_bus": hvmv_name,
                        "to_bus": nearest_name,
                        "voltage_level": 5,
                        "voltage_kv": dave_settings["mv_voltage"],
                        "source": "topr internal",
                    }
                )

        if renamed:
            mv_lines["from_bus"] = mv_lines["from_bus"].replace(renamed)
            mv_lines["to_bus"] = mv_lines["to_bus"].replace(renamed)

        if new_sub_nodes:
            sub_nodes_gdf = GeoDataFrame(new_sub_nodes, crs=dave_settings["crs_main"])
            mv_nodes = concat([mv_nodes, sub_nodes_gdf], ignore_index=True)

        if new_sub_lines:
            sub_lines_gdf = GeoDataFrame(new_sub_lines, crs=dave_settings["crs_main"])
            sub_lines_3035 = sub_lines_gdf.to_crs(dave_settings["crs_meter"])
            sub_lines_gdf["length_km"] = sub_lines_3035.geometry.length / 1000
            mv_lines = concat([mv_lines, sub_lines_gdf], ignore_index=True)

        print(
            f"[MV]   after insertion: {mv_nodes['node_type'].value_counts().to_dict()}", flush=True
        )

    pbar.update(15)

    # --- Step 5: related_hvmv_substation is assigned by network distance in cluster_mv_feeders
    # --- Step 6: compute lengths, drop zero-length lines, write to grid_data
    mv_lines_3035 = mv_lines.to_crs(dave_settings["crs_meter"])
    mv_lines["length_km"] = mv_lines_3035.geometry.length / 1000
    mv_lines = mv_lines[mv_lines["length_km"] > 0].reset_index(drop=True)
    mv_lines["dave_name"] = [f"line_5_{i}" for i in range(len(mv_lines))]
    mv_nodes.reset_index(drop=True, inplace=True)
    _snapshot_mv_lines(grid_data, mv_lines, "mv_lines_02_after_zero_length")

    grid_data.mv_data.mv_nodes = concat([grid_data.mv_data.mv_nodes, mv_nodes], ignore_index=True)
    grid_data.mv_data.mv_lines = concat([grid_data.mv_data.mv_lines, mv_lines], ignore_index=True)
    print(
        f"[MV] Written {len(mv_nodes)} nodes, {len(mv_lines)} lines to grid_data",
        flush=True,
    )
    pbar.update(10)

    # --- Step 8: connect each mvlv_substation to its nearest road node
    # The backbone holds road geometry only, so the substations arrive with no lines.
    # They must be wired into the graph before Dijkstra runs.
    _add_substation_connections(grid_data)

    print(f"[MV] After step 8: {len(grid_data.mv_data.mv_lines)} lines", flush=True)
    # Not a drop, but this is the exact input Dijkstra sees — the baseline to diff 04 against.
    _snapshot_mv_lines(grid_data, grid_data.mv_data.mv_lines, "mv_lines_03_after_connections")

    # --- Step 9: open rings planned for their load, drawn along the roads; the road network
    # itself is not part of the grid
    if dave_settings["mv_feeder_structure"] == "open_rings":
        build_mv_rings(grid_data)
        _snapshot_mv_lines(grid_data, grid_data.mv_data.mv_lines, "mv_lines_04_rings")
        grid_data.mv_data.mv_knots = GeoDataFrame(geometry=[], crs=dave_settings["crs_main"])
        pbar.close()
        return

    # --- Step 9 (shortest_path_tree): Dijkstra feeder clustering — keep only shortest-path edges
    cluster_mv_feeders(grid_data)
    print(f"[MV] After step 9 (cluster): {len(grid_data.mv_data.mv_lines)} lines", flush=True)
    _snapshot_mv_lines(grid_data, grid_data.mv_data.mv_lines, "mv_lines_04_after_cluster")

    # --- Step 9b: remove dangling stubs (degree-1 non-substation nodes)
    remove_mv_dangling_stubs(grid_data)
    print(f"[MV] After step 9b (stubs): {len(grid_data.mv_data.mv_lines)} lines", flush=True)
    _snapshot_mv_lines(grid_data, grid_data.mv_data.mv_lines, "mv_lines_05_after_stubs")

    # --- Step 10: spatial offset (done last so pruning steps never undo it)
    _MV_OFFSET_X, _MV_OFFSET_Y = 2.0, 4.0  # metres in EPSG:3035
    _keep_at_real_pos = _STATION_TYPES

    if not grid_data.mv_data.mv_lines.empty:
        mv_l_m = grid_data.mv_data.mv_lines.to_crs(dave_settings["crs_meter"])
        shifted_line_geoms = GeoSeries(
            [_affine_translate(g, xoff=_MV_OFFSET_X, yoff=_MV_OFFSET_Y) for g in mv_l_m.geometry],
            crs=dave_settings["crs_meter"],
            index=mv_l_m.index,
        )
        grid_data.mv_data.mv_lines = mv_l_m.set_geometry(shifted_line_geoms).to_crs(
            dave_settings["crs_main"]
        )

    if not grid_data.mv_data.mv_nodes.empty:
        ndf = grid_data.mv_data.mv_nodes
        fixed_mask = ndf["node_type"].isin(_keep_at_real_pos)
        fixed_nodes = ndf[fixed_mask].copy()
        non_fixed_nodes = ndf[~fixed_mask].copy()
        if not non_fixed_nodes.empty:
            nf_m = non_fixed_nodes.to_crs(dave_settings["crs_meter"])
            shifted_node_geoms = GeoSeries(
                [_affine_translate(g, xoff=_MV_OFFSET_X, yoff=_MV_OFFSET_Y) for g in nf_m.geometry],
                crs=dave_settings["crs_meter"],
                index=nf_m.index,
            )
            non_fixed_shifted = nf_m.set_geometry(shifted_node_geoms).to_crs(
                dave_settings["crs_main"]
            )
            grid_data.mv_data.mv_nodes = (
                concat([fixed_nodes, non_fixed_shifted]).sort_index().reset_index(drop=True)
            )

    # Also shift the HV/MV substation component data — that table is exported as
    # substations_hv_mv.geojson independently of mv_nodes, so it must be offset there too.
    hvmv_comp = grid_data.components_power.substations.hv_mv
    if not hvmv_comp.empty:
        hvmv_m = hvmv_comp.to_crs(dave_settings["crs_meter"])
        shifted_hvmv_geoms = GeoSeries(
            [_affine_translate(g, xoff=_MV_OFFSET_X, yoff=_MV_OFFSET_Y) for g in hvmv_m.geometry],
            crs=dave_settings["crs_meter"],
            index=hvmv_m.index,
        )
        grid_data.components_power.substations.hv_mv = hvmv_m.set_geometry(
            shifted_hvmv_geoms
        ).to_crs(dave_settings["crs_main"])

    # Fix connection-line geometries: after the uniform shift both endpoints moved, but the
    # to_bus (mvlv_substation) was intentionally kept at its real position in the node table.
    # Rebuild each connection line so it goes from the (shifted) road node to the real mvlv point.
    _node_pos = grid_data.mv_data.mv_nodes.set_index("dave_name")["geometry"].to_dict()
    _mvlv_names = set(
        grid_data.mv_data.mv_nodes.loc[
            grid_data.mv_data.mv_nodes["node_type"].isin(_STATION_TYPES), "dave_name"
        ]
    )
    _lines = grid_data.mv_data.mv_lines
    _conn_mask = _lines["to_bus"].isin(_mvlv_names)
    if _conn_mask.any():
        backbone_lines = _lines[~_conn_mask].copy()
        conn_lines = _lines[_conn_mask].copy()
        new_conn_geoms = GeoSeries(
            [
                LineString([_node_pos[row["from_bus"]], _node_pos[row["to_bus"]]])
                if _node_pos.get(row["from_bus"]) and _node_pos.get(row["to_bus"])
                else row.geometry
                for _, row in conn_lines.iterrows()
            ],
            crs=dave_settings["crs_main"],
            index=conn_lines.index,
        )
        conn_lines = conn_lines.set_geometry(new_conn_geoms)
        grid_data.mv_data.mv_lines = (
            concat([backbone_lines, conn_lines]).sort_index().reset_index(drop=True)
        )

    # --- Step 11: orient edges so from_bus = upstream (toward hvmv), to_bus = downstream
    _orient_mv_tree(grid_data)

    # Geometry here differs from 05 by the Step 10 offset, not by any dropped line.
    _snapshot_mv_lines(grid_data, grid_data.mv_data.mv_lines, "mv_lines_06_after_orientation")

    # --- Step 12: expose surviving road_junction + service_node nodes as mv_knots
    grid_data.mv_data.mv_knots = grid_data.mv_data.mv_nodes[
        grid_data.mv_data.mv_nodes["node_type"].isin({"road_junction", "service_node"})
    ].reset_index(drop=True)

    pbar.close()
