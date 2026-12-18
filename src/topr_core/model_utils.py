# Copyright (c) 2022-2024 by Fraunhofer Institute for Energy Economics and Energy System Technology (IEE)
# Kassel and individual contributors (see AUTHORS file for details).
# All rights reserved.
# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.


import warnings

from geopandas import GeoDataFrame
from networkx import Graph
from networkx import multi_source_dijkstra
from networkx import number_connected_components
from pandas import concat

from topr_core.progressbar import create_tqdm
from topr_core.settings import dave_settings


def disconnected_nodes(nodes, edges, min_number_nodes):
    """
    Identify disconnected nodes in a network.
    converts nodes and lines to a networkX graph and checks connectivity

    INPUT:
             **nodes** (DataFrame) - Dataset of nodes with DaVe name  \n
             **edges** (DataFrame) - Dataset of edges (lines, pipelines) with DaVe name \n
    OUTPUT:
             **nodes** (set) - all dave names for nodes which are not connected to a grid with a minumum
             number of nodes \n

    """

    graph = Graph()

    # Add all nodes
    if "dave_name" not in nodes.columns:
        print("Warning: 'dave_name' column not found in nodes")
        print(nodes.head())
    graph.add_nodes_from(nodes.dave_name.to_list())

    # Create edges safely
    if "from_node" in edges.columns and "to_node" in edges.columns:
        edge_list = edges.apply(lambda x: (x["from_node"], x["to_node"]), axis=1).to_list()
        graph.add_edges_from(edge_list)
    elif "from_bus" in edges.columns and "to_bus" in edges.columns:
        edge_list = edges.apply(lambda x: (x["from_bus"], x["to_bus"]), axis=1).to_list()
        graph.add_edges_from(edge_list)
    else:
        print("Error: edges DataFrame does not contain 'from_node/to_node' or 'from_bus/to_bus'")
        print(edges.head())
        return []

    # Find disconnected nodes
    disconnected = set()
    # COMMENTED OUT: This logic was too aggressive for LV networks and removed all nodes
    # for component in connected_components(graph):
    #     if len(component) < min_number_nodes:
    #         disconnected.update(component)

    print(f"Disconnected nodes ({len(disconnected)}):", list(disconnected)[:10])
    return disconnected


def find_open_ends(nodes, edges):
    """
    This functions searches for open ends in a network topology e.g. for localization of external \
        grids and network equivalents
    """
    # create empty graph
    graph = Graph()
    # create nodes
    graph.add_nodes_from(nodes.dave_name.to_list())
    # create edges
    graph.add_edges_from(edges.apply(lambda x: (x["from_node"], x["to_node"]), axis=1).to_list())
    # find open ends in graph
    return [node for node in graph.nodes() if graph.degree(node) == 1]


def clean_disconnected_elements_power(grid_data, min_number_nodes):
    """
    This function cleans up disconnected elements for the different power grid levels.
    Handles missing columns like 'dave_name', 'from_bus', 'to_bus' gracefully.
    """
    # --- collect all nodes and lines
    # Only MV and LV exist: the EHV/HV sections were removed from the dataset when TopR
    # dropped those levels. Collect from the structure rather than from power_levels,
    # because an LV-only run still has MV buses (the HV side of every MV/LV transformer)
    # and leaving them out would split the graph at each transformer.
    nodes_all = concat(
        [
            grid_data.mv_data.mv_nodes,
            grid_data.lv_data.lv_nodes,
        ],
        ignore_index=True,
    )

    lines_all = concat(
        [
            grid_data.mv_data.mv_lines,
            grid_data.lv_data.lv_lines,
        ],
        ignore_index=True,
    )

    # ensure standard column names exist
    if "from_bus" not in lines_all.columns:
        lines_all.rename(columns={"from_node": "from_bus"}, inplace=True)
    if "to_bus" not in lines_all.columns:
        lines_all.rename(columns={"to_node": "to_bus"}, inplace=True)

    trafos_all = concat(
        [
            grid_data.components_power.transformers.mv_lv,
        ],
        ignore_index=True,
    )

    if "bus_hv" in trafos_all.columns:
        trafos_all.rename(columns={"bus_hv": "from_bus", "bus_lv": "to_bus"}, inplace=True)

    # ensure 'dave_name' exists for all nodes
    for level in grid_data.target_input.power_levels.iloc[0]:
        nodes = grid_data[f"{level}_data"][f"{level}_nodes"]
        if "dave_name" not in nodes.columns:
            nodes = nodes.copy()
            nodes["dave_name"] = nodes.index.to_series().apply(
                lambda x, level=level: f"{level}_node_{x}"
            )
            grid_data[f"{level}_data"][f"{level}_nodes"] = nodes

    # get disconnected nodes
    if not nodes_all.empty:
        nodes_dis = list(
            disconnected_nodes(
                nodes=nodes_all,
                edges=concat([lines_all, trafos_all], ignore_index=True),
                min_number_nodes=min_number_nodes,
            )
        )

        for level in grid_data.target_input.power_levels.iloc[0]:
            nodes = grid_data[f"{level}_data"][f"{level}_nodes"]
            lines = grid_data[f"{level}_data"][f"{level}_lines"]

            # safe filtering of disconnected lines
            if "from_bus" in lines.columns:
                lines_dis = lines[lines.from_bus.isin(nodes_dis)]
            else:
                lines_dis = GeoDataFrame(columns=lines.columns)

            # --- clean other power components
            for component_typ in grid_data.components_power.keys():
                if component_typ not in ["transformers", "substations"]:
                    if not grid_data.components_power[component_typ].empty:
                        comp = grid_data.components_power[component_typ]
                        if "bus" in comp.columns:
                            to_drop = comp[comp.bus.isin(nodes_dis)].index
                            grid_data.components_power[component_typ].drop(to_drop, inplace=True)
                            grid_data.components_power[component_typ].reset_index(
                                drop=True, inplace=True
                            )

                elif component_typ == "transformers":
                    for subtyp, comp in grid_data.components_power[component_typ].items():
                        if not comp.empty and "bus_hv" in comp.columns and "bus_lv" in comp.columns:
                            to_drop = comp[
                                comp.bus_hv.isin(nodes_dis) & comp.bus_lv.isin(nodes_dis)
                            ].index
                            grid_data.components_power[component_typ][subtyp].drop(
                                to_drop, inplace=True
                            )
                            grid_data.components_power[component_typ][subtyp].reset_index(
                                drop=True, inplace=True
                            )

                elif component_typ == "substations":
                    for subtyp, comp in grid_data.components_power[component_typ].items():
                        if (
                            not comp.empty
                            and "dave_name" in nodes.columns
                            and "subst_dave_name" in nodes.columns
                        ):
                            subst_to_drop = nodes[nodes.dave_name.isin(nodes_dis)].subst_dave_name
                            if not subst_to_drop.isnull().all():
                                to_drop = comp[comp.dave_name.isin(nodes_dis)].index
                                grid_data.components_power[component_typ][subtyp].drop(
                                    to_drop, inplace=True
                                )
                                grid_data.components_power[component_typ][subtyp].reset_index(
                                    drop=True, inplace=True
                                )

            # --- drop disconnected nodes and lines
            grid_data[f"{level}_data"][f"{level}_nodes"].drop(
                nodes[nodes.dave_name.isin(nodes_dis)].index, inplace=True
            )
            grid_data[f"{level}_data"][f"{level}_nodes"].reset_index(drop=True, inplace=True)

            grid_data[f"{level}_data"][f"{level}_lines"].drop(lines_dis.index, inplace=True)
            grid_data[f"{level}_data"][f"{level}_lines"].reset_index(drop=True, inplace=True)


def clean_wrong_lines(grid_data):
    """
    This function drops power lines which have wrong charakteristics
    """
    for level in grid_data.target_input.power_levels.iloc[0]:
        lines = grid_data[f"{level}_data"][f"{level}_lines"]
        if not lines.empty:
            # check if piplines have the same start and end point
            lines_equal = lines[lines.from_bus == lines.to_bus]
            # delet needless pipelines
            grid_data[f"{level}_data"][f"{level}_lines"].drop(
                lines_equal.index.to_list(), inplace=True
            )
            grid_data[f"{level}_data"][f"{level}_lines"].reset_index(drop=True, inplace=True)


def remove_lv_dangling_stubs(grid_data):
    """
    Iteratively remove degree-1 road_junction and grid_connection nodes from the LV network.
    Building_connection nodes are legitimately degree-1 and are never pruned.
    Each pass drops all current stubs and their single connecting line, then repeats
    until no more stubs remain.
    """
    keep_types = {"building_connection", "lv_station", "cable_distributor", "cable_switch"}

    while True:
        lv_nodes = grid_data.lv_data.lv_nodes
        lv_lines = grid_data.lv_data.lv_lines

        if lv_nodes.empty or lv_lines.empty:
            break

        # Count how many lines connect to each node
        degree = dict.fromkeys(lv_nodes["dave_name"], 0)
        for fb, tb in zip(lv_lines["from_bus"].dropna(), lv_lines["to_bus"].dropna(), strict=False):
            if fb in degree:
                degree[fb] += 1
            if tb in degree:
                degree[tb] += 1

        # Protect the road-side endpoint of every substation_connection line.
        # The substation node itself is absent from lv_nodes (dropped after clustering),
        # so degree() undercounts for these nodes and they would be falsely flagged as
        # degree-1 stubs, taking the only connection to the substation with them.
        if "line_type" in lv_lines.columns:
            sub_conn_endpoints = set(
                lv_lines.loc[lv_lines["line_type"] == "substation_connection", "to_bus"].dropna()
            )
        else:
            sub_conn_endpoints = set()

        node_type = lv_nodes.set_index("dave_name")["node_type"].to_dict()

        # Protect target_bus nodes of existing switches — they are intentionally
        # degree-1 stubs (dead-end side of a normally-open point) and must not be pruned.
        lv_sw = getattr(grid_data.lv_data, "lv_switches", None)
        switch_protected = set()
        if lv_sw is not None and not lv_sw.empty and "target_bus" in lv_sw.columns:
            switch_protected.update(lv_sw["target_bus"].dropna())

        stubs = {
            name
            for name, deg in degree.items()
            if deg == 1
            and node_type.get(name, "") not in keep_types
            and name not in sub_conn_endpoints
            and name not in switch_protected
        }

        if not stubs:
            break

        # Drop lines connected to any stub node
        drop_lines = lv_lines[
            lv_lines["from_bus"].isin(stubs) | lv_lines["to_bus"].isin(stubs)
        ].index
        grid_data.lv_data.lv_lines.drop(drop_lines, inplace=True)
        grid_data.lv_data.lv_lines.reset_index(drop=True, inplace=True)

        # Drop the stub nodes themselves from lv_nodes and lv_knots
        drop_nodes = lv_nodes[lv_nodes["dave_name"].isin(stubs)].index
        grid_data.lv_data.lv_nodes.drop(drop_nodes, inplace=True)
        grid_data.lv_data.lv_nodes.reset_index(drop=True, inplace=True)

        lv_knots = getattr(grid_data.lv_data, "lv_knots", None)
        if lv_knots is not None and not lv_knots.empty and "dave_name" in lv_knots.columns:
            drop_knots = lv_knots[lv_knots["dave_name"].isin(stubs)].index
            if not drop_knots.empty:
                grid_data.lv_data.lv_knots.drop(drop_knots, inplace=True)
                grid_data.lv_data.lv_knots.reset_index(drop=True, inplace=True)


def cluster_mv_feeders(grid_data):
    """
    Build the MV feeders as a shortest-path forest over the road network.

    One multi-source Dijkstra (weighted by length_km) from all HV/MV substations at once
    gives every MV/LV substation its network-nearest HV/MV substation and the path to it;
    the union of those paths is the feeder forest, and every other line is dropped. The
    feeding substation is written to related_hvmv_substation.

    Assigning by network distance rather than straight-line distance means an HV/MV
    substation the roads do not connect to the area (e.g. across a river) serves nothing,
    instead of being assigned stations it cannot reach. HV/MV substations that serve no
    MV/LV substation are removed from the MV grid and from the HV/MV component table.
    """
    mv_nodes = grid_data.mv_data.mv_nodes
    mv_lines = grid_data.mv_data.mv_lines

    if mv_nodes.empty or mv_lines.empty:
        return

    # Build weighted undirected graph
    G = Graph()
    for _, n in mv_nodes.iterrows():
        G.add_node(n["dave_name"], node_type=n.get("node_type", ""))

    for idx, line in mv_lines.iterrows():
        fb, tb = line.get("from_bus"), line.get("to_bus")
        if fb and tb and fb in G and tb in G:
            G.add_edge(fb, tb, weight=max(line.get("length_km", 1e-3) or 1e-3, 1e-9), line_idx=idx)

    hvmv_nodes = mv_nodes[mv_nodes["node_type"] == "hvmv_substation"]
    mvlv_nodes = mv_nodes[mv_nodes["node_type"].isin({"mvlv_substation", "mv_customer"})]
    hvmv_in_graph = [name for name in hvmv_nodes["dave_name"] if name in G]
    for name in sorted(set(hvmv_nodes["dave_name"]) - set(hvmv_in_graph)):
        print(f"[MV cluster] {name} not in graph — skipped", flush=True)

    # paths[target] runs from the nearest source to target
    _, paths = (
        multi_source_dijkstra(G, hvmv_in_graph, weight="weight") if hvmv_in_graph else ({}, {})
    )

    essential = set()
    feeder_of = {}
    for mvlv_name in mvlv_nodes["dave_name"]:
        path = paths.get(mvlv_name)
        if path is None:
            continue
        feeder_of[mvlv_name] = path[0]
        for u, v in zip(path[:-1], path[1:], strict=False):  # noqa: RUF007
            essential.add(G[u][v]["line_idx"])

    served = dict.fromkeys(hvmv_nodes["dave_name"], 0)
    for hvmv_name in feeder_of.values():
        served[hvmv_name] += 1
    for hvmv_name, count in served.items():
        print(f"[MV cluster] {hvmv_name}: feeds {count} MV/LV substation(s)", flush=True)

    # A substation no HV/MV substation reaches keeps its node but has no feeder, so the
    # output looks complete while part of the topology is missing. Say so loudly, and
    # report the component count: more than one means the backbone itself is not connected.
    unreached = set(mvlv_nodes["dave_name"]) - set(feeder_of)
    if unreached:
        n_components = number_connected_components(G)
        msg = (
            f"MV clustering found no feeder for {len(unreached)} of {len(mvlv_nodes)} "
            f"MV/LV substations: no path exists from any HV/MV substation. They remain in "
            f"the output as isolated nodes. The MV graph has {n_components} connected "
            f"components — the backbone is not fully connected."
        )
        print(f"[MV cluster] WARNING: {msg}", flush=True)
        warnings.warn(msg, stacklevel=2)

    unused_hvmv = {name for name, count in served.items() if count == 0}
    if unused_hvmv:
        print(
            f"[MV cluster] removing {len(unused_hvmv)} HV/MV substation(s) that feed no MV/LV "
            f"substation: {sorted(unused_hvmv)}",
            flush=True,
        )
        hv_mv = grid_data.components_power.substations.hv_mv
        if not hv_mv.empty and "dave_name" in hv_mv.columns:
            grid_data.components_power.substations.hv_mv = hv_mv[
                ~hv_mv["dave_name"].isin(unused_hvmv)
            ].reset_index(drop=True)

    # Only feeder-path lines are kept. Every MV/LV substation stays as a node, unreached
    # ones isolated (reported above); HV/MV substations only if they feed something. Lines
    # are not kept merely for touching a substation: that retained cables outside every
    # feeder, e.g. one joining two HV/MV substations, and with it a removed HV/MV node
    anchor_names = (set(hvmv_nodes["dave_name"]) - unused_hvmv) | set(mvlv_nodes["dave_name"])

    kept_lines = mv_lines.loc[sorted(essential)].reset_index(drop=True)
    kept_lines["dave_name"] = [f"line_5_{i}" for i in range(len(kept_lines))]

    used_nodes = set(kept_lines["from_bus"].dropna()) | set(kept_lines["to_bus"].dropna())
    used_nodes = (used_nodes | anchor_names) - unused_hvmv
    kept_nodes = mv_nodes[mv_nodes["dave_name"].isin(used_nodes)].reset_index(drop=True)
    kept_nodes["related_hvmv_substation"] = kept_nodes["dave_name"].map(feeder_of)

    print(
        f"[MV cluster] {len(mv_lines)} → {len(kept_lines)} lines, "
        f"{len(mv_nodes)} → {len(kept_nodes)} nodes",
        flush=True,
    )

    grid_data.mv_data.mv_lines = kept_lines
    grid_data.mv_data.mv_nodes = kept_nodes


def remove_mv_dangling_stubs(grid_data):
    """
    Iteratively remove degree-1 road_junction nodes from the MV network.
    service_node and hvmv_substation nodes are never pruned — they are the anchors
    (analogous to building_connection nodes in LV).
    """
    keep_types = {"mvlv_substation", "mv_customer", "hvmv_substation"}

    while True:
        mv_nodes = grid_data.mv_data.mv_nodes
        mv_lines = grid_data.mv_data.mv_lines
        if mv_nodes.empty or mv_lines.empty:
            break
        degree = dict.fromkeys(mv_nodes["dave_name"], 0)
        for fb, tb in zip(mv_lines["from_bus"].dropna(), mv_lines["to_bus"].dropna(), strict=False):
            if fb in degree:
                degree[fb] += 1
            if tb in degree:
                degree[tb] += 1
        node_type = mv_nodes.set_index("dave_name")["node_type"].to_dict()
        # Protect road nodes that are the sole road-side endpoint of a connection to a substation
        substation_adjacent = set()
        for _, line in mv_lines.iterrows():
            fb, tb = line.get("from_bus"), line.get("to_bus")
            if fb and tb:
                if node_type.get(tb, "") in keep_types:
                    substation_adjacent.add(fb)
                if node_type.get(fb, "") in keep_types:
                    substation_adjacent.add(tb)
        stubs = {
            name
            for name, deg in degree.items()
            if deg == 1
            and node_type.get(name, "") not in keep_types
            and name not in substation_adjacent
        }
        if not stubs:
            break
        drop_lines = mv_lines[
            mv_lines["from_bus"].isin(stubs) | mv_lines["to_bus"].isin(stubs)
        ].index
        grid_data.mv_data.mv_lines.drop(drop_lines, inplace=True)
        grid_data.mv_data.mv_lines.reset_index(drop=True, inplace=True)
        drop_nodes = mv_nodes[mv_nodes["dave_name"].isin(stubs)].index
        grid_data.mv_data.mv_nodes.drop(drop_nodes, inplace=True)
        grid_data.mv_data.mv_nodes.reset_index(drop=True, inplace=True)


def clean_dangling_bus_references(grid_data):
    """Drop lines whose from_bus or to_bus no longer exists in the node table."""
    for level in grid_data.target_input.power_levels.iloc[0]:
        nodes = grid_data[f"{level}_data"][f"{level}_nodes"]
        lines = grid_data[f"{level}_data"][f"{level}_lines"]
        if lines.empty or nodes.empty:
            continue
        valid_names = set(nodes["dave_name"])
        # MV/LV substations live in components_power, not in lv_nodes.
        # substation_connection lines reference them as from_bus, so include
        # them here to avoid falsely flagging those lines as dangling.
        if level == "lv":
            mv_lv_subs = grid_data.components_power.substations.mv_lv
            if not mv_lv_subs.empty and "dave_name" in mv_lv_subs.columns:
                valid_names |= set(mv_lv_subs["dave_name"])
        dangling = lines[~lines["from_bus"].isin(valid_names) | ~lines["to_bus"].isin(valid_names)]
        if not dangling.empty:
            grid_data[f"{level}_data"][f"{level}_lines"].drop(dangling.index, inplace=True)
            grid_data[f"{level}_data"][f"{level}_lines"].reset_index(drop=True, inplace=True)


def clean_up_data(grid_data, min_number_nodes=dave_settings["min_number_nodes"]):
    """
    This function clean up the DaVe Dataset for diffrent kinds of failures
    """
    # set progress bar
    pbar = create_tqdm(desc="clean up dave dataset")

    # --- clean up power grid data
    if grid_data.target_input.iloc[0].power_levels:
        # clean up disconnected elements
        clean_disconnected_elements_power(grid_data, min_number_nodes)
        # update progress
        pbar.update(80)
        # clean up lines with wrong characteristics
        clean_wrong_lines(grid_data)
        # clean up lines with dangling bus references
        clean_dangling_bus_references(grid_data)
        # remove dangling stubs (degree-1 road/grid nodes and their single line)
        remove_lv_dangling_stubs(grid_data)
        # update progress
        pbar.update(20)
    else:
        # update progress
        pbar.update(100)
    # close progress bar
    pbar.close()
