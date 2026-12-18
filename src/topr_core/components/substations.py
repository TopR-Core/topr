# Copyright (c) 2022-2024 by Fraunhofer Institute for Energy Economics and Energy System Technology (IEE)
# Kassel and individual contributors (see AUTHORS file for details).
# All rights reserved.
# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.


import warnings
from pathlib import Path

import geopandas as gpd
from pandas import Series
from pandas import concat
from shapely import union_all

from topr_core.datapool.oep_request import oep_request
from topr_core.settings import dave_settings
from topr_core.toolbox import voronoi


def create_hv_mv_substations(grid_data):
    """
    This function requests data for the hv/mv substations if there not already
    included in grid data
    """
    custom_path = getattr(grid_data, "hvmv_substation_file", None)

    # --- Path 1: user provided a custom GeoJSON file — use it directly
    if custom_path is not None:
        hvmv_substations = gpd.read_file(custom_path)
        hvmv_substations.reset_index(drop=True, inplace=True)
        hvmv_substations.rename(columns={"id": "ego_subst_id"}, inplace=True)
        hvmv_substations["voltage_level"] = 4
        if "dave_name" not in hvmv_substations.columns:
            hvmv_substations.insert(
                0, "dave_name", Series([f"substation_4_{x}" for x in hvmv_substations.index])
            )
        # reproject rather than relabel: a file in e.g. EPSG:25832 would otherwise keep its
        # metre coordinates under a lon/lat label. A file without a CRS is taken as lon/lat
        if hvmv_substations.crs is None:
            hvmv_substations.set_crs(dave_settings["crs_main"], inplace=True)
        else:
            hvmv_substations.to_crs(dave_settings["crs_main"], inplace=True)
        grid_data.components_power.substations.hv_mv = hvmv_substations.copy()
        return hvmv_substations

    # --- Path 2: nothing loaded yet — fetch from OEP and select relevant substations
    if grid_data.components_power.substations.hv_mv.empty:
        hvmv_substations, meta_data = oep_request(
            table="ego_dp_hvmv_substation"
        )  # take polygon for full area
        # add meta data
        if (
            bool(meta_data)
            and f"{meta_data['Main'].Titel.loc[0]}" not in grid_data.meta_data.keys()
        ):
            grid_data.meta_data[f"{meta_data['Main'].Titel.loc[0]}"] = meta_data
        hvmv_substations.rename(
            columns={
                "version": "ego_version",
                "subst_id": "ego_subst_id",
                "voltage": "voltage_kv",
                "ags_0": "Gemeindeschluessel",
            },
            inplace=True,
        )
        # convert polygon geometry to centroid as representative point
        hvmv_substations["geometry"] = hvmv_substations.geometry.centroid
        # user override: use specific substation IDs if provided
        if getattr(grid_data, "hvmv_substation_ids", None) is not None:
            hvmv_substations = hvmv_substations[
                hvmv_substations["ego_subst_id"].isin(grid_data.hvmv_substation_ids)
            ].copy()
        else:
            # default: Voronoi-based selection — build service territories from all German
            # substations and keep those whose territory overlaps the target area
            hvmv_substations["dave_name"] = hvmv_substations["ego_subst_id"].astype(str)
            voronoi_polygons = voronoi(hvmv_substations[["dave_name", "geometry"]])
            hvmv_substations.drop(columns=["dave_name"], inplace=True)
            target_geom = union_all(grid_data.area.to_crs(dave_settings["crs_main"]).geometry)
            serving_ids = (
                voronoi_polygons[voronoi_polygons.intersects(target_geom)]["dave_name"]
                .astype(int)
                .tolist()
            )
            hvmv_substations = hvmv_substations[
                hvmv_substations["ego_subst_id"].isin(serving_ids)
            ].copy()
        if not hvmv_substations.empty:
            hvmv_substations["voltage_level"] = 4
            hvmv_substations.reset_index(drop=True, inplace=True)
            hvmv_substations.insert(
                0,
                "dave_name",
                Series([f"substation_4_{x}" for x in hvmv_substations.index]),
            )
            hvmv_substations.set_crs(dave_settings["crs_main"], inplace=True)
            grid_data.components_power.substations.hv_mv = concat(
                [
                    grid_data.components_power.substations.hv_mv,
                    hvmv_substations,
                ]
            )
    else:
        # --- Path 3: already populated (e.g. by a prior LV run) — reuse as-is
        hvmv_substations = grid_data.components_power.substations.hv_mv.copy()
    return hvmv_substations


def create_mv_lv_substations(grid_data):
    """
    This function requests data for the mv/lv substations if there not already
    included in grid data
    """
    custom_path = getattr(grid_data, "mvlv_substation_file", None)

    # --- Path 1: user provided a custom GeoJSON file — use it directly, unless an earlier
    # step of this run already placed the stations: in a combined LV + MV run, LV runs first
    # and its final table (relocated positions, segment_id) is what MV has to connect
    if custom_path is not None and grid_data.components_power.substations.mv_lv.empty:
        mvlv_substations = gpd.read_file(custom_path)
        mvlv_substations.reset_index(drop=True, inplace=True)
        mvlv_substations.rename(columns={"id": "ego_subst_id"}, inplace=True)
        mvlv_substations["voltage_level"] = 6
        if "dave_name" not in mvlv_substations.columns:
            mvlv_substations.insert(
                0, "dave_name", Series([f"substation_6_{x}" for x in mvlv_substations.index])
            )
        # reproject rather than relabel: a file in e.g. EPSG:25832 would otherwise keep its
        # metre coordinates under a lon/lat label. A file without a CRS is taken as lon/lat
        if mvlv_substations.crs is None:
            mvlv_substations.set_crs(dave_settings["crs_main"], inplace=True)
        else:
            mvlv_substations.to_crs(dave_settings["crs_main"], inplace=True)
        grid_data.components_power.substations.mv_lv = mvlv_substations.copy()
        return mvlv_substations

    # --- Path 2: nothing loaded yet. The stations come from the LV level (OSM plus synthetic
    # ones, as the paper describes); an MV-only run cannot place them on its own
    if grid_data.components_power.substations.mv_lv.empty:
        raw = grid_data.target_input.power_levels
        levels = [
            str(level).lower() for sub in raw for level in (sub if isinstance(sub, list) else [sub])
        ]
        if "lv" not in levels:
            raise ValueError(
                "An MV-only run needs the MV/LV substations: run the LV level first, in the same "
                "run (power_levels=['lv', 'mv']) or separately, and pass its "
                "substations_mv_lv.geojson as mvlv_substation_file."
            )
        warnings.warn(
            "The LV level placed no MV/LV substation in this area; the MV grid connects none.",
            stacklevel=2,
        )
        mvlv_substations = grid_data.components_power.substations.mv_lv.copy()
    else:
        # --- Path 3: already populated (e.g. by a prior MV or LV run) — reuse as-is
        mvlv_substations = grid_data.components_power.substations.mv_lv.copy()
    return mvlv_substations


def create_mv_customer_stations(grid_data):
    """
    Connect the largest customers to the MV grid through a customer station of their own.

    A building whose own coincident peak (installed peak_kw x g of its own households, one
    unit for a commercial building) exceeds mv_customer_min_kw leaves the LV grid: its
    building connection and service line are removed, so no LV station is placed or sized
    for it, and a customer station takes its place at the building's connection point. The
    MV step connects it like an MV/LV station; its load sits on its MV node, the customer's
    own transformer being behind the meter.

    Needs peak_kw on the building connections (estimate_building_peaks) and must run before
    any LV station is placed.
    """
    from topr_core.analysis.aggregation import own_coincident_kw

    threshold = dave_settings["mv_customer_min_kw"]
    nodes, lines = grid_data.lv_data.lv_nodes, grid_data.lv_data.lv_lines
    if threshold is None or nodes.empty or "peak_kw" not in nodes.columns:
        return
    bc = nodes[nodes["node_type"] == "building_connection"]
    own_kw = own_coincident_kw(bc)
    big = bc[own_kw > threshold]
    if big.empty:
        return
    customers = gpd.GeoDataFrame(
        {
            "building_node": big["dave_name"],
            "building": big.get("building"),
            "peak_kw": big["peak_kw"],
            "n_households": big.get("n_households", Series(0, index=big.index)),
            "sim_kw": own_kw[big.index],
        },
        geometry=big.geometry,
        crs=nodes.crs,
    ).reset_index(drop=True)
    # the building's name, where OSM has one, makes the station recognisable
    buildings = concat([grid_data.buildings.residential, grid_data.buildings.commercial])
    if "name" in buildings.columns:
        named = gpd.sjoin_nearest(
            customers[["geometry"]].to_crs(dave_settings["crs_meter"]),
            buildings[["name", "geometry"]].to_crs(dave_settings["crs_meter"]),
            how="left",
            max_distance=2,
        )
        customers["name"] = named[~named.index.duplicated()]["name"]
    customers.insert(0, "dave_name", [f"mv_customer_{i}" for i in customers.index])
    customers["voltage_level"] = 6
    customers["source"] = "building"
    grid_data.components_power.substations.mv_customer = customers
    gone = set(big["dave_name"])
    grid_data.lv_data.lv_nodes = nodes[~nodes["dave_name"].isin(gone)]
    grid_data.lv_data.lv_lines = lines[~(lines["from_bus"].isin(gone) | lines["to_bus"].isin(gone))]
    print(
        f"[LV] {len(customers)} building(s) above {threshold} kW connected to MV through a "
        f"customer station ({customers.sim_kw.sum() / 1000:.1f} MW)",
        flush=True,
    )


def mv_customers(grid_data):
    """The customer stations; empty for a dataset saved before they existed."""
    return getattr(grid_data.components_power.substations, "mv_customer", gpd.GeoDataFrame([]))


def mv_customer_nodes(grid_data):
    """The MV node of every customer station, named after the station."""
    customers = mv_customers(grid_data)
    if customers.empty:
        return customers
    nodes = customers[["dave_name", "geometry"]].copy().to_crs(dave_settings["crs_main"])
    nodes["node_type"] = "mv_customer"
    nodes["voltage_level"] = 5
    nodes["voltage_kv"] = dave_settings["mv_voltage"]
    nodes["source"] = "building"
    return nodes


def add_mv_customer_nodes(grid_data):
    """Add the customer stations' MV nodes to mv_nodes, for a run without an MV grid."""
    nodes = mv_customer_nodes(grid_data)
    if not nodes.empty:
        grid_data.mv_data.mv_nodes = concat([grid_data.mv_data.mv_nodes, nodes], ignore_index=True)


def read_mv_customer_stations(grid_data):
    """Read the customer stations of a separate LV run (mv_customer_file), if none exist yet."""
    path = getattr(grid_data, "mv_customer_file", None)
    # an LV run without customer stations writes no file
    if path is None or not Path(path).exists():
        return
    if not mv_customers(grid_data).empty:
        return
    customers = gpd.read_file(path)
    if customers.crs is None:
        customers.set_crs(dave_settings["crs_main"], inplace=True)
    grid_data.components_power.substations.mv_customer = customers.to_crs(dave_settings["crs_main"])
