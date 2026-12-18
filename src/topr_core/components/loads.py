# Copyright (c) 2022-2024 by Fraunhofer Institute for Energy Economics and Energy System Technology (IEE)
# Kassel and individual contributors (see AUTHORS file for details).
# All rights reserved.
# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.


from math import acos
from math import sin

from geopandas import GeoDataFrame
from pandas import Series
from pandas import concat

from topr_core.progressbar import create_tqdm
from topr_core.settings import dave_settings
from topr_core.toolbox import intersection_with_area
from topr_core.toolbox import voronoi


def get_household_power(consumption_data, household_size):
    """
    This function calculates the active and reactive power consumption for a given houshold size
    based on the consumption data for a year

    INPUT:
        **consumption_data** (Dict) - consumption data for germany from topr internal datapool
        **household_size** (int) - size of the houshold between 1 and 5 person
    """
    # set power factor
    household_consumption = consumption_data["household_consumptions"][
        consumption_data["household_consumptions"]["Personen pro Haushalt"] == household_size
    ]
    p_mw = (household_consumption.iloc[0]["Durchschnitt  [kwh/a]"] / 1000) / dave_settings[
        "h_per_a"
    ]
    q_mvar = (
        p_mw
        * sin(acos(dave_settings["cos_phi_residential"]))
        / dave_settings["cos_phi_residential"]
    )
    return p_mw, q_mvar


def create_lv_peak_loads(grid_data):
    """
    One LV load per building connection, at that building's share of its subgrid's peak.

    The installed peak of a building (peak_kw: households x peak_load_household_kw, or
    floor area x the peak density of its use for the others, see
    aggregation.estimate_building_peaks) is scaled by the coincidence factor of its category
    over its whole subgrid (aggregation.group_coincidence): g of the households behind the
    MV/LV transformer for a residential building, g of the subgrid's commercial or public
    buildings for one of those. A subgrid's loads therefore add up to the coincident load its
    transformer was sized for, so a load flow on the exported model is the peak situation
    the grid was designed for. Cables near the end of a feeder carry fewer households than
    the whole subgrid, so their coincident load, and loading, is somewhat understated.

    The power factor is cos_phi_residential for every load, matching the sizing.
    """
    from topr_core.analysis.aggregation import group_coincidence
    from topr_core.analysis.aggregation import load_category

    nodes = grid_data.lv_data.lv_nodes
    bc = nodes[nodes["node_type"] == "building_connection"]
    if bc.empty or "peak_kw" not in bc.columns:
        return
    # a building outside every subgrid is diversified only against itself
    seg = bc["segment_id"] if "segment_id" in bc.columns else None
    g = group_coincidence(bc, seg)
    cos_phi = dave_settings["cos_phi_residential"]
    p_mw = bc["peak_kw"].fillna(0.0) * g / 1000
    if "n_households" in bc.columns:
        n_hh = bc["n_households"].fillna(0)
    else:
        n_hh = Series(0, index=bc.index)
    loads = GeoDataFrame(
        {
            "bus": bc["dave_name"],
            "p_mw": p_mw,
            "q_mvar": p_mw * sin(acos(cos_phi)) / cos_phi,
            "landuse": load_category(bc),
            "n_households": n_hh,
            "peak_kw_installed": bc["peak_kw"],
            "coincidence_factor": g,
            "voltage_level": 7,
        },
        geometry=bc.geometry,
        crs=nodes.crs,
    )
    loads = loads[loads["p_mw"] > 0]
    grid_data.components_power.loads = concat(
        [grid_data.components_power.loads, loads], ignore_index=True
    )


def create_mv_customer_loads(grid_data):
    """
    One MV load per customer station, at its building's own coincident peak.

    The load sits on the station's MV node; the customer's transformer is the customer's own,
    behind the meter. The power factor is cos_phi_residential, as for the LV loads. In an MV
    run that also estimates loads from landuse, a customer's demand is counted by its
    landuse area as well.
    """
    from topr_core.components.substations import mv_customers

    customers = mv_customers(grid_data)
    if customers.empty:
        return
    cos_phi = dave_settings["cos_phi_residential"]
    p_mw = customers["sim_kw"] / 1000
    n_hh = customers["n_households"].fillna(0)
    loads = GeoDataFrame(
        {
            "bus": customers["dave_name"],
            "p_mw": p_mw,
            "q_mvar": p_mw * sin(acos(cos_phi)) / cos_phi,
            "landuse": n_hh.gt(0).map({True: "residential", False: "commercial"}),
            "n_households": n_hh,
            "peak_kw_installed": customers["peak_kw"],
            "voltage_level": 5,
        },
        geometry=customers.geometry,
        crs=customers.crs,
    )
    grid_data.components_power.loads = concat(
        [grid_data.components_power.loads, loads], ignore_index=True
    )


def create_loads(grid_data):
    """
    This function creates loads by osm landuse polygons in the target area an assigne them to a
    suitable node on the considered voltage level by voronoi analysis
    """
    # set progress bar
    pbar = create_tqdm(desc="create electrical loads")

    # define avarage load values
    residential_load = dave_settings["residential_load"]
    industrial_load = dave_settings["industrial_load"]
    commercial_load = dave_settings["commercial_load"]
    # set power factor for loads
    cos_phi_residential = dave_settings["cos_phi_residential"]
    cos_phi_industrial = dave_settings["cos_phi_industrial"]
    cos_phi_commercial = dave_settings["cos_phi_commercial"]
    # define power_levels
    power_levels = grid_data.target_input.power_levels[0]
    # create loads on grid level 7 (LV)
    if "lv" in power_levels and not grid_data.lv_data.lv_nodes.empty:
        create_lv_peak_loads(grid_data)
        pbar.update(90)

    # create loads for MV level (grid level 6)
    elif "mv" in power_levels and not grid_data.components_power.transformers.mv_lv.empty:
        # loads assigned to the nearest mv/lv-transformer
        voronoi_polygons = voronoi(
            grid_data.components_power.transformers.mv_lv[["dave_name", "geometry"]]
        )
        trafos = grid_data.components_power.transformers.mv_lv
        voltage_level = 6
        # update progress
        pbar.update(10)
        # --- create loads for the lowest considered voltage level
        # filter landuses which are within the voronoi regions
        intersection = intersection_with_area(
            grid_data.landuse, voronoi_polygons, remove_columns=False
        )
        intersection.drop(columns=["area_km2"], inplace=True)
        # calculate area from intersected polygons
        intersection_3035 = intersection.to_crs(dave_settings["crs_meter"])
        intersection["area_km2"] = intersection_3035.area / 1e06
        # --- calculate consumption for the diffrent landuses in every single voronoi polygon
        # create list of all diffrent connection transformers
        trafo_names = list(set(intersection.dave_name))
        trafo_names.sort()
        # update progress
        pbar.update(10)
        # iterate trough diffrent transformers and calulate the diffrent landuse consumptions
        for trafo_name in trafo_names:
            # search trafo bus
            trafo = trafos[trafos.dave_name == trafo_name].iloc[0]
            landuse_polygons = intersection[intersection.dave_name == trafo_name]
            # categorize landuse polygons and add to grid_data
            for loadtype in ["residential", "industrial", "commercial"]:
                if loadtype == "residential":
                    residential_polygons = landuse_polygons[
                        landuse_polygons.landuse == "residential"
                    ]
                    area = residential_polygons.area_km2.sum()
                    p_mw = residential_load * area
                    q_mvar = p_mw * sin(acos(cos_phi_residential)) / cos_phi_residential
                elif loadtype == "industrial":
                    industrial_polygons = landuse_polygons[landuse_polygons.landuse == "industrial"]
                    area = industrial_polygons.area_km2.sum()
                    p_mw = industrial_load * area
                    q_mvar = p_mw * sin(acos(cos_phi_industrial)) / cos_phi_industrial
                elif loadtype == "commercial":
                    commercial_polygons = landuse_polygons[
                        landuse_polygons.landuse.isin(["commercial", "retail"])
                    ]
                    area = commercial_polygons.area_km2.sum()
                    p_mw = commercial_load * area
                    q_mvar = p_mw * sin(acos(cos_phi_commercial)) / cos_phi_commercial
                if p_mw != 0:
                    load_df = GeoDataFrame(
                        {
                            "bus": trafo.bus_lv,
                            "p_mw": p_mw,
                            "q_mvar": q_mvar,
                            "landuse": loadtype,
                            "trafo_name": trafo_name,
                            "area_km2": area,
                            "voltage_level": [voltage_level],
                            "geometry": trafo.geometry,
                        }
                    )
                    grid_data.components_power.loads = concat(
                        [grid_data.components_power.loads, load_df],
                        ignore_index=True,
                    )
            # update progress
            pbar.update(79.8 / len(trafo_names))
    # customer stations carry their load on their MV node in any run that has them: an LV
    # run, which created them, or a separate MV run, which read them with mv_customer_file
    create_mv_customer_loads(grid_data)
    # add dave name
    if not grid_data.components_power.loads.empty:
        grid_data.components_power.loads.insert(
            0,
            "dave_name",
            grid_data.components_power.loads.apply(
                lambda x: f"load_{x.voltage_level}_{x.name}", axis=1
            ),
        )
    # close progress bar
    pbar.close()
