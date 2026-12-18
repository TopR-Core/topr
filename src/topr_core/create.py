# Copyright (c) 2022-2024 by Fraunhofer Institute for Energy Economics and Energy System Technology (IEE)
# Kassel and individual contributors (see AUTHORS file for details).
# All rights reserved.
# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.


from os import environ
from os import name as osname
from pathlib import Path
from timeit import default_timer
from warnings import catch_warnings
from warnings import simplefilter

environ["USE_PYGEOS"] = "0"  # use shapely 2.0 instead of pygeos at geopandas

# imports from dave
from topr_core.analysis.aggregation import aggregate_lv_loads
from topr_core.analysis.aggregation import cable_length_km
from topr_core.archiv_io import from_archiv
from topr_core.archiv_io import to_archiv
from topr_core.components.loads import create_loads
from topr_core.components.substations import add_mv_customer_nodes
from topr_core.components.transformers import create_transformers
from topr_core.converter.create_pandapower import create_pandapower
from topr_core.dave_structure import create_empty_dataset
from topr_core.geography.osm_data import road_junctions
from topr_core.geography.target_area import target_area
from topr_core.io.file_io import to_geojson
from topr_core.io.file_io import to_gpkg
from topr_core.io.file_io import to_hdf
from topr_core.io.file_io import to_json
from topr_core.model_utils import clean_up_data
from topr_core.settings import dave_settings
from topr_core.toolbox import create_interim_area
from topr_core.topology.low_voltage import create_lv_topology
from topr_core.topology.medium_voltage import create_mv_topology


def format_input_levels(power_levels):
    """
    Normalise MV/LV level inputs.
    """
    # set level inputs to lower strings
    power_levels = list(map(str.lower, power_levels))
    unknown = sorted(set(power_levels) - {"lv", "mv", "all"})
    if unknown or ("all" in power_levels and len(power_levels) > 1):
        raise ValueError(
            f"Unknown power_levels {unknown or power_levels}: TopR builds 'lv', 'mv', both "
            "(['lv', 'mv']) or 'all' on its own."
        )
    # convert input value 'ALL'
    if power_levels == ["all"]:
        power_levels = ["mv", "lv"]
    # sort level inputs. LV runs first: it places the MV/LV substations (OSM + greenfield),
    # which the MV step then connects.
    order_power = ["lv", "mv"]
    power_sort = sorted(map(order_power.index, power_levels))
    return [order_power[x] for x in power_sort]


def _check_request(power_levels, geodata):
    """Stop a run that would build and download nothing."""
    if not power_levels and not geodata:
        raise ValueError(
            "Nothing to build: pass power_levels (['lv'], ['mv'] or ['lv', 'mv']), or geodata "
            "(e.g. ['roads', 'buildings']) to download the area's data only."
        )


def geo_info_needs(power_levels, loads):
    """
    This function decides which geographical informations are necessary for the different grid
    levels
    """
    if "lv" in power_levels:
        roads, buildings, landuse = True, True, True
    elif "mv" in power_levels:
        roads, buildings = True, False  # roads needed for MV line routing
        landuse = bool(loads)  # landuse is needed for load calculation
    else:
        roads, buildings = False, False
        landuse = bool(loads and power_levels)  # landuse is needed for load calculation
    return roads, buildings, landuse


def save_dataset_to_archiv(grid_data):
    """
    This function saves the dave dataset in the own archiv.
    Hint: datasets based on own area definitions will not be saved
    """
    print("Save DaVe dataset to archiv")
    print("----------------------------------")
    # check if archiv folder exists otherwise create one
    archiv_dir = Path(dave_settings["dave_dir"]) / "datapool" / "dave_archiv"
    if not Path(archiv_dir).exists():
        Path(archiv_dir).mkdir(parents=True)
    with catch_warnings():
        # filter warnings because of the PerformanceWarning from pytables at the geometry type
        simplefilter("ignore")
        # save dataset to archiv
        to_archiv(grid_data)


def save_dataset_to_user_folder(grid_data, output_format, output_folder, filename, save_data):
    """
    This function saves the DAVE dataset to an output folder.

    Input:
        **grid_data** (attrdict) - dave attrdict with empty tables
        **output_format** (string, default 'json') - this parameter defines the output format. \
            Available formats are currently: 'json', 'hdf' and 'gpkg' \n
        **output_folder** (string, default user desktop) - absolute path to the folder where the \
            generated data should be saved. if for this path no folder exists, dave will be \
                create one \n
        **save_data** (boolean, default True) - if true, the resulting data will stored in a \
            local folder
    OUTPUT:
        **grid_data** (attrdict) - grid_data as a attrdict in dave structure \n
    """
    if save_data:
        with catch_warnings():
            # filter warnings because of the PerformanceWarning from pytables at the geometry type
            simplefilter("ignore")
            # check operating system
            if osname == "nt":
                output_folder = f"{output_folder}\\"
            elif osname == "posix":
                output_folder = f"{output_folder}/"

            if output_format == "json":
                to_json(
                    grid_data,
                    file_path=f"{output_folder}{filename}.json",
                )
            elif output_format == "hdf":
                to_hdf(
                    grid_data,
                    file_path=f"{output_folder}{filename}.h5",
                )
            elif output_format == "gpkg":
                to_gpkg(
                    grid_data,
                    file_path=f"{output_folder}{filename}.gpkg",
                )
            elif output_format == "geojson":
                to_geojson(
                    grid_data,
                    file_path=f"{output_folder}{filename}",
                )


def fetch_geodata_only(
    postalcode=None,
    town_name=None,
    federal_state=None,
    nuts_region=None,
    own_area=None,
    geodata=None,
    power_levels=None,
    loads=True,
    area_type=None,
):
    """Run only the OSM/OEP data-collection stage of the pipeline and return a
    populated grid_data. Intended for sensitivity sweeps and other repeated
    runs on the same area: fetch once here, then pass the result as
    ``precomputed_grid_data=deepcopy(shared)`` to :func:`create_grid` for each
    parameter configuration to skip Overpass queries entirely.
    """
    grid_data = create_empty_dataset()
    grid_data.area_type = area_type

    if power_levels is None:
        power_levels = []
    power_levels = format_input_levels(power_levels)

    if geodata is None:
        geodata = []
    else:
        geodata = list(map(str.lower, geodata))
    roads_l, buildings_l, landuse_l = geo_info_needs(power_levels, loads)
    _check_request(power_levels, geodata)
    target_area(
        grid_data,
        power_levels=power_levels,
        postalcode=postalcode,
        town_name=town_name,
        federal_state=federal_state,
        nuts_region=nuts_region,
        own_area=own_area,
        buffer=0,
        roads=bool("roads" in geodata or "all" in geodata or roads_l),
        buildings=bool("buildings" in geodata or "all" in geodata or buildings_l),
        landuse=bool("landuse" in geodata or "all" in geodata or landuse_l),
        railways=bool("railways" in geodata or "all" in geodata),
        waterways=bool("waterways" in geodata or "all" in geodata),
    )
    return grid_data


def create_grid(
    postalcode=None,
    town_name=None,
    federal_state=None,
    nuts_region=None,
    own_area=None,
    geodata=None,
    power_levels=None,
    convert_power=None,
    opt_model=False,
    combine_areas=None,
    transformers=True,
    loads=True,
    output_folder=dave_settings["dave_output_dir"],
    filename="dave_dataset",
    output_format="json",
    save_data=True,
    hvmv_substation_ids=None,
    hvmv_substation_file=None,
    mvlv_substation_file=None,
    mv_customer_file=None,
    lv_operation=None,
    households=None,
    area_type=None,
    threshold_fraction: float | None = None,
    radius_m: float | None = None,
    hc_min: float | None = None,
    hc_max: float | None = None,
    csv_suffix: str = "",
    precomputed_grid_data=None,
):
    """
    The main function of TopR: generates medium- and low-voltage grid models for the target area

    INPUT:
        One of these parameters must be set: \n
        **postalcode** (List of strings) - numbers of the target postalcode areas. it could also \
            be choose ['ALL'] for all postalcode areas in germany \n
        **town_name** (List of strings) - names of the target towns it could also be choose \
            ['ALL'] for all citys in germany \n
        **federal_state** (List of strings) - names of the target federal states it could also be \
            choose ['ALL'] for all federal states in germany \n
        **nuts_region** (tuple(List of strings, string)) - this tuple includes first a list of the \
            target nuts regions codes (independent from nuts level). It could also be choose ['ALL'] \
            for all nuts regions in europe. The second tuple parameter defines the nuts \
            year as string. The year options are 2013, 2016 and 2021. \n
        **own_area** (string / Polygon) - First Option for this parameter is to hand over a string \
            which could be the absolute path to a geographical file (.shp or .geojson) which \
            includes own target area (e.g. "C:/Users/name/test/test.shp") or a JSON string with \
            the area information. The second option is to hand over a shapely Polygon which defines \
            the area \n

    OPTIONAL:
        **geodata** (list, default None) - this parameter defines which geodata should be considered.\
            options: 'roads','buildings','landuse', 'railways', 'waterways', []. \
                there could be choose: one/multiple geoobjects or 'ALL' \n
        **power_levels** (list, default None) - this parameter defines which power levels should be \
            considered. options: 'mv', 'lv', []. there could be choose: one/both level(s) or \
                'ALL' \n
        **convert_power** (list, default None) - this parameter defines in witch formats the power \
            grid data should be converted. Available formats are currently: 'pandapower' \n
        **opt_model** (boolean, default True) - if this value is true dave will be use the optimal \
            power flow calculation to get no boundary violations. Currently a experimental feature \
                and only available for pandapower \n
        **combine_areas** (list, default None) - this parameter defines on which power levels not \
            connected areas should combined. options: 'EHV','HV','MV','LV', [] \n
        **transformers** (boolean, default True) - if true, transformers are added to the grid \
            model \n
        **loads** (boolean, default True) - if true, loads are added to the grid model \n
        **output_folder** (string, default user desktop) - absolute path to the folder where the \
            generated data should be saved. if for this path no folder exists, dave will be \
                create one \n
        **output_format** (string, default 'json') - this parameter defines the output format. \
            Available formats are currently: 'json', 'hdf' and 'gpkg' \n
        **filename** (string, default 'dave_dataset') - this parameter defines the name of the \
            output file
        **save_data** (boolean, default True) - if true, the resulting data will stored in a \
            local folder
        **threshold_fraction** (float, default None) - share of a cable's rated current a LV \
            feeder is planned to carry before it is split onto a further outgoing cable. If \
            None, the setting 'lv_line_threshold_fraction' (0.70) is read at call time. The \
            thermal limit used is 'lv_line_max_i_ka' * threshold_fraction, so 0.70 of 0.270 kA \
            gives 189 A. Lower values split more feeders
        **lv_operation** (str, default None) - how the LV grid is operated: 'radial' (the \
            default, as most German DSOs) or 'meshed', most stations meshed with neighbours \
            through closed ties, as a normally-meshed DSO (see docs/lv_structure.rst). If \
            None, the setting 'lv_operation' is read
        **households** (str, default None) - how many private households live in each \
            residential building: 'zensus' (the 2022 census per 100 m cell, shared among the \
            cell's buildings by floor area) or 'osm' (estimated from the building's floor \
            area and tag). If None, the setting 'households' is read
        **mv_customer_file** (str, default None) - the substations_mv_customer.geojson of a \
            separate LV run, for an MV run that connects its customer stations

    OUTPUT:
        **grid_data** (attrdict) - grid_data as a attrdict in dave structure \n
        **net_power** - the pandapower net, if convert_power includes 'pandapower' \n

    EXAMPLE:
        from topr_core.create import create_grid

        grid_data = create_grid(postalcode=['53604'], power_levels=['LV', 'MV'])

    """
    # start runtime
    _start_time = default_timer()

    # create dave output folder for DaVe dataset, plotting and converted model
    if save_data:
        if not Path(output_folder).exists():
            Path(output_folder).mkdir(parents=True)

    # create empty datastructure (or reuse a pre-fetched one to skip OSM queries)
    if precomputed_grid_data is not None:
        grid_data = precomputed_grid_data
    else:
        grid_data = create_empty_dataset()
    grid_data.hvmv_substation_ids = hvmv_substation_ids
    grid_data.hvmv_substation_file = hvmv_substation_file
    grid_data.mvlv_substation_file = mvlv_substation_file
    # an LV run's substations_mv_customer.geojson, for an MV run made separately
    grid_data.mv_customer_file = mv_customer_file
    # "radial" or "meshed", see lv_operation in settings.py
    grid_data.lv_operation = lv_operation or dave_settings["lv_operation"]
    # "zensus" or "osm", see households in settings.py
    grid_data.households = households or dave_settings["households"]
    grid_data.area_type = area_type
    grid_data.output_folder = output_folder

    # format level inputs
    if power_levels is None:
        power_levels = []
    power_levels = format_input_levels(power_levels)
    if combine_areas is None:
        combine_areas = []
    else:
        combine_areas = list(map(str.lower, combine_areas))

    # create geographical informations
    if geodata is None:
        geodata = []
    else:
        geodata = list(map(str.lower, geodata))
    roads_l, buildings_l, landuse_l = geo_info_needs(power_levels, loads)
    _check_request(power_levels, geodata)
    if precomputed_grid_data is not None:
        # Skip OSM fetch entirely — the caller has already populated grid_data
        # with roads/buildings/landuse/etc via a prior target_area() call.
        # `file_exists=False` keeps the downstream topology loop enabled.
        file_exists, file_name = False, filename
    else:
        file_exists, file_name = target_area(
            grid_data,
            power_levels=power_levels,
            postalcode=postalcode,
            town_name=town_name,
            federal_state=federal_state,
            nuts_region=nuts_region,
            own_area=own_area,
            buffer=0,
            roads=bool("roads" in geodata or "all" in geodata or roads_l),
            buildings=bool("buildings" in geodata or "all" in geodata or buildings_l),
            landuse=bool("landuse" in geodata or "all" in geodata or landuse_l),
            railways=bool("railways" in geodata or "all" in geodata),
            waterways=bool("waterways" in geodata or "all" in geodata),
        )
    # save interim status of the informations in user folder
    save_dataset_to_user_folder(grid_data, output_format, output_folder, filename, save_data)

    # --- collect data for the requested dataset
    if not file_exists:
        # create extended grid area to combine not connected areas
        if combine_areas:
            # save origin area
            origin_area = grid_data.area
            # hier dann die erstellung über funktion
            combined_area = create_interim_area(grid_data.area)
        # --- create desired power grid levels
        for level in power_levels:
            # temporary extend grid area to combine not connected areas
            if level in combine_areas:
                # temporary use of extended grid area
                grid_data.area = combined_area
            if level == "mv":
                if "lv" in power_levels:
                    # the junctions were computed from roads_lv for the LV step; the MV
                    # backbone also routes along roads_mv-only types such as tracks
                    roads = grid_data.roads.roads
                    grid_data.roads.road_junctions = grid_data.roads.road_junctions.iloc[0:0]
                    road_junctions(roads[roads.highway.isin(dave_settings["roads_mv"])], grid_data)
                create_mv_topology(grid_data)
                # save interim status of the informations in user folder
                save_dataset_to_user_folder(
                    grid_data,
                    output_format,
                    output_folder,
                    filename,
                    save_data,
                )
            elif level == "lv":
                create_lv_topology(
                    grid_data,
                    threshold_fraction=threshold_fraction,
                    radius_m=radius_m,
                    hc_min=hc_min,
                    hc_max=hc_max,
                )
                aggregate_lv_loads(grid_data)
                # save interim status of the informations in user folder
                save_dataset_to_user_folder(
                    grid_data,
                    output_format,
                    output_folder,
                    filename,
                    save_data,
                )
            else:
                print("no voltage level was choosen or their is a failure in the input value.")
                print(f"the input for the power levels was: {power_levels}")
                print("---------------------------------------------------")
            # replace grid area with the origin one for further steps
            if level in combine_areas:
                grid_data.area = origin_area
        # --- create power grid components
        if power_levels:
            # add transformers
            if transformers:
                create_transformers(grid_data)
                # Backfill trafo_kva and utilisation on substations now that
                # the transformer table exists (the earlier aggregate_lv_loads
                # call ran before create_transformers, so those columns were
                # left NULL).
                if "lv" in power_levels:
                    aggregate_lv_loads(grid_data)
                # save interim status of the informations in user folder
                save_dataset_to_user_folder(
                    grid_data,
                    output_format,
                    output_folder,
                    filename,
                    save_data,
                )
            if "lv" in power_levels and save_data and output_folder:
                _write_area_metrics(grid_data, output_folder, csv_suffix, radius_m, hc_min, hc_max)
            # without an MV grid, the customer stations' MV nodes are made here, after the
            # transformers, which create their own MV nodes only while there are none
            if "mv" not in power_levels:
                add_mv_customer_nodes(grid_data)
            # add loads
            if loads:
                create_loads(grid_data)
                # save interim status of the informations in user folder
                save_dataset_to_user_folder(
                    grid_data,
                    output_format,
                    output_folder,
                    filename,
                    save_data,
                )

        # clean up power grid data
        clean_up_data(grid_data)
    else:
        # read dataset from archiv
        grid_data = from_archiv(f"{file_name}.h5")

    # save DaVe dataset to archiv
    if not grid_data.target_input.iloc[0].typ == "own area":
        # this function is temporary taken out for development
        # save_dataset_to_archiv(grid_data)
        pass

    # save informations in user folder
    save_dataset_to_user_folder(grid_data, output_format, output_folder, filename, save_data)

    # convert power model
    net_power = None
    if convert_power:
        if "pandapower" in convert_power:
            net_power = create_pandapower(
                grid_data,
                opt_model=opt_model,
                output_folder=output_folder,
                save_data=save_data,
            )

    # show general informations from the generating process
    if save_data:
        # print output folder
        print(f"\nSave DaVe output data at the following path: {output_folder}")
    # return runtime
    _stop_time = default_timer()
    print("runtime = " + str(round((_stop_time - _start_time) / 60, 2)) + " min")

    # return data
    if net_power:
        return grid_data, net_power
    else:
        return grid_data


def _write_area_metrics(grid_data, output_folder, csv_suffix, radius_m, hc_min, hc_max):
    """
    Append the run's area-type metrics to area_type_sensitivity<csv_suffix>.csv. Called
    after create_transformers, so total_substation_mva is the capacity of the transformers
    the stations get; it used to be written before they existed and so always fell back to
    the estimate from building counts, which is left only for runs without transformers.
    """
    from pandas import DataFrame

    def _parse_mva(s):
        try:
            return float(str(s).split()[0])
        except (ValueError, AttributeError):
            return 0.0

    from topr_core.components.transformers import _pick_mvlv_trafo

    mv_lv_subs = grid_data.components_power.substations.mv_lv
    lv_nodes_df = grid_data.lv_data.lv_nodes
    lv_lines_df = grid_data.lv_data.lv_lines

    if not mv_lv_subs.empty and "source" in mv_lv_subs.columns:
        n_greenfield = int((mv_lv_subs["source"] == "greenfield").sum())
    else:
        n_greenfield = 0

    if (
        not lv_nodes_df.empty
        and "subst_dave_name" in lv_nodes_df.columns
        and "node_type" in lv_nodes_df.columns
    ):
        # Sum the ratings actually assigned to the transformers rather
        # than re-deriving them from connection counts, so this metric
        # always reflects the load model the pipeline used.
        # Stations exceeding the single-unit ceiling carry the extra
        # capacity via `parallel`; multiply so the MVA reflects the
        # true installed capacity per station.
        trafos = grid_data.components_power.transformers.mv_lv
        if not trafos.empty and "std_type" in trafos.columns:
            if "parallel" in trafos.columns:
                from pandas import to_numeric

                _par = (
                    to_numeric(trafos["parallel"], errors="coerce")
                    .fillna(1)
                    .astype(int)
                    .clip(lower=1)
                )
            else:
                _par = [1] * len(trafos)
            total_mva = float(
                sum(_parse_mva(s) * int(n) for s, n in zip(trafos["std_type"], _par, strict=False))
            )
        else:
            bc = lv_nodes_df[lv_nodes_df["node_type"] == "building_connection"]
            n_per_sub = bc.groupby("subst_dave_name").size()
            _area_type = getattr(grid_data, "area_type", None)

            # a run without transformers: a rough 3.5 kW per building, not the paper's load
            # model, so that the CSV still has an estimate. _area_type is read on the line
            # below and this helper is consumed by the sum() immediately after, within the
            # same loop pass, so late binding cannot apply here.
            def _fallback_mva(n_bld):
                std_type, n_units = _pick_mvlv_trafo(n_bld * 3.5 / 0.95, _area_type)
                return _parse_mva(std_type) * n_units

            total_mva = float(sum(_fallback_mva(int(n)) for n in n_per_sub))
    else:
        total_mva = 0.0

    area_metrics = {
        "area_type": getattr(grid_data, "area_type", None),
        "radius_m": radius_m,
        "hc_min": hc_min,
        "hc_max": hc_max,
        "n_greenfield_substations": n_greenfield,
        "total_substation_mva": total_mva,
        "total_main_cable_km": float(
            cable_length_km(lv_lines_df[lv_lines_df["line_type"] != "line_buildings"]).sum()
        ),
    }
    area_csv_path = Path(output_folder) / f"area_type_sensitivity{csv_suffix}.csv"
    DataFrame([area_metrics]).to_csv(
        area_csv_path,
        mode="a",
        header=not area_csv_path.exists(),
        index=False,
    )
    print(f"[area_type] metrics appended to {area_csv_path}")
