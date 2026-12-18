# Copyright (c) 2022-2024 by Fraunhofer Institute for Energy Economics and Energy System Technology (IEE)
# Kassel and individual contributors (see AUTHORS file for details).
# All rights reserved.
# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.


from pathlib import Path

from geopandas import GeoDataFrame
from pandapower import __version__ as pp_version
from pandapower import available_std_types
from pandapower import create_buses
from pandapower import create_empty_network
from pandapower import create_ext_grid
from pandapower import create_gens
from pandapower import create_lines
from pandapower import create_loads
from pandapower import create_sgens
from pandapower import diagnostic
from pandapower import runopp
from pandapower import runpp
from pandapower.toolbox import create_replacement_switch_for_branch
from pandapower.toolbox import drop_buses
from pandapower.toolbox import drop_lines
from pandas import DataFrame
from pandas import Series
from pandas import concat
from pandas import isna

from topr_core.components.substations import mv_customers
from topr_core.io.file_io import pp_to_json
from topr_core.progressbar import create_tqdm
from topr_core.settings import dave_settings


def _register_missing_mvlv_std_types(net):
    """Create trafo std_types for MV/LV ratings pandapower does not ship.

    NOT CALLED in the current pipeline, and deliberately so. pandapower provides only
    250, 400 and 630 kVA at 20/0.4 kV, and ``mvlv_trafo_ratings_kva`` is restricted to
    exactly those three; capacity beyond one unit is reached through the ``parallel``
    field instead, so every std_type the sizing step emits already exists and the
    lookups in ``create_pp_transformers`` cannot fail.

    Kept for the case where a future catalogue adds a rating pandapower lacks. Call it
    immediately before ``available_std_types`` in ``create_pp_transformers``.

    Be aware of what it fabricates: missing entries are built from the 630 kVA type with
    the rating set to the target and the no-load loss scaled linearly. Real iron losses
    do not scale linearly with rating, so these are interpolated stand-ins, not
    manufacturer data. They affect the losses a power flow reports; they do not affect
    topology or transformer selection. Prefer datasheet values, or a parallel-unit
    combination of the shipped ratings, over relying on this.
    """
    from pandapower import create_std_type

    existing = available_std_types(net, element="trafo")
    template_name = "0.63 MVA 20/0.4 kV"
    if template_name not in existing.index:
        return
    template = existing.loc[template_name]

    for kva in sorted(dave_settings["mvlv_trafo_ratings_kva"]):
        name = f"{kva / 1000:g} MVA 20/0.4 kV"
        if name in existing.index:
            continue
        data = template.to_dict()
        data["sn_mva"] = kva / 1000.0
        data["pfe_kw"] = round(template.pfe_kw * (kva / 630.0), 4)
        create_std_type(net=net, data=data, name=name, element="trafo")


def create_pp_buses(net, buses):
    if "dave_name" in buses.keys():
        buses.rename(columns={"dave_name": "name"}, inplace=True)
    else:
        buses.insert(
            0, "name", Series([f"node_{x}" for x in buses.index])
        )  # TODO: hier fehlt noch das voltage level
    if "voltage_kv" in buses.keys():
        buses.rename(columns={"voltage_kv": "vn_kv"}, inplace=True)
    # create buses
    create_buses(
        net,
        nr_buses=len(buses),
        vn_kv=buses["vn_kv"],
        name=buses["name"],
        type=(
            "b"
            if "type" not in buses.keys() or all(buses.type.isna())
            else buses.type.apply(lambda x: "b" if isna(x) else x)
        ),
        geodata=buses.geometry.apply(lambda x: (x.coords[:][0][0], x.coords[:][0][1])).to_list(),
        in_service=(
            True
            if "in_service" not in buses.keys() or all(buses.in_service.isna())
            else buses.in_service.apply(lambda x: True if isna(x) else x)
        ),
    )


def create_pp_mvlv_lines(net, lines):
    # create line names
    if "dave_name" in lines.keys():
        lines.rename(columns={"dave_name": "name"}, inplace=True)
    else:
        lines.insert(
            0, "name", Series([f"line_{x}" for x in lines.index])
        )  # TODO: hier fehlt noch das voltage level
    # create lines
    create_lines(
        net,
        from_buses=lines.from_bus.apply(
            lambda x: net.bus[net.bus["name"] == x].index[0] if isinstance(x, str) else x
        ),
        to_buses=lines.to_bus.apply(
            lambda x: net.bus[net.bus["name"] == x].index[0] if isinstance(x, str) else x
        ),
        # a line of a few millimetres, left where a station or building projects onto a road
        # junction, has next to no impedance and keeps the power flow from converging
        length_km=lines["length_km"].clip(lower=dave_settings["min_line_length_km"]),
        std_type=lines.apply(
            lambda x: (
                x.std_type
                if ("std_type" in x.keys() and str(x.std_type) != "nan")
                else {
                    5: dave_settings["mv_line_std_type"],
                    7: dave_settings["lv_line_std_type"],
                }[x.voltage_level]
            ),
            axis=1,
        ),
        name=lines["name"],
        geodata=lines.geometry.apply(lambda x: [list(coords) for coords in x.coords[:]]).to_list(),
        df=(
            float(1)
            if "df" not in lines.keys() or all(lines.df.isna())
            else lines.df.apply(lambda x: float(1) if isna(x) else x)
        ),
        parallel=(
            1
            if "parallel" not in lines.keys() or all(lines.parallel.isna())
            else lines.parallel.apply(lambda x: 1 if isna(x) else x)
        ),
        in_service=(
            True
            if "in_service" not in lines.keys() or all(lines.in_service.isna())
            else lines.in_service.apply(lambda x: True if isna(x) else x)
        ),
    )


def create_pp_lv_switches(net, grid_data, busbar_names=None):
    """Export lv_switches as pandapower line switches (normally open by default)."""
    _create_pp_line_switches(
        net,
        getattr(grid_data.lv_data, "lv_switches", None),
        busbar_names,
        dave_settings["lv_switch_type"],
        "switch_7",
    )


def create_pp_mv_switches(net, grid_data):
    """Export mv_switches, the open points of the MV rings, as pandapower line switches."""
    _create_pp_line_switches(
        net,
        getattr(grid_data.mv_data, "mv_switches", None),
        None,
        dave_settings["mv_switch_type"],
        "switch_5",
    )


# pandapower knows a switch as LS, CB, LBS or DS; a fused switch is given its switch part, a
# load-break switch, and keeps its fuse in TopR's own tables and the combined export
_PP_SWITCH_TYPES = {"fused_switch": "LBS"}


def _create_pp_line_switches(net, lv_switches, busbar_names, default_type, prefix):
    from pandapower import create_switch

    if lv_switches is None or lv_switches.empty:
        return

    bus_name_to_idx = {name: idx for idx, name in net.bus["name"].items()}
    line_name_to_idx = {name: idx for idx, name in net.line["name"].items()}

    for _idx, sw in lv_switches.iterrows():
        bus_idx = bus_name_to_idx.get((busbar_names or {}).get(sw["bus"], sw["bus"]))
        line_idx = line_name_to_idx.get(sw["line"])
        if bus_idx is None or line_idx is None:
            continue
        switch_type = str(sw.get("switch_type", default_type))
        create_switch(
            net,
            bus=bus_idx,
            element=line_idx,
            et="l",
            closed=bool(sw.get("closed", False)),
            type=_PP_SWITCH_TYPES.get(switch_type, switch_type),
            name=str(sw.get("dave_name", f"{prefix}_{_idx}")),
        )


def create_pp_trafos(net, grid_data, busbar_names=None):  # TODO: Umschreiben auf pp.create_trafos
    # create mv/lv transformers, from a copy: the dataset keeps its own columns (dave_name),
    # which a combined export written after the conversion reads
    trafos_mvlv = grid_data.components_power.transformers.mv_lv.copy()
    if not trafos_mvlv.empty:
        # TODO: Anpassung an create_transformer function from pandapower
        trafos_mvlv.rename(columns={"dave_name": "name"}, inplace=True)
        trafos_mvlv["hv_bus"] = trafos_mvlv.bus_hv.apply(
            lambda x: net.bus[net.bus["name"] == x].index[0]
        )
        busbar_names = busbar_names or {}
        trafos_mvlv["lv_bus"] = trafos_mvlv.bus_lv.apply(
            lambda x: net.bus[net.bus["name"] == busbar_names.get(x, x)].index[0]
        )
        trafos_mvlv["std_type"] = trafos_mvlv.apply(
            lambda x: (
                x.std_type
                if "std_type" in x.keys() and str(x.std_type) != "nan"
                else dave_settings["mvlv_trafo_std_type"]
            ),
            axis=1,
        )
        # add data from standart type
        std_trafo = available_std_types(net, element="trafo")
        trafos_mvlv["i0_percent"] = trafos_mvlv.std_type.apply(
            lambda x: std_trafo.loc[x].i0_percent
        )
        trafos_mvlv["pfe_kw"] = trafos_mvlv.std_type.apply(lambda x: std_trafo.loc[x].pfe_kw)
        trafos_mvlv["vkr_percent"] = trafos_mvlv.std_type.apply(
            lambda x: std_trafo.loc[x].vkr_percent
        )
        trafos_mvlv["sn_mva"] = trafos_mvlv.std_type.apply(lambda x: std_trafo.loc[x].sn_mva)
        trafos_mvlv["vn_lv_kv"] = trafos_mvlv.std_type.apply(lambda x: std_trafo.loc[x].vn_lv_kv)
        trafos_mvlv["vn_hv_kv"] = trafos_mvlv.std_type.apply(lambda x: std_trafo.loc[x].vn_hv_kv)
        trafos_mvlv["vk_percent"] = trafos_mvlv.std_type.apply(
            lambda x: std_trafo.loc[x].vk_percent
        )
        trafos_mvlv["shift_degree"] = trafos_mvlv.std_type.apply(
            lambda x: std_trafo.loc[x].shift_degree
        )
        trafos_mvlv["vector_group"] = trafos_mvlv.std_type.apply(
            lambda x: std_trafo.loc[x].vector_group
        )
        trafos_mvlv["tap_side"] = trafos_mvlv.std_type.apply(lambda x: std_trafo.loc[x].tap_side)
        trafos_mvlv["tap_neutral"] = trafos_mvlv.std_type.apply(
            lambda x: std_trafo.loc[x].tap_neutral
        )
        trafos_mvlv["tap_min"] = trafos_mvlv.std_type.apply(lambda x: std_trafo.loc[x].tap_min)
        trafos_mvlv["tap_max"] = trafos_mvlv.std_type.apply(lambda x: std_trafo.loc[x].tap_max)
        trafos_mvlv["tap_step_degree"] = trafos_mvlv.std_type.apply(
            lambda x: std_trafo.loc[x].tap_step_degree
        )
        trafos_mvlv["tap_step_percent"] = trafos_mvlv.std_type.apply(
            lambda x: std_trafo.loc[x].tap_step_percent
        )
        if int(pp_version[0]) < 3:
            trafos_mvlv["tap_phase_shifter"] = trafos_mvlv.std_type.apply(
                lambda x: std_trafo.loc[x].tap_phase_shifter
            )
    # write trafo data into pandapower structure
    net.trafo = concat([net.trafo, trafos_mvlv], ignore_index=True)
    # check necessary parameters and add pandapower standart if needed
    net.trafo["in_service"] = (
        True
        if all(net.trafo.in_service.isna())
        else net.trafo.in_service.apply(lambda x: True if isna(x) else x)
    )
    net.trafo["df"] = (
        float(1)
        if all(net.trafo.df.isna())
        else net.trafo.df.apply(lambda x: float(1) if isna(x) else x)
    )
    net.trafo["parallel"] = (
        1
        if all(net.trafo.parallel.isna())
        else net.trafo.parallel.apply(lambda x: 1 if isna(x) else x)
    )
    net.trafo["shift_degree"] = (
        float(0)
        if all(net.trafo.shift_degree.isna())
        else net.trafo.shift_degree.apply(lambda x: float(0) if isna(x) else x)
    )
    if int(pp_version[0]) < 3:
        net.trafo["tap_phase_shifter"] = (
            False
            if all(net.trafo.tap_phase_shifter.isna())
            else net.trafo.tap_phase_shifter.apply(lambda x: False if isna(x) else x)
        )


def create_pp_sgens(net, sgens):
    if "name" in sgens.keys():
        sgens.rename(columns={"name": "plant_name"}, inplace=True)
    if "dave_name" in sgens.keys():
        sgens.rename(columns={"dave_name": "name"}, inplace=True)
    else:
        sgens.insert(
            0,
            "name",
            Series([f"ren_powerplants_{x}" for x in sgens.index]),
        )  # TODO: hier fehlt noch das voltage level
    if "generation_type" in sgens.keys():
        sgens.rename(columns={"generation_type": "type"}, inplace=True)
    # create sgens
    create_sgens(
        net,
        buses=sgens.bus.apply(lambda x: net.bus[net.bus["name"] == x].index[0]),
        p_mw=sgens.electrical_capacity_kw.apply(lambda x: float(x) / 1000),
        q_mvar=(
            float(0)
            if "q_mvar" not in sgens.keys() or all(sgens.q_mvar.isna())
            else sgens.q_mvar.apply(lambda x: float(0) if isna(x) else x)
        ),
        name=sgens["name"],
        scaling=(
            float(1)
            if "scaling" not in sgens.keys() or all(sgens.scaling.isna())
            else sgens.scaling.apply(lambda x: float(1) if isna(x) else x)
        ),
        type=(
            "wye"
            if "type" not in sgens.keys() or all(sgens.type.isna())
            else sgens.type.apply(lambda x: "wye" if isna(x) else x)
        ),
        in_service=(
            True
            if "in_service" not in sgens.keys() or all(sgens.in_service.isna())
            else sgens.in_service.apply(lambda x: True if isna(x) else x)
        ),
        current_source=(
            True
            if "current_source" not in sgens.keys() or all(sgens.current_source.isna())
            else sgens.current_source.apply(lambda x: True if isna(x) else x)
        ),
    )


def create_pp_gens(net, gens):
    if "name" in gens.keys():
        gens.rename(columns={"name": "plant_name"}, inplace=True)
    if "dave_name" in gens.keys():
        gens.rename(columns={"dave_name": "name"}, inplace=True)
    else:
        gens.insert(
            0,
            "name",
            Series([f"con_powerplants_{x}" for x in gens.index]),
        )  # TODO: hier fehlt noch das voltage level
    if "type" in gens.keys():
        gens.rename(columns={"type": "type_2"}, inplace=True)
    if "fuel" in gens.keys():
        gens.rename(columns={"fuel": "type"}, inplace=True)
    if "electrical_capacity_mw" in gens.keys():
        gens.rename(columns={"electrical_capacity_mw": "p_mw"}, inplace=True)

    create_gens(
        net,
        buses=gens.bus.apply(lambda x: net.bus[net.bus["name"] == x].index[0]),
        p_mw=gens["p_mw"],
        vm_pu=(
            float(1)
            if "vm_pu" not in gens.keys() or all(gens.vm_pu.isna())
            else gens.vm_pu.apply(lambda x: float(1) if isna(x) else x)
        ),
        name=gens["name"],
        scaling=(
            float(1)
            if "scaling" not in gens.keys() or all(gens.scaling.isna())
            else gens.scaling.apply(lambda x: float(1) if isna(x) else x)
        ),
        slack=(
            False
            if "slack" not in gens.keys() or all(gens.slack.isna())
            else gens.slack.apply(lambda x: False if isna(x) else x)
        ),
        in_service=(
            True
            if "in_service" not in gens.keys() or all(gens.in_service.isna())
            else gens.in_service.apply(lambda x: True if isna(x) else x)
        ),
    )


def create_pp_loads(net, loads):
    create_loads(
        net,
        buses=loads.bus.apply(lambda x: net.bus[net.bus["name"] == x].index[0]),
        p_mw=loads["p_mw"],
        q_mvar=(
            float(0)
            if "q_mvar" not in loads.keys() or all(loads.q_mvar.isna())
            else loads.q_mvar.apply(lambda x: float(0) if isna(x) else x)
        ),
        const_z_percent=(
            float(0)
            if "const_z_percent" not in loads.keys() or all(loads.const_z_percent.isna())
            else loads.const_z_percent.apply(lambda x: float(0) if isna(x) else x)
        ),
        const_i_percent=(
            float(0)
            if "const_i_percent" not in loads.keys() or all(loads.const_i_percent.isna())
            else loads.const_i_percent.apply(lambda x: float(0) if isna(x) else x)
        ),
        # sn_mva=nan, # TODO kann aus p und q abgeleitete werden
        name=loads["name"],
        scaling=(
            float(1)
            if "scaling" not in loads.keys() or all(loads.scaling.isna())
            else loads.scaling.apply(lambda x: float(1) if isna(x) else x)
        ),
        in_service=(
            True
            if "in_service" not in loads.keys() or all(loads.in_service.isna())
            else loads.in_service.apply(lambda x: True if isna(x) else x)
        ),
        type=(
            "wye"
            if "type" not in loads.keys() or all(loads.type.isna())
            else loads.type.apply(lambda x: "wye" if isna(x) else x)
        ),
    )


def _lv_busbar_names(grid_data):
    """
    {station dave_name: name of its 0.4 kV busbar in the pandapower net}.

    Names are unique per voltage level in TopR: LV lines and the transformer's bus_lv refer
    to a station by its dave_name, and in a combined MV + LV run the MV node of the same
    station carries that name too. pandapower has one bus table, so the LV side gets its
    own name; otherwise the transformer would connect the 20 kV node to itself.
    """
    stations = grid_data.components_power.substations.mv_lv
    if stations.empty or "dave_name" not in stations.columns:
        return {}
    lv_lines = grid_data.lv_data.lv_lines
    trafos = grid_data.components_power.transformers.mv_lv
    referenced = set()
    if not lv_lines.empty:
        referenced |= set(lv_lines["from_bus"]) | set(lv_lines["to_bus"])
    if not trafos.empty and "bus_lv" in trafos.columns:
        referenced |= set(trafos["bus_lv"])
    return {name: f"{name}_lv" for name in stations["dave_name"] if name in referenced}


def _station_busbars(grid_data, busbar_names):
    """
    LV busbars for the MV/LV substations.

    The LV topology keeps the stations in components_power rather than in lv_nodes, but
    every feeder's substation_connection line and the transformer's LV side end at the
    station, so pandapower needs a 0.4 kV bus there.
    """
    stations = grid_data.components_power.substations.mv_lv
    if not busbar_names:
        return GeoDataFrame()
    busbars = stations[stations["dave_name"].isin(busbar_names)]
    return GeoDataFrame(
        {
            "dave_name": busbars["dave_name"].map(busbar_names),
            "voltage_kv": 0.4,
            "voltage_level": 7,
            "node_type": "lv_busbar",
        },
        geometry=busbars.geometry,
        crs=busbars.crs,
    )


def create_pp_ext_grid(net, grid_data):
    top_level = grid_data.target_input.power_levels[0]
    hvmv_nodes = grid_data.mv_data.mv_nodes
    if "node_type" in hvmv_nodes.columns:
        hvmv_nodes = hvmv_nodes[hvmv_nodes["node_type"] == "hvmv_substation"]
    if "mv" in top_level and not hvmv_nodes.empty:
        # MV run: the HV/MV substations feed the MV grid. Placing the slack at every MV/LV
        # transformer instead left the MV lines carrying almost no power.
        for i, node in enumerate(hvmv_nodes.itertuples()):
            ext_id = create_ext_grid(
                net,
                bus=net.bus[net.bus["name"] == node.dave_name].index[0],
                name=f"ext_grid_4_{i}",
            )
            net.ext_grid.at[ext_id, "voltage_level"] = 4
    elif "mv" in top_level:
        print(
            "[pandapower] no HV/MV substation in the MV grid; using the MV side of each "
            "MV/LV transformer as external grid"
        )
        for (
            i,
            trafo,
        ) in grid_data.components_power.transformers.mv_lv.iterrows():
            ext_id = create_ext_grid(
                net,
                bus=net.bus[net.bus["name"] == trafo.bus_hv].index[0],
                name=f"ext_grid_4_{i}",
            )
            net.ext_grid.at[ext_id, "voltage_level"] = 4
    elif "lv" in top_level:
        for (
            i,
            trafo,
        ) in grid_data.components_power.transformers.mv_lv.iterrows():
            ext_id = create_ext_grid(
                net,
                bus=net.bus[net.bus["name"] == trafo.bus_hv].index[0],
                name=f"ext_grid_6_{i}",
            )
            net.ext_grid.at[ext_id, "voltage_level"] = 6
    if "mv" in top_level and not hvmv_nodes.empty:
        return
    # without HV/MV substations nothing feeds a customer station's MV node but a slack of its own
    customers = mv_customers(grid_data)
    for i, name in enumerate([] if customers.empty else customers.dave_name):
        ext_id = create_ext_grid(
            net, bus=net.bus[net.bus["name"] == name].index[0], name=f"ext_grid_customer_{i}"
        )
        net.ext_grid.at[ext_id, "voltage_level"] = 5


def create_pandapower(grid_data, opt_model, output_folder, save_data=True):
    """
    This function creates a pandapower network based an the DaVe dataset

    INPUT:
        **grid_data** (attrdict) - calculated grid data from dave \n
        **opt_model** (bool) - optimize model during model processing \n
        **output_folder** (str) - patht to the location where the results will be saved \n
        **save_data** (boolean, default True) - if true, the resulting data will stored in a \
            local folder

    OUTPUT:
        **net** (attrdict) - pandapower attrdict with grid data \n
    """
    # set progress bar
    pbar = create_tqdm(desc="create pandapower network")

    # create empty network
    net = create_empty_network()
    # add dave version
    net["dave_version"] = grid_data.dave_version

    # --- create buses
    busbar_names = _lv_busbar_names(grid_data)
    # collect bus informations and aggregate them
    all_buses = concat(
        [
            grid_data.mv_data.mv_nodes,
            grid_data.lv_data.lv_nodes,
            _station_busbars(grid_data, busbar_names),
        ]
    )
    if not all_buses.empty:
        # create bus names
        create_pp_buses(net, all_buses.reset_index(drop=True))
    # update progress
    pbar.update(15)

    # --- create lines
    lv_lines = grid_data.lv_data.lv_lines.copy()
    if not lv_lines.empty:
        lv_lines["from_bus"] = lv_lines["from_bus"].replace(busbar_names)
        lv_lines["to_bus"] = lv_lines["to_bus"].replace(busbar_names)
    lines_mvlv = concat([grid_data.mv_data.mv_lines, lv_lines])
    if not lines_mvlv.empty:
        create_pp_mvlv_lines(net, lines_mvlv.reset_index(drop=True))

    # create LV normally-open switches at cable distributors, and the MV rings' open points
    create_pp_lv_switches(net, grid_data, busbar_names)
    create_pp_mv_switches(net, grid_data)

    # update progress
    pbar.update(20)

    # ---create substations
    net["substations"] = DataFrame(grid_data.components_power.substations.mv_lv)
    net.substations.reset_index(drop=True, inplace=True)
    # update progress
    pbar.update(5)

    # --- create transformers
    create_pp_trafos(net, grid_data, busbar_names)
    # update progress
    pbar.update(50)

    # --- create loads
    if not grid_data.components_power.loads.empty:
        loads = grid_data.components_power.loads.rename(
            columns={
                "dave_name": "name",
                "landuse": "type",
                "electrical_capacity_mw": "p_mw",
            }
        )
        loads.reset_index(drop=True, inplace=True)
        create_pp_loads(net, loads)
    # update progress
    pbar.update(10)

    # --- create ext_grid
    create_pp_ext_grid(net, grid_data)

    # --- add geodata as aditional informations
    net["buildings"] = DataFrame(
        concat(
            [
                grid_data.buildings.residential,
                grid_data.buildings.commercial,
                grid_data.buildings.other,
            ]
        )
    )
    net["roads"] = DataFrame(grid_data.roads.roads)
    net["road_junctions"] = DataFrame(grid_data.roads.road_junctions)
    net["railways"] = DataFrame(grid_data.railways)
    net["waterways"] = DataFrame(grid_data.waterways)
    net["landuse"] = DataFrame(grid_data.landuse)

    # close progress bar
    pbar.close()
    # run pandapower model processing
    if not net.bus.empty:
        net = power_processing(net, opt_model=opt_model)
    # save pandapower model in the dave output folder
    if save_data:
        file_path = Path(output_folder) / "dave_pandapower.json"
        pp_to_json(net, file_path)
    return net


def power_processing(
    net,
    opt_model=False,
    min_vm_pu=0.95,
    max_vm_pu=1.05,
    max_line_loading=100,
    max_trafo_loading=100,
):
    """
    This function run a diagnosis of the pandapower network and clean up occurring failures.
    Furthermore the grid will be adapt so all boundarys be respected.

    INPUT:
        **net** (attrdict) - pandapower attrdict \n

    OPTIONAL:
        **opt_model** (bool, default False) - If True the model will be optimized to respecting \
            defined grid limits \
        **min_vm_pu** (float, default 0.95) - minimal permissible node voltage in p.u. \n
        **max_vm_pu** (float, default 1.05) - maximum permissible node voltage in p.u. \n
        **max_line_loading** (int, default 100) - maximum permissible line loading in % \n
        **max_trafo_loading** (int, default 100) - maximum permissible transformer loading in % \n

    OUTPUT:
        **net** (attrdict) - A cleaned up and if necessary optimized pandapower attrdict
    """
    # set progress bar
    pbar = create_tqdm(desc="run pandapower model processing")

    # run network diagnostic
    pp_diagnostic = diagnostic(net, report_style="None")
    # update progress
    pbar.update(15)
    pbar.refresh()
    # --- clean up failures detected by the diagnostic tool
    # delete disconected buses and the elements connected to them
    if "disconnected_elements" in pp_diagnostic.keys():
        for idx in range(len(pp_diagnostic["disconnected_elements"])):
            drop_buses(net, pp_diagnostic["disconnected_elements"][idx]["buses"])
            pbar.update(10 / len(pp_diagnostic["disconnected_elements"]))
        # run network diagnostic
        pp_diagnostic = diagnostic(net, report_style="None")
        # update progress
        pbar.update(15)
        pbar.refresh()
    else:
        # update progress
        pbar.update(25)
        pbar.refresh()
    # change lines with impedance close to zero to switches
    if "impedance_values_close_to_zero" in pp_diagnostic.keys():
        lines = pp_diagnostic["impedance_values_close_to_zero"][0]["line"]
        for line_index in lines:
            create_replacement_switch_for_branch(net, element_type="line", element_index=line_index)
            # update progress
            pbar.update(10 / len(lines))
            pbar.refresh()
        drop_lines(net, lines=lines)
        # run network diagnostic
        pp_diagnostic = diagnostic(net, report_style="None")
        # update progress
        pbar.update(15)
        pbar.refresh()
    else:
        # update progress
        pbar.update(25)
        pbar.refresh()
    # correct invalid values
    if "invalid_values" in pp_diagnostic.keys():
        if "gen" in pp_diagnostic["invalid_values"].keys():
            for gen in pp_diagnostic["invalid_values"]["gen"]:
                if (gen[1] == "p_mw") and (gen[2] == "nan"):
                    net.gen.at[gen[0], "p_mw"] = 0
        if "line" in pp_diagnostic["invalid_values"].keys():
            drop_lines_diag = []
            for line in pp_diagnostic["invalid_values"]["line"]:
                if (line[1] == "length_km") and (line[2] == 0):
                    create_replacement_switch_for_branch(
                        net, element_type="line", element_index=line[0]
                    )
                    drop_lines_diag.append(line[0])
            drop_lines(net, lines=drop_lines_diag)
        # update progress
        pbar.update(10)
        pbar.refresh()
        # run network diagnostic
        pp_diagnostic = diagnostic(net, report_style="None")
        # update progress
        pbar.update(15)
        pbar.refresh()
    else:
        # update progress
        pbar.update(25)
        pbar.refresh()
    # delete parallel switches
    if "parallel_switches" in pp_diagnostic.keys():
        for i in range(len(pp_diagnostic["parallel_switches"])):
            parallel_switches = pp_diagnostic["parallel_switches"][i]
            # keep the first switch and delete the other ones
            for j in range(1, len(parallel_switches)):
                net.switch = net.switch.drop([parallel_switches[j]])
            # update progress
            pbar.update(10 / len(pp_diagnostic["parallel_switches"]))
            pbar.refresh()
    else:
        # update progress
        pbar.update(10)
        pbar.refresh()
    # close progress bar
    pbar.close()

    # --- optimize grid model
    if opt_model:
        # set progress bar
        pbar = create_tqdm(desc="run power grid optimization")

        # run network diagnostic
        pp_diagnostic = diagnostic(net, report_style="None")
        # update progress
        pbar.update(20)
        pbar.refresh()
        # clean up overloads
        while "overload" in pp_diagnostic.keys():
            if (pp_diagnostic["overload"]["generation"]) and (net.sgen.scaling.min() >= 0.1):
                # scale down sgens about 10%
                net.sgen.scaling -= 0.1
                # run diagnostic after scale down for a new report
                pp_diagnostic = diagnostic(net, report_style="None")
            elif (pp_diagnostic["overload"]["load"]) and (net.load.scaling.min() >= 0.1):
                # scale down sgens about 10%
                net.load.scaling -= 0.1
                # run diagnostic after scale down for a new report
                pp_diagnostic = diagnostic(net, report_style="None")
            else:
                break
        # update progress
        pbar.update(20)
        pbar.refresh()
        # check if pf converged and there are no violations, otherwise must use opf
        try:
            # run powerflow
            runpp(net, max_iteration=100)
            pf_converged = True
            # check boundarys, all four are needed below to judge the opf result
            min_vm_pu_pf = net.res_bus.vm_pu.min()
            max_vm_pu_pf = net.res_bus.vm_pu.max()
            max_line_loading_pf = net.res_line.loading_percent.max()
            max_trafo_loading_pf = net.res_trafo.loading_percent.max()
            use_opf = (
                (min_vm_pu_pf < min_vm_pu)
                or (max_vm_pu_pf > max_vm_pu)
                or (max_line_loading_pf > max_line_loading)
                or (max_trafo_loading_pf > max_trafo_loading)
            )
            if not use_opf:
                print("power flow converged and has no violations")
        except Exception:
            use_opf = True
            pf_converged = False
            print("power flow did not converged")
        # update progress
        pbar.update(10)
        pbar.refresh()
        # optimize grid with opf
        if use_opf:
            # --- try opf to find optimized network to network constraints
            # set grid parameter boundrys
            net.bus["min_vm_pu"] = min_vm_pu
            net.bus["max_vm_pu"] = max_vm_pu
            net.line["max_loading_percent"] = max_line_loading
            net.trafo["max_loading_percent"] = max_trafo_loading
            # set flexibilities
            # for loads
            net.load["min_p_mw"] = 0
            net.load["max_p_mw"] = net.load.p_mw
            net.load["min_q_mvar"] = 0
            net.load["max_q_mvar"] = net.load.q_mvar
            net.load["controllable"] = True
            # for sgens
            net.sgen["min_p_mw"] = 0
            net.sgen["max_p_mw"] = net.sgen.p_mw
            net.sgen["min_q_mvar"] = 0
            net.sgen["max_q_mvar"] = 0
            net.sgen["controllable"] = True
            # for gens
            net.gen["min_vm_pu"] = min_vm_pu  # necessary for OPF
            net.gen["max_vm_pu"] = max_vm_pu  # necessary for OPF
            net.gen["min_p_mw"] = 0
            net.gen["max_p_mw"] = net.gen.p_mw
            # net.gen['min_q_mvar']
            # net.gen['max_q_mvar']
            net.gen["controllable"] = True
            # check if opf converged and the results are better as before
            try:
                # run optimal power flow
                runopp(net, verbose=True)
                # check results and compare with previous parameters
                if pf_converged:
                    min_bus = (net.res_bus.vm_pu.min() > min_vm_pu_pf) or (
                        net.res_bus.vm_pu.min() > min_vm_pu
                    )
                    max_bus = (net.res_bus.vm_pu.max() < max_vm_pu_pf) or (
                        net.res_bus.vm_pu.max() < max_vm_pu
                    )
                    # a network without lines or transformers has nothing to violate; the
                    # max of an empty result table is NaN, which compares False
                    max_line = (
                        net.line.empty
                        or (net.res_line.loading_percent.max() < max_line_loading_pf)
                        or (net.res_line.loading_percent.max() < max_line_loading)
                    )
                    max_trafo = (
                        net.trafo.empty
                        or (net.res_trafo.loading_percent.max() < max_trafo_loading_pf)
                        or (net.res_trafo.loading_percent.max() < max_trafo_loading)
                    )
                if (not pf_converged) or (min_bus and max_bus and max_line and max_trafo):
                    # save original parameters as installed power in grid model
                    net.sgen["p_mw_installed"] = net.sgen.p_mw
                    net.sgen["q_mvar_installed"] = net.sgen.q_mvar
                    net.load["p_mw_installed"] = net.load.p_mw
                    net.load["q_mvar_installed"] = net.load.q_mvar
                    net.gen["p_mw_installed"] = net.gen.p_mw
                    net.gen["sn_mva_installed"] = net.gen.sn_mva
                    net.gen["vm_pu_installed"] = net.gen.vm_pu
                    # set grid parameters to the calculated ones from the opf
                    net.sgen.p_mw = net.res_sgen.p_mw
                    net.sgen.q_mvar = net.res_sgen.q_mvar
                    net.load.p_mw = net.res_load.p_mw
                    net.load.q_mvar = net.res_load.q_mvar
                    net.gen.p_mw = net.res_gen.p_mw
                    net.gen.sn_mva = (net.res_gen.p_mw**2 + net.res_gen.q_mvar**2).pow(1 / 2)
                    net.gen.vm_pu = net.res_gen.vm_pu
            except Exception:
                print("optimal power flow did not converged")
        # update progress
        pbar.update(50)
        pbar.refresh()
        # print results for boundaries parameters
        print("the optimized grid modell has the following charakteristik:")
        print(f"min_vm_pu: {net.res_bus.vm_pu.min()}")
        print(f"max_vm_pu: {net.res_bus.vm_pu.max()}")
        print(f"max_line_loading: {net.res_line.loading_percent.max()}")
        print(f"max_trafo_loading: {net.res_trafo.loading_percent.max()}")
        # close progress bar
        pbar.close()
    return net
