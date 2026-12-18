# Copyright (c) 2022-2024 by Fraunhofer Institute for Energy Economics and Energy System Technology (IEE)
# Kassel and individual contributors (see AUTHORS file for details).
# All rights reserved.
# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.


from dask_geopandas import from_geopandas
from geopandas import GeoDataFrame
from geopandas import GeoSeries
from pandas import Series
from pandas import concat

from topr_core.progressbar import create_tqdm
from topr_core.settings import dave_settings

_MVLV_STANDARD_MVA = [0.25, 0.4, 0.63]


def mvlv_trafo_ceiling_kva(area_type: str | None = None) -> float:
    """Largest coincident load one substation may carry in the given area type.

    ``tau * max_units * largest_rating`` — the capacity of a fully populated substation
    at the planned Belastungsgrad. The clustering load gate splits any subgrid above
    this, so that every subgrid reaching the sizing step below can be served.
    """
    settings_ratings = dave_settings["mvlv_trafo_ratings_kva"]
    max_units = dave_settings["mvlv_trafo_max_units"].get(
        area_type or dave_settings["area_type"], 1
    )
    return dave_settings["lv_subgrid_max_utilisation"] * max_units * max(settings_ratings)


def _pick_mvlv_trafo(peak_kva: float, area_type: str | None = None) -> tuple[str, int]:
    """Choose a transformer rating and unit count for a subgrid's coincident load.

    Returns ``(std_type_name, n_units)``. A combination qualifies when
    ``peak_kva <= tau * n_units * rating``; among those, the one with the fewest units
    wins, and ties break to the smallest rating.

    Fewest-units-first matters for realism. Four 250 kVA units also reach 1000 kVA, but
    no DSO builds that — four sets of switchgear and bays where two 630s would do. Every
    multi-unit station in the DSO-C export is built from 630 kVA units, so preferring few
    large units over many small ones reproduces observed practice.

    Only the ratings pandapower ships are used, and capacity beyond one unit is expressed
    through the ``parallel`` field rather than through a fabricated std_type, so the
    pandapower export always resolves.
    """
    ratings = dave_settings["mvlv_trafo_ratings_kva"]
    tau = dave_settings["lv_subgrid_max_utilisation"]
    area_type = area_type or dave_settings["area_type"]
    planned_units = dave_settings["mvlv_trafo_max_units"].get(area_type, 1)
    installed_units = max(
        planned_units, dave_settings["mvlv_trafo_max_units_installed"].get(area_type, 1)
    )
    largest = f"{max(ratings) / 1000:g} MVA 20/0.4 kV"

    for n_units in range(1, planned_units + 1):
        for kva in ratings:
            if peak_kva <= tau * n_units * kva:
                return f"{kva / 1000:g} MVA 20/0.4 kV", n_units
    # Above the planning ceiling (placement works on straight-line territories, subgrids on
    # the road network, so a few end up there). The planned units stay as long as they
    # are not overloaded, running above the planned utilisation, up to mvlv_trafo_max_loading
    # of their rating (losses and reactive power take the rest); a further unit is added
    # only beyond, so multi-unit stations remain occasional.
    if peak_kva <= dave_settings["mvlv_trafo_max_loading"] * planned_units * max(ratings):
        return largest, planned_units
    for n_units in range(planned_units + 1, installed_units + 1):
        if peak_kva <= tau * n_units * max(ratings):
            return largest, n_units
    # Clustering should have split this, but a subgrid whose geometry defeats k-means can
    # still arrive here. Install the largest permitted station and let the reported
    # utilisation show the overload rather than inventing a rating.
    return largest, installed_units


def _nearest_bus(point, buses):
    """
    dave_name of the bus nearest to point on the ground. Euclid on lon/lat would favour
    north-south neighbours, because a degree of longitude is shorter than one of latitude.
    """
    crs = buses.crs or dave_settings["crs_main"]
    buses_m = buses.geometry.set_crs(crs, allow_override=True).to_crs(dave_settings["crs_meter"])
    point_m = GeoSeries([point], crs=crs).to_crs(dave_settings["crs_meter"]).iloc[0]
    return buses.loc[buses_m.distance(point_m).idxmin(), "dave_name"]


def create_transformer(
    substation, mv_buses, lv_buses
):  # !!! hvmv kann hiermit auch gemacht werden, dafür die Funktion verallgemeinern
    mv_buses_mvlv = mv_buses[mv_buses.node_type == "mvlv_substation"]
    has_ego = (
        "ego_subst_id" in substation.index
        and "ego_subst_id" in mv_buses.columns
        and substation.ego_subst_id is not None
    )
    if (
        (not mv_buses_mvlv.empty)
        and has_ego
        and (substation.ego_subst_id in mv_buses.ego_subst_id.tolist())
    ):
        bus_hv = mv_buses[mv_buses.ego_subst_id == substation.ego_subst_id].iloc[0].dave_name
    else:
        # find closest mv node to the substation
        bus_hv = _nearest_bus(substation.geometry, mv_buses)

    # get lv bus
    if (
        "ego_subst_id" in substation.index
        and "ego_subst_id" in lv_buses.keys()
        and substation.ego_subst_id is not None
        and substation.ego_subst_id in lv_buses.ego_subst_id.tolist()
    ):
        bus_lv = lv_buses[lv_buses.ego_subst_id == substation.ego_subst_id].iloc[0].dave_name
    else:
        # find closest lv node to the substation (only road junctions allowed)
        bus_lv = _nearest_bus(substation.geometry, lv_buses[lv_buses.node_type == "road_junction"])
    # create transformer
    # Info: [bus_hv, bus_lv, voltage_kv_hv, voltage_kv_lv, voltage_level, ego_version, ego_subst_id, geometry]
    return [
        bus_hv,
        bus_lv,
        dave_settings["mv_voltage"],
        0.4,
        6,
        getattr(substation, "ego_version", None),
        getattr(substation, "ego_subst_id", None),
        substation.geometry,
    ]


def create_mv_lv_trafos(grid_data, power_levels, pbar):
    """
    This function generates mv/lv transformers
    """
    # --- get substation information (create_transformers calls this only when there are some)
    substations = grid_data.components_power.substations.mv_lv.copy()
    substations.drop(
        columns=(["la_id", "geom", "subst_id", "is_dummy", "subst_cnt"]),
        inplace=True,
        errors="ignore",
    )
    # update progress
    pbar.update(10)

    # --- prepare mv nodes for the transformers
    # check if the mv nodes already exist, otherwise create them
    if grid_data.mv_data.mv_nodes.empty:
        # --- in this case the missing mv nodes for the transformator must be created
        mv_buses = substations.copy()
        mv_buses.rename(
            columns={"dave_name": "subst_dave_name"},
            inplace=True,
        )
        mv_buses["node_type"] = "mvlv_substation"
        mv_buses["voltage_level"] = 5
        mv_buses["voltage_kv"] = dave_settings["mv_voltage"]
        # add oep as source
        mv_buses["source"] = "OEP"
        # add dave name
        mv_buses.reset_index(drop=True, inplace=True)
        mv_buses.insert(
            0,
            "dave_name",
            Series([f"node_5_{x}" for x in mv_buses.index], dtype=str),
        )
        # set crs
        mv_buses.set_crs(dave_settings["crs_main"], inplace=True)
        # add mv nodes to grid data
        grid_data.mv_data.mv_nodes = concat(
            [grid_data.mv_data.mv_nodes, mv_buses], ignore_index=True
        )
    else:
        mv_buses = grid_data.mv_data.mv_nodes

    # --- prepare lv nodes for the transformers
    # check if the lv nodes already exist, otherwise create them
    if grid_data.lv_data.lv_nodes.empty:
        # --- in this case the missing lv nodes for the transformator must be created
        lv_buses = substations.copy()
        lv_buses.rename(
            columns={"dave_name": "subst_dave_name"},
            inplace=True,
        )
        lv_buses["node_type"] = "mvlv_substation"
        lv_buses["voltage_level"] = 7
        lv_buses["voltage_kv"] = 0.4
        # add oep as source
        lv_buses["source"] = "OEP"
        # add dave name
        lv_buses.reset_index(drop=True, inplace=True)
        lv_buses.insert(
            0,
            "dave_name",
            Series([f"node_7_{x}" for x in lv_buses.index], dtype=str),
        )
        # set crs
        lv_buses.set_crs(dave_settings["crs_main"], inplace=True)
        # add mv nodes to grid data
        grid_data.lv_data.lv_nodes = concat(
            [grid_data.lv_data.lv_nodes, lv_buses], ignore_index=True
        )
    else:
        lv_buses = grid_data.lv_data.lv_nodes
    # update progress
    pbar.update(10)

    # create mv/lv transfromers
    substations_dask = from_geopandas(substations, npartitions=dave_settings["cpu_number"])
    trafo_gdf = GeoDataFrame(
        columns=[
            "bus_hv",
            "bus_lv",
            "voltage_kv_hv",
            "voltage_kv_lv",
            "voltage_level",
            "ego_version",
            "ego_subst_id",
            "geometry",
        ]
    )
    trafo_gdf[
        [
            "bus_hv",
            "bus_lv",
            "voltage_kv_hv",
            "voltage_kv_lv",
            "voltage_level",
            "ego_version",
            "ego_subst_id",
            "geometry",
        ]
    ] = substations_dask.apply(
        lambda x: create_transformer(x, mv_buses, lv_buses),
        axis=1,
        result_type="expand",
        meta=trafo_gdf,
    ).compute()
    trafo_gdf.set_geometry("geometry", inplace=True, crs=dave_settings["crs_main"])
    # Explicit link back to the substation this transformer represents. Downstream
    # code should join on this rather than the positional index of trafo_gdf.
    if not substations.empty and "dave_name" in substations.columns:
        trafo_gdf["subst_dave_name"] = substations["dave_name"].reset_index(drop=True).values
        # A station that feeds its LV network through substation_connection lines is itself
        # the LV busbar: every feeder leaves from it. The nearest road junction chosen above
        # is one feeder's tap, which left the station's other feeders without a supply.
        # Like lv_lines, bus_lv names the station in the LV namespace; in a combined run the
        # station's MV node has the same name, and the pandapower export gives the LV
        # busbar its own name (see create_pandapower._lv_busbar_names).
        lv_lines = grid_data.lv_data.lv_lines
        if not lv_lines.empty and "line_type" in lv_lines.columns:
            busbars = set(
                lv_lines.loc[lv_lines["line_type"] == "substation_connection", "from_bus"]
            )
            is_busbar = trafo_gdf["subst_dave_name"].isin(busbars)
            trafo_gdf.loc[is_busbar, "bus_lv"] = trafo_gdf.loc[is_busbar, "subst_dave_name"]
    # Assign per-substation transformer capacity from the coincident peak load of the
    # subgrid. This uses the same per-building peaks (peak_kw, written by
    # estimate_building_peaks) and the same coincidence factor as the parallel-cable
    # sizing step, so cable capacity and transformer rating share one load model.
    # Without per-building peaks (never after an LV run, which estimates them) it falls back
    # to a rough 3.5 kW per building, which is not the paper's load model.
    # Needs the subgrids (segment_id) of an LV run.
    lv_nodes_df = grid_data.lv_data.lv_nodes
    if "segment_id" in substations.columns and "segment_id" in lv_nodes_df.columns:
        bc = lv_nodes_df[lv_nodes_df["node_type"] == "building_connection"]
        n_hc_per_seg = bc.groupby("segment_id").size()

        if "peak_kw" in bc.columns:
            from topr_core.analysis.aggregation import coincident_load_kva
            from topr_core.analysis.aggregation import load_vectors

            kva_per_seg = {
                seg: coincident_load_kva(load_vectors(group).sum(axis=0))
                for seg, group in bc.groupby("segment_id")
            }
        else:
            kva_per_seg = (n_hc_per_seg * 3.5 / 0.95).to_dict()

        _area_type = getattr(grid_data, "area_type", None)
        subs_seg = substations["segment_id"].reset_index(drop=True)
        trafo_gdf = trafo_gdf.reset_index(drop=True)
        _picked = subs_seg.map(lambda seg: _pick_mvlv_trafo(kva_per_seg.get(seg, 0.0), _area_type))
        trafo_gdf["std_type"] = [p[0] for p in _picked]
        # Substations needing more than one unit carry them in parallel. pandapower reads
        # this field directly, so capacity above a single 630 kVA unit needs no fabricated
        # standard type.
        trafo_gdf["parallel"] = [p[1] for p in _picked]

        _ceiling = mvlv_trafo_ceiling_kva(_area_type)
        _loads = [kva_per_seg.get(seg, 0.0) for seg in subs_seg]
        _over = [kva for kva in _loads if kva > _ceiling]
        _n_multi = sum(1 for p in _picked if p[1] > 1)
        _rated = [p[1] * float(p[0].split()[0]) * 1000 for p in _picked]
        _n_overloaded = sum(1 for kva, r in zip(_loads, _rated, strict=True) if kva > r)
        print(
            f"[transformers] {len(trafo_gdf)} MV/LV station(s), {_n_multi} with parallel units; "
            f"planning ceiling {_ceiling:.0f} kVA"
            + (f"; {len(_over)} above it (max {max(_over):.0f} kVA)" if _over else "")
            + (f"; {_n_overloaded} above their installed rating" if _n_overloaded else "")
        )
    grid_data.components_power.transformers.mv_lv = concat(
        [grid_data.components_power.transformers.mv_lv, trafo_gdf],
        ignore_index=True,
    )
    # add a synthetic tranformer on the first grid node if necessary
    if grid_data.components_power.transformers.mv_lv.empty:
        if "mv" not in power_levels:
            buses_lv = grid_data.lv_data.lv_nodes
            first_bus = buses_lv[buses_lv.node_type == "road_junction"].iloc[0]
            if grid_data.mv_data.mv_nodes.empty:
                # if there are no mv nodes, create a new one from data of the first lv bus
                dave_name = "node_5_0"
                mv_bus_df = GeoDataFrame(
                    {
                        "dave_name": dave_name,
                        "voltage_kv": [dave_settings["mv_voltage"]],
                        "voltage_level": [5],
                        "geometry": [first_bus.geometry],
                        "source": "topr internal",
                    },
                    crs=dave_settings["crs_main"],
                )
                grid_data.mv_data.mv_nodes = concat(
                    [grid_data.mv_data.mv_nodes, mv_bus_df], ignore_index=True
                )
                bus_hv = dave_name
            bus_lv = first_bus.dave_name
            # create transformer
            trafo_df = GeoDataFrame(
                {
                    "bus_hv": bus_hv,
                    "bus_lv": bus_lv,
                    "voltage_kv_hv": [dave_settings["mv_voltage"]],
                    "voltage_kv_lv": [0.4],
                    "voltage_level": [6],
                    "geometry": [first_bus.geometry],
                },
                crs=dave_settings["crs_main"],
            )
            grid_data.components_power.transformers.mv_lv = concat(
                [grid_data.components_power.transformers.mv_lv, trafo_df],
                ignore_index=True,
            )
        elif "lv" not in power_levels:
            pass
            # noch definieren

    # add dave name
    grid_data.components_power.transformers.mv_lv.insert(
        0,
        "dave_name",
        Series(
            [f"trafo_6_{x}" for x in grid_data.components_power.transformers.mv_lv.index],
            dtype=str,
        ),
    )
    # update progress
    pbar.update(10)


def create_transformers(grid_data):
    """
    Create MV/LV transformers from OEP substation data.
    """
    pbar = create_tqdm(desc="create transformers")

    # --- normalize power_levels ---
    raw = grid_data.target_input.power_levels
    power_levels = [
        str(level).lower() for sub in raw for level in (sub if isinstance(sub, list) else [sub])
    ]

    # --- MV/LV transformers ---
    # Allow transformer creation when substations exist, even if MV/LV nodes don't exist yet;
    # create_mv_lv_trafos handles creating missing nodes from substation data.
    if (
        any(x in power_levels for x in ["mv", "lv"])
        and not grid_data.components_power.substations.mv_lv.empty
        and grid_data.components_power.transformers.mv_lv.empty
    ):
        create_mv_lv_trafos(grid_data, power_levels, pbar)
    else:
        pbar.update(90)

    # --- finish ---
    pbar.update(10)
    pbar.close()

    # lv_nodes find closest node, hierbei wenn distanz mehr als 50 m dann leitung erstellen auf
    # lv ebene. schauen ob bereits ein Knoten existiert (distance <=10E-05?) da die bei mv ebene
    # schon erstellt werden, ansonsonsten knoten erstellen an dem trafo und mit dem nächsten
    # knoten verbinden + Leitung diese zusätzzliche Leitung auch bei hv/mv trafos mit rein
