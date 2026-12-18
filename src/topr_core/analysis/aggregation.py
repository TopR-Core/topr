# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

"""
LV aggregation module — pylovo/Kerber methodology.

For each building connection node: estimate peak load from building footprint
(peak_load_household_kw × n_households for residential; floor area × W/m² of its use for the others).
Apply Kerber coincidence factor per feeder, then aggregate to station level.

The coincidence factor is taken per load category, as pylovo does (Kerber 2011, eq. 3.2;
the category loads are added): residential load over its households, commercial and public
load over their buildings, each with its own asymptote g_inf (cf_g_inf_residential,
cf_g_inf_commercial, cf_g_inf_public). A school among 200 households keeps most of its
load, instead of being diversified like one more household.

Reference: Kerber (2010) §5.1.2.5; pylovo config_version.yaml.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from geopandas import GeoDataFrame
from shapely.geometry import Polygon

from topr_core.datapool.zensus import read_zensus_households
from topr_core.settings import dave_settings


def coincidence_units(nodes) -> pd.Series:
    """
    Units the coincidence factor counts for each building connection: its households, or
    one for a connection without households (commercial). A building without load
    (peak_kw 0, such as a residential building in a census cell without households) counts
    none: it would diversify the load of the others, carrying none itself.

    Installed residential power is counted per household (n_households x
    peak_load_household_kw), so the diversity has to be counted per household as well.
    Counting connections instead gave a 20-household block g(1) = 1, i.e. its full
    installed power, which inflated transformer and cable sizing in multi-family areas.
    """
    if "n_households" not in nodes.columns:
        units = pd.Series(1, index=nodes.index)
    else:
        units = nodes["n_households"].fillna(0).astype(int).clip(lower=1)
    if "peak_kw" in nodes.columns:
        units = units.mask(nodes["peak_kw"] == 0, 0)
    return units


LOAD_CATEGORIES = ("residential", "commercial", "public")


def load_category(nodes) -> pd.Series:
    """
    The coincidence category of each building connection: residential with households,
    otherwise public for a building of buildings_public use and commercial for the rest.
    Without n_households (before estimate_building_peaks), the building tag decides.
    """
    tag = nodes["building"] if "building" in nodes.columns else pd.Series(None, index=nodes.index)
    tag = tag.fillna("yes").astype(str).str.lower()
    if "n_households" in nodes.columns:
        residential = nodes["n_households"].fillna(0) > 0
    else:
        residential = ~tag.isin(set(dave_settings["buildings_commercial"]))
    category = pd.Series("commercial", index=nodes.index)
    category[tag.isin(set(dave_settings["buildings_public"]))] = "public"
    category[residential] = "residential"
    return category


def coincidence_factor(n: int, category: str = "residential") -> float:
    """Kerber coincidence factor for ``n`` units of a load category (see coincidence_units).

    ``g(n) = g_inf + (1 - g_inf) * n ** -0.75``, tending to ``g_inf`` for large n, with
    ``g_inf`` the category's cf_g_inf_<category>. A single unit carries its full
    installed load, so ``g(1) = 1``.
    """
    if n <= 0:
        return 0.0
    if n == 1:
        return 1.0
    g_inf = dave_settings[f"cf_g_inf_{category}"]
    return g_inf + (1.0 - g_inf) * (n**-0.75)


def coincident_kva(installed_kw: float, n: int, category: str = "residential") -> float:
    """Coincident apparent power (kVA) of ``n`` units of one category carrying ``installed_kw``.

    This is the load a single transformer sees: the coincidence factor is applied
    once to the whole group, not per feeder. Summing feeder-level coincident loads
    instead would overstate the station load substantially, because each feeder is
    diversified only against its own connections.
    """
    if n <= 0:
        return 0.0
    return installed_kw * coincidence_factor(n, category) / dave_settings["cos_phi_residential"]


def load_vectors(nodes, default_kw: float = 0.0) -> np.ndarray:
    """
    Installed peak (kW) and coincidence units of each building connection per category, as
    rows [kW, units] x LOAD_CATEGORIES that add up over any group of buildings; see
    coincident_load_kw. A building without peak_kw counts default_kw.
    """
    out = np.zeros((len(nodes), 2 * len(LOAD_CATEGORIES)))
    if not len(nodes):
        return out
    kw = (
        nodes["peak_kw"].fillna(default_kw).to_numpy(dtype=float)
        if "peak_kw" in nodes.columns
        else np.full(len(nodes), float(default_kw))
    )
    units = coincidence_units(nodes).to_numpy(dtype=float)
    column = load_category(nodes).map({c: i for i, c in enumerate(LOAD_CATEGORIES)}).to_numpy()
    rows = np.arange(len(nodes))
    out[rows, 2 * column] = kw
    out[rows, 2 * column + 1] = units
    return out


def coincident_load_kw(vector) -> float:
    """Coincident peak (kW) of a group of buildings from the sum of their load_vectors: the
    coincident loads of its categories, added."""
    return float(
        sum(
            vector[2 * i] * coincidence_factor(int(round(vector[2 * i + 1])), c)
            for i, c in enumerate(LOAD_CATEGORIES)
        )
    )


def coincident_load_kva(vector) -> float:
    """coincident_load_kw in kVA, at cos_phi_residential."""
    return coincident_load_kw(vector) / dave_settings["cos_phi_residential"]


def group_coincidence(nodes, groups) -> pd.Series:
    """
    The coincidence factor of every building within its group (``groups``, aligned with
    nodes; NaN for a building on its own): that of its category over the units of that
    category in the group. Scaling each building's peak by it makes a group's loads add up
    to its coincident load.
    """
    category = load_category(nodes)
    units = coincidence_units(nodes)
    key = pd.Series(groups, index=nodes.index, dtype=object)
    own = pd.Series([f"own:{i}" for i in range(len(nodes))], index=nodes.index)
    key = key.where(key.notna(), own)
    total = units.groupby([key, category]).transform("sum")
    return pd.Series(
        [coincidence_factor(int(u), c) for u, c in zip(total, category, strict=True)],
        index=nodes.index,
        dtype=float,
    )


def own_coincident_kw(nodes) -> pd.Series:
    """A building's own coincident peak: its installed peak times g of its own units."""
    return nodes["peak_kw"].fillna(0.0) * group_coincidence(nodes, None)


def _geom_area_m2(geom) -> float:
    """Return polygon area in m² — handles both Polygon and closed LineString geometries."""
    if geom is None or geom.is_empty:
        return 0.0
    if geom.geom_type in ("LineString", "LinearRing"):
        try:
            return Polygon(geom.coords).area
        except Exception:
            return 0.0
    return float(geom.area)


def aggregate_lv_loads(grid_data) -> None:
    """
    Compute coincident peak loads per feeder and per station and write results
    back into grid_data.

    Adds:
        - ``peak_kw`` and ``n_households`` columns to ``lv_data.lv_nodes``
          (building_connection rows only)
        - ``sim_kw``, ``installed_kw``, ``n_households``, ``gc_count``,
          ``cf_value`` onto tap node rows in ``lv_data.lv_nodes``
        - ``sim_kw``, ``gc_count``, ``feeder_count``, ``utilisation``
          onto ``components_power.substations.mv_lv``
        - ``analysis.lv_feeder_summary`` GeoDataFrame (one row per feeder)
    """
    lv_nodes = grid_data.lv_data.lv_nodes
    lv_lines = grid_data.lv_data.lv_lines

    if lv_nodes.empty or "feeder_id" not in lv_nodes.columns:
        return

    # peak_kw may already have been estimated earlier in the pipeline, so that the
    # topology sizing steps could use it (see estimate_building_peaks). Only redo the
    # estimation when it has not run yet.
    if "peak_kw" not in lv_nodes.columns:
        lv_nodes = _estimate_building_peaks(grid_data, lv_nodes)
        grid_data.lv_data.lv_nodes = lv_nodes

    feeder_df = _compute_feeder_aggregates(lv_nodes, lv_lines)

    _write_feeder_attrs_to_nodes(grid_data, feeder_df)
    _write_station_attrs(grid_data, feeder_df)

    grid_data.analysis.lv_feeder_summary = feeder_df


# ---------------------------------------------------------------------------
# Step 1: per-building peak load estimation
# ---------------------------------------------------------------------------


def estimate_building_peaks(grid_data) -> None:
    """
    Write ``peak_kw`` and ``n_households`` onto the building_connection rows of
    ``lv_data.lv_nodes``.

    Exposed separately from :func:`aggregate_lv_loads` so that the topology sizing
    steps (parallel cables, transformer rating) can run on estimated loads rather
    than on building counts. Unlike the feeder and station aggregation, this step
    needs no ``feeder_id``, so it can be called any time after LV node creation.

    Buildings that carry an estimate keep it. The census shares a cell's households among
    the buildings there at the first estimate; estimating again after the largest customers
    have left the LV grid (create_mv_customer_stations) would share theirs among the rest.
    """
    lv_nodes = grid_data.lv_data.lv_nodes
    if lv_nodes.empty or "node_type" not in lv_nodes.columns:
        return
    bc = lv_nodes[lv_nodes["node_type"] == "building_connection"]
    columns = ["peak_kw", "n_households"]
    if set(columns) <= set(lv_nodes.columns) and bc[columns].notna().all(axis=None):
        return
    grid_data.lv_data.lv_nodes = _estimate_building_peaks(grid_data, lv_nodes)


def _estimate_building_peaks(grid_data, lv_nodes: GeoDataFrame) -> GeoDataFrame:
    """Add peak_kw and n_households columns to building_connection rows."""
    settings = dave_settings
    peak_hh_kw = settings["peak_load_household_kw"]
    apt_size_m2 = settings["avg_apartment_size_m2"]
    crs_meter = settings["crs_meter"]
    single_family_tags = set(settings["buildings_residential"]) - {
        "yes",
        "residential",
        "apartments",
        "dormitory",
        "houseboat",
        "static_caravan",
    }
    commercial_tags = set(settings["buildings_commercial"])

    lv_nodes = lv_nodes.copy()
    lv_nodes["peak_kw"] = 0.0
    lv_nodes["n_households"] = 0

    bc_mask = lv_nodes["node_type"] == "building_connection"
    if not bc_mask.any():
        return lv_nodes

    bc_nodes = lv_nodes.loc[bc_mask].copy()

    # Classify nodes by building tag
    b_tag = bc_nodes.get("building", "").fillna("yes").str.lower()
    is_commercial = b_tag.isin(commercial_tags)
    res_idx = bc_nodes.index[~is_commercial]
    com_idx = bc_nodes.index[is_commercial]

    # --- Residential ---
    res_buildings = grid_data.buildings.residential
    if len(res_idx) > 0 and not res_buildings.empty:
        res_nodes = bc_nodes.loc[res_idx].to_crs(crs_meter)
        res_bld_proj = res_buildings.to_crs(crs_meter)[["building", "building:levels", "geometry"]]

        joined = gpd.sjoin_nearest(
            res_nodes[["dave_name", "building", "geometry"]],
            res_bld_proj,
            how="left",
            rsuffix="bld",
        )
        joined = joined[~joined.index.duplicated(keep="first")]

        # Floor count
        floors = joined["building:levels"].apply(_parse_floors)

        # Footprint area — use helper to handle LineString footprints from some GeoJSON exports
        bld_areas = res_bld_proj.geometry.apply(_geom_area_m2)
        joined_area = joined["index_bld"].map(bld_areas)

        gross_m2 = joined_area.fillna(0) * floors
        source = getattr(grid_data, "households", None) or settings["households"]
        cells = read_zensus_households() if source == "zensus" else None
        if cells is not None:
            # the building itself, not its connection point on the wall facing the road
            at = joined["index_bld"].map(res_bld_proj.geometry.representative_point())
            at = gpd.GeoSeries(at.where(at.notna(), res_nodes.geometry), crs=crs_meter)
            area = getattr(grid_data, "area", None)
            shape = (
                area.to_crs("EPSG:3035").union_all()
                if area is not None and not area.empty
                else None
            )
            n_hh = households_from_census(at.to_crs("EPSG:3035"), gross_m2, cells, area=shape)
            _report_census_households(grid_data, n_hh, at.to_crs("EPSG:3035"), cells)
        else:
            n_hh = (gross_m2 / apt_size_m2).clip(lower=1).round().astype(int)

            # Cap single-family buildings
            b_tag_joined = joined["building_left"].fillna("yes").str.lower()
            is_sf = b_tag_joined.isin(single_family_tags)
            n_hh = n_hh.where(~is_sf, n_hh.clip(upper=2))

            # building=yes is OSM's catch-all — we know nothing about actual use, so treat as 1 household
            n_hh = n_hh.where(b_tag_joined != "yes", 1)

        lv_nodes.loc[res_idx, "n_households"] = n_hh.values
        lv_nodes.loc[res_idx, "peak_kw"] = (n_hh * peak_hh_kw).values
    else:
        # Fallback: 1 household per node
        lv_nodes.loc[res_idx, "n_households"] = 1
        lv_nodes.loc[res_idx, "peak_kw"] = peak_hh_kw

    # --- Commercial / industrial ---
    com_buildings = grid_data.buildings.commercial
    if len(com_idx) > 0 and not com_buildings.empty:
        com_nodes = bc_nodes.loc[com_idx].to_crs(crs_meter)
        com_bld_proj = com_buildings.to_crs(crs_meter)
        levels = (
            com_bld_proj["building:levels"]
            if "building:levels" in com_bld_proj.columns
            else pd.Series(None, index=com_bld_proj.index)
        )

        joined_com = gpd.sjoin_nearest(
            com_nodes[["dave_name", "geometry"]],
            com_bld_proj[["geometry"]],
            how="left",
            rsuffix="bld",
        )
        joined_com = joined_com[~joined_com.index.duplicated(keep="first")]

        bld_areas_com = com_bld_proj.geometry.apply(_geom_area_m2)
        joined_area_com = joined_com["index_bld"].map(bld_areas_com).fillna(0)
        # floor area x the peak density of the building's use (nonresidential_peak_kw)
        tag = b_tag.loc[com_idx]
        floors = joined_com["index_bld"].map(levels)
        peak_com = nonresidential_peak_kw(joined_area_com, floors, tag)

        lv_nodes.loc[com_idx, "n_households"] = 0
        lv_nodes.loc[com_idx, "peak_kw"] = peak_com.values
    elif len(com_idx) > 0:
        lv_nodes.loc[com_idx, "n_households"] = 0
        lv_nodes.loc[com_idx, "peak_kw"] = peak_hh_kw

    return lv_nodes


def nonresidential_peak_kw(footprint_m2, levels, tag) -> pd.Series:
    """
    Peak load (kW) of non-residential buildings: footprint x floors x the peak density of
    their use (peak_load_nonresidential_w_m2, by building tag) x nonresidential_peak_factor. The floors are building:levels
    where OSM has them, nonresidential_floors for the use otherwise.
    """
    densities = dave_settings["peak_load_nonresidential_w_m2"]
    default_floors = dave_settings["nonresidential_floors"]
    tag = pd.Series(tag, index=footprint_m2.index).fillna("yes").astype(str).str.lower()
    w_m2 = tag.map(lambda t: densities.get(t, densities["default"]))
    tagged = pd.to_numeric(pd.Series(levels, index=footprint_m2.index), errors="coerce")
    # a tagged count counts when it is a finite number of at least one ("inf" parses too)
    valid = np.isfinite(tagged) & (tagged >= 1)
    floors = tagged.where(
        valid, tag.map(lambda t: default_floors.get(t, default_floors["default"]))
    )
    factor = dave_settings["nonresidential_peak_factor"]
    return footprint_m2 * floors.round() * w_m2 * factor / 1000


def _census_cell(points: gpd.GeoSeries) -> pd.DataFrame:
    """The 100 m census cell (its centre, EPSG:3035) each point lies in."""
    return pd.DataFrame(
        {
            "x": (np.floor(points.x / 100) * 100 + 50).astype("int64"),
            "y": (np.floor(points.y / 100) * 100 + 50).astype("int64"),
        },
        index=points.index,
    )


def households_from_census(
    points: gpd.GeoSeries, floor_m2: pd.Series, cells, area=None
) -> pd.Series:
    """
    Private households per residential building: the households of its 100 m census cell,
    shared among the cell's buildings by floor area.

    A cell the target area cuts counts with the share of it inside: its buildings outside are
    not in the grid, and its households are taken as spread evenly over it. The shares are
    rounded by largest remainder, so the buildings of a cell hold exactly its (rounded)
    households; on a tie the building listed first gets the household. A building in a cell
    without households holds none.

    INPUT:
        **points** (GeoSeries, EPSG:3035) - the buildings \n
        **floor_m2** (Series) - their floor areas, the weights; none counts as 1 m2 \n
        **cells** (DataFrame) - x, y (cell centres) and households, as read_zensus_households

    OPTIONAL:
        **area** (shapely geometry, EPSG:3035) - the target area
    """
    table = _census_cell(points)
    table["w"] = floor_m2.reindex(points.index).fillna(0).clip(lower=1).to_numpy()
    in_cell = cells.set_index(["x", "y"])["households"]
    held = in_cell.reindex(pd.MultiIndex.from_frame(table[["x", "y"]])).fillna(0)
    if area is not None:
        x, y = table["x"].to_numpy(), table["y"].to_numpy()
        squares = shapely.box(x - 50, y - 50, x + 50, y + 50)
        held = held * shapely.area(shapely.intersection(squares, area)) / 1e4
    table["cell_hh"] = held.round().to_numpy()
    cell = table.groupby(["x", "y"], sort=False)
    share = table["cell_hh"] * table["w"] / cell["w"].transform("sum")
    whole = share.floordiv(1)
    left = table["cell_hh"] - whole.groupby([table["x"], table["y"]], sort=False).transform("sum")
    rank = (
        (share - whole)
        .groupby([table["x"], table["y"]], sort=False)
        .rank(method="first", ascending=False)
    )
    return (whole + (rank <= left)).astype(int)


def _report_census_households(grid_data, n_hh: pd.Series, points: gpd.GeoSeries, cells) -> None:
    """Print how many census households the buildings hold, and how many of the target
    area's lie in cells without a residential building (flats above shops tagged retail,
    buildings OSM lacks)."""
    held = set(map(tuple, _census_cell(points).to_numpy()))
    area = getattr(grid_data, "area", None)
    lost = None
    if area is not None and not area.empty:
        shape = area.to_crs("EPSG:3035").union_all()
        x0, y0, x1, y1 = shape.bounds
        box = cells[cells.x.between(x0, x1) & cells.y.between(y0, y1)]
        inside = box[gpd.points_from_xy(box.x, box.y).within(shape)]
        lost = int(
            inside.households[[c not in held for c in zip(inside.x, inside.y, strict=True)]].sum()
        )
    print(
        f"[households] Zensus 2022: {int(n_hh.sum())} private households in {len(held)} cells "
        f"held by {int((n_hh > 0).sum())} of {len(n_hh)} residential buildings"
        + (f"; {lost} more in the area's cells without one" if lost is not None else ""),
        flush=True,
    )


def _parse_floors(val) -> int:
    try:
        return max(1, int(float(val)))
    except (TypeError, ValueError):
        return 2


# ---------------------------------------------------------------------------
# Step 2: feeder-level aggregation
# ---------------------------------------------------------------------------


def cable_length_km(lines) -> pd.Series:
    """Cable length of every line in km: a section laid with n parallel cables counts n times,
    as the DSO reference lengths count each physical cable."""
    if "parallel" not in lines.columns:
        return lines["length_km"].astype(float)
    return lines["length_km"] * pd.to_numeric(lines["parallel"], errors="coerce").fillna(1)


def _compute_feeder_aggregates(lv_nodes: GeoDataFrame, lv_lines: GeoDataFrame) -> GeoDataFrame:
    """Return one-row-per-feeder GeoDataFrame with aggregated load metrics."""
    crs = dave_settings["crs_main"]

    bc_nodes = lv_nodes[lv_nodes["node_type"] == "building_connection"].copy()
    bc_nodes["segment_id"] = bc_nodes["segment_id"].astype(float).astype("Int64")

    # Tap node per feeder_id from substation_connection lines
    sc_lines = lv_lines[lv_lines["line_type"] == "substation_connection"]
    feeder_to_tap = (
        sc_lines.set_index("feeder_id")["to_bus"].to_dict() if not sc_lines.empty else {}
    )

    # Cable length per feeder
    lc_lines = lv_lines[lv_lines["line_type"] == "line_connections"]
    cable_len = (
        cable_length_km(lc_lines).groupby(lc_lines["feeder_id"]).sum().to_dict()
        if not lc_lines.empty
        else {}
    )

    # Tap node geometries
    name_to_geom = lv_nodes.set_index("dave_name")["geometry"].to_dict()

    records = []
    for feeder_id, group in bc_nodes.groupby("feeder_id"):
        n = len(group)
        installed_kw = float(group["peak_kw"].sum())
        n_hh = int(group["n_households"].sum())
        cf_units = int(coincidence_units(group).sum())
        seg_id = group["segment_id"].iloc[0]

        # each load category diversified over its own units, then added; cf_value is the
        # resulting factor over the feeder's whole installed peak
        sim_kw = coincident_load_kw(load_vectors(group).sum(axis=0))
        cf_value = sim_kw / installed_kw if installed_kw > 0 else 0.0

        tap_name = feeder_to_tap.get(feeder_id)
        tap_geom = name_to_geom.get(tap_name) if tap_name else None

        records.append(
            {
                "feeder_id": feeder_id,
                # segment_id is cast to nullable Int64 above, so a missing value is
                # pd.NA rather than None. `is not None` is True for pd.NA, which let
                # int(pd.NA) run and raise TypeError.
                "segment_id": None if pd.isna(seg_id) else int(seg_id),
                "tap_node": tap_name,
                "gc_count": n,
                "n_households": n_hh,
                "cf_units": cf_units,
                "installed_kw": round(installed_kw, 3),
                "cf_value": round(cf_value, 4),
                "sim_kw": round(sim_kw, 3),
                "cable_length_km": round(cable_len.get(feeder_id, 0.0), 4),
                "geometry": tap_geom,
            }
        )

    if not records:
        return GeoDataFrame(
            columns=[
                "feeder_id",
                "segment_id",
                "tap_node",
                "gc_count",
                "n_households",
                "cf_units",
                "installed_kw",
                "cf_value",
                "sim_kw",
                "cable_length_km",
                "geometry",
            ],
            crs=crs,
        )

    return GeoDataFrame(records, crs=crs)


# ---------------------------------------------------------------------------
# Step 3: write attributes back to lv_nodes and substations
# ---------------------------------------------------------------------------


def _write_feeder_attrs_to_nodes(grid_data, feeder_df: GeoDataFrame) -> None:
    """Write feeder aggregation results onto tap node rows in lv_nodes."""
    lv_nodes = grid_data.lv_data.lv_nodes
    feeder_cols = ["sim_kw", "installed_kw", "n_households", "gc_count", "cf_value"]

    for col in feeder_cols:
        if col not in lv_nodes.columns:
            lv_nodes[col] = None

    name_to_idx = lv_nodes.reset_index().set_index("dave_name")["index"].to_dict()

    for _, row in feeder_df.iterrows():
        tap_name = row.get("tap_node")
        if tap_name is None:
            continue
        node_idx = name_to_idx.get(tap_name)
        if node_idx is None:
            continue
        for col in feeder_cols:
            lv_nodes.at[node_idx, col] = row[col]

    grid_data.lv_data.lv_nodes = lv_nodes


def _parse_kva(std_type) -> float:
    """Extract the kVA rating from a standard type string such as '0.63 MVA 20/0.4 kV'."""
    try:
        return float(str(std_type).split()[0]) * 1000.0
    except (ValueError, AttributeError, IndexError):
        return 0.0


def _station_ratings_by_segment(grid_data) -> dict:
    """Map segment_id to the kVA rating assigned by create_transformers().

    create_transformers() assigns std_type positionally: transformer row i belongs to
    substation row i (see components/transformers.py). _write_station_attrs in turn
    addresses substations by segment_id as row index, so segment_id, substation row and
    transformer row all coincide. The length check guards that assumption; if it fails
    the ratings are dropped rather than mismatched.
    """
    trafos = getattr(grid_data.components_power.transformers, "mv_lv", None)
    subs = grid_data.components_power.substations.mv_lv
    if trafos is None or trafos.empty or "std_type" not in trafos.columns:
        return {}
    if len(trafos) != len(subs):
        print(
            f"[aggregation] transformer count ({len(trafos)}) does not match substation "
            f"count ({len(subs)}); utilisation left unset"
        )
        return {}
    # Substations exceeding the 1.6 MVA single-unit ceiling carry the extra
    # capacity via the `parallel` field (see _pick_mvlv_trafo). Multiply the
    # std_type rating by parallel so utilisation reflects the true installed
    # capacity per station, not just one unit.
    if "parallel" in trafos.columns:
        parallel = (
            pd.to_numeric(trafos["parallel"], errors="coerce").fillna(1).astype(int).clip(lower=1)
        )
    else:
        parallel = [1] * len(trafos)
    ratings = [_parse_kva(s) * int(n) for s, n in zip(trafos["std_type"], parallel, strict=False)]
    return {seg: kva for seg, kva in enumerate(ratings) if kva > 0}


def _write_station_attrs(grid_data, feeder_df: GeoDataFrame) -> None:
    """Aggregate feeder results per station and write onto substations.mv_lv."""
    substations = grid_data.components_power.substations.mv_lv.reset_index(drop=True)
    if substations.empty:
        return

    cos_phi = dave_settings["cos_phi_residential"]
    # Rating actually assigned to each station by create_transformers(), keyed by
    # segment_id. Falls back to the settings default only where no transformer was
    # created -- e.g. runs with transformers=False, where utilisation is not
    # meaningful and is therefore left unset.
    rating_by_seg = _station_ratings_by_segment(grid_data)
    default_kva = dave_settings["mvlv_trafo_rated_kva"]

    # each station's buildings, as load vectors per category (see coincident_load_kw)
    nodes = grid_data.lv_data.lv_nodes
    bc = nodes[nodes["node_type"] == "building_connection"]
    seg = pd.to_numeric(bc["segment_id"], errors="coerce")
    vector_by_seg = {
        int(s): load_vectors(group).sum(axis=0) for s, group in bc.groupby(seg) if s == s
    }

    station_cols = ["sim_kw", "gc_count", "feeder_count", "trafo_kva", "utilisation"]
    for col in station_cols:
        if col not in substations.columns:
            substations[col] = None

    n_trafo_written = 0
    n_seg_iterated = 0
    n_seg_missing_rating = 0
    n_seg_unmatched = 0
    seg_ids_seen: list = []
    for seg_id, group in feeder_df.groupby("segment_id"):
        n_seg_iterated += 1
        seg_ids_seen.append(seg_id)
        if pd.isna(seg_id):
            n_seg_unmatched += 1
            continue
        seg_id_int = int(seg_id)
        # Station-level coincident load: apply Kerber CF once to the full segment,
        # not per feeder. Summing feeder-level sim_kw overstates the load because
        # each feeder's CF is computed against only its own connections (smaller n
        # → larger CF). See coincident_kva docstring and create_mv_lv_trafos:
        # both the sizing decision and this utilisation must use the same load model.
        n_hc = int(group["gc_count"].sum())
        vector = vector_by_seg.get(seg_id_int)
        sim_kva = 0.0 if vector is None else coincident_load_kva(vector)
        sim_kw = round(sim_kva * cos_phi, 3)
        trafo_kva = rating_by_seg.get(seg_id)
        if trafo_kva and trafo_kva > 0:
            utilisation = round(sim_kva / trafo_kva, 4)
        else:
            # No assigned rating: report the load but not a ratio against a
            # placeholder rating, which would be misleading.
            n_seg_missing_rating += 1
            trafo_kva, utilisation = None, None
        # .at[] with a label that is not in the index ENLARGES the frame rather than
        # raising, so the old `except (IndexError, KeyError)` could never fire: an
        # unknown segment_id silently appended a phantom substation row with
        # dave_name=NaN and geometry=None. That row then makes the len(trafos) vs
        # len(subs) check in _station_ratings_by_segment fail on the next call, which
        # leaves every station without a trafo_kva. Test membership explicitly.
        if seg_id_int not in substations.index:
            n_seg_unmatched += 1
            continue
        substations.at[seg_id_int, "sim_kw"] = sim_kw
        substations.at[seg_id_int, "gc_count"] = n_hc
        substations.at[seg_id_int, "feeder_count"] = len(group)
        substations.at[seg_id_int, "trafo_kva"] = trafo_kva
        substations.at[seg_id_int, "utilisation"] = utilisation
        if trafo_kva is not None:
            n_trafo_written += 1

    if not rating_by_seg:
        print(
            "[aggregation] no MV/LV transformer ratings available "
            f"(default {default_kva} kVA not used); utilisation left unset"
        )

    # Diagnostic: help pin down why trafo_kva / utilisation end up NULL.
    _ratings_sample = list(rating_by_seg.items())[:5]
    _seg_sample = seg_ids_seen[:5]
    print(
        f"[aggregation] _write_station_attrs: "
        f"rating_by_seg has {len(rating_by_seg)} entries (sample: {_ratings_sample}), "
        f"iterated {n_seg_iterated} feeder segment_ids (sample: {_seg_sample}), "
        f"wrote {n_trafo_written} trafo_kva values, "
        f"{n_seg_missing_rating} segments had no rating, "
        f"{n_seg_unmatched} had no matching substation row"
    )

    grid_data.components_power.substations.mv_lv = substations
