# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

"""
Combine MV and LV grid outputs into 7 unified GeoJSON files.

Usage (from grid_data in memory):
    from topr_core.io.combine_outputs import combine_grid_outputs
    combine_grid_outputs(grid_data, output_dir="path/to/output")

Usage (from an existing GeoJSON output directory):
    from topr_core.io.combine_outputs import combine_from_dir
    combine_from_dir(input_dir="path/to/geojsons", output_dir="path/to/combined")

Output files:
    stations.geojson        HV/MV + MV/LV + customer stations → station_type: hv_mv | mv_lv | mv_customer
    knots.geojson           MV nodes + LV knots         → knot_type: mv | lv
    grid_connections.geojson LV building connections
    lines.geojson           MV + LV lines               → line_type: mv | lv
                                                           lv_line_category: line_connections | line_buildings | substation_connection | distributor_feeder
                                                           std_type, parallel: cable type and number of parallel cables
    busbars.geojson         the stations' busbars       → station, voltage_kv, section (LV sections, MV double busbar A/B)
    switches.geojson        every switch                → switch_level: hv | mv | lv; switch_type, rated_current_a
                                                           (the switch's own; none for a fused_switch), fuse_rating_a
                                                           (its fuse: NH at LV, HH at MV),
                                                           closed: False for an open point (MV ring, LV open point, tie),
                                                           a disconnector to the other busbar, an HV/MV
                                                           substation's coupler, an earthing switch
                                                           in a station (station, bay, bay_kind): the switches of its
                                                           bays, see components.station_interiors for the terminals
                                                           in the grid: bus, the node the switch sits at, an end of its line
    transformers.geojson    the stations' transformers  → one row per unit: subst_dave_name (the station), std_type;
                                                           hv_bay_id / lv_bay_id, the switch next to each winding;
                                                           hv_busbar / lv_busbar; bus_hv, an MV node of the combined
                                                           knots where an MV network is combined; the HV/MV units too

A reader that builds every line closed joins the subgrids of neighbouring stations at their
open points: the switches have to be applied, the line cut from its node at an open switch.
The station interiors (components.station_interiors) open each station up into its busbars and
bays; a reader may also keep a station as one node per voltage and use only the grid's switches
(those without a station) and the open bay switches that lead out of a station.
"""

from pathlib import Path

import geopandas as gpd
from pandas import concat

from topr_core.components.station_interiors import station_interiors


def _safe_read(path):
    """Read a GeoJSON file if it exists and is non-empty, else return None."""
    p = Path(path)
    if p.exists() and p.stat().st_size > 0:
        try:
            gdf = gpd.read_file(str(p))
            return gdf if not gdf.empty else None
        except Exception:
            return None
    return None


def _write(gdf, path):
    if gdf is not None and not gdf.empty:
        gdf.to_file(str(path), driver="GeoJSON")
        print(f"  ✅ {Path(path).name}: {len(gdf)} features")
    else:
        print(f"  ⚠️  {Path(path).name}: no data, skipped")


def _merge(gdfs, type_col, type_vals):
    """
    Merge a list of GeoDataFrames, adding type_col = type_vals[i] to each.
    Returns a single GeoDataFrame or None if all inputs are None/empty.
    """
    parts = []
    for gdf, val in zip(gdfs, type_vals, strict=False):
        if gdf is not None and not gdf.empty:
            gdf = gdf.copy()
            gdf[type_col] = val
            parts.append(gdf)
    if not parts:
        return None
    result = concat(parts, ignore_index=True)
    # move type_col to first position after geometry
    cols = [c for c in result.columns if c not in ("geometry", type_col)]
    result = result[[type_col, *cols, "geometry"]]
    result = result.set_geometry("geometry")
    return result


def _bind_hv_terminals(transformers, mv_nodes):
    """
    Point each transformer's HV terminal (bus_hv) at an MV node of the combined grid.

    An LV run without MV gives its transformers synthetic HV terminals (node_5_*); a separate MV
    run names its station nodes after the stations. Where the terminal is not an MV node but the
    transformer's station (subst_dave_name) is, the station's node is its terminal. Without an MV
    network the terminals stay as they are.
    """
    if transformers is None or mv_nodes is None or "bus_hv" not in transformers.columns:
        return transformers
    if "subst_dave_name" not in transformers.columns:
        return transformers
    mv_names = set(mv_nodes["dave_name"])
    stale = ~transformers["bus_hv"].isin(mv_names) & transformers["subst_dave_name"].isin(mv_names)
    if not stale.any():
        return transformers
    transformers = transformers.copy()
    transformers.loc[stale, "bus_hv"] = transformers.loc[stale, "subst_dave_name"]
    print(f"  ↪ transformers: {int(stale.sum())} HV terminal(s) bound to their station's MV node")
    return transformers


def _combine(
    hv_mv_subs,
    mv_lv_subs,
    mv_nodes,
    lv_knots,
    lv_grid_connections,
    mv_lines,
    lv_lines,
    output_dir,
    mv_customer_subs=None,
    mv_switches=None,
    lv_switches=None,
    transformers=None,
    lv_busbars=None,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n🔄 Combining outputs → {output_dir}")

    # --- stations ---
    stations = _merge(
        [hv_mv_subs, mv_lv_subs, mv_customer_subs],
        "station_type",
        ["hv_mv", "mv_lv", "mv_customer"],
    )
    _write(stations, output_dir / "stations.geojson")

    # --- knots ---
    knots = _merge(
        [mv_nodes, lv_knots],
        "knot_type",
        ["mv", "lv"],
    )
    _write(knots, output_dir / "knots.geojson")

    # --- grid_connections ---
    _write(lv_grid_connections, output_dir / "grid_connections.geojson")

    # --- lines ---
    # Preserve LV's existing line_type detail under a renamed column
    if lv_lines is not None and not lv_lines.empty and "line_type" in lv_lines.columns:
        lv_lines = lv_lines.copy()
        lv_lines.rename(columns={"line_type": "lv_line_category"}, inplace=True)

    lines = _merge(
        [mv_lines, lv_lines],
        "line_type",
        ["mv", "lv"],
    )
    _write(lines, output_dir / "lines.geojson")

    # --- switches: the open points of the MV rings and of the LV grid, and the closed ones
    switches = _merge([mv_switches, lv_switches], "switch_level", ["mv", "lv"])
    # --- transformers of the MV/LV stations, their HV terminals on the combined MV network
    transformers = _bind_hv_terminals(transformers, mv_nodes)

    # --- the stations opened up into busbars and bays: every switch, a row per transformer unit
    busbars, switches, transformers = station_interiors(
        stations, transformers, lines, switches, mv_nodes=mv_nodes, lv_busbars=lv_busbars
    )
    _write(busbars, output_dir / "busbars.geojson")
    _write(switches, output_dir / "switches.geojson")
    _write(transformers, output_dir / "transformers.geojson")

    print(f"✅ Done. Combined files written to {output_dir}")


def combine_grid_outputs(mv_grid_data, output_dir, lv_grid_data=None):
    """
    Combine MV/LV layers from in-memory grid_data objects into 7 GeoJSON files.

    Parameters
    ----------
    mv_grid_data : davestructure
        Dataset returned by create_grid() for the MV run. When lv_grid_data is
        not provided this object is also used as the source for LV data (legacy
        single-run usage).
    output_dir : str or Path
        Directory where the combined files will be written.
    lv_grid_data : davestructure, optional
        Dataset returned by a separate create_grid() LV run. When provided, all
        LV layers (lv_lines, lv_knots, lv_grid_connections, mv_lv substations)
        are taken from this object instead of mv_grid_data.
    """

    def _get(obj, *attrs):
        for a in attrs:
            obj = getattr(obj, a, None)
            if obj is None:
                return None
        return obj if (obj is not None and hasattr(obj, "empty") and not obj.empty) else None

    lv_src = lv_grid_data if lv_grid_data is not None else mv_grid_data

    _combine(
        hv_mv_subs=_get(mv_grid_data, "components_power", "substations", "hv_mv"),
        mv_lv_subs=_get(lv_src, "components_power", "substations", "mv_lv"),
        mv_nodes=_get(mv_grid_data, "mv_data", "mv_nodes"),
        lv_knots=_get(lv_src, "lv_data", "lv_knots"),
        lv_grid_connections=_get(lv_src, "lv_data", "lv_grid_connections"),
        mv_lines=_get(mv_grid_data, "mv_data", "mv_lines"),
        lv_lines=_get(lv_src, "lv_data", "lv_lines"),
        output_dir=output_dir,
        mv_customer_subs=_get(lv_src, "components_power", "substations", "mv_customer"),
        mv_switches=_get(mv_grid_data, "mv_data", "mv_switches"),
        lv_switches=_get(lv_src, "lv_data", "lv_switches"),
        transformers=_get(lv_src, "components_power", "transformers", "mv_lv"),
        lv_busbars=_get(lv_src, "lv_data", "lv_busbars"),
    )


def combine_from_dirs(mv_dir, lv_dir, output_dir):
    """
    Combine MV and LV GeoJSON files from two separate output directories.

    Parameters
    ----------
    mv_dir : str or Path
        Directory containing the MV run GeoJSON exports.
    lv_dir : str or Path
        Directory containing the LV run GeoJSON exports.
    output_dir : str or Path
        Directory where the combined files will be written.
    """
    mv_dir = Path(mv_dir)
    lv_dir = Path(lv_dir)
    _combine(
        hv_mv_subs=_safe_read(mv_dir / "substations_hv_mv.geojson"),
        mv_lv_subs=_safe_read(lv_dir / "substations_mv_lv.geojson"),
        mv_nodes=_safe_read(mv_dir / "mv_nodes.geojson"),
        lv_knots=_safe_read(lv_dir / "lv_knots.geojson"),
        lv_grid_connections=_safe_read(lv_dir / "lv_grid_connections.geojson"),
        mv_lines=_safe_read(mv_dir / "mv_lines.geojson"),
        lv_lines=_safe_read(lv_dir / "lv_lines.geojson"),
        output_dir=output_dir,
        mv_customer_subs=_safe_read(lv_dir / "substations_mv_customer.geojson"),
        mv_switches=_safe_read(mv_dir / "mv_switches.geojson"),
        lv_switches=_safe_read(lv_dir / "lv_switches.geojson"),
        transformers=_safe_read(lv_dir / "transformers_mv_lv.geojson"),
        lv_busbars=_safe_read(lv_dir / "lv_busbars.geojson"),
    )


def combine_from_dir(input_dir, output_dir=None):
    """
    Combine MV/LV GeoJSON files from an existing output directory into unified files.

    Parameters
    ----------
    input_dir : str or Path
        Directory containing DAVE GeoJSON exports (e.g. mv_nodes.geojson, lv_lines.geojson, …).
    output_dir : str or Path, optional
        Where to write the combined files. Defaults to input_dir/combined/.
    """
    input_dir = Path(input_dir)
    if output_dir is None:
        output_dir = input_dir / "combined"

    _combine(
        hv_mv_subs=_safe_read(input_dir / "substations_hv_mv.geojson"),
        mv_lv_subs=_safe_read(input_dir / "substations_mv_lv.geojson"),
        mv_nodes=_safe_read(input_dir / "mv_nodes.geojson"),
        lv_knots=_safe_read(input_dir / "lv_knots.geojson"),
        lv_grid_connections=_safe_read(input_dir / "lv_grid_connections.geojson"),
        mv_lines=_safe_read(input_dir / "mv_lines.geojson"),
        lv_lines=_safe_read(input_dir / "lv_lines.geojson"),
        output_dir=output_dir,
        mv_customer_subs=_safe_read(input_dir / "substations_mv_customer.geojson"),
        mv_switches=_safe_read(input_dir / "mv_switches.geojson"),
        lv_switches=_safe_read(input_dir / "lv_switches.geojson"),
        transformers=_safe_read(input_dir / "transformers_mv_lv.geojson"),
        lv_busbars=_safe_read(input_dir / "lv_busbars.geojson"),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Combine MV/LV TopR outputs into unified files")
    parser.add_argument("input_dir", help="Directory containing DAVE GeoJSON exports")
    parser.add_argument("--output", "-o", help="Output directory (default: input_dir/combined)")
    args = parser.parse_args()

    combine_from_dir(args.input_dir, args.output)
