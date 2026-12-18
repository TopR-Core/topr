"""Validation runs of the paper: for each city an LV run, an MV run on the LV run's stations and
the combined LV + MV export, then the comparison metrics in results/summary.csv.

    python run_city.py badhonnef               # one city
    python run_city.py erlangen bonn            # several, one after the other
    python run_city.py --summary badhonnef      # metrics of the city's latest run only
    python run_city.py --meshed badhonnef       # LV in the meshed operating profile

The five cities are the paper's independent areas. Its three calibration areas (DSO-A, DSO-B,
DSO-C) are not included: their reference data is the operators' own and confidential.

Without --meshed the LV grid is built in the radial profile, TopR's default and the profile of
the paper's runs. A meshed run goes to its own folder (<tag>_meshed) and its own row in
summary.csv, so it never replaces the radial one.

Every run writes to output/<city>/<tag>/ and records there which TopR code produced it
(run_info.json), so a rerun after a code change does not overwrite an earlier one. The git
commands only read the branch, commit and changed files; nothing is committed or pushed.
"""

import json
import subprocess
import sys
import time
import traceback
from datetime import UTC
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely import make_valid
from shapely import union_all

from topr_core.create import create_grid
from topr_core.io.combine_outputs import combine_from_dirs

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
AREAS = HERE / "areas"
OUTPUT = HERE / "output"
SUMMARY_CSV = HERE / "results" / "summary.csv"

# target: how create_grid selects the area — postalcode, town_name, or own_area (a polygon
# file in areas/). The HV/MV substations of every city come from the OEP table (paper, Step 8).
CITIES = {
    "badhonnef": {
        # Bad Honnef AG's Netzgebiet is "das Gebiet der Stadt Bad Honnef", PLZ 53604
        "target": {"postalcode": ["53604"]},
        "area_type": "semi-urban",
    },
    "emsdetten": {
        # Stadtwerke Emsdetten's Versorgungsgebiet (72.06 km²) is the Stadt Emsdetten
        "target": {"town_name": ["Emsdetten"]},
        "area_type": "semi-urban",
    },
    "freiberg": {
        # Freiberger Stromversorgung: core city plus Zug and Kleinwaltersdorf, all in PLZ 09599
        "target": {"postalcode": ["09599"]},
        "area_type": "semi-urban",
    },
    "erlangen": {
        # ESTW serves the city but not the districts incorporated in 1972 (Frauenaurach,
        # Kriegenbrunn, Kosbach, Häusling): the admin boundary over-covers by about 5-10 %
        "target": {"town_name": ["Erlangen"]},
        "area_type": "urban",
    },
    "bonn": {
        # Bonn-Netz serves the whole city since 2015; the city's official boundary (README)
        "target": {"own_area": AREAS / "bonn_polygon.geojson"},
        "area_type": "urban",
    },
}

# households from the 2022 census, as described in the paper (Step 3)
HOUSEHOLDS = "zensus"


def git_info():
    """Branch, commit and uncommitted files of the TopR code (read only)."""

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(REPO), *args], capture_output=True, text=True
        ).stdout.strip()

    return {
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "commit": git("rev-parse", "--short", "HEAD"),
        "uncommitted_changes": git("status", "--short").splitlines(),
    }


def target_kwargs(cfg):
    """The area arguments of create_grid. A polygon file is read here, repaired if invalid
    and passed in lon/lat, which create_grid assumes for a polygon."""
    target = dict(cfg["target"])
    if "own_area" in target:
        area = gpd.read_file(target["own_area"]).to_crs("EPSG:4326")
        target["own_area"] = make_valid(union_all(area.geometry))
    return target


def _parallel(df):
    if "parallel" not in df.columns:
        return 1
    return pd.to_numeric(df["parallel"], errors="coerce").fillna(1)


def metrics(city, out):
    """The comparison metrics of one run, from its exported files."""
    lv = out / f"{city}_lv"
    trafos = gpd.read_file(lv / "transformers_mv_lv.geojson")
    mva = trafos["std_type"].str.extract(r"([\d.]+) MVA")[0].astype(float) * _parallel(trafos)
    lines = gpd.read_file(lv / "lv_lines.geojson")
    cable_km = lines["length_km"] * _parallel(lines)  # each physical cable
    service = lines["line_type"] == "line_buildings"
    mv_lines = gpd.read_file(out / f"{city}_mv" / "mv_lines.geojson")
    nodes = gpd.read_file(lv / "lv_nodes.geojson")
    customers = gpd.read_file(lv / "substations_mv_customer.geojson")
    return {
        "city": city,
        "run": out.name,
        "mvlv_stations": len(trafos),
        # installed MV/LV capacity: rated power x units of every station's transformer
        "installed_mva": round(float(mva.sum()), 2),
        # LV cable without service lines, each parallel cable counted
        "lv_main_cable_km": round(float(cable_km[~service].sum()), 2),
        "lv_service_cable_km": round(float(cable_km[service].sum()), 2),
        "lv_building_connections": int((nodes["node_type"] == "building_connection").sum()),
        "mv_cable_km": round(float((mv_lines["length_km"] * _parallel(mv_lines)).sum()), 2),
        "mv_customer_stations": len(customers),
    }


def write_summary(row):
    """Append one run's metrics to summary.csv, replacing an earlier row of the same run."""
    table = pd.read_csv(SUMMARY_CSV) if SUMMARY_CSV.exists() else pd.DataFrame()
    if not table.empty:
        table = table[~((table["city"] == row["city"]) & (table["run"] == row["run"]))]
    table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(SUMMARY_CSV, index=False)
    print(f"[run_city] metrics: {row}")


def run(city, lv_operation="radial"):
    cfg = CITIES[city]
    info = git_info()
    tag = f"{datetime.now(UTC).astimezone():%Y-%m-%d}_{info['branch']}_{info['commit']}".replace(
        "/", "-"
    )
    if lv_operation != "radial":
        tag += f"_{lv_operation}"
    out = OUTPUT / city / tag
    out.mkdir(parents=True, exist_ok=True)
    lv_name, mv_name = f"{city}_lv", f"{city}_mv"
    target = target_kwargs(cfg)
    timings = {}

    t0 = time.time()
    create_grid(
        **target,
        power_levels=["LV"],
        loads=False,
        transformers=True,
        filename=lv_name,
        output_format="geojson",
        output_folder=out,
        area_type=cfg["area_type"],
        households=HOUSEHOLDS,
        lv_operation=lv_operation,
    )
    timings["lv_s"] = round(time.time() - t0)

    t0 = time.time()
    create_grid(
        **target,
        power_levels=["MV"],
        transformers=False,
        loads=False,
        filename=mv_name,
        output_format="geojson",
        output_folder=out,
        mvlv_substation_file=out / lv_name / "substations_mv_lv.geojson",
        mv_customer_file=out / lv_name / "substations_mv_customer.geojson",
    )
    timings["mv_s"] = round(time.time() - t0)

    t0 = time.time()
    combine_from_dirs(mv_dir=out / mv_name, lv_dir=out / lv_name, output_dir=out / "combined")
    timings["combine_s"] = round(time.time() - t0)

    run_info = {
        "city": city,
        "config": {k: str(v) for k, v in cfg.items()},
        "households": HOUSEHOLDS,
        "lv_operation": lv_operation,
        "topr": info,
        "timings": timings,
        "finished": f"{datetime.now(UTC).astimezone():%Y-%m-%d %H:%M}",
    }
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2))
    write_summary(metrics(city, out))
    print(f"[run_city] {city} done in {sum(timings.values())} s -> {out}")


def latest_run(city, lv_operation="radial"):
    def operation(p):
        return json.loads((p / "run_info.json").read_text()).get("lv_operation", "radial")

    runs = sorted(
        p
        for p in (OUTPUT / city).iterdir()
        if (p / "run_info.json").exists() and operation(p) == lv_operation
    )
    if not runs:
        raise FileNotFoundError(f"no finished run of {city} in {OUTPUT / city}")
    return runs[-1]


if __name__ == "__main__":
    args = sys.argv[1:]
    summary_only = "--summary" in args
    lv_operation = "meshed" if "--meshed" in args else "radial"
    names = [a for a in args if not a.startswith("--")] or ["badhonnef"]
    unknown = [n for n in names if n not in CITIES]
    if unknown:
        sys.exit(f"unknown city {unknown}; known: {list(CITIES)}")
    failed = []
    for name in names:
        try:
            if summary_only:
                write_summary(metrics(name, latest_run(name, lv_operation)))
            else:
                run(name, lv_operation)
        except Exception:
            # one city's failure (e.g. Overpass down) does not stop the others
            traceback.print_exc()
            failed.append(name)
    if failed:
        sys.exit(f"[run_city] failed: {failed}")
