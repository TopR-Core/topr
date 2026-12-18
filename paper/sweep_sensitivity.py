"""Sensitivity of TopR to the three clustering parameters (r, hc_min, hc_max) on Bad Honnef, for
the paper's sensitivity analysis. Each run varies one parameter around the semi-urban preset
(450 m, 30, 150) and keeps the other two; only the LV grid is built, as both metrics are LV.

    python -u sweep_sensitivity.py

Bad Honnef's OSM data is cached after the first run (~/.topr_osm_cache), so later runs do not
query Overpass. Every run writes to output/badhonnef_sweep/<tag>/<label>/ and one row to
results/sweep.csv. A run whose row is already in sweep.csv is skipped, so the sweep can be
restarted after an interruption.
"""

import json
import sys
import time
import traceback

import pandas as pd
from run_city import CITIES
from run_city import HERE
from run_city import HOUSEHOLDS
from run_city import OUTPUT
from run_city import git_info
from run_city import target_kwargs

from topr_core.create import create_grid

CITY = "badhonnef"

# label, radius_m, hc_min, hc_max (None keeps the semi-urban preset)
CONFIGS = [
    ("baseline", None, None, None),
    ("r200", 200, None, None),
    ("r300", 300, None, None),
    ("r400", 400, None, None),
    ("r500", 500, None, None),
    ("r600", 600, None, None),
    ("r700", 700, None, None),
    ("r800", 800, None, None),
    ("r1000", 1000, None, None),
    ("mx75", None, None, 75),
    ("mx100", None, None, 100),
    ("mx125", None, None, 125),
    ("mx175", None, None, 175),
    ("mx200", None, None, 200),
    ("mx250", None, None, 250),
    ("mx300", None, None, 300),
    ("mn5", None, 5, None),
    ("mn15", None, 15, None),
    ("mn45", None, 45, None),
    ("mn60", None, 60, None),
    ("mn80", None, 80, None),
    ("mn100", None, 100, None),
]

SWEEP_CSV = HERE / "results" / "sweep.csv"


def lv_metrics(lv_dir):
    """Installed MVA and LV main cable km, computed as in run_city.metrics."""
    import geopandas as gpd

    def parallel(df):
        if "parallel" not in df.columns:
            return 1
        return pd.to_numeric(df["parallel"], errors="coerce").fillna(1)

    trafos = gpd.read_file(lv_dir / "transformers_mv_lv.geojson")
    mva = trafos["std_type"].str.extract(r"([\d.]+) MVA")[0].astype(float) * parallel(trafos)
    lines = gpd.read_file(lv_dir / "lv_lines.geojson")
    km = lines["length_km"] * parallel(lines)
    main = lines["line_type"] != "line_buildings"
    return {
        "mvlv_stations": len(trafos),
        "installed_mva": round(float(mva.sum()), 2),
        "lv_main_cable_km": round(float(km[main].sum()), 2),
    }


def main():
    cfg = CITIES[CITY]
    info = git_info()
    tag = f"{info['branch']}_{info['commit']}".replace("/", "-")
    out = OUTPUT / f"{CITY}_sweep" / tag
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    if SWEEP_CSV.exists():
        table = pd.read_csv(SWEEP_CSV)
        done = set(table.loc[table["code"] == tag, "label"])
    target = target_kwargs(cfg)
    failed = []
    for label, radius_m, hc_min, hc_max in CONFIGS:
        if label in done:
            print(f"[sweep] {label} already in {SWEEP_CSV.name}, skipped")
            continue
        try:
            t0 = time.time()
            create_grid(
                **target,
                power_levels=["LV"],
                loads=False,
                transformers=True,
                filename=label,
                output_format="geojson",
                output_folder=out,
                area_type=cfg["area_type"],
                households=HOUSEHOLDS,
                radius_m=radius_m,
                hc_min=hc_min,
                hc_max=hc_max,
            )
            row = {
                "label": label,
                "radius_m": radius_m,
                "hc_min": hc_min,
                "hc_max": hc_max,
                **lv_metrics(out / label),
                "runtime_s": round(time.time() - t0),
                "code": tag,
                "uncommitted_changes": json.dumps(info["uncommitted_changes"]),
            }
            SWEEP_CSV.parent.mkdir(parents=True, exist_ok=True)
            pd.concat(
                [
                    pd.read_csv(SWEEP_CSV) if SWEEP_CSV.exists() else pd.DataFrame(),
                    pd.DataFrame([row]),
                ],
                ignore_index=True,
            ).to_csv(SWEEP_CSV, index=False)
            print(f"[sweep] {label}: {row}", flush=True)
        except Exception:
            # one failed run does not stop the sweep
            traceback.print_exc()
            failed.append(label)
    if failed:
        sys.exit(f"[sweep] failed: {failed}")


if __name__ == "__main__":
    main()
