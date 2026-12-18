"""The paper's validation figure: TopR's installed MV/LV capacity and main-feeder cable length as a
percentage of the reference, in the eight cities.

    python plot_validation.py

The five independent cities are computed from results/summary.csv (the latest run of each city,
written by run_city.py) and their operators' §23c EnWG publications below. The three calibration
areas (DSO-A, DSO-B, DSO-C) cannot be rerun: their references are the operators' own,
confidential grid data. They enter as the ratios the paper publishes, fixed below. Also prints
the ratios, means and standard deviations quoted in the paper. Writes
figures/validation_ratios.png/.pdf.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"

# city key in summary.csv -> (label in the paper, settlement class)
CITIES = {
    "badhonnef": ("Bad Honnef", "semi-urban"),
    "emsdetten": ("Emsdetten", "semi-urban"),
    "freiberg": ("Freiberg", "semi-urban"),
    "erlangen": ("Erlangen", "urban"),
    "bonn": ("Bonn", "urban"),
}

# §23c EnWG references (sources and reporting years in README.rst):
#   - MVA: "installierte Leistung der Umspannebene MS/NS"
#   - km: LV cable length ("Stromkreislänge Kabel, Niederspannung"), without overhead lines.
#     Emsdetten's 526.06 km includes the house-connection cables; the others do not say.
REFERENCES = {
    "total_MVA": {
        "badhonnef": 43.41,
        "emsdetten": 74.14,
        "freiberg": 81.0,
        "erlangen": 259.0,
        "bonn": 631.29,
    },
    "total_main_cable_km": {
        "badhonnef": 233.18,
        "emsdetten": 526.06,
        "freiberg": 316.0,
        "erlangen": 1111.13,
        "bonn": 2711.77,
    },
}
# TopR / reference (%) of the calibration areas, as published in the paper; their references
# are confidential, so they are not recomputed here
CALIBRATION_RATIOS = {
    "total_MVA": {"DSO-A": 112.7, "DSO-B": 65.0, "DSO-C": 85.4},
    "total_main_cable_km": {"DSO-A": 71.3, "DSO-B": 114.6, "DSO-C": 86.8},
}
CALIBRATION_CLASS = {"DSO-A": "semi-urban", "DSO-B": "semi-urban", "DSO-C": "urban"}

# summary.csv column of each metric: installed capacity, and LV cable without service lines
# (each parallel cable counted)
TOPR_COLUMN = {"total_MVA": "installed_mva", "total_main_cable_km": "lv_main_cable_km"}
# references whose LV cable length explicitly includes the house-connection cables: TopR's
# house-connection cables are added to its main-feeder length, so that both sides count the
# same cables
CABLE_INCLUDES_SERVICE = {"emsdetten"}

METRIC_NAME = {
    "total_MVA": "Installed MV/LV substation capacity",
    "total_main_cable_km": "Main-feeder cable length",
}
METRIC_UNIT = {"total_MVA": "MVA", "total_main_cable_km": "km"}

# IEEE single-column: 3.5" wide
FIG_WIDTH = 3.5
COLORS = {
    "semi-urban": "#3d5a80",
    "urban": "#ee6c4d",
    "in_band": "#4c956c",
    "mid_band": "#e0a030",
    "out_band": "#c44536",
}
# Agreement bands on the TopR/reference ratio, in percent: green close agreement, amber a
# deviation still within the spread of the reference data itself (§23c publications differ on
# whether service connections are counted), red a discrepancy that needs explaining
BAND_CLOSE = 15.0
BAND_LOOSE = 30.0


def load_ratios():
    """(label, class, ratio %, independent) per metric; TopR from each city's latest run."""
    summary = pd.read_csv(HERE / "results" / "summary.csv").sort_values("run")
    latest = summary.groupby("city").tail(1).set_index("city")
    ratios = {}
    for metric, refs in REFERENCES.items():
        rows = []
        for key, (label, cls) in CITIES.items():
            topr = float(latest.loc[key, TOPR_COLUMN[metric]])
            if metric == "total_main_cable_km" and key in CABLE_INCLUDES_SERVICE:
                topr += float(latest.loc[key, "lv_service_cable_km"])
            rows.append((label, cls, 100.0 * topr / refs[key], True))
        for label, ratio in CALIBRATION_RATIOS[metric].items():
            rows.append((label, CALIBRATION_CLASS[label], ratio, False))
        ratios[metric] = rows
    return ratios, latest["run"].to_dict()


def print_statistics(ratios, runs):
    """Ratios, mean and standard deviation per metric and group, as quoted in the paper."""
    print("runs used:", runs)
    for metric, rows in ratios.items():
        print(f"\n{metric}")
        for label, _, ratio, _ in sorted(rows, key=lambda r: -r[2]):
            print(f"  {label:<11} {ratio:6.1f} %")
        for group, independent in (("independent", True), ("calibration", False)):
            values = np.array([r for _, _, r, ind in rows if ind == independent])
            print(
                f"  {group}: mean {values.mean():.1f} %, sd {values.std(ddof=1):.1f} pp, "
                f"range {values.min():.0f}-{values.max():.0f} %"
            )


def band_colour(ratio_pct):
    """Colour for a TopR/reference ratio given in percent."""
    dev = abs(ratio_pct - 100.0)
    if dev <= BAND_CLOSE:
        return COLORS["in_band"]
    if dev <= BAND_LOOSE:
        return COLORS["mid_band"]
    return COLORS["out_band"]


def make_figure(ratios):
    OUT.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(FIG_WIDTH, 4.6), sharex=False)
    for ax, (metric, rows) in zip(axes, ratios.items(), strict=True):
        pts = sorted(rows, key=lambda r: -r[2])
        y = np.arange(len(pts))
        for yi, (_, _, r, _) in zip(y, pts, strict=True):
            ax.barh(yi, r, color=band_colour(r), edgecolor="black", linewidth=0.4, height=0.7)
            ax.text(r + 2, yi, f" {r:.0f}%", va="center", fontsize=6)
        ax.axvline(100, color="black", linestyle="--", linewidth=0.6, alpha=0.7)
        ax.set_yticks(y)
        ax.set_yticklabels([p[0] for p in pts], fontsize=7)
        ax.set_xlabel("TopR / reference (%)", fontsize=7)
        ax.set_title(
            f"{METRIC_NAME[metric]} ({METRIC_UNIT[metric]})",
            fontsize=8,
            fontweight="bold",
            loc="left",
        )
        ax.tick_params(axis="x", labelsize=6)
        ax.set_xlim(0, max(160, max(p[2] for p in pts) * 1.15))
        ax.invert_yaxis()
        ax.grid(axis="x", linestyle=":", alpha=0.4, linewidth=0.4)
        # city names coloured by settlement class
        for tick_lbl, p in zip(ax.get_yticklabels(), pts, strict=True):
            tick_lbl.set_color(COLORS[p[1]])

    handles = [
        Patch(color=COLORS["semi-urban"], label="semi-urban"),
        Patch(color=COLORS["urban"], label="urban"),
        Patch(color=COLORS["in_band"], label=f"within ±{BAND_CLOSE:.0f}% of ref"),
        Patch(color=COLORS["mid_band"], label=f"within ±{BAND_LOOSE:.0f}%"),
        Patch(color=COLORS["out_band"], label=f"outside ±{BAND_LOOSE:.0f}%"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.04),
        fontsize=6,
        frameon=False,
    )
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("pdf", "png"):
        plt.savefig(OUT / f"validation_ratios.{ext}", dpi=300, bbox_inches="tight")
    print(f"[figure] saved: {OUT / 'validation_ratios.png'}")
    plt.close(fig)


if __name__ == "__main__":
    ratios, runs = load_ratios()
    print_statistics(ratios, runs)
    make_figure(ratios)
