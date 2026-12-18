"""The paper's sensitivity figure: installed MV/LV capacity and main-feeder cable length on Bad
Honnef against the three clustering parameters, from results/sweep.csv (written by
sweep_sensitivity.py).

    python plot_sensitivity.py

Rows: the two metrics. Columns: r, hc_max, hc_min, each varied with the other two at the
semi-urban preset (450 m, 150, 30); no title, as the paper's caption names the area; axis labels
in the paper's symbols; each row +-20 % around the baseline. Also prints the swing of each metric
relative to the baseline, as quoted in the text. Writes figures/area_type_sensitivity.png/.pdf.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"

PRESET = {"radius_m": 450, "hc_max": 150, "hc_min": 30}
PARAMS = ["radius_m", "hc_max", "hc_min"]
METRICS = [
    ("installed_mva", "Installed MV/LV\ncapacity (MVA)", "darkorange"),
    ("lv_main_cable_km", "Main-feeder cable\nlength (km)", "seagreen"),
]
XLABEL = {
    "radius_m": r"$r$ (m)",
    "hc_max": r"$\mathrm{hc}_\mathrm{max}$",
    "hc_min": r"$\mathrm{hc}_\mathrm{min}$",
}


def sweep_of(df, param):
    """The runs varying param only, plus the baseline at the preset value."""
    others = [p for p in PARAMS if p != param]
    rows = df[df[param].notna() & df[others].isna().all(axis=1)].copy()
    base = df[df[PARAMS].isna().all(axis=1)].copy()
    base[param] = PRESET[param]
    return pd.concat([rows, base]).sort_values(param)


def main():
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(HERE / "results" / "sweep.csv")
    base = df[df[PARAMS].isna().all(axis=1)].iloc[0]
    plt.rcParams.update({"font.size": 6.5})
    fig, axes = plt.subplots(2, 3, figsize=(3.5, 2.9), sharey="row")
    for col, param in enumerate(PARAMS):
        sweep = sweep_of(df, param)
        for row, (metric, ylabel, colour) in enumerate(METRICS):
            ax = axes[row, col]
            ax.plot(sweep[param], sweep[metric], "o-", color=colour, linewidth=1, markersize=2.5)
            ax.plot(PRESET[param], base[metric], "*", color="crimson", markersize=7, zorder=5)
            ax.grid(alpha=0.3, linewidth=0.4)
            ax.tick_params(labelsize=5.5, length=2)
            if row == 1:
                ax.set_xlabel(XLABEL[param])
            if col == 0:
                ax.set_ylabel(ylabel)
            print(
                f"{param:<9} {metric:<17} {sweep[metric].min():7.2f} - {sweep[metric].max():7.2f}"
                f"  ({100 * (sweep[metric].min() / base[metric] - 1):+5.1f} % to "
                f"{100 * (sweep[metric].max() / base[metric] - 1):+5.1f} % of the baseline "
                f"{base[metric]:.2f})"
            )
    # both rows span +-20 % around the baseline, so that equal changes look equal, with the
    # baseline as a dashed line
    for row, (metric, _, _) in enumerate(METRICS):
        axes[row, 0].set_ylim(0.8 * base[metric], 1.2 * base[metric])
        for ax in axes[row]:
            ax.axhline(base[metric], linestyle="--", color="grey", linewidth=0.6, alpha=0.7)
    fig.align_ylabels(axes[:, 0])
    plt.tight_layout(pad=0.4, w_pad=0.3, h_pad=0.6)
    for ext in ("png", "pdf"):
        fig.savefig(
            OUT / f"area_type_sensitivity.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02
        )
    print(f"saved {OUT / 'area_type_sensitivity.png'}")


if __name__ == "__main__":
    main()
