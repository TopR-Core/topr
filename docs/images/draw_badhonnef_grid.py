"""Draws the README's picture, badhonnef_grid.png: Bad Honnef's MV rings over the LV grid, with
the stations and the LV grid's open switches.

    python paper/run_city.py badhonnef
    python docs/images/draw_badhonnef_grid.py paper/output/badhonnef/<run>

The picture in the README was drawn from the run 2026-12-18_release-v1.0_e32a468. An optional
second argument sets the output file (default: badhonnef_grid.png next to this script).
"""

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# one colour per MV ring; no red, which marks the open switches
RING_COLOURS = [
    "#1f77b4",
    "#2ca02c",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#17becf",
    "#ff7f0e",
    "#bcbd22",
    "#08306b",
    "#b8860b",
    "#00a86b",
    "#6a3d9a",
]


def draw(run, out):
    crs = 3035  # metric projection, so the map is not distorted
    lv = gpd.read_file(run / "badhonnef_lv" / "lv_lines.geojson").to_crs(crs)
    mv = gpd.read_file(run / "badhonnef_mv" / "mv_lines.geojson").to_crs(crs)
    lv_switches = gpd.read_file(run / "badhonnef_lv" / "lv_switches.geojson").to_crs(crs)
    stations = gpd.read_file(run / "combined" / "stations.geojson").to_crs(crs)
    area = gpd.read_file(run / "badhonnef_lv" / "area_boundary.geojson").to_crs(crs)

    fig, ax = plt.subplots(figsize=(10, 6.4))
    area.boundary.plot(ax=ax, color="#9a9a9a", linewidth=0.6, linestyle="--")
    house = lv["line_type"] == "line_buildings"
    lv[house].plot(ax=ax, color="#d9d9d9", linewidth=0.25)
    lv[~house].plot(ax=ax, color="#7f7f7f", linewidth=0.45)

    rings = sorted(mv["ring_id"].dropna().unique())
    if len(rings) > len(RING_COLOURS):
        sys.exit(f"{len(rings)} MV rings but only {len(RING_COLOURS)} colours")
    for ring, colour in zip(rings, RING_COLOURS, strict=False):
        mv[mv["ring_id"] == ring].plot(ax=ax, color=colour, linewidth=1.8)
    if mv["ring_id"].isna().any():
        mv[mv["ring_id"].isna()].plot(ax=ax, color="#1f3b73", linewidth=1.8)

    open_switches = lv_switches[~lv_switches["closed"].astype(bool)]
    open_switches.plot(
        ax=ax, color="#d62728", edgecolor="white", linewidth=0.3, markersize=9, zorder=4
    )
    kind = stations["station_type"]
    stations[kind == "mv_lv"].plot(
        ax=ax, color="white", edgecolor="black", marker="s", markersize=14, linewidth=0.6, zorder=5
    )
    stations[kind == "mv_customer"].plot(
        ax=ax,
        color="#ffbf00",
        edgecolor="black",
        marker="s",
        markersize=14,
        linewidth=0.6,
        zorder=5,
    )
    stations[kind == "hv_mv"].plot(ax=ax, color="black", marker="^", markersize=90, zorder=6)

    ax.set_axis_off()
    handles = [
        Line2D([], [], color="#7f7f7f", linewidth=1, label="LV cables"),
        Line2D([], [], color="#1f77b4", linewidth=2, label="MV rings, one colour per ring"),
        Line2D(
            [], [], marker="^", color="black", linestyle="", markersize=8, label="HV/MV substation"
        ),
        Line2D(
            [],
            [],
            marker="s",
            color="white",
            markeredgecolor="black",
            linestyle="",
            markersize=5,
            label="MV/LV substation",
        ),
        Line2D(
            [],
            [],
            marker="s",
            color="#ffbf00",
            markeredgecolor="black",
            linestyle="",
            markersize=5,
            label="MV customer station",
        ),
        Line2D(
            [], [], marker="o", color="#d62728", linestyle="", markersize=4, label="LV open switch"
        ),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=3,
        fontsize=8,
        frameon=False,
    )
    # required by the ODbL licence of the OpenStreetMap data
    fig.text(0.99, 0.01, "Data © OpenStreetMap contributors", ha="right", fontsize=7, color="#555")
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved {out}: {len(rings)} MV rings, {len(open_switches)} open LV switches")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    run = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).with_name("badhonnef_grid.png")
    draw(run, out)
