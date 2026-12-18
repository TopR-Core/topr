"""Offenbach am Main: a dense city, about 2,500 inhabitants per km², the urban example.

The target area is the town, found by its name.

The recipe of every example: an LV run, which places the MV/LV substations (mapped in OSM, and
synthetic ones where none are mapped) and builds the LV grid with its loads; an MV run, which
connects the LV run's substations in open rings; and the combined LV + MV export, one connected
network. All settings are TopR's defaults, those of the paper, except the area type.
"""

from pathlib import Path

from topr_core.create import create_grid
from topr_core.io.combine_outputs import combine_from_dirs
from topr_core.settings import dave_settings

_OUTPUT = Path(dave_settings["dave_output_dir"]) / "offenbach"
_LV_NAME, _MV_NAME = "offenbach_lv", "offenbach_mv"

# --- LV run
create_grid(
    town_name=["Offenbach am Main"],
    power_levels=["LV"],
    loads=True,
    transformers=True,
    filename=_LV_NAME,
    output_format="geojson",
    output_folder=_OUTPUT,
    area_type="urban",
)

# --- MV run on the LV run's substations; HV/MV substations from the Open Energy Platform's table
create_grid(
    town_name=["Offenbach am Main"],
    power_levels=["MV"],
    transformers=False,
    loads=False,
    filename=_MV_NAME,
    output_format="geojson",
    output_folder=_OUTPUT,
    mvlv_substation_file=_OUTPUT / _LV_NAME / "substations_mv_lv.geojson",
    mv_customer_file=_OUTPUT / _LV_NAME / "substations_mv_customer.geojson",
)

# --- combined LV + MV export
combine_from_dirs(
    mv_dir=_OUTPUT / _MV_NAME,
    lv_dir=_OUTPUT / _LV_NAME,
    output_dir=_OUTPUT / "offenbach_combined",
)
