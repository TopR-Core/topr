"""Bad Honnef: a small town on the Rhine, the semi-urban example.

The local DSO, Bad Honnef AG, states that its network area is "das Gebiet der Stadt Bad Honnef",
so the town's postal code 53604 is the target area. Bad Honnef is one of the paper's validation
cities (paper/run_city.py runs it as the paper did).

The recipe of every example: an LV run, which places the MV/LV substations (mapped in OSM, and
synthetic ones where none are mapped) and builds the LV grid with its loads; an MV run, which
connects the LV run's substations in open rings; and the combined LV + MV export, one connected
network. All settings are TopR's defaults, those of the paper, except the area type.
"""

from pathlib import Path

from topr_core.create import create_grid
from topr_core.io.combine_outputs import combine_from_dirs
from topr_core.settings import dave_settings

_OUTPUT = Path(dave_settings["dave_output_dir"]) / "badhonnef"
_LV_NAME, _MV_NAME = "badhonnef_lv", "badhonnef_mv"

# --- LV run
create_grid(
    postalcode=["53604"],
    power_levels=["LV"],
    loads=True,
    transformers=True,
    filename=_LV_NAME,
    output_format="geojson",
    output_folder=_OUTPUT,
    area_type="semi-urban",
)

# --- MV run on the LV run's substations; HV/MV substations from the Open Energy Platform's table
create_grid(
    postalcode=["53604"],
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
    output_dir=_OUTPUT / "badhonnef_combined",
)
