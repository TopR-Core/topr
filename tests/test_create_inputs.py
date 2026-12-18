"""What create_grid accepts before it fetches anything."""

import pytest

from topr_core.create import _check_request
from topr_core.create import create_grid
from topr_core.create import fetch_geodata_only
from topr_core.create import format_input_levels


@pytest.mark.parametrize(
    ("levels", "expected"),
    [
        (["lv"], ["lv"]),
        (["MV"], ["mv"]),
        (["MV", "LV"], ["lv", "mv"]),
        (["all"], ["lv", "mv"]),
        (["ALL"], ["lv", "mv"]),
        ([], []),
    ],
)
def test_valid_levels_are_normalised(levels, expected):
    assert format_input_levels(levels) == expected


@pytest.mark.parametrize("levels", [["hv"], ["low"], ["lv", "ehv"], ["all", "lv"]])
def test_an_unknown_level_names_the_valid_ones(levels):
    with pytest.raises(ValueError, match="TopR builds 'lv', 'mv'"):
        format_input_levels(levels)


def test_a_run_with_levels_or_geodata_goes_ahead():
    _check_request(["lv"], [])
    _check_request([], ["roads"])
    _check_request(["lv", "mv"], ["all"])


def test_a_run_without_levels_or_geodata_stops_before_fetching_anything():
    # no area either: the check comes first, so neither call touches the network
    with pytest.raises(ValueError, match="Nothing to build"):
        create_grid()
    with pytest.raises(ValueError, match="Nothing to build"):
        fetch_geodata_only()
