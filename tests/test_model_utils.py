# Copyright (c) 2022-2024 by Fraunhofer Institute for Energy Economics and Energy System Technology (IEE)
# Kassel and individual contributors (see AUTHORS file for details).
# All rights reserved.
# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

from pathlib import Path

import pytest
from pandas import DataFrame

from topr_core.dave_structure import create_empty_dataset
from topr_core.io.file_io import from_json
from topr_core.model_utils import clean_up_data


def _target_input(power_levels):
    """
    Build the one-row target_input frame that clean_up_data reads. Only the power_levels
    cell matters; the rest mirrors what target_area writes for an own-area run.
    """
    return DataFrame(
        {
            "typ": ["own area"],
            "data": [None],
            "power_levels": [power_levels],
        }
    )


def _populated_dataset():
    """
    A current-schema dataset holding real MV/LV grid data.

    The tables are lifted out of dave_dataset.json rather than the file being used
    directly: that fixture predates the removal of the EHV/HV sections, so loading it
    as-is would hand clean_up_data a shape create_grid can no longer produce - which is
    exactly the shape this test exists to guard against.
    """
    old = from_json(Path(__file__).resolve().parent / "dave_dataset.json")
    grid_data = create_empty_dataset()
    grid_data.mv_data.mv_nodes = old.mv_data.mv_nodes.copy()
    grid_data.mv_data.mv_lines = old.mv_data.mv_lines.copy()
    grid_data.lv_data.lv_nodes = old.lv_data.lv_nodes.copy()
    grid_data.lv_data.lv_lines = old.lv_data.lv_lines.copy()
    grid_data.components_power.transformers.mv_lv = old.components_power.transformers.mv_lv.copy()
    grid_data.components_power.substations.mv_lv = old.components_power.substations.mv_lv.copy()
    grid_data.target_input = _target_input(["lv"])
    return grid_data


def test_clean_up_data_runs_on_populated_dataset():
    """
    clean_up_data must survive a dataset built by the current create_empty_dataset.

    It read grid_data.ehv_data until the EHV/HV sections were removed from the schema,
    which crashed every run with power levels set - at the very end of the pipeline and
    before the dataset was saved.
    """
    grid_data = _populated_dataset()
    nodes_before = len(grid_data.lv_data.lv_nodes)
    lines_before = len(grid_data.lv_data.lv_lines)
    assert nodes_before, "fixture carries no LV nodes to clean"
    assert lines_before, "fixture carries no LV lines to clean"

    clean_up_data(grid_data)

    # remove_lv_dangling_stubs is the one stage that changes anything on this data.
    # The crash aborted the chain before it ran, so pin that it is reached.
    assert len(grid_data.lv_data.lv_nodes) < nodes_before
    assert len(grid_data.lv_data.lv_lines) < lines_before


@pytest.mark.parametrize("power_levels", [["lv"], ["mv"], ["mv", "lv"]])
def test_clean_up_data_runs_on_empty_dataset(power_levels):
    """
    The degenerate path: an empty dataset for every level combination that
    format_input_levels can produce.
    """
    grid_data = create_empty_dataset()
    grid_data.target_input = _target_input(power_levels)

    clean_up_data(grid_data)


if __name__ == "__main__":
    pytest.main([__file__, "-xs"])
