# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

from types import SimpleNamespace

import pandas as pd
import pytest

from topr_core.create import _write_area_metrics


def _grid(trafos):
    nodes = pd.DataFrame(
        {
            "dave_name": [f"b{i}" for i in range(40)],
            "node_type": "building_connection",
            "subst_dave_name": ["s0"] * 20 + ["s1"] * 20,
        }
    )
    lines = pd.DataFrame(
        {
            "line_type": ["line_connections", "line_connections", "line_buildings"],
            "length_km": [0.2, 0.1, 0.05],
            "parallel": [2, None, None],
        }
    )
    stations = pd.DataFrame({"dave_name": ["s0", "s1"], "source": ["osm", "greenfield"]})
    return SimpleNamespace(
        area_type="semi-urban",
        components_power=SimpleNamespace(
            substations=SimpleNamespace(mv_lv=stations),
            transformers=SimpleNamespace(mv_lv=trafos),
        ),
        lv_data=SimpleNamespace(lv_nodes=nodes, lv_lines=lines),
    )


def test_the_metrics_hold_the_capacity_of_the_transformers_built(tmp_path):
    # the CSV used to be written before the transformers existed, so it always held an
    # estimate from building counts instead of the installed capacity
    trafos = pd.DataFrame(
        {"std_type": ["0.63 MVA 20/0.4 kV", "0.25 MVA 20/0.4 kV"], "parallel": [2, 1]}
    )
    _write_area_metrics(_grid(trafos), tmp_path, "_x", None, None, None)
    row = pd.read_csv(tmp_path / "area_type_sensitivity_x.csv").iloc[0]
    assert row.total_substation_mva == pytest.approx(2 * 0.63 + 0.25)
    assert row.n_greenfield_substations == 1
    # street cables only, a section laid twice counted twice
    assert row.total_main_cable_km == pytest.approx(2 * 0.2 + 0.1)
