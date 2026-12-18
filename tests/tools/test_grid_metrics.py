# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

import importlib.util
from pathlib import Path

import pytest
from geopandas import GeoDataFrame
from shapely.geometry import LineString

_spec = importlib.util.spec_from_file_location(
    "grid_metrics", Path(__file__).resolve().parents[2] / "tools" / "grid_metrics.py"
)
grid_metrics = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(grid_metrics)


def _lines(n):
    return GeoDataFrame(
        {"line_type": "line_connections", "length_km": [0.1] * n},
        geometry=[LineString([(7, 50 + i / 1000), (7.001, 50 + i / 1000)]) for i in range(n)],
        crs="EPSG:4326",
    )


def _run(path, n_lv, n_mv):
    path.mkdir(parents=True)
    _lines(n_lv).to_file(path / "lv_lines.geojson")
    _lines(n_mv).to_file(path / "mv_lines.geojson")
    return path


def test_combined_run_reports_both_levels(tmp_path):
    # a folder with both LV and MV output used to be summarised as LV only
    base = _run(tmp_path / "base" / "run", 2, 1)
    cand = _run(tmp_path / "cand" / "run", 2, 2)
    rows = grid_metrics.compare(
        grid_metrics.summarise(base.parent), grid_metrics.summarise(cand.parent)
    )
    assert ("run", "mv.lines", 1, 2, "+100.0%") in rows


def test_output_folder_can_be_passed_directly(tmp_path):
    run = _run(tmp_path / "run", 1, 1)
    assert grid_metrics.summarise(run)["run"]["lv.lines"] == 1


def test_folder_without_output_is_an_error(tmp_path):
    with pytest.raises(SystemExit, match="no TopR"):
        grid_metrics.summarise(tmp_path)
