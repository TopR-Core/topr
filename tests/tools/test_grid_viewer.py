# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

import importlib.util
import json
import re
from pathlib import Path

from geopandas import read_file

from topr_core import create_grid

_spec = importlib.util.spec_from_file_location(
    "grid_viewer", Path(__file__).resolve().parents[2] / "tools" / "grid_viewer.py"
)
grid_viewer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(grid_viewer)


def test_viewer_for_an_lv_run(offline_osm, tmp_path):
    area = (
        read_file(
            Path(__file__).resolve().parents[2] / "examples" / "example_geodata.gpkg",
            layer="hertingshausen",
        )
        .iloc[0]
        .geometry
    )
    create_grid(
        own_area=area,
        power_levels=["lv"],
        transformers=True,
        loads=False,
        output_format="geojson",
        output_folder=tmp_path,
        filename="hertingshausen",
        area_type="semi-urban",
    )
    page = grid_viewer.write_viewer(tmp_path, tmp_path / "grid.html", title="Hertingshausen")
    html = page.read_text(encoding="utf-8")
    payload = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)
    data = json.loads(payload.group(1))
    assert data["summary"]["stations"] == len(data["stations"]) > 0
    # the cash-and-carry store and the DIY store, among others, get customer stations, labelled
    # with their OSM names
    labels = {c["label"] for c in data["customers"]}
    assert {"Ratio Land", "Hagebaumarkt"} <= labels
    assert data["lv_main"]["geom"]
    assert data["buildings"]["residential"]
    assert '"title": "Hertingshausen"' in html
