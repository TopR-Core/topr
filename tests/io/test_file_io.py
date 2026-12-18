# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

from pathlib import Path

from topr_core.io.file_io import from_hdf
from topr_core.io.file_io import from_json
from topr_core.io.file_io import to_hdf


def test_hdf_round_trip(tmp_path):
    # from_hdf used DataFrame.append, which pandas 2 removed, so a dataset written with
    # output_format="hdf" could not be read back
    grid_data = from_json(Path(__file__).resolve().parents[1] / "dave_dataset.json")
    to_hdf(grid_data, tmp_path / "dataset.h5")
    read_back = from_hdf(tmp_path / "dataset.h5")
    assert len(read_back.lv_data.lv_nodes) == len(grid_data.lv_data.lv_nodes)
    assert len(read_back.lv_data.lv_lines) == len(grid_data.lv_data.lv_lines)
    assert len(read_back.buildings.residential) == len(grid_data.buildings.residential)
