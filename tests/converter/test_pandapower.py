# Copyright (c) 2022-2024 by Fraunhofer Institute for Energy Economics and Energy System Technology (IEE)
# Kassel and individual contributors (see AUTHORS file for details).
# All rights reserved.
# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

from pathlib import Path

import pytest
from pandapower import create_bus
from pandapower import create_empty_network
from pandapower import create_ext_grid
from pandapower import create_line
from pandapower import create_load
from pandapower.auxiliary import pandapowerNet
from shapely.geometry import box

from topr_core.converter import create_pandapower
from topr_core.converter import power_processing
from topr_core.converter import reduce_network
from topr_core.io.file_io import from_json


def test_pp_converter():
    # read example dave dataset
    grid_data = from_json(Path(__file__).resolve().parents[1] / "dave_dataset.json")

    # url = "https://owncloud.fraunhofer.de/index.php/s/McrHKZ62ci0FxCN/download?path=%2F&files=core/"
    # response = requests.head(url, timeout=10)  # Verwende HEAD, um nur die Header abzurufen
    # assert response.status_code == 200, f"Data Repo is not available: {response.status_code}"

    net = create_pandapower(
        grid_data, opt_model=False, output_folder=Path(__file__).resolve(), save_data=False
    )
    assert isinstance(net, pandapowerNet)
    # check net elements
    # assert len(net.bus) == len(grid_data.mv_data.mv_nodes) + len(grid_data.lv_data.lv_nodes)
    # assert len(net.line) == len(grid_data.lv_data.lv_lines)
    # assert len(net.trafo) == len(grid_data.components_power.transformers.mv_lv)
    # assert not net.ext_grid.empty
    # !!! some of the nodes and lines are filtered wrongly out through the diagostic (disconnected elements)


def test_pp_converter_saves_into_output_folder(tmp_path):
    # the json used to be written to "<output_folder>\\dave_pandapower.json", which on
    # POSIX is a file next to the output folder rather than inside it
    grid_data = from_json(Path(__file__).resolve().parents[1] / "dave_dataset.json")
    create_pandapower(grid_data, opt_model=False, output_folder=tmp_path, save_data=True)
    assert (tmp_path / "dave_pandapower.json").is_file()


def _feeder(length_km):
    net = create_empty_network()
    buses = [create_bus(net, 20, geodata=(7.0 + 0.1 * i, 50.0)) for i in range(4)]
    create_ext_grid(net, buses[0])
    for i in range(3):
        create_line(
            net,
            buses[i],
            buses[i + 1],
            length_km[i],
            "NA2XS2Y 1x185 RM/25 12/20 kV",
            geodata=[(7.0 + 0.1 * i, 50.0), (7.1 + 0.1 * i, 50.0)],
        )
    create_load(net, buses[3], 0.1)
    return net


def test_power_processing_replaces_zero_length_lines():
    net = power_processing(_feeder([1.0, 0.0, 1.0]))
    assert 1 not in net.line.index
    assert ((net.switch.et == "b") & net.switch.closed).sum() == 1


def test_opf_result_is_kept_without_transformers():
    # the max of the empty res_trafo table is NaN, which made the acceptance check reject
    # a converged OPF that removed the line overload
    net = _feeder([1.0, 1.0, 1.0])
    net.load["p_mw"] = 1.0
    net = power_processing(net, opt_model=True, max_line_loading=1)
    assert net.load.p_mw_installed.iloc[0] == 1.0
    assert net.load.p_mw.iloc[0] == pytest.approx(net.res_load.p_mw.iloc[0])
    assert net.load.p_mw.iloc[0] < 1.0


@pytest.mark.parametrize(
    ("cross_border", "buses", "lines"), [(True, [0, 1, 2], [0, 1]), (False, [0, 1], [0])]
)
def test_reduce_network(cross_border, buses, lines):
    net = _feeder([1.0, 1.0, 1.0])
    reduce_network(net, box(6.95, 49.9, 7.15, 50.1), cross_border=cross_border)
    assert sorted(net.bus.index) == buses
    assert sorted(net.line.index) == lines


if __name__ == "__main__":
    pytest.main([__file__, "-xs"])
