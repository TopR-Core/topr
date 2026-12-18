"""The dataset archive's inventory, in the schema of current and earlier TopR versions."""

from types import SimpleNamespace

import pytest
from pandas import DataFrame
from pandas import read_csv

from topr_core import archiv_io


def _grid_data(postalcode):
    target_input = DataFrame(
        {"typ": ["postalcode"], "data": [[postalcode]], "power_levels": [["lv"]]}
    )
    return SimpleNamespace(target_input=target_input, dave_version="0.1.0")


def _inventory(*, legacy):
    row = {
        "id": 1,
        "postalcode": "['53604']",
        "town_name": "None",
        "federal_state": "None",
        "power_levels": "['lv']",
        "dave_version": "0.1.0",
    }
    if legacy:  # written before gas was removed
        row = {**row, "gas_levels": "[]"}
    return DataFrame([row])


@pytest.fixture
def archive(tmp_path, monkeypatch):
    monkeypatch.setattr(
        archiv_io, "get_data_path", lambda filename=None, dirname=None: str(tmp_path / filename)
    )
    return tmp_path / "inventory.csv"


@pytest.mark.parametrize("legacy", [False, True], ids=["current", "with gas_levels"])
def test_an_earlier_inventory_reads_as_a_current_one(archive, legacy):
    # An inventory with gas_levels made the comparison raise "Operands are not aligned".
    # The lookup itself never matches a stored "None" (read_csv reads it as NaN), so a
    # listed dataset comes back as a new one -- DAVE's behaviour, left as it is while
    # saving to the archive is switched off (create.save_dataset_to_archiv).
    _inventory(legacy=legacy).to_csv(archive, index=False)
    assert archiv_io.archiv_inventory(_grid_data("53604"), read_only=True) == (False, "dataset_2")


def test_a_new_dataset_is_added_to_an_earlier_inventory_without_its_retired_column(archive):
    _inventory(legacy=True).to_csv(archive, index=False)
    assert archiv_io.archiv_inventory(_grid_data("53639")) == (False, "dataset_2")
    inventory = read_csv(archive)
    assert list(inventory.id) == [1, 2]
    assert "gas_levels" not in inventory.columns
