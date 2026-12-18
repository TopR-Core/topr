# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

import importlib

import pytest
import requests

from topr_core.settings import dave_settings

# topr_core.datapool re-exports the oep_request function under the module's own name
oep_module = importlib.import_module("topr_core.datapool.oep_request")

ROWS = [{"subst_id": 1, "voltage": "110000"}]
META = {
    "title": "t",
    "description": "d",
    "resources": [{"spatial": {}, "sources": [{"title": "s"}], "schema": {"fields": []}}],
    "metaMetadata": {"metadataLicense": {}, "metadataVersion": "1"},
}


class _Response:
    def __init__(self, status_code, payload, url="https://oep"):
        self.status_code = status_code
        self._payload = payload
        self.url = url

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


@pytest.fixture
def oep(monkeypatch, tmp_path):
    """Redirect the cache and register a geometry-free test table."""
    monkeypatch.setitem(dave_settings, "oep_cache_dir", tmp_path)
    tables = {**dave_settings["oep_tables"], "test_table": ("schema", None, None)}
    monkeypatch.setitem(dave_settings, "oep_tables", tables)
    answers = {"rows": _Response(200, ROWS), "meta": _Response(200, META)}

    def get(url, timeout=None, verify=None):
        answer = answers["meta" if url.endswith("/meta/") else "rows"]
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(oep_module, "get", get)
    return answers


def test_successful_request_is_cached(oep, tmp_path):
    data, meta = oep_module.oep_request("test_table")
    assert list(data.subst_id) == [1]
    assert meta
    assert len(list(tmp_path.iterdir())) == 2


@pytest.mark.parametrize(
    "answer",
    [
        _Response(503, None),
        _Response(200, ValueError("Expecting value")),
        requests.ConnectionError("unreachable"),
    ],
)
def test_failed_request_raises_and_is_not_cached(oep, tmp_path, answer):
    # these used to become an empty table, cached permanently for non-geo tables
    oep["rows"] = answer
    with pytest.raises(oep_module.OEPRequestError):
        oep_module.oep_request("test_table")
    assert list(tmp_path.iterdir()) == []


def test_missing_meta_data_is_not_cached(oep, tmp_path):
    oep["meta"] = _Response(500, None)
    data, meta = oep_module.oep_request("test_table")
    assert list(data.subst_id) == [1]
    assert meta == {}
    assert list(tmp_path.iterdir()) == []
