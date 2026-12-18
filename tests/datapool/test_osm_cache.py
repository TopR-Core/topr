# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

import importlib
import os
import time

import pytest
from shapely.geometry import box

from topr_core.settings import dave_settings

# topr_core.datapool re-exports the osm_request function under the module's own name
osm_module = importlib.import_module("topr_core.datapool.osm_request")

OSM_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6">
  <node id="1" lat="50.0" lon="7.0"><tag k="building" v="yes"/></node>
</osm>"""

OSM_XML_TIMEOUT = b"""<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6">
  <remark> runtime error: Query timed out in "query" at line 1 after 181 seconds. </remark>
  <node id="1" lat="50.0" lon="7.0"><tag k="building" v="yes"/></node>
</osm>"""

AREA = box(7.0, 50.0, 7.1, 50.1)


class _FakeResponse:
    def __init__(self, content):
        self._content = content

    def read(self):
        return self._content

    def getcode(self):
        return 200

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


@pytest.fixture
def overpass(monkeypatch, tmp_path):
    """Redirect the cache to a temporary directory and count calls to a fake Overpass."""
    monkeypatch.setitem(dave_settings, "osm_cache_dir", tmp_path)
    monkeypatch.setitem(dave_settings, "osm_cache_max_age_days", 30)
    fake = {"calls": 0, "content": OSM_XML}

    def fake_urlopen(req, timeout=None):
        fake["calls"] += 1
        return _FakeResponse(fake["content"])

    monkeypatch.setattr(osm_module, "urlopen", fake_urlopen)
    return fake


def _query(**kwargs):
    return osm_module.query_osm("node", AREA, tags="building", **kwargs)


def _cache_files(tmp_path):
    return list(tmp_path.glob("*.osm.xml"))


def test_second_query_is_served_from_cache(overpass, tmp_path):
    first, _ = _query()
    assert overpass["calls"] == 1
    assert len(_cache_files(tmp_path)) == 1
    second, _ = _query()
    assert overpass["calls"] == 1
    assert first.equals(second)


def test_raw_query_is_served_from_cache(overpass):
    _query(raw=True)
    content, _ = _query(raw=True)
    assert overpass["calls"] == 1
    assert content == OSM_XML


def test_db_update_bypasses_cache(overpass):
    _query()
    _query(db_update=True)
    assert overpass["calls"] == 2


def test_expired_cache_is_refetched(overpass, tmp_path):
    _query()
    (cache_file,) = _cache_files(tmp_path)
    old = time.time() - 31 * 86400
    os.utime(cache_file, (old, old))
    _query()
    assert overpass["calls"] == 2
    assert cache_file.stat().st_mtime > old


def test_cache_never_expires_when_max_age_is_none(overpass, tmp_path, monkeypatch):
    monkeypatch.setitem(dave_settings, "osm_cache_max_age_days", None)
    _query()
    (cache_file,) = _cache_files(tmp_path)
    old = time.time() - 365 * 86400
    os.utime(cache_file, (old, old))
    _query()
    assert overpass["calls"] == 1


def test_corrupt_cache_is_discarded_and_refetched(overpass, tmp_path):
    _query()
    (cache_file,) = _cache_files(tmp_path)
    cache_file.write_bytes(OSM_XML[:40])
    data, _ = _query()
    assert overpass["calls"] == 2
    assert not data.empty
    assert cache_file.read_bytes() == OSM_XML


def test_partial_response_is_returned_but_not_cached(overpass, tmp_path):
    overpass["content"] = OSM_XML_TIMEOUT
    data, _ = _query()
    assert not data.empty
    assert _cache_files(tmp_path) == []
    _query()
    assert overpass["calls"] == 2


def test_different_area_uses_different_cache_entry(overpass, tmp_path):
    _query()
    osm_module.query_osm("node", box(8.0, 51.0, 8.1, 51.1), tags="building")
    assert overpass["calls"] == 2
    assert len(_cache_files(tmp_path)) == 2


@pytest.fixture
def _no_sleep(monkeypatch):
    monkeypatch.setattr(osm_module, "sleep", lambda seconds: None)


def _failing_urlopen(errors, fake):
    """urlopen that raises the given errors in turn, then answers normally."""

    def urlopen(req, timeout=None):
        fake["calls"] += 1
        if errors:
            raise errors.pop(0)
        return _FakeResponse(fake["content"])

    return urlopen


def _http_error(code):
    return osm_module.HTTPError("https://overpass", code, "error", {}, None)


@pytest.mark.usefixtures("_no_sleep")
def test_overload_is_retried(overpass, monkeypatch):
    errors = [_http_error(504), _http_error(429), TimeoutError("timed out")]
    monkeypatch.setattr(osm_module, "urlopen", _failing_urlopen(errors, overpass))
    data, _ = _query()
    assert overpass["calls"] == 4
    assert not data.empty


@pytest.mark.usefixtures("_no_sleep")
def test_bad_query_is_not_retried(overpass, monkeypatch):
    # a 400 used to be retried every 60 s forever
    monkeypatch.setattr(osm_module, "urlopen", _failing_urlopen([_http_error(400)], overpass))
    with pytest.raises(osm_module.OSMRequestError, match="rejected"):
        _query()
    assert overpass["calls"] == 1


@pytest.mark.usefixtures("_no_sleep")
def test_retries_are_bounded(overpass, monkeypatch):
    monkeypatch.setitem(dave_settings, "osm_max_retries", 3)
    errors = [_http_error(504) for _ in range(5)]
    monkeypatch.setattr(osm_module, "urlopen", _failing_urlopen(errors, overpass))
    with pytest.raises(osm_module.OSMRequestError, match="3 attempts"):
        _query()
    assert overpass["calls"] == 3


XHTML_ERROR = b"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Strict//EN" "">
<html xmlns="http://www.w3.org/1999/xhtml"><body><p>runtime error: open64</p></body></html>"""


@pytest.mark.usefixtures("_no_sleep")
@pytest.mark.parametrize(
    "bad_answer",
    [b"<html>rate limited</html>", XHTML_ERROR, b"<?xml version='1.0'?><osm><node"],
    ids=["html", "xml-declared-xhtml", "truncated-osm"],
)
def test_non_osm_answer_is_retried_and_not_cached(overpass, monkeypatch, tmp_path, bad_answer):
    # an Overpass error page used to be cached and read back as an area without features
    contents = [bad_answer, OSM_XML]

    def urlopen(req, timeout=None):
        overpass["calls"] += 1
        return _FakeResponse(contents.pop(0))

    monkeypatch.setattr(osm_module, "urlopen", urlopen)
    data, _ = _query()
    assert overpass["calls"] == 2
    assert not data.empty
    assert [f.read_bytes() for f in _cache_files(tmp_path)] == [OSM_XML]


@pytest.mark.usefixtures("_no_sleep")
def test_overloaded_endpoint_falls_over_to_the_next(overpass, monkeypatch, tmp_path):
    monkeypatch.setitem(dave_settings, "osm_overpass_urls", ["https://first", "https://second"])
    hosts = []

    def urlopen(req, timeout=None):
        hosts.append(req.full_url.split("?")[0])
        if len(hosts) == 1:
            raise _http_error(504)
        return _FakeResponse(OSM_XML)

    monkeypatch.setattr(osm_module, "urlopen", urlopen)
    _query()
    assert hosts == ["https://first", "https://second"]
    # the cache key does not depend on which endpoint answered
    url = osm_module._build_url("node", AREA, None, "building", False)
    assert osm_module._osm_cache_file(url).exists()
