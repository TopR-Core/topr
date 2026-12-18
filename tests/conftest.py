# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

import importlib
import os
import shutil
from pathlib import Path

import pytest
import requests

from topr_core.settings import dave_settings

OSM_FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "osm_cache"


class OfflineError(RuntimeError):
    """
    A test using offline_osm tried to reach Overpass. Deliberately not an OSError, which
    the Overpass client would treat as a network hiccup and retry with backoff.
    """


class OfflineRequestsError(requests.ConnectionError):
    """
    A test using offline_osm tried to make an HTTP request through requests. This one is a
    ConnectionError, so the datapool falls back to its bundled copy as it would offline.
    """


@pytest.fixture(scope="session", autouse=True)
def households_from_buildings():
    """
    Tests estimate households from the buildings ('osm') rather than from the census grid,
    a 24 MB download from Destatis: offline tests stay offline and give the same result on
    every machine. tests/datapool/test_zensus.py covers the census, setting it itself.
    """
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setitem(dave_settings, "households", "osm")
        yield


@pytest.fixture
def offline_osm(monkeypatch, tmp_path):
    """
    Serve every OSM query from the responses recorded in tests/fixtures/osm_cache.

    The network is blocked, so a query that is not in the fixture fails at once instead of
    waiting on the public Overpass servers, and the test sees the same OSM data on every
    machine and every day. Covers TopR's own Overpass cache and the osmnx cache used for
    substations.

    To record or refresh the fixture after a change to the queries, run the test with
    TOPR_RECORD_OSM=1: queries then go to Overpass and new responses are written into the
    fixture directory. The data is OpenStreetMap, (c) OpenStreetMap contributors, ODbL.
    """
    return _offline_osm(monkeypatch, tmp_path)


@pytest.fixture(scope="module")
def offline_osm_module(tmp_path_factory):
    """offline_osm for a module-scoped fixture: a grid built once and shared by the tests
    of a module, which a test runner on CI takes minutes to build each time."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        yield _offline_osm(monkeypatch, tmp_path_factory.mktemp("offline_osm"))


def _offline_osm(monkeypatch, tmp_path):
    if os.environ.get("TOPR_RECORD_OSM") == "1":
        cache_dir = OSM_FIXTURE_DIR
    else:
        # a copy, so a test can never alter the fixture (e.g. by discarding an entry)
        cache_dir = tmp_path / "osm_cache"
        shutil.copytree(OSM_FIXTURE_DIR, cache_dir)

        message = (
            "network access in an offline_osm test: this OSM query is not in "
            f"{OSM_FIXTURE_DIR}. Rerun with TOPR_RECORD_OSM=1 to record it."
        )

        def blocked(*args, **kwargs):
            raise OfflineError(message)

        def blocked_requests(*args, **kwargs):
            raise OfflineRequestsError(message)

        # topr_core.datapool re-exports the function under the module's own name
        osm_module = importlib.import_module("topr_core.datapool.osm_request")
        monkeypatch.setattr(osm_module, "urlopen", blocked)
        # osmnx and the datapool download use requests; an unreachable datapool host
        # falls back to the bundled copy, as it would offline
        monkeypatch.setattr(requests, "get", blocked_requests)
        monkeypatch.setattr(requests, "post", blocked_requests)
        # On a cache miss osmnx first asks the Overpass status endpoint how long to wait;
        # the blocked request makes it fall back to a 60 s pause before the query fails.
        # Without the rate limiting the query itself fails at once.
        import osmnx as ox

        monkeypatch.setattr(ox.settings, "overpass_rate_limit", False)
        # the substation fetch retries a connection error on the next server; offline that
        # would only repeat the same blocked request
        monkeypatch.setitem(dave_settings, "osm_max_retries", 1)
    monkeypatch.setitem(dave_settings, "osm_cache_dir", cache_dir)
    monkeypatch.setitem(dave_settings, "osm_cache_max_age_days", None)
    return cache_dir
