# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

import json
from pathlib import Path

import osmnx as ox
import pytest
import requests
from geopandas import read_file
from shapely.geometry import box

from topr_core.datapool import osm_transformer_fetch
from topr_core.datapool.osm_request import OSMRequestError
from topr_core.datapool.osm_transformer_fetch import fetch_osm_substations
from topr_core.settings import dave_settings

AREA = box(7.0, 50.0, 7.01, 50.01)
TRANSFORMER = {
    "type": "node",
    "id": 1,
    "lat": 50.005,
    "lon": 7.005,
    "tags": {"power": "transformer"},
}


def _response(content, status=200, url="https://overpass-api.de/api/interpreter"):
    response = requests.Response()
    response.status_code = status
    response.reason = "OK" if status == 200 else "Bad Gateway"
    response.url = url
    response._content = content if isinstance(content, bytes) else json.dumps(content).encode()
    return response


@pytest.fixture
def overpass_answers(monkeypatch, tmp_path):
    """osmnx with an empty cache, no rate-limit wait, no wait between retries, and a fake
    Overpass answer: answer["content"] for every query, or one per query from
    answer["sequence"] as (status, content). The URLs asked are in answer["asked"]."""
    monkeypatch.setitem(dave_settings, "osm_cache_dir", tmp_path)
    monkeypatch.setitem(dave_settings, "osm_max_retries", 3)
    monkeypatch.setattr(ox.settings, "overpass_rate_limit", False)
    monkeypatch.setattr(osm_transformer_fetch, "sleep", lambda seconds: None)
    answer = {"asked": []}

    def post(url, *args, **kwargs):
        answer["asked"].append(url)
        if "sequence" in answer:
            status, content = answer["sequence"].pop(0)
            return _response(content, status, url)
        return _response(answer["content"], url=url)

    monkeypatch.setattr(requests, "post", post)
    return answer


@pytest.mark.parametrize(
    "content",
    [
        b"<html><body>504 Gateway Timeout</body></html>",
        {"elements": [], "remark": "runtime error: Query timed out in 'query' at line 1"},
    ],
    ids=["html-error-page", "runtime-error-remark"],
)
def test_failed_substation_query_raises(overpass_answers, content):
    # both used to come back as an empty substation set, i.e. greenfield-only placement
    overpass_answers["content"] = content
    with pytest.raises(OSMRequestError):
        fetch_osm_substations(AREA, "EPSG:4326")


def test_area_without_substations_is_empty(overpass_answers):
    overpass_answers["content"] = {"elements": []}
    assert fetch_osm_substations(AREA, "EPSG:4326").empty


def test_substations_are_returned(overpass_answers):
    overpass_answers["content"] = {"elements": [TRANSFORMER]}
    assert len(fetch_osm_substations(AREA, "EPSG:4326")) == 1


def test_an_overloaded_server_is_retried_on_the_next(overpass_answers):
    # osmnx asks one server once; a single "at capacity" answer used to end the run. A 503,
    # because osmnx retries a 429, 502 or 504 on the same server itself (502 since 2.2)
    overload = b"# 503 Service Unavailable\nThis Overpass API server is currently at capacity."
    overpass_answers["sequence"] = [(503, overload), (200, {"elements": [TRANSFORMER]})]
    assert len(fetch_osm_substations(AREA, "EPSG:4326")) == 1
    first, second = overpass_answers["asked"]
    assert first.startswith(dave_settings["osm_overpass_urls"][0])
    assert second.startswith(dave_settings["osm_overpass_urls"][1])
    # the server osmnx asks by default is restored for other users of osmnx
    assert ox.settings.overpass_url == "https://overpass-api.de/api"


def test_a_rejected_query_is_not_retried(overpass_answers):
    overpass_answers["sequence"] = [(400, b"Error: line 1: parse error")]
    with pytest.raises(OSMRequestError, match="rejected"):
        fetch_osm_substations(AREA, "EPSG:4326")
    assert len(overpass_answers["asked"]) == 1


def test_missing_osmnx_recording_fails_without_waiting(offline_osm, monkeypatch):
    # osmnx used to wait 60 s for the Overpass status endpoint before the blocked query
    for cached in (offline_osm / "osmnx").glob("*.json"):
        cached.unlink()
    pauses = []
    monkeypatch.setattr(ox._overpass.time, "sleep", pauses.append)
    area = (
        read_file(
            Path(__file__).resolve().parents[2] / "examples" / "example_geodata.gpkg",
            layer="hertingshausen",
        )
        .iloc[0]
        .geometry
    )
    with pytest.raises(OSMRequestError, match="not in"):
        fetch_osm_substations(area, "EPSG:4326")
    assert not any(pauses)  # osmnx calls sleep(0) when rate limiting is off
