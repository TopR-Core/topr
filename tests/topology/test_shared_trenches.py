# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

from types import SimpleNamespace

from geopandas import GeoDataFrame
from geopandas import GeoSeries
from shapely.geometry import LineString

from topr_core.topology.lv_subgrid_clustering import separate_shared_trenches


def overlapping_pairs(lines, tol=0.15, min_m=2.0):
    """Pairs of cables running closer than tol to each other for at least min_m, in metres:
    drawn on top of each other rather than at the trench spacing. Crossings don't count."""
    geoms = lines.geometry.to_crs("EPSG:3035").reset_index(drop=True)
    pairs = []
    for i, g in enumerate(geoms):
        for j in geoms.sindex.query(g.buffer(tol)):
            if j <= i:
                continue
            shared = geoms[j].intersection(g.buffer(tol, cap_style="flat"))
            if sum(p.length for p in getattr(shared, "geoms", [shared]) if p.length >= 1) >= min_m:
                pairs.append((lines.dave_name.iloc[i], lines.dave_name.iloc[j]))
    return pairs


def _trench():
    """Two street cables, a cable from the busbar laid over both, and two service lines from
    one service node, the one to the rear building over the one to the front building."""
    x0, y0 = 4200000.0, 3000000.0
    cables = [
        ("street_1", "line_connections", None, [(x0, y0), (x0 + 100, y0)]),
        ("street_2", "line_connections", None, [(x0 + 100, y0), (x0 + 200, y0)]),
        ("split", "substation_connection", "split", [(x0, y0), (x0 + 200, y0)]),
        ("front", "line_buildings", None, [(x0 + 50, y0), (x0 + 50, y0 + 5)]),
        ("rear", "line_buildings", None, [(x0 + 50, y0), (x0 + 50, y0 + 5), (x0 + 50, y0 + 12)]),
    ]
    lines = GeoDataFrame(
        {
            "dave_name": [c[0] for c in cables],
            "line_type": [c[1] for c in cables],
            "feeder_cable": [c[2] for c in cables],
            "length_km": [LineString(c[3]).length / 1000 for c in cables],
        },
        geometry=GeoSeries([LineString(c[3]) for c in cables], crs="EPSG:3035").to_crs("EPSG:4326"),
        crs="EPSG:4326",
    )
    return SimpleNamespace(lv_data=SimpleNamespace(lv_lines=lines))


def test_cables_in_one_trench_are_drawn_apart():
    grid_data = _trench()
    before = grid_data.lv_data.lv_lines.copy()
    assert len(overlapping_pairs(before)) == 3

    assert separate_shared_trenches(grid_data) == 2
    after = grid_data.lv_data.lv_lines
    assert overlapping_pairs(after) == []
    # street cables keep their course, the added cable and the rear service line move
    moved = dict(zip(after.dave_name, ~after.geometry.geom_equals(before.geometry), strict=True))
    assert moved == {
        "street_1": False,
        "street_2": False,
        "split": True,
        "front": False,
        "rear": True,
    }
    # by the trench spacing, ending exactly on the same nodes, with the same electrical length
    metric = after.set_index("dave_name").geometry.to_crs("EPSG:3035")
    midpoint = metric["split"].interpolate(0.5, normalized=True)
    assert abs(midpoint.distance(metric["street_1"].union(metric["street_2"])) - 0.35) < 0.01
    for (_, old), (_, new) in zip(before.iterrows(), after.iterrows(), strict=True):
        assert new.geometry.coords[0] == old.geometry.coords[0]
        assert new.geometry.coords[-1] == old.geometry.coords[-1]
    assert after.length_km.tolist() == before.length_km.tolist()
