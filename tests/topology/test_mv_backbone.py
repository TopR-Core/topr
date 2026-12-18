"""The MV backbone bridges a station's road that roads_mv cuts off from every HV/MV substation."""

from types import SimpleNamespace

import networkx as nx
import pytest
from geopandas import GeoDataFrame
from geopandas import GeoSeries
from shapely.geometry import LineString
from shapely.geometry import Point

from topr_core.topology.mv_backbone import create_mv_backbone

X0, Y0 = 4200000.0, 3000000.0


def _lonlat(geoms):
    return GeoSeries(geoms, crs="EPSG:3035").to_crs("EPSG:4326")


def _two_streets_and_steps(
    *, station_y=Y0 + 60, steps="steps", hv=(X0 + 150, Y0 - 20), station_x=X0 + 450
):
    """Street A (600 m, the HV/MV substation beside it) and street B (600 m, parallel, 40 m
    away, an MV/LV station beside it), with junctions only at their ends. A way of type `steps`
    joins them from the middle vertex of A to that of B: no junction there, as in OSM where a
    footway meets a street at an ordinary node."""
    a = [(X0, Y0), (X0 + 300, Y0), (X0 + 600, Y0)]
    b = [(X0, Y0 + 40), (X0 + 300, Y0 + 40), (X0 + 600, Y0 + 40)]
    street_a, street_b = _lonlat([LineString(a), LineString(b)])
    # ways that share an OSM node share the coordinate exactly
    way = LineString([street_a.coords[1], street_b.coords[1]])
    roads = GeoDataFrame(
        {"highway": ["residential", "residential", steps]},
        geometry=[street_a, street_b, way],
        crs="EPSG:4326",
    )
    ends = [street_a.coords[0], street_a.coords[-1], street_b.coords[0], street_b.coords[-1]]
    junctions = GeoDataFrame(geometry=[Point(c) for c in ends], crs="EPSG:4326")
    hv_mv = GeoDataFrame({"dave_name": ["H"]}, geometry=_lonlat([Point(*hv)]))
    mv_lv = GeoDataFrame({"dave_name": ["S"]}, geometry=_lonlat([Point(station_x, station_y)]))
    return SimpleNamespace(
        roads=SimpleNamespace(roads=roads, road_junctions=junctions),
        components_power=SimpleNamespace(
            substations=SimpleNamespace(mv_lv=mv_lv, mv_customer=GeoDataFrame([]), hv_mv=hv_mv)
        ),
    )


def _node(nodes, x, y):
    point = _lonlat([Point(x, y)]).iloc[0]
    return nodes.loc[nodes.geometry.distance(point).idxmin(), "dave_name"]


def _reaches(nodes, lines, at, to=(X0, Y0)):
    graph = nx.Graph(list(zip(lines.from_bus, lines.to_bus, strict=True)))
    a, b = _node(nodes, *at), _node(nodes, *to)
    return a in graph and b in graph and nx.has_path(graph, a, b)


def _station_reaches_street_a(nodes, lines):
    return _reaches(nodes, lines, (X0 + 450, Y0 + 40))


def test_a_station_cut_off_by_the_road_selection_is_bridged_over_the_way_between():
    nodes, lines = create_mv_backbone(_two_streets_and_steps())
    assert _station_reaches_street_a(nodes, lines)
    bridged = lines[lines.road_bridge.notna()]
    assert list(bridged.road_bridge) == ["steps"]
    assert bridged.length_km.sum() * 1000 == pytest.approx(40, abs=0.5)


def test_without_a_way_between_the_station_stays_cut_off():
    nodes, lines = create_mv_backbone(_two_streets_and_steps(steps="proposed"))
    assert not _station_reaches_street_a(nodes, lines)


def test_a_station_the_selection_reaches_adds_no_bridge():
    # the station beside street A: nothing to bridge, and the steps stay out
    _nodes, lines = create_mv_backbone(_two_streets_and_steps(station_y=Y0 - 20))
    assert "road_bridge" not in lines
    assert lines.length_km.sum() * 1000 == pytest.approx(1200, abs=1)


def test_the_station_is_bridged_to_the_street_the_hv_mv_substation_is_on():
    # the other way round: the HV/MV substation beside street B, the station beside A
    grid_data = _two_streets_and_steps(station_y=Y0 - 20, hv=(X0 + 150, Y0 + 60))
    nodes, lines = create_mv_backbone(grid_data)
    assert list(lines.road_bridge.dropna()) == ["steps"]
    assert _reaches(nodes, lines, (X0 + 450, Y0), to=(X0, Y0 + 40))


def test_an_hv_mv_substation_supplies_the_street_of_its_nearest_road_node():
    # beside B's middle vertex, but nearest to the station's node on A, where it is joined
    grid_data = _two_streets_and_steps(station_y=Y0 - 20, hv=(X0 + 300, Y0 + 60))
    _nodes, lines = create_mv_backbone(grid_data)
    assert "road_bridge" not in lines


def test_the_ring_over_a_bridge_names_the_way(monkeypatch):
    import topr_core.topology.medium_voltage as medium_voltage

    grid_data = _two_streets_and_steps()
    grid_data.mv_data = SimpleNamespace(mv_nodes=GeoDataFrame([]), mv_lines=GeoDataFrame([]))
    hv_mv = grid_data.components_power.substations.hv_mv
    monkeypatch.setattr(medium_voltage, "create_hv_mv_substations", lambda gd: hv_mv)
    monkeypatch.setattr(medium_voltage, "create_mv_lv_substations", lambda gd: None)
    monkeypatch.setattr(medium_voltage, "read_mv_customer_stations", lambda gd: None)
    # no debug snapshots, even if mv_line_snapshots is switched on
    monkeypatch.setattr(medium_voltage, "_snapshot_mv_lines", lambda *a, **k: None)
    medium_voltage.create_mv_topology(grid_data)
    # the ring sections that run over the steps say so, the others don't
    assert set(grid_data.mv_data.mv_lines.road_bridge.dropna()) == {"steps"}


def _two_pieces_behind_one_way():
    """Streets B and C, each with a station, reach street A only through a point P: B and C
    over a cycleway each, P over steps. C's bridge ends where B's crosses P."""
    a = [(X0, Y0), (X0 + 300, Y0), (X0 + 600, Y0)]
    b = [(X0 + 100, Y0 + 100), (X0 + 200, Y0 + 100), (X0 + 260, Y0 + 100)]
    c = [(X0 + 340, Y0 + 100), (X0 + 400, Y0 + 100), (X0 + 500, Y0 + 100)]
    street_a, street_b, street_c = _lonlat([LineString(a), LineString(b), LineString(c)])
    p = _lonlat([Point(X0 + 300, Y0 + 40)]).iloc[0].coords[0]
    ways = [
        LineString([street_a.coords[1], p]),  # steps, 40 m
        LineString([p, street_b.coords[2]]),  # cycleway to B
        LineString([p, street_c.coords[0]]),  # cycleway to C
    ]
    roads = GeoDataFrame(
        {"highway": ["residential"] * 3 + ["steps", "cycleway", "cycleway"]},
        geometry=[street_a, street_b, street_c, *ways],
        crs="EPSG:4326",
    )
    ends = [s.coords[i] for s in (street_a, street_b, street_c) for i in (0, -1)]
    stations = _lonlat([Point(X0 + 150, Y0 + 120), Point(X0 + 450, Y0 + 120)])
    grid_data = SimpleNamespace(
        roads=SimpleNamespace(
            roads=roads,
            road_junctions=GeoDataFrame(geometry=[Point(e) for e in ends], crs="EPSG:4326"),
        ),
        components_power=SimpleNamespace(
            substations=SimpleNamespace(
                mv_lv=GeoDataFrame({"dave_name": ["S1", "S2"]}, geometry=stations),
                mv_customer=GeoDataFrame([]),
                hv_mv=GeoDataFrame(
                    # beside A's end: its nearest road node, where create_mv_topology joins it
                    {"dave_name": ["H"]},
                    geometry=_lonlat([Point(X0 - 20, Y0)]),
                ),
            )
        ),
    )
    return grid_data, ways


def test_two_pieces_behind_one_way_bridge_it_once():
    grid_data, ways = _two_pieces_behind_one_way()
    _nodes, lines = create_mv_backbone(grid_data)
    # the ways off the MV roads the pieces need, each once: the steps too
    bridged = lines[lines.road_bridge.notna()]
    metres = GeoSeries(ways, crs="EPSG:4326").to_crs("EPSG:3035").length
    assert bridged.length_km.sum() * 1000 == pytest.approx(metres.sum(), abs=0.5)
    assert sum("steps" in h for h in bridged.road_bridge) == 1


def test_a_piece_behind_another_ones_bridge_joins_it_where_it_ends_on_it():
    nodes, lines = create_mv_backbone(_two_pieces_behind_one_way()[0])
    assert _reaches(nodes, lines, (X0 + 150, Y0 + 100))
    assert _reaches(nodes, lines, (X0 + 450, Y0 + 100))


def test_a_bridge_over_another_stations_street_joins_it_there():
    """Steps run from street A over the middle of a short street D to street B. Stations
    stand on B and on D, and B's bridge is found first: it is all D gets."""
    a = [(X0, Y0), (X0 + 300, Y0), (X0 + 600, Y0)]
    b = [(X0, Y0 + 80), (X0 + 300, Y0 + 80), (X0 + 600, Y0 + 80)]
    d = [(X0 + 250, Y0 + 40), (X0 + 300, Y0 + 40), (X0 + 350, Y0 + 40)]
    street_a, street_b, street_d = _lonlat([LineString(a), LineString(b), LineString(d)])
    steps = LineString([street_a.coords[1], street_d.coords[1], street_b.coords[1]])
    roads = GeoDataFrame(
        # in this order the pieces are numbered A, B, D: B is bridged before D
        {"highway": ["residential"] * 3 + ["steps"]},
        geometry=[street_a, street_b, street_d, steps],
        crs="EPSG:4326",
    )
    ends = [s.coords[i] for s in (street_a, street_b, street_d) for i in (0, -1)]
    stations = _lonlat([Point(X0 + 450, Y0 + 100), Point(X0 + 330, Y0 + 45)])
    grid_data = SimpleNamespace(
        roads=SimpleNamespace(
            roads=roads,
            road_junctions=GeoDataFrame(geometry=[Point(e) for e in ends], crs="EPSG:4326"),
        ),
        components_power=SimpleNamespace(
            substations=SimpleNamespace(
                mv_lv=GeoDataFrame({"dave_name": ["S1", "S2"]}, geometry=stations),
                mv_customer=GeoDataFrame([]),
                hv_mv=GeoDataFrame({"dave_name": ["H"]}, geometry=_lonlat([Point(X0 - 20, Y0)])),
            )
        ),
    )
    nodes, lines = create_mv_backbone(grid_data)
    assert _reaches(nodes, lines, (X0 + 450, Y0 + 80))
    assert _reaches(nodes, lines, (X0 + 330, Y0 + 40))


def test_a_station_on_a_long_straight_road_belongs_to_that_road():
    """Street B runs 2 km straight with vertices only at its ends; street A, 40 m away, has a
    vertex right beside the station. The station is on B, which only steps at the far end join
    to A: it is bridged, though the vertex nearest to it is on A."""
    a = [(X0, Y0), (X0 + 1000, Y0), (X0 + 2000, Y0)]
    b = [(X0, Y0 + 40), (X0 + 2000, Y0 + 40)]
    street_a, street_b = _lonlat([LineString(a), LineString(b)])
    way = LineString([street_a.coords[-1], street_b.coords[-1]])
    roads = GeoDataFrame(
        {"highway": ["residential", "residential", "steps"]},
        geometry=[street_a, street_b, way],
        crs="EPSG:4326",
    )
    ends = [street_a.coords[0], street_a.coords[-1], street_b.coords[0], street_b.coords[-1]]
    grid_data = SimpleNamespace(
        roads=SimpleNamespace(
            roads=roads,
            road_junctions=GeoDataFrame(geometry=[Point(e) for e in ends], crs="EPSG:4326"),
        ),
        components_power=SimpleNamespace(
            substations=SimpleNamespace(
                mv_lv=GeoDataFrame(
                    {"dave_name": ["S"]}, geometry=_lonlat([Point(X0 + 1000, Y0 + 60)])
                ),
                mv_customer=GeoDataFrame([]),
                hv_mv=GeoDataFrame({"dave_name": ["H"]}, geometry=_lonlat([Point(X0 - 20, Y0)])),
            )
        ),
    )
    nodes, lines = create_mv_backbone(grid_data)
    assert list(lines.road_bridge.dropna()) == ["steps"]
    graph = nx.Graph(list(zip(lines.from_bus, lines.to_bus, strict=True)))
    assert nx.has_path(graph, _node(nodes, X0 + 1000, Y0 + 40), _node(nodes, X0, Y0))


def test_a_way_crossing_itself_is_bridged_whole():
    """A staircase that turns back over itself (in Erlangen a set of 7 vertices): noding the
    roads would cut it where it crosses itself, into pieces that meet no node."""
    grid_data = _two_streets_and_steps()
    roads = grid_data.roads.roads
    a, b = roads.geometry.iloc[0].coords[1], roads.geometry.iloc[1].coords[1]
    turns = _lonlat([Point(X0 + 300, Y0 + 30), Point(X0 + 310, Y0 + 20), Point(X0 + 290, Y0 + 20)])
    stairs = LineString([a, *(p.coords[0] for p in turns), b])
    assert not stairs.is_simple
    roads.loc[2, "geometry"] = stairs
    nodes, lines = create_mv_backbone(grid_data)
    assert _station_reaches_street_a(nodes, lines)
    bridged = lines[lines.road_bridge.notna()]
    metres = GeoSeries([stairs], crs="EPSG:4326").to_crs("EPSG:3035").length.iloc[0]
    assert bridged.length_km.sum() * 1000 == pytest.approx(metres, abs=0.5)


def test_a_road_another_one_ends_on_between_its_vertices_needs_no_bridge():
    """Street C runs from street A to footway F and ends on it between F's vertices, as where
    a way's end is not one of the other way's nodes: the road junction there joins them. The
    station beside F reaches A over C, though steps lead from F's end to A as well."""
    a = [(X0, Y0), (X0 + 250, Y0), (X0 + 300, Y0), (X0 + 600, Y0)]
    street_a, footway = _lonlat(
        [LineString(a), LineString([(X0 + 250, Y0 + 40), (X0 + 350, Y0 + 40)])]
    )
    # a junction is an intersection in lon/lat: on F's segment, not one of its vertices
    j = footway.interpolate(0.5, normalized=True)
    street_c = LineString([street_a.coords[2], j.coords[0]])
    steps = LineString([footway.coords[0], street_a.coords[1]])
    roads = GeoDataFrame(
        {"highway": ["residential", "footway", "residential", "steps"]},
        geometry=[street_a, footway, street_c, steps],
        crs="EPSG:4326",
    )
    junctions = [
        Point(street_a.coords[0]),
        Point(street_a.coords[-1]),
        Point(street_a.coords[2]),
        j,
    ]
    grid_data = SimpleNamespace(
        roads=SimpleNamespace(
            roads=roads, road_junctions=GeoDataFrame(geometry=junctions, crs="EPSG:4326")
        ),
        components_power=SimpleNamespace(
            substations=SimpleNamespace(
                mv_lv=GeoDataFrame(
                    {"dave_name": ["S"]}, geometry=_lonlat([Point(X0 + 330, Y0 + 50)])
                ),
                mv_customer=GeoDataFrame([]),
                hv_mv=GeoDataFrame({"dave_name": ["H"]}, geometry=_lonlat([Point(X0 - 20, Y0)])),
            )
        ),
    )
    nodes, lines = create_mv_backbone(grid_data)
    assert _reaches(nodes, lines, (X0 + 330, Y0 + 40))
    assert "road_bridge" not in lines


def test_a_bridge_along_another_stations_street_runs_on_the_backbone_there():
    """Steps lead from street B to street D, D runs on with a station beside it, and more steps
    lead from D to street A. The way along D is the backbone's, not a bridge."""
    a = [(X0, Y0), (X0 + 350, Y0), (X0 + 600, Y0)]
    b = [(X0, Y0 + 80), (X0 + 250, Y0 + 80), (X0 + 600, Y0 + 80)]
    d = [(X0 + 200, Y0 + 40), (X0 + 250, Y0 + 40), (X0 + 350, Y0 + 40), (X0 + 400, Y0 + 40)]
    street_a, street_b, street_d = _lonlat([LineString(a), LineString(b), LineString(d)])
    steps = [
        LineString([street_b.coords[1], street_d.coords[1]]),
        LineString([street_d.coords[2], street_a.coords[1]]),
    ]
    roads = GeoDataFrame(
        {"highway": ["residential"] * 3 + ["steps"] * 2},
        geometry=[street_a, street_b, street_d, *steps],
        crs="EPSG:4326",
    )
    ends = [s.coords[i] for s in (street_a, street_b, street_d) for i in (0, -1)]
    stations = _lonlat([Point(X0 + 450, Y0 + 100), Point(X0 + 300, Y0 + 45)])
    grid_data = SimpleNamespace(
        roads=SimpleNamespace(
            roads=roads,
            road_junctions=GeoDataFrame(geometry=[Point(e) for e in ends], crs="EPSG:4326"),
        ),
        components_power=SimpleNamespace(
            substations=SimpleNamespace(
                mv_lv=GeoDataFrame({"dave_name": ["S1", "S2"]}, geometry=stations),
                mv_customer=GeoDataFrame([]),
                hv_mv=GeoDataFrame({"dave_name": ["H"]}, geometry=_lonlat([Point(X0 - 20, Y0)])),
            )
        ),
    )
    nodes, lines = create_mv_backbone(grid_data)
    assert set(lines.road_bridge.dropna()) == {"steps"}
    assert lines[lines.road_bridge.notna()].length_km.sum() * 1000 == pytest.approx(80, abs=0.5)
    assert _reaches(nodes, lines, (X0 + 450, Y0 + 80))
    assert _reaches(nodes, lines, (X0 + 300, Y0 + 40))


def test_a_node_beside_a_road_does_not_join_it():
    """Street B runs diagonally, and the end of street C, off A, lies within B's bounds but
    22 m from it: B stays cut off, and is bridged over the steps from its end to A."""
    a = [(X0, Y0), (X0 + 200, Y0), (X0 + 300, Y0), (X0 + 600, Y0)]
    b = [(X0 + 200, Y0 + 60), (X0 + 500, Y0 + 260)]
    c = [(X0 + 300, Y0), (X0 + 300, Y0 + 100)]
    street_a, street_b, street_c = _lonlat([LineString(a), LineString(b), LineString(c)])
    steps = LineString([street_b.coords[0], street_a.coords[1]])
    roads = GeoDataFrame(
        {"highway": ["residential"] * 3 + ["steps"]},
        geometry=[street_a, street_b, street_c, steps],
        crs="EPSG:4326",
    )
    ends = [street_a.coords[0], street_a.coords[-1], *street_b.coords, *street_c.coords]
    grid_data = SimpleNamespace(
        roads=SimpleNamespace(
            roads=roads,
            road_junctions=GeoDataFrame(geometry=[Point(e) for e in ends], crs="EPSG:4326"),
        ),
        components_power=SimpleNamespace(
            substations=SimpleNamespace(
                mv_lv=GeoDataFrame(
                    {"dave_name": ["S"]}, geometry=_lonlat([Point(X0 + 400, Y0 + 210)])
                ),
                mv_customer=GeoDataFrame([]),
                hv_mv=GeoDataFrame({"dave_name": ["H"]}, geometry=_lonlat([Point(X0 - 20, Y0)])),
            )
        ),
    )
    nodes, lines = create_mv_backbone(grid_data)
    assert list(lines.road_bridge.dropna()) == ["steps"]
    assert _reaches(nodes, lines, (X0 + 200, Y0 + 60))


def test_a_station_at_the_end_of_its_street_is_bridged():
    # its service node is where street B ends, on the junction there
    nodes, lines = create_mv_backbone(_two_streets_and_steps(station_y=Y0 + 40, station_x=X0 + 620))
    assert list(lines.road_bridge.dropna()) == ["steps"]
    assert _reaches(nodes, lines, (X0 + 600, Y0 + 40))


def test_a_bridge_that_is_the_whole_backbone_is_kept():
    """Streets A and B are two ways each, meeting at the street's only junction, so no road
    carries two nodes: the steps between the junctions are the whole backbone."""
    from topr_core.geography.osm_data import road_junctions

    grid_data = _two_streets_and_steps(station_x=X0 + 300, station_y=Y0 + 40, hv=(X0 + 300, Y0))
    roads = grid_data.roads.roads
    halves = [LineString(s.coords[i : i + 2]) for i in (0, 1) for s in roads.geometry.iloc[:2]]
    grid_data.roads.roads = GeoDataFrame(
        {"highway": ["residential"] * 4 + ["steps"]},
        geometry=[*halves, roads.geometry.iloc[2]],
        crs="EPSG:4326",
    )
    grid_data.roads.road_junctions = GeoDataFrame(geometry=[], crs="EPSG:4326")
    road_junctions(grid_data.roads.roads.iloc[:4], grid_data)
    nodes, lines = create_mv_backbone(grid_data)
    assert list(lines.road_bridge) == ["steps"]
    assert _reaches(nodes, lines, (X0 + 300, Y0 + 40), to=(X0 + 300, Y0))


def test_a_road_that_closes_on_itself_keeps_its_lines():
    """Street L leaves street A, runs a loop and ends on one of its own vertices, as an OSM way
    closing on its own node does (a footway in Offenbach). The road is split where it meets
    itself; without a node there the pieces either side carry one node each and lose their
    lines, and the station on the loop with them."""
    a = [(X0, Y0), (X0 + 300, Y0), (X0 + 600, Y0)]
    loop = [(X0 + 300, Y0), (X0 + 300, Y0 + 100), (X0 + 300, Y0 + 200), (X0 + 400, Y0 + 200)]
    loop += [(X0 + 400, Y0 + 100), (X0 + 300, Y0 + 100)]
    street_a, loop = _lonlat([LineString(a), LineString(loop)])
    assert not loop.is_simple
    roads = GeoDataFrame(
        {"highway": ["residential", "residential"]}, geometry=[street_a, loop], crs="EPSG:4326"
    )
    ends = [street_a.coords[0], street_a.coords[-1], street_a.coords[1]]
    grid_data = SimpleNamespace(
        roads=SimpleNamespace(
            roads=roads,
            road_junctions=GeoDataFrame(geometry=[Point(e) for e in ends], crs="EPSG:4326"),
        ),
        components_power=SimpleNamespace(
            substations=SimpleNamespace(
                mv_lv=GeoDataFrame(
                    {"dave_name": ["S"]}, geometry=_lonlat([Point(X0 + 420, Y0 + 150)])
                ),
                mv_customer=GeoDataFrame([]),
                hv_mv=GeoDataFrame({"dave_name": ["H"]}, geometry=_lonlat([Point(X0 - 20, Y0)])),
            )
        ),
    )
    nodes, lines = create_mv_backbone(grid_data)
    assert _reaches(nodes, lines, (X0 + 400, Y0 + 150))


def test_mv_line_snapshots_are_written_only_when_switched_on(tmp_path, monkeypatch):
    import topr_core.topology.medium_voltage as medium_voltage
    from topr_core.settings import dave_settings

    grid_data = SimpleNamespace(output_folder=tmp_path)
    lines = GeoDataFrame({"name": ["a"]}, geometry=[LineString([(0, 0), (1, 1)])], crs=4326)

    medium_voltage._snapshot_mv_lines(grid_data, lines, "mv_lines_01_backbone")
    assert not (tmp_path / "grid_snapshot").exists()

    monkeypatch.setitem(dave_settings, "mv_line_snapshots", True)
    medium_voltage._snapshot_mv_lines(grid_data, lines, "mv_lines_01_backbone")
    assert (tmp_path / "grid_snapshot" / "mv_lines_01_backbone.geojson").exists()
