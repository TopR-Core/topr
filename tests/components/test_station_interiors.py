"""The stations of the combined export opened up into busbars, bays and their switches."""

from math import cos
from math import radians
from math import sin
from math import sqrt

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import LineString
from shapely.geometry import Point

from topr_core.components.station_interiors import _Cable
from topr_core.components.station_interiors import _split_rings
from topr_core.components.station_interiors import hvmv_units
from topr_core.components.station_interiors import station_interiors
from topr_core.settings import dave_settings


def _gdf(rows):
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")


@pytest.fixture
def interiors():
    # an HV/MV substation, a two-unit MV/LV station st on its ring with the ring's open point,
    # and a customer station; st's LV board has four feeders, one an untyped stub
    stations = _gdf(
        [
            {"dave_name": "uw", "station_type": "hv_mv", "sim_kw": None, "geometry": Point(0, 0)},
            {"dave_name": "st", "station_type": "mv_lv", "sim_kw": 900.0, "geometry": Point(1, 0)},
            {
                "dave_name": "cu",
                "station_type": "mv_customer",
                "sim_kw": 400.0,
                "geometry": Point(2, 0),
            },
        ]
    )
    mv = [("m1", "uw", "st"), ("m2", "st", "cu"), ("m3", "cu", "uw")]
    lv = [
        ("l1", "NAYY 4x150 SE", 1, (1.0, 0.1)),
        ("l2", None, 1, (1.0, 0.2)),  # a stub to a tap, typed as the pandapower export types it
        ("l3", "NAYY 4x50 SE", 1, (1.0, -0.1)),
        ("l4", "NAYY 4x150 SE", 2, (1.0, -0.2)),
    ]
    lines = _gdf(
        [
            {
                "line_type": "mv",
                "dave_name": n,
                "from_bus": a,
                "to_bus": b,
                "std_type": "NA2XS2Y 1x240 RM/25 12/20 kV",
                "parallel": 1,
                "ring_id": 0,
                "geometry": LineString([(0, 0), (1, 0)]),
            }
            for n, a, b in mv
        ]
        + [
            {
                "line_type": "lv",
                "dave_name": n,
                "from_bus": "st",
                "to_bus": f"t{n}",
                "std_type": t,
                "parallel": p,
                "ring_id": None,
                "geometry": LineString([end, (end[0] + 0.5, end[1])]),
            }
            for n, t, p, end in lv
        ]
    )
    switches = _gdf(
        [
            {
                "switch_level": "mv",
                "dave_name": "switch_5_0",
                "bus": "st",
                "line": "m2",
                "closed": False,
                "ring_id": 0,
                "switch_type": "LBS",
                "geometry": Point(1, 0),
            },
            {
                "switch_level": "lv",
                "dave_name": "sw_op_1",
                "bus": "tl1",
                "line": "l1",
                "closed": False,
                "ring_id": None,
                "switch_type": "LBS",
                "geometry": Point(1.5, 0.1),
            },
        ]
    )
    transformers = _gdf(
        [
            {
                "dave_name": "trafo_6_0",
                "subst_dave_name": "st",
                "std_type": "0.63 MVA 20/0.4 kV",
                "parallel": 2,
                "voltage_level": 6,
                "geometry": Point(1, 0),
            }
        ]
    )
    mv_nodes = _gdf(
        [
            {
                "dave_name": "st",
                "related_hvmv_substation": "uw",
                "ring_id": 0,
                "geometry": Point(1, 0),
            },
            {
                "dave_name": "cu",
                "related_hvmv_substation": "uw",
                "ring_id": 0,
                "geometry": Point(2, 0),
            },
        ]
    )
    # the LV busbar drawn across the cables' terminals, l2 and l1 at one end, l3 and l4 at the other
    lv_busbars = _gdf([{"bus": "st", "geometry": LineString([(1.0, 0.25), (1.0, -0.25)])}])
    busbars, switches, units = station_interiors(
        stations, transformers, lines, switches, mv_nodes=mv_nodes, lv_busbars=lv_busbars
    )
    return busbars, switches.set_index("dave_name"), units.set_index("dave_name")


def test_a_two_unit_station_has_a_busbar_section_per_unit_and_a_closed_coupler(interiors):
    busbars, switches, units = interiors
    st = busbars[busbars.station == "st"]
    assert st.dave_name.tolist() == ["st_mv_busbar", "st_lv_busbar_1", "st_lv_busbar_2"]
    coupler = switches.loc["st_lv_coupler1_ls"]
    assert (coupler.bus, coupler.target_bus, coupler.closed) == (
        "st_lv_busbar_1",
        "st_lv_busbar_2",
        True,
    )
    # each unit on its own section, behind a fused transformer bay (40 A HV HRC fuse for 630 kVA,
    # no rating of the switch part)
    assert units.loc[["trafo_6_0_1", "trafo_6_0_2"], "lv_busbar"].tolist() == [
        "st_lv_busbar_1",
        "st_lv_busbar_2",
    ]
    hv_bay = switches.loc[units.loc["trafo_6_0_2", "hv_bay_id"]]
    assert (hv_bay.switch_type, hv_bay.fuse_rating_a, hv_bay.transformer, hv_bay.side) == (
        "fused_switch",
        40,
        "trafo_6_0_2",
        "hv",
    )
    assert pd.isna(hv_bay.rated_current_a)
    incomer = switches.loc[units.loc["trafo_6_0_1", "lv_bay_id"]]
    assert (incomer.switch_type, incomer.rated_current_a) == ("load_break_switch", 1000)  # 909 A
    assert pd.isna(incomer.fuse_rating_a)
    # the feeders numbered along the busbar, each on the section it ends at
    feeders = switches[
        (switches.station == "st") & (switches.bay_kind == "line") & (switches.switch_level == "lv")
    ]
    assert feeders.line.tolist() == ["l2", "l1", "l3", "l4"]
    assert feeders.bus.tolist() == ["st_lv_busbar_1"] * 2 + ["st_lv_busbar_2"] * 2
    # NH fuses at or below the cable's rating; the stub as NAYY 4x150, l4's two cables fused each
    assert feeders.fuse_rating_a.tolist() == [250, 250, 125, 250]
    assert feeders.rated_current_a.isna().all()
    assert feeders.parallel.tolist() == [1, 1, 1, 2]
    assert set(feeders.switch_type) == {"fused_switch"}


def test_a_rings_open_point_is_its_cable_bay_switch(interiors):
    _, switches, _ = interiors
    bay = switches.loc["switch_5_0"]
    assert (bay.station, bay.bus, bay.line, bay.closed, bay.ring_id) == (
        "st",
        "st_mv_busbar",
        "m2",
        False,
        0,
    )
    assert (switches.index == "switch_5_0").sum() == 1
    # the grid's other switches stay as they are, their types named as in the interiors
    grid = switches.loc["sw_op_1"]
    assert (grid.station != grid.station, grid.switch_type, grid.closed) == (
        True,
        "load_break_switch",
        False,
    )


def _grid_switches(cables, switches):
    """The combined switches of an MV/LV station st at (0, 0) and the grid behind it: cables
    (name, from, to, std_type, line_type and optionally parallel, default 1), the grid's own
    switches (name, level, bus, line, type), each at bus on line."""
    stations = _gdf(
        [{"dave_name": "st", "station_type": "mv_lv", "sim_kw": 300.0, "geometry": Point(0, 0)}]
    )
    lines = _gdf(
        [
            {
                "line_type": kind,
                "dave_name": name,
                "from_bus": a,
                "to_bus": b,
                "std_type": std_type,
                "parallel": parallel[0] if parallel else 1,
                "ring_id": None,
                "geometry": LineString([(0, 0), (0.001 * (k + 1), 0.001)]),
            }
            for k, (name, a, b, std_type, kind, *parallel) in enumerate(cables)
        ]
    )
    rows = _gdf(
        [
            {
                "switch_level": level,
                "dave_name": name,
                "bus": bus,
                "line": line,
                "closed": False,
                "switch_type": switch_type,
                "geometry": Point(0, 0),
            }
            for name, level, bus, line, switch_type in switches
        ]
    )
    _, combined, _ = station_interiors(stations, None, lines, rows)
    return combined.set_index("dave_name")


def test_the_grids_own_lv_switches_are_fused_by_the_cable_they_protect():
    # st's cable f1 meets the thinner c1 at n1, which leads to the cabinet n2 of three cables:
    # c1, c2 and the untyped c3. c2 meets c4, of a type unknown, at n3.
    fused = dave_settings["lv_switch_type"]
    switches = _grid_switches(
        [
            ("f1", "st", "n1", "NAYY 4x150 SE", "lv"),  # 270 A
            ("c1", "n1", "n2", "NAYY 4x50 SE", "lv"),  # 142 A
            ("c2", "n2", "n3", "NAYY 4x150 SE", "lv"),
            ("c3", "n2", "n4", None, "lv"),  # as the pandapower export types it
            ("c4", "n3", "n5", "no such cable", "lv"),
            ("m1", "st", "m", "NA2XS2Y 1x240 RM/25 12/20 kV", "mv"),
        ],
        [
            ("between", "lv", "n1", "f1", fused),
            ("outlet", "lv", "n2", "c2", fused),
            ("outlet_untyped", "lv", "n2", "c3", fused),
            ("outlet_thin", "lv", "n2", "c1", fused),
            ("unknown", "lv", "n3", "c2", fused),
            ("unfused", "lv", "n1", "c1", "LBS"),
            ("mv", "mv", "m", "m1", "fused_switch"),
        ],
    )
    grid = switches[switches.station.isna()]
    assert fused == "fused_switch"
    assert grid.switch_type.to_dict() == {
        "between": "fused_switch",
        "outlet": "fused_switch",
        "outlet_untyped": "fused_switch",
        "outlet_thin": "fused_switch",
        "unknown": "fused_switch",
        "unfused": "load_break_switch",
        "mv": "fused_switch",
    }
    # NH fuses at or below the rating of the cable each protects: between two cables the weaker,
    # either of which it may feed; a cabinet's outlet its own; none where a cable's rating is
    # unknown, nor for a switch without fuses or one not on an LV cable
    assert grid.fuse_rating_a.astype(object).where(grid.fuse_rating_a.notna(), None).to_dict() == {
        "between": 125,
        "outlet": 250,
        "outlet_untyped": 250,
        "outlet_thin": 125,
        "unknown": None,
        "unfused": None,
        "mv": None,
    }
    # a fused switch has no rating of its own, a switch without fuses no fuse
    assert switches.rated_current_a[switches.switch_type == "fused_switch"].isna().all()
    assert switches.fuse_rating_a[switches.switch_type != "fused_switch"].isna().all()


def test_a_switch_on_parallel_cables_shares_out_what_the_weaker_side_carries():
    # n1 joins st's two cables a to the single cable b, n2 joins b to the two thin cables c. A
    # switch's fuses, one per cable of its own line, together stay within what each side carries.
    fused = dave_settings["lv_switch_type"]
    switches = _grid_switches(
        [
            ("a", "st", "n1", "NAYY 4x150 SE", "lv", 2),  # 540 A
            ("b", "n1", "n2", "NAYY 4x150 SE", "lv"),  # 270 A
            ("c", "n2", "n3", "NAYY 4x50 SE", "lv", 2),  # 284 A
        ],
        [("more", "lv", "n1", "a", fused), ("fewer", "lv", "n2", "b", fused)],
    )
    grid = switches[switches.station.isna()]
    # two fuses within b's 270 A, 135 A each; one within b's 270 A, though a cable of c has 142 A
    assert grid.fuse_rating_a.to_dict() == {"more": 125, "fewer": 250}
    assert grid.parallel.astype(object).where(grid.parallel.notna(), None).to_dict() == {
        "more": 2,
        "fewer": None,
    }


def test_every_mv_bay_has_an_open_earthing_switch_on_its_terminal(interiors):
    _, switches, _ = interiors
    mv = switches[(switches.switch_level == "mv") & switches.station.notna()]
    earthing = mv[mv.switch_type == "ground_disconnector"]
    assert not earthing.closed.any()
    assert earthing.bus.isna().all()
    # the terminal outside the bay: a cable, a transformer winding or the customer
    terminal = ["line", "transformer", "side", "target_bus"]
    outside = mv[terminal].fillna("")
    outside = outside[
        (outside.line + outside.transformer).ne("") | outside.target_bus.str.endswith("_customer")
    ]
    for bay, group in mv.groupby("bay"):
        es = group[group.switch_type == "ground_disconnector"]
        if (group.bay_kind == "coupler").all():
            assert es.empty
            continue
        main = outside.loc[outside.index.isin(group.index) & ~outside.index.isin(es.index)]
        assert len(es) == 1, bay
        assert len(main) == 1, bay
        assert es[terminal].fillna("").values.tolist() == main.values.tolist()


def test_an_hvmv_substation_runs_its_double_busbar_split(interiors):
    busbars, switches, units = interiors
    uw = busbars[busbars.station == "uw"]
    assert uw.dave_name.tolist() == ["uw_hv_busbar", "uw_mv_busbar_a", "uw_mv_busbar_b"]
    # two units of 25 MVA, either carrying st and cu alone (n-1)
    assert units.loc[["uw_tf1", "uw_tf2"], "std_type"].tolist() == ["25 MVA 110/20 kV"] * 2
    # transformer 1 on busbar A, transformer 2 on B
    assert units.loc[["uw_tf1", "uw_tf2"], "lv_busbar"].tolist() == [
        "uw_mv_busbar_a",
        "uw_mv_busbar_b",
    ]
    tf2 = switches[switches.bay == "uw_mv_tf2"].set_index("bus").closed
    assert (tf2["uw_mv_busbar_a"], tf2["uw_mv_busbar_b"]) == (False, True)
    # a cable bay of the ring, on A: disconnectors to A (closed) and B (open) meet the breaker
    bay = switches[switches.bay == "uw_mv_bay1"]
    assert bay[["switch_type", "bus", "target_bus", "closed"]].values.tolist() == [
        ["disconnector", "uw_mv_busbar_a", "uw_mv_bay1_n1", True],
        ["disconnector", "uw_mv_busbar_b", "uw_mv_bay1_n1", False],
        ["circuit_breaker", "uw_mv_bay1_n1", None, True],
        ["ground_disconnector", None, None, False],
    ]
    assert bay.loc["uw_mv_bay1_cb", "line"] == "m1"
    # the coupler: A, disconnector, breaker, disconnector, B; open at its breaker
    coupler = switches[switches.bay == "uw_mv_coupler"]
    assert coupler[["bus", "target_bus", "closed"]].values.tolist() == [
        ["uw_mv_busbar_a", "uw_mv_coupler_n1", True],
        ["uw_mv_coupler_n1", "uw_mv_coupler_n2", False],
        ["uw_mv_busbar_b", "uw_mv_coupler_n2", True],
    ]
    # the bay ids are the circuit breakers next to the windings
    assert units.loc["uw_tf1", ["hv_bay_id", "lv_bay_id"]].tolist() == [
        "uw_hv_tf1_cb",
        "uw_mv_tf1_cb",
    ]
    assert switches.loc["uw_hv_tf1_cb", "rated_current_a"] == 400  # 131 A at 110 kV
    assert switches.loc["uw_mv_tf1_cb", "rated_current_a"] == 800  # 722 A at 20 kV


def test_a_customer_station_has_a_transfer_bay_to_the_customer(interiors):
    _, switches, _ = interiors
    transfer = switches[switches.bay == "cu_transfer"]
    assert transfer.switch_type.tolist() == ["circuit_breaker", "ground_disconnector"]
    assert set(transfer.target_bus) == {"cu_customer"}


def test_the_bays_of_parallel_cables_come_once_per_cable():
    # a 24 MW station the ring builder supplies over three parallel cables: at both ends, every
    # switch of their bays comes once per cable, so that together they carry the station's load
    from tests.topology.test_mv_rings import _star

    from topr_core.topology.mv_rings import build_mv_rings
    from topr_core.topology.mv_rings import station_load_kva

    grid_data = _star(n_roads=4, per_road=2, kw=400)
    mv_lv = grid_data.components_power.substations.mv_lv
    mv_lv.loc[mv_lv.dave_name == "S0_2", "sim_kw"] = 24000.0
    with pytest.warns(UserWarning, match="parallel cables"):
        build_mv_rings(grid_data)
    nodes = grid_data.mv_data.mv_nodes
    lines = grid_data.mv_data.mv_lines.assign(line_type="mv")  # as the combined export has them
    hvmv = nodes[nodes.dave_name == "H"][["dave_name", "geometry"]].assign(station_type="hv_mv")
    stations = gpd.GeoDataFrame(
        pd.concat([hvmv, mv_lv.assign(station_type="mv_lv")], ignore_index=True),
        geometry="geometry",
        crs=nodes.crs,
    )
    switches = grid_data.mv_data.mv_switches.assign(switch_level="mv")
    _, switches, _ = station_interiors(stations, None, lines, switches, mv_nodes=nodes)

    parallel = set(lines.dave_name[lines.parallel == 3])
    assert len(parallel) == 2
    bays = switches[switches.bay.isin(switches.bay[switches.line.isin(parallel)])]
    assert bays.bay.nunique() == 4  # each cable's bay in the HV/MV substation and in the station
    assert (bays.parallel == 3).all()
    amps = station_load_kva(24000.0) / (sqrt(3) * 20)
    closed = bays[bays.closed.astype(bool) & bays.rated_current_a.notna()]
    assert set(closed.switch_type) == {"disconnector", "circuit_breaker", "load_break_switch"}
    assert (closed.rated_current_a * closed.parallel >= amps).all()


@pytest.mark.parametrize("missing", ["column", "value"])
def test_a_transformer_without_a_type_is_built_as_the_default_type(missing):
    # as the pandapower export builds it: an MV-only run's transformers have no std_type
    def interior(transformer):
        stations = _gdf(
            [{"dave_name": "st", "station_type": "mv_lv", "sim_kw": 300.0, "geometry": Point(0, 0)}]
        )
        row = {"dave_name": "trafo_6_0", "subst_dave_name": "st", "parallel": 1, **transformer}
        _, switches, units = station_interiors(
            stations, _gdf([dict(row, geometry=Point(0, 0))]), None, None
        )
        rated = switches[switches.switch_type != "ground_disconnector"].set_index("dave_name")
        # a switch's own rating, or its fuse's for a fused switch
        return rated.rated_current_a.fillna(rated.fuse_rating_a), units.set_index("dave_name")

    default = dave_settings["mvlv_trafo_std_type"]
    ratings, units = interior({} if missing == "column" else {"std_type": None})
    typed_ratings, _ = interior({"std_type": default})
    assert units.at["trafo_6_0", "std_type"] == default
    assert ratings.notna().all()
    assert ratings.to_dict() == typed_ratings.to_dict()


# metres east and north of a point in Bad Honnef
_LOCAL = "+proj=aeqd +lat_0=50.64 +lon_0=7.23 +datum=WGS84 +units=m"
X0, Y0 = 0.0, 0.0


def _drawn(leave):
    """The interiors of an HV/MV substation uw, an MV/LV station st 300 m east of it and a
    customer station cu 600 m east, on one ring, in metres. st has one unit and five LV cables
    on the busbar drawn east-west across them, 0.35 m apart, all leaving to one side (leave: 1
    north, -1 south)."""

    def gdf(rows):
        return gpd.GeoDataFrame(rows, geometry="geometry", crs=_LOCAL)

    at = {"uw": (X0, Y0), "st": (X0 + 300, Y0), "cu": (X0 + 600, Y0)}
    kinds = [("uw", "hv_mv", None), ("st", "mv_lv", 300.0), ("cu", "mv_customer", 400.0)]
    stations = gdf(
        [
            {"dave_name": n, "station_type": t, "sim_kw": kw, "geometry": Point(at[n])}
            for n, t, kw in kinds
        ]
    )
    terminals = [at["st"][0] + 0.35 * k for k in (-2, -1, 0, 1, 2)]
    lines = gdf(
        [
            {
                "line_type": "mv",
                "dave_name": n,
                "from_bus": a,
                "to_bus": b,
                "std_type": "NA2XS2Y 1x240 RM/25 12/20 kV",
                "parallel": 1,
                "ring_id": 0,
                "geometry": LineString([at[a], at[b]]),
            }
            for n, a, b in (("m1", "uw", "st"), ("m2", "st", "cu"), ("m3", "cu", "uw"))
        ]
        + [
            {
                "line_type": "lv",
                "dave_name": f"l{k}",
                "from_bus": "st",
                "to_bus": f"t{k}",
                "std_type": "NAYY 4x150 SE",
                "parallel": 1,
                "ring_id": None,
                "geometry": LineString(
                    [(x, Y0), (x, Y0 + 5 * leave), (x + 9 * k, Y0 + 40 * leave)]
                ),
            }
            for k, x in enumerate(terminals)
        ]
    )
    transformers = gdf(
        [
            {
                "dave_name": "trafo_6_0",
                "subst_dave_name": "st",
                "std_type": "0.4 MVA 20/0.4 kV",
                "parallel": 1,
                "voltage_level": 6,
                "geometry": Point(at["st"]),
            }
        ]
    )
    mv_nodes = gdf(
        [
            {
                "dave_name": n,
                "related_hvmv_substation": "uw",
                "ring_id": 0,
                "geometry": Point(at[n]),
            }
            for n in ("st", "cu")
        ]
    )
    lv_busbars = gdf(
        [{"bus": "st", "geometry": LineString([(terminals[0], Y0), (terminals[-1], Y0)])}]
    )
    busbars, switches, units = station_interiors(
        stations, transformers, lines, None, mv_nodes=mv_nodes, lv_busbars=lv_busbars
    )
    assert busbars.crs == switches.crs == units.crs == stations.crs
    return (
        busbars.set_index("dave_name").geometry,
        switches.set_index("dave_name"),
        units.set_index("dave_name").geometry,
        lines.set_index("dave_name").geometry,
    )


def _apart_and_near(points, station, within=5.0):
    """Whether the points are each in a place of their own, all within metres of station."""
    places = {(round(p.x, 3), round(p.y, 3)) for p in points}
    return len(places) == len(points) and max(p.distance(Point(station)) for p in points) < within


@pytest.mark.parametrize("leave", [1, -1])
def test_an_mvlv_station_is_drawn_as_its_single_line_diagram(leave):
    bars, switches, units, lines = _drawn(leave)
    pitch = dave_settings["station_schematic_pitch_m"]
    lv_bar, mv_bar = bars["st_lv_busbar"], bars["st_mv_busbar"]
    st = switches[switches.station == "st"].geometry
    # the LV busbar is the one drawn for the cables, each feeder's fuse on its cable's terminal
    assert lv_bar.equals_exact(LineString([(X0 + 299.3, Y0), (X0 + 300.7, Y0)]), 1e-6)
    fuses = switches[(switches.station == "st") & (switches.switch_level == "lv")]
    fuses = fuses[fuses.bay_kind == "line"]
    assert len(fuses) == 5
    assert all(
        g.equals_exact(Point(lines[line].coords[0]), 1e-6)
        for line, g in zip(fuses.line, fuses.geometry, strict=True)
    )
    # the ring main unit's busbar along it, on the side the cables do not leave to
    (_, y0), (_, y1) = mv_bar.coords
    assert y0 == pytest.approx(y1, abs=1e-3)
    assert (y0 - Y0) * leave < 0
    # down the transformer bay: busbar, fused switch, transformer, incomer, LV busbar
    bay = [st["st_mv_tf1_fs"], units["trafo_6_0"], st["st_lv_tf1_ls"]]
    from_mv = [mv_bar.distance(g) for g in bay]
    from_lv = [lv_bar.distance(g) for g in bay]
    assert from_mv == sorted(set(from_mv))
    assert from_lv == sorted(set(from_lv), reverse=True)
    # the cable bays hang from the busbar beside it, each earthing switch beyond its bay's switch
    for k in (1, 2):
        assert mv_bar.distance(st[f"st_mv_bay{k}_lbs"]) == pytest.approx(pitch)
        assert mv_bar.distance(st[f"st_mv_bay{k}_es"]) > pitch
    assert _apart_and_near([*st, units["trafo_6_0"]], (X0 + 300, Y0))


def test_an_hvmv_substation_is_drawn_as_its_single_line_diagram():
    bars, switches, units, _ = _drawn(-1)
    uw = switches[switches.station == "uw"].geometry
    hv, a, b = bars["uw_hv_busbar"], bars["uw_mv_busbar_a"], bars["uw_mv_busbar_b"]
    # busbar A through the station's point, B below it, the 110 kV busbar above
    assert a.distance(Point(X0, Y0)) == pytest.approx(0, abs=1e-6)
    assert hv.coords[0][1] > a.coords[0][1] > b.coords[0][1]
    # up each transformer bay from A: disconnector, breaker, transformer, breaker, disconnector
    for u in (1, 2):
        names = [f"uw_mv_tf{u}_ds_a", f"uw_mv_tf{u}_cb", f"uw_hv_tf{u}_cb", f"uw_hv_tf{u}_ds"]
        ys = [g.y for g in (uw[names[0]], uw[names[1]], units[f"uw_tf{u}"], *uw[names[2:]])]
        assert a.coords[0][1] < ys[0]
        assert ys == sorted(set(ys))
        assert ys[-1] < hv.coords[0][1]
    # down each cable bay from B: disconnector, breaker, earthing switch
    for k in (1, 2):
        ys = [uw[f"uw_mv_bay{k}_{d}"].y for d in ("ds_a", "cb", "es")]
        assert ys == sorted(set(ys), reverse=True)
        assert ys[0] < b.coords[0][1]
    # along the busbars: the ring's bays on A, transformer 1 on A, the coupler, transformer 2
    xs = [uw[name].x for name in ("uw_mv_bay1_cb", "uw_mv_bay2_cb", "uw_mv_tf1_cb")]
    xs += [uw["uw_mv_coupler_cb"].x, uw["uw_mv_tf2_cb"].x]
    assert xs == sorted(set(xs))
    assert _apart_and_near([*uw, units["uw_tf1"], units["uw_tf2"]], (X0, Y0))


@pytest.mark.parametrize("angle", [0, 30, 120])
def test_the_drawing_leaves_each_feeder_on_its_section(angle):
    # a two-unit station's LV busbar, 1.4 m long in a projected crs, with five cables 0.35 m apart:
    # the middle one ends on the boundary between the sections. Each feeder stays on the section
    # the export's own coordinates put it on, whatever the drawing's reprojection makes of them.
    def gdf(rows):
        return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:3035")

    x0, y0, a = 4100000.0, 3050000.0, radians(angle)
    ends = {f"l{k + 2}": (x0 + 0.35 * k * cos(a), y0 + 0.35 * k * sin(a)) for k in range(-2, 3)}
    bar = LineString([ends["l0"], ends["l4"]])
    lines = gdf(
        [
            {
                "line_type": "lv",
                "dave_name": line,
                "from_bus": "st",
                "to_bus": f"t{line}",
                "std_type": "NAYY 4x150 SE",
                "parallel": 1,
                "ring_id": None,
                "geometry": LineString([(x, y), (x + 20 * sin(a), y - 20 * cos(a))]),
            }
            for line, (x, y) in ends.items()
        ]
    )
    stations = gdf(
        [{"dave_name": "st", "station_type": "mv_lv", "sim_kw": 700.0, "geometry": Point(x0, y0)}]
    )
    transformers = gdf(
        [
            {
                "dave_name": "trafo_6_0",
                "subst_dave_name": "st",
                "std_type": "0.63 MVA 20/0.4 kV",
                "parallel": 2,
                "geometry": Point(x0, y0),
            }
        ]
    )
    _, switches, _ = station_interiors(
        stations, transformers, lines, None, lv_busbars=gdf([{"bus": "st", "geometry": bar}])
    )
    feeders = switches[(switches.switch_level == "lv") & (switches.bay_kind == "line")]
    expected = {
        line: f"st_lv_busbar_{min(int(bar.project(Point(end), normalized=True) * 2), 1) + 1}"
        for line, end in ends.items()
    }
    assert dict(zip(feeders.line, feeders.bus, strict=True)) == expected


def test_a_customer_station_is_drawn_as_its_single_line_diagram():
    bars, switches, _, _ = _drawn(-1)
    cu = switches[switches.station == "cu"].geometry
    # the busbar through the station's point, the cable bays and the transfer bay below it
    assert bars["cu_mv_busbar"].distance(Point(X0 + 600, Y0)) == pytest.approx(0, abs=1e-6)
    assert (cu.y < Y0).all()
    assert cu["cu_transfer_cb"].x > max(cu["cu_mv_bay1_lbs"].x, cu["cu_mv_bay2_lbs"].x)
    assert _apart_and_near(list(cu), (X0 + 600, Y0))


def test_whole_rings_go_onto_the_lighter_busbar_heaviest_first():
    cables = [_Cable(f"c{k}", None, 1, ring, None) for k, ring in enumerate([0, 1, 2, 0, 1, 2])]
    # 9 onto A, 5 onto B, 3 onto B (5 < 9); each ring with both its cables
    assert _split_rings(cables, {0: 5.0, 1: 9.0, 2: 3.0}) == [1, 0, 1, 1, 0, 1]


@pytest.mark.parametrize(
    ("mva", "units", "rating"), [(5, 2, 25), (30, 2, 40), (63, 2, 63), (70, 3, 63), (130, 4, 63)]
)
def test_hvmv_units_carry_the_whole_load_when_one_fails(mva, units, rating):
    assert hvmv_units(mva * 1000) == (units, rating)
