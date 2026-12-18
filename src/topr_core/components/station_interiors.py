# Copyright (c) 2025-2026 enersis suisse AG and TopR contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.

"""
Station interiors: busbars, bays and their switches, as DSOs build them.

The grid model has one node per station and voltage. For the combined export
(``io/combine_outputs``) each station is opened up into the switchgear it stands for:

- MV/LV station: a ring main unit with a cable bay per MV cable (load-break switch) and a
  transformer bay per unit (switch-fuse combination, its HV HRC fuse after the unit's rating,
  ``mvlv_trafo_hv_fuse_a``); on the LV board an incoming switch-disconnector per unit, a busbar
  section per unit joined by closed couplers, and a fused bay per outgoing cable, its NH fuse
  the largest at or below the cable's rated current (``lv_feeder_fuse_ratings_a``).
- Customer station: the cable bays and a transfer bay, a circuit breaker to the customer's own
  installation.
- HV/MV substation: a 110 kV busbar; ``hvmv_trafo_units`` transformers, each able to carry the
  substation's whole load when the other fails (n-1); an MV double busbar operated split, as
  DSOs run it to limit the short-circuit current: transformer 1 on busbar A, transformer 2 on
  B, each ring with both its cables on one of them (the heaviest first onto the lighter), a
  bay's disconnector to the other busbar open, a circuit breaker per bay, and the coupler bay
  between A and B open, to be closed when a transformer fails.

Every MV bay but the coupler has an earthing switch, open. A ring's open point is the cable bay
switch it sits in. Switchgear is rated at the smallest standard value at or above what the bay
carries. The interior adds no impedance, and in its normal switching state it connects every
cable of a station to a transformer of the station, so the grid and its pandapower model stay as
they are.

A switch's ``rated_current_a`` is its own rating and ``fuse_rating_a`` the rating of its fuse. A
fused switch has only the fuse's: TopR chooses no rating for its switch part. The grid's own LV
switches, a cabinet's outlets and the open points, are fused switches too (``lv_switch_type``),
NH fuse switch strips as cable distribution cabinets hold them, an open point one with its fuses
out. Each fuse is chosen as a feeder's: the largest at or below the rated current of the cable
it protects. A switch at a node of two cables stands between them and protects the weaker,
since either may be fed through it; a cabinet's outlet protects its own cable. A switch on a line
of several cables has a fuse on each, which together stay within what the protected side
carries.

Each switch connects two terminals: ``bus`` (a busbar, or a node inside a bay named
``<bay>_n<k>``) and ``target_bus`` (likewise), or ``bus`` and the station end of ``line``, or
``bus`` and the ``side`` winding of ``transformer``. A transfer bay leads to the node
``<station>_customer``, the customer's installation. An earthing switch earths the terminal its
bay's main switch leads to (``line``, ``transformer``/``side`` or ``target_bus``) and has no
``bus``: its other terminal is earth. ``parallel`` counts the cables of a line, each with a bay of
its own: every switch and fuse of the bay, of ``rated_current_a`` or ``fuse_rating_a``, and its
earthing switch.

Each station is drawn in its place as its single-line diagram, as a DSO's GIS draws a station's
interior: busbars as lines, the bays across them ``station_schematic_pitch_m`` apart, and the
devices of a bay in their order from the busbar, as far apart, an earthing switch beside its
bay. An MV/LV station keeps the LV busbar drawn for its cables' terminals (``lv_busbars``), with
each feeder's fuse on its cable's terminal; its transformers stand above their busbar sections
and the ring main unit above them, on the side the LV cables do not leave to. A customer station
and an HV/MV substation have their MV busbars on the station's point and the bays below; the
substation's transformers and its 110 kV busbar stand above. The drawing only places the
devices: the cables still end where they did.
"""

from functools import cache
from math import ceil
from math import cos
from math import hypot
from math import radians
from math import sin
from math import sqrt
from typing import NamedTuple

import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString
from shapely.geometry import Point
from shapely.ops import substring

from topr_core.settings import dave_settings
from topr_core.topology.mv_rings import station_load_kva

# the pandapower switch types of the grid's own switches, by the names the interiors use
_TYPE_NAMES = {"LBS": "load_break_switch", "CB": "circuit_breaker", "DS": "disconnector"}


# an earthing switch is drawn this far (in pitches) beside its bay
_ASIDE = 0.25


class _Cable(NamedTuple):
    """A cable at a station: its line, type, cables in parallel, ring and end at the station, and
    its next point, where it heads from there."""

    line: str
    std_type: str
    parallel: int
    ring_id: object
    end: Point | None
    lead: Point | None = None


def _metres_per_degree(lat):
    """Metres per degree of longitude and of latitude at lat, on the WGS84 ellipsoid."""
    a, e2 = 6378137.0, 6.69437999014e-3
    w = 1 - e2 * sin(radians(lat)) ** 2
    return radians(a * cos(radians(lat)) / sqrt(w)), radians(a * (1 - e2) / w**1.5)


class _Frame(NamedTuple):
    """Where a station is drawn: x along its busbars and y across them, in pitches from its point,
    along the unit vectors ux and uy (east and north). kx and ky are the metres per unit of the
    coordinates east and north."""

    origin: Point
    ux: tuple
    uy: tuple
    pitch: float
    kx: float = 1.0
    ky: float = 1.0

    def at(self, x, y):
        (ax, ay), (bx, by), d = self.ux, self.uy, self.pitch
        east, north = d * (x * ax + y * bx), d * (x * ay + y * by)
        return Point(self.origin.x + east / self.kx, self.origin.y + north / self.ky)

    def line(self, x0, x1, y):
        return LineString([self.at(x0, y), self.at(x1, y)])

    def metres(self, a, b):
        """How far b lies east and north of a (m)."""
        return (b.x - a.x) * self.kx, (b.y - a.y) * self.ky

    def x(self, point):
        """Where point lies along the busbars."""
        east, north = self.metres(self.origin, point)
        return (east * self.ux[0] + north * self.ux[1]) / self.pitch


def _mvlv_frame(upright, drawn, lv_cables):
    """x along the LV busbar drawn for the cables' terminals, y towards the side the cables do
    not leave to: across the busbar, the north side if they leave to neither."""
    if drawn is None:
        return upright
    east, north = upright.metres(Point(drawn.coords[0]), Point(drawn.coords[-1]))
    ux = (east / hypot(east, north), north / hypot(east, north))
    # of the two normals the one pointing north (east, if the busbar runs north-south)
    up = (-ux[1], ux[0]) if (ux[0], -ux[1]) > (0.0, 0.0) else (ux[1], -ux[0])
    leave = 0.0
    for cable in lv_cables:
        if cable.end is not None and cable.lead is not None:
            east, north = upright.metres(cable.end, cable.lead)
            leave += (east * up[0] + north * up[1]) / hypot(east, north)
    uy = up if leave <= 0 else (-up[0], -up[1])
    return upright._replace(ux=ux, uy=uy)


def _at_least(value, ratings):
    """The smallest rating at or above value; None above the largest or without a value."""
    if value is None or value != value:
        return None
    return next((r for r in sorted(ratings) if r >= value - 1e-9), None)


def _at_most(value, ratings):
    """The largest rating at or below value; None below the smallest or without a value."""
    if value is None or value != value:
        return None
    return next((r for r in sorted(ratings, reverse=True) if r <= value + 1e-9), None)


@cache
def _cable_rated_a(std_type):
    """Rated current (A) of one cable of a pandapower line type; None for an unknown type."""
    from topr_core.topology.lv_voltage import _cable

    try:
        return _cable(std_type)[2] * 1000
    except Exception:
        return None


def _unit_kva(std_type):
    """Rating (kVA) of a transformer type named '<MVA> MVA <hv>/<lv> kV'; None otherwise."""
    try:
        return float(str(std_type).split()[0]) * 1000
    except (ValueError, IndexError):
        return None


def _rated_a(kva, kv):
    return kva / (sqrt(3) * kv) if kva else None


def _count(value):
    """Cables of a line: its parallel, at least one."""
    try:
        return max(int(value), 1)
    except (TypeError, ValueError):
        return 1


def hvmv_units(load_kva):
    """Units and rating (MVA) of an HV/MV substation carrying load_kva: hvmv_trafo_units, of the
    smallest rating with which the others carry the whole load when one fails (n-1); more units
    where even the largest cannot."""
    ratings = sorted(dave_settings["hvmv_trafo_ratings_mva"])
    units = dave_settings["hvmv_trafo_units"]
    mva = (load_kva or 0.0) / 1000
    for rating in ratings:
        if mva <= (units - 1) * rating:
            return units, rating
    return max(units, ceil(mva / ratings[-1]) + 1), ratings[-1]


class _Interior:
    """The busbars, switches and transformer units of the stations, as rows."""

    def __init__(self):
        self.busbars, self.switches, self.units = [], [], []
        self.taken = set()  # the grid's switches that became a bay's switch

    def busbar(self, name, station, kv, level, at, section=None):
        self.busbars.append(
            {
                "dave_name": name,
                "station": station,
                "voltage_kv": kv,
                "voltage_level": level,
                "section": section,
                "geometry": at,
            }
        )
        return name

    def switch(self, name, station, level, bay, kind, switch_type, at, label, **terminal):
        """A switch of a bay; terminal holds bus, target_bus, line, transformer and side, and
        closed (default True), rated_a (the switch's own), fuse_a, parallel and a ring_id it
        keeps."""
        self.switches.append(
            {
                "switch_level": level,
                "dave_name": name,
                "station": station,
                "bay": bay,
                "bay_kind": kind,
                "switch_type": switch_type,
                "rated_current_a": terminal.get("rated_a"),
                "fuse_rating_a": terminal.get("fuse_a"),
                "closed": terminal.get("closed", True),
                "name": label,
                "parallel": terminal.get("parallel", 1),
                "bus": terminal.get("bus"),
                "target_bus": terminal.get("target_bus"),
                "line": terminal.get("line"),
                "transformer": terminal.get("transformer"),
                "side": terminal.get("side"),
                "ring_id": terminal.get("ring_id"),
                "geometry": at,
            }
        )
        return name

    def earthing(self, station, level, bay, kind, at, label, **far):
        """The open earthing switch of an MV bay, on the terminal its main switch leads to."""
        keep = ("line", "transformer", "side", "target_bus", "parallel")
        far = {k: far[k] for k in keep if k in far}
        return self.switch(
            f"{bay}_es",
            station,
            level,
            bay,
            kind,
            "ground_disconnector",
            at,
            label,
            closed=False,
            **far,
        )

    def main_switch(self, name, station, level, bay, kind, switch_type, at, label, own, **terminal):
        """The switch of a bay that leads out of it; a switch of the grid at this place (own),
        such as a ring's open point, is this switch and keeps its name, state and ring."""
        if own is not None:
            self.taken.add(own["dave_name"])
            name = own["dave_name"]
            terminal.update(closed=bool(own["closed"]), ring_id=own.get("ring_id"))
        return self.switch(name, station, level, bay, kind, switch_type, at, label, **terminal)


def _cable_bays(interior, station, bus, cables, own, frame, xs, y):
    """A cable bay per MV cable: load-break switch and earthing switch, drawn at xs below the
    busbar at y."""
    gear = dave_settings["switchgear_ratings_a"]
    for k, (cable, x) in enumerate(zip(cables, xs, strict=True), start=1):
        bay, label = f"{station}_mv_bay{k}", f"MV bay {k}"
        interior.main_switch(
            f"{bay}_lbs",
            station,
            "mv",
            bay,
            "line",
            "load_break_switch",
            frame.at(x, y - 1),
            label,
            own.get(cable.line),
            bus=bus,
            line=cable.line,
            ring_id=cable.ring_id,
            rated_a=_at_least(_cable_rated_a(cable.std_type), gear),
            parallel=cable.parallel,
        )
        interior.earthing(
            station,
            "mv",
            bay,
            "line",
            frame.at(x + _ASIDE, y - 1.5),
            label,
            line=cable.line,
            parallel=cable.parallel,
        )


def _mvlv_station(interior, name, frame, units, mv_cables, lv_cables, own, drawn, along):
    """Ring main unit, transformer bays and LV board of an MV/LV station. The LV busbar is the
    one drawn for the cables' terminals (y = 0), a pitch per section where none is; the
    transformers stand above their sections and the ring main unit's busbar above them, its
    cable bays to the side of the transformer bays. along gives where each LV cable ends along
    the drawn busbar, from 0 to 1."""
    n = max(len(units), 1)
    bar = drawn if drawn is not None else frame.line(-max(n, 2) / 2, max(n, 2) / 2, 0)
    xs = [frame.x(bar.interpolate((s + 0.5) / n, normalized=True)) for s in range(n)]
    rmu = 4  # the ring main unit's busbar, above the transformers and their incomers
    cable_xs = [xs[0] - len(mv_cables) + k for k in range(len(mv_cables))]
    spread = cable_xs + xs[: len(units)] or xs[:1]
    mv_bus = interior.busbar(
        f"{name}_mv_busbar",
        name,
        dave_settings["mv_voltage"],
        5,
        frame.line(min(spread) - 0.5, max(spread) + 0.5, rmu),
    )
    _cable_bays(interior, name, mv_bus, mv_cables, own["mv"], frame, cable_xs, rmu)

    # the LV busbar, a section per unit
    sections = [
        interior.busbar(
            f"{name}_lv_busbar_{s + 1}" if n > 1 else f"{name}_lv_busbar",
            name,
            0.4,
            7,
            substring(bar, s / n, (s + 1) / n, normalized=True),
            section=str(s + 1) if n > 1 else None,
        )
        for s in range(n)
    ]

    switch_ratings = dave_settings["lv_switch_ratings_a"]
    for u, unit in enumerate(units, start=1):
        kva = _unit_kva(unit["std_type"])
        bay, label = f"{name}_mv_tf{u}", f"transformer bay {u}"
        winding = {"transformer": unit["dave_name"], "side": "hv"}
        fuse = dave_settings["mvlv_trafo_hv_fuse_a"].get(int(kva)) if kva else None
        hv_bay = interior.switch(
            f"{bay}_fs",
            name,
            "mv",
            bay,
            "transformer",
            "fused_switch",
            frame.at(xs[u - 1], rmu - 1),
            label,
            bus=mv_bus,
            fuse_a=fuse,
            **winding,
        )
        interior.earthing(
            name,
            "mv",
            bay,
            "transformer",
            frame.at(xs[u - 1] + _ASIDE, rmu - 1.5),
            label,
            **winding,
        )
        bay = f"{name}_lv_tf{u}"
        lv_bay = interior.switch(
            f"{bay}_ls",
            name,
            "lv",
            bay,
            "transformer",
            "load_break_switch",
            frame.at(xs[u - 1], 1),
            f"transformer incomer {u}",
            bus=sections[u - 1],
            transformer=unit["dave_name"],
            side="lv",
            rated_a=_at_least(_rated_a(kva, 0.4), switch_ratings),
        )
        unit.update(
            hv_bay_id=hv_bay,
            lv_bay_id=lv_bay,
            hv_busbar=mv_bus,
            lv_busbar=sections[u - 1],
            geometry=frame.at(xs[u - 1], 2),
        )
    # the sections joined by closed couplers, each rated for the larger unit it ties in
    for s in range(1, n):
        kva = max(_unit_kva(units[s - 1]["std_type"]) or 0, _unit_kva(units[s]["std_type"]) or 0)
        bay = f"{name}_lv_coupler{s}"
        interior.switch(
            f"{bay}_ls",
            name,
            "lv",
            bay,
            "coupler",
            "load_break_switch",
            frame.at(frame.x(bar.interpolate(s / n, normalized=True)), 0.5),
            f"coupler {s}" if n > 2 else "coupler",
            bus=sections[s - 1],
            target_bus=sections[s],
            rated_a=_at_least(_rated_a(kva, 0.4), switch_ratings),
        )

    # a fused bay per outgoing cable, numbered along the busbar, on the section where it ends
    fuses = dave_settings["lv_feeder_fuse_ratings_a"]
    for k, cable in enumerate(
        sorted(lv_cables, key=lambda c: (along.get(c.line, 0.0), c.line)), start=1
    ):
        bay = f"{name}_lv_bay{k}"
        interior.main_switch(
            f"{bay}_fs",
            name,
            "lv",
            bay,
            "line",
            "fused_switch",
            frame.origin if cable.end is None else cable.end,
            f"LV feeder {k}",
            own["lv"].get(cable.line),
            bus=sections[min(int(along.get(cable.line, 0.0) * n), n - 1)],
            line=cable.line,
            fuse_a=_at_most(_cable_rated_a(cable.std_type), fuses),
            parallel=cable.parallel,
        )


def _customer_station(interior, name, frame, sim_kw, mv_cables, own):
    """Cable bays and the transfer bay of a customer station, below its busbar."""
    mv_kv = dave_settings["mv_voltage"]
    xs = [k - len(mv_cables) / 2 for k in range(len(mv_cables) + 1)]
    mv_bus = interior.busbar(
        f"{name}_mv_busbar", name, mv_kv, 5, frame.line(xs[0] - 0.5, xs[-1] + 0.5, 0)
    )
    _cable_bays(interior, name, mv_bus, mv_cables, own["mv"], frame, xs[:-1], 0)
    bay, customer = f"{name}_transfer", f"{name}_customer"
    current = _rated_a(station_load_kva(sim_kw), mv_kv)
    interior.switch(
        f"{bay}_cb",
        name,
        "mv",
        bay,
        "connection",
        "circuit_breaker",
        frame.at(xs[-1], -1),
        "transfer bay",
        bus=mv_bus,
        target_bus=customer,
        rated_a=_at_least(current, dave_settings["switchgear_ratings_a"]),
    )
    interior.earthing(
        name,
        "mv",
        bay,
        "connection",
        frame.at(xs[-1] + _ASIDE, -1.5),
        "transfer bay",
        target_bus=customer,
    )


def _split_rings(cables, ring_load):
    """The busbar (0: A, 1: B) of each cable: whole rings, the heaviest first onto the lighter."""

    def ring(cable):
        return cable.ring_id if cable.ring_id == cable.ring_id else None

    load, bar = [0.0, 0.0], {}
    for r in sorted({ring(c) for c in cables}, key=lambda r: (-ring_load.get(r, 0.0), str(r))):
        bar[r] = 0 if load[0] <= load[1] else 1
        load[bar[r]] += ring_load.get(r, 0.0)
    return [bar[ring(c)] for c in cables]


def _hvmv_station(interior, name, frame, load_kva, mv_cables, own, ring_load):
    """110 kV busbar, transformers and MV double busbar of an HV/MV substation. Busbar A runs
    through the station's point (y = 0) and B below it; along them the cable bays on A, the
    transformers on A, the coupler, the transformers on B and the cable bays on B. The cable
    bays hang below B, the transformers stand above A and the 110 kV busbar above them."""
    mv_kv, hv_kv = dave_settings["mv_voltage"], 110.0
    gear = dave_settings["switchgear_ratings_a"]
    n_units, mva = hvmv_units(load_kva)
    unit_on = [(u - 1) % 2 for u in range(1, n_units + 1)]
    cable_on = _split_rings(mv_cables, ring_load)
    columns = [("cable", k) for k, on in enumerate(cable_on) if on == 0]
    columns += [("unit", u) for u, on in enumerate(unit_on) if on == 0]
    columns += [("coupler", 0)] + [("unit", u) for u, on in enumerate(unit_on) if on == 1]
    columns += [("cable", k) for k, on in enumerate(cable_on) if on == 1]
    place = {column: i - (len(columns) - 1) / 2 for i, column in enumerate(columns)}
    units_x = [place["unit", u] for u in range(n_units)]
    ends = min(place.values()) - 0.5, max(place.values()) + 0.5
    hv_bus = interior.busbar(
        f"{name}_hv_busbar", name, hv_kv, 3, frame.line(min(units_x) - 0.5, max(units_x) + 0.5, 6)
    )
    bus_a = interior.busbar(
        f"{name}_mv_busbar_a", name, mv_kv, 5, frame.line(*ends, 0), section="A"
    )
    bus_b = interior.busbar(
        f"{name}_mv_busbar_b", name, mv_kv, 5, frame.line(*ends, -1), section="B"
    )

    def double_busbar_bay(bay, kind, label, rated_a, on, x, up, grid_switch=None, **far):
        """Disconnectors to A and B, the one to busbar ``on`` (0: A, 1: B) closed; the circuit
        breaker leading out of the bay and its earthing switch; returns the circuit breaker. The
        bay is drawn at x, above A (up) or below B."""
        y, d = (0, 1) if up else (-1, -1)
        node = f"{bay}_n1"
        for bus, side, closed, aside in (
            (bus_a, "a", on == 0, -_ASIDE),
            (bus_b, "b", on == 1, _ASIDE),
        ):
            interior.switch(
                f"{bay}_ds_{side}",
                name,
                "mv",
                bay,
                kind,
                "disconnector",
                frame.at(x + aside, y + d * 0.5),
                label,
                bus=bus,
                target_bus=node,
                closed=closed,
                rated_a=rated_a,
                parallel=far.get("parallel", 1),
            )
        breaker = interior.main_switch(
            f"{bay}_cb",
            name,
            "mv",
            bay,
            kind,
            "circuit_breaker",
            frame.at(x, y + d * 1.5),
            label,
            grid_switch,
            bus=node,
            rated_a=rated_a,
            **far,
        )
        interior.earthing(name, "mv", bay, kind, frame.at(x + _ASIDE, y + d * 2), label, **far)
        return breaker

    mv_unit_a = _at_least(_rated_a(mva * 1000, mv_kv), gear)
    hv_unit_a = _at_least(_rated_a(mva * 1000, hv_kv), gear)
    for u in range(1, n_units + 1):
        unit = f"{name}_tf{u}"
        bay, label = f"{name}_hv_tf{u}", f"transformer bay {u}"
        interior.switch(
            f"{bay}_ds",
            name,
            "hv",
            bay,
            "transformer",
            "disconnector",
            frame.at(units_x[u - 1], 5),
            label,
            bus=hv_bus,
            target_bus=f"{bay}_n1",
            rated_a=hv_unit_a,
        )
        hv_bay = interior.switch(
            f"{bay}_cb",
            name,
            "hv",
            bay,
            "transformer",
            "circuit_breaker",
            frame.at(units_x[u - 1], 4),
            label,
            bus=f"{bay}_n1",
            transformer=unit,
            side="hv",
            rated_a=hv_unit_a,
        )
        on = unit_on[u - 1]
        lv_bay = double_busbar_bay(
            f"{name}_mv_tf{u}",
            "transformer",
            label,
            mv_unit_a,
            on,
            units_x[u - 1],
            True,
            transformer=unit,
            side="lv",
        )
        interior.units.append(
            {
                "dave_name": unit,
                "bus_lv": name,
                "voltage_kv_hv": hv_kv,
                "voltage_kv_lv": mv_kv,
                "voltage_level": 4,
                "subst_dave_name": name,
                "std_type": f"{mva:g} MVA {hv_kv:g}/{mv_kv:g} kV",
                "parallel": 1,
                "unit": u,
                "hv_bay_id": hv_bay,
                "lv_bay_id": lv_bay,
                "hv_busbar": hv_bus,
                "lv_busbar": (bus_a, bus_b)[on],
                "geometry": frame.at(units_x[u - 1], 3),
            }
        )

    for k, (cable, on) in enumerate(zip(mv_cables, cable_on, strict=True), start=1):
        double_busbar_bay(
            f"{name}_mv_bay{k}",
            "line",
            f"MV bay {k}",
            _at_least(_cable_rated_a(cable.std_type), gear),
            on,
            place["cable", k - 1],
            False,
            own["mv"].get(cable.line),
            line=cable.line,
            parallel=cable.parallel,
        )

    # the coupler bay below B: disconnector, circuit breaker, disconnector; the breaker open
    bay, at = f"{name}_mv_coupler", place["coupler", 0]
    for device, switch_type, bus, target, closed, where in (
        ("ds_a", "disconnector", bus_a, f"{bay}_n1", True, frame.at(at - _ASIDE, -1.5)),
        ("cb", "circuit_breaker", f"{bay}_n1", f"{bay}_n2", False, frame.at(at, -2)),
        ("ds_b", "disconnector", bus_b, f"{bay}_n2", True, frame.at(at + _ASIDE, -1.5)),
    ):
        interior.switch(
            f"{bay}_{device}",
            name,
            "mv",
            bay,
            "coupler",
            switch_type,
            where,
            "coupler",
            bus=bus,
            target_bus=target,
            closed=closed,
            rated_a=mv_unit_a,
        )


def _layer(rows, crs):
    """The rows as a layer; None without rows, so that the export leaves the layer out."""
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=crs) if rows else None


def _cables_at_stations(lines, level, stations):
    """The cables of the given line_type at each station, by station. A cable without a type
    has the one the pandapower export gives it, mv_line_std_type or lv_line_std_type."""
    default = dave_settings[f"{level}_line_std_type"]
    out = {}
    if lines is None or lines.empty or "line_type" not in lines:
        return out
    for row in lines[lines["line_type"] == level].to_dict("records"):
        geom = row.get("geometry")
        for end, node in ((0, row.get("from_bus")), (-1, row.get("to_bus"))):
            if node not in stations:
                continue
            tail = lead = None
            if geom is not None and not geom.is_empty:
                coords = list(geom.coords)[:: 1 if end == 0 else -1]
                tail = Point(coords[0])
                lead = next((Point(c) for c in coords[1:] if c != coords[0]), None)
            out.setdefault(node, []).append(
                _Cable(
                    row["dave_name"],
                    row.get("std_type") if isinstance(row.get("std_type"), str) else default,
                    _count(row.get("parallel")),
                    row.get("ring_id"),
                    tail,
                    lead,
                )
            )
    return out


def _grid_fuses(
    switches: pd.DataFrame, lines: pd.DataFrame
) -> tuple[list[float | None], list[int | None]]:
    """The NH fuses of the grid's own switches, and the cables of each one's line where it has
    more than one (``parallel``; none means one), each cable with a fuse of its own as at a
    station's bay. An LV fused switch's fuse is the largest of lv_feeder_fuse_ratings_a at or
    below the rated current of the cables it protects, all of a line's cables together, shared
    out over the switch's own; every other switch has none. At a node of two cables the switch
    stands between them and either may be fed through it, so it protects the weaker; at a
    cabinet of more cables it is the outlet of its own cable. A cable without a type has the one
    the pandapower export gives it; a cable of unknown rating leaves the fuse unknown."""
    fuses: list[float | None] = [None] * len(switches)
    parallel: list[int | None] = [None] * len(switches)
    default = dave_settings["lv_line_std_type"]
    rated: dict[str, float | None] = {}  # all cables of the line together
    systems: dict[str, int] = {}
    at: dict[str, list[str]] = {}
    for row in lines[lines["line_type"] == "lv"].to_dict("records"):
        name, std_type = row["dave_name"], row.get("std_type")
        one = _cable_rated_a(std_type if isinstance(std_type, str) else default)
        systems[name] = _count(row.get("parallel"))
        rated[name] = None if one is None else one * systems[name]
        for node in (row["from_bus"], row["to_bus"]):
            at.setdefault(node, []).append(name)
    for k, row in enumerate(switches[["switch_type", "bus", "line"]].to_dict("records")):
        if row["line"] not in rated:
            continue
        own = systems[row["line"]]
        parallel[k] = own if own > 1 else None
        if row["switch_type"] != "fused_switch":
            continue
        here = at[row["bus"]]
        cables = here if len(here) == 2 else [row["line"]]
        known = [amps for cable in cables if (amps := rated[cable]) is not None]
        if len(known) == len(cables):
            fuses[k] = _at_most(min(known) / own, dave_settings["lv_feeder_fuse_ratings_a"])
    return fuses, parallel


def station_interiors(stations, transformers, lines, switches, mv_nodes=None, lv_busbars=None):
    """
    The interiors of the stations of a combined export (see the module docstring).

    INPUT:
        **stations** (GeoDataFrame) - the combined stations, with station_type \n
        **transformers** (GeoDataFrame) - the MV/LV transformers, parallel units per row \n
        **lines** (GeoDataFrame) - the combined lines, with line_type mv / lv \n
        **switches** (GeoDataFrame) - the combined switches, with switch_level

    OPTIONAL:
        **mv_nodes** (GeoDataFrame) - MV nodes with related_hvmv_substation: an HV/MV
        substation carries the loads of the stations it supplies \n
        **lv_busbars** (GeoDataFrame) - the busbars drawn at the stations (lv_busbars)

    OUTPUT:
        **busbars** (GeoDataFrame) - one row per busbar or busbar section \n
        **switches** (GeoDataFrame) - every switch: the grid's own, those at a station's cable
        end now its bay switch, and the switches of the interiors \n
        **transformers** (GeoDataFrame) - one row per unit, with hv_bay_id / lv_bay_id (the
        switch next to each winding) and hv_busbar / lv_busbar, the HV/MV units included \n
        Each is None without rows, as the transformers are in a run without them.
    """
    if stations is None or stations.empty:
        return None, switches, transformers
    crs = stations.crs
    # the stations are drawn in metres east and north of their points, with true north up;
    # without a crs, the coordinates are taken as metres east and north
    lonlat = "EPSG:4326" if crs is not None else None

    def geographic(layer):
        """The layer in lon/lat; one without a crs of its own is in the stations' crs."""
        if lonlat is None or layer is None or layer.empty:
            return layer
        return (layer if layer.crs is not None else layer.set_crs(crs)).to_crs(lonlat)

    kind = dict(zip(stations["dave_name"], stations["station_type"], strict=True))
    mv_at = _cables_at_stations(geographic(lines), "mv", kind)
    lv_at = _cables_at_stations(geographic(lines), "lv", kind)

    # a switch of the grid at a station's end of one of its cables is that cable's bay switch
    own = {name: {"mv": {}, "lv": {}} for name in kind}
    if switches is not None and not switches.empty:
        for row in switches[switches["bus"].isin(kind)].to_dict("records"):
            own[row["bus"]][row.get("switch_level", "lv")][row["line"]] = row

    units = {}
    if transformers is not None and not transformers.empty:
        for row in geographic(transformers).to_dict("records"):
            n = _count(row.get("parallel"))
            # without a type, the one the pandapower export gives it
            std_type = row.get("std_type")
            if not isinstance(std_type, str):
                std_type = dave_settings["mvlv_trafo_std_type"]
            for u in range(1, n + 1):
                name = f"{row['dave_name']}_{u}" if n > 1 else row["dave_name"]
                units.setdefault(row["subst_dave_name"], []).append(
                    dict(row, dave_name=name, parallel=1, unit=u, std_type=std_type)
                )

    def bars(layer):
        return {
            bus: shape
            for bus, shape in zip(layer["bus"], layer.geometry, strict=True)
            if shape is not None and shape.length > 0
        }

    # where each LV cable ends along its station's busbar, from 0 to 1, in the export's own
    # coordinates: its feeder's section follows from it, and the drawing's reprojection could move
    # a cable on the boundary between two sections across it
    drawn, along = {}, {}
    if lv_busbars is not None and not lv_busbars.empty:
        drawn = bars(geographic(lv_busbars))
        own_bars = bars(lv_busbars.to_crs(crs) if lv_busbars.crs and crs else lv_busbars)
        for station, cables in _cables_at_stations(lines, "lv", kind).items():
            if station in own_bars:
                along[station] = {
                    cable.line: own_bars[station].project(cable.end, normalized=True)
                    for cable in cables
                    if cable.end is not None
                }

    sim_kw = dict(
        zip(stations["dave_name"], stations.get("sim_kw", [None] * len(kind)), strict=True)
    )
    # what each HV/MV substation supplies, in all and per ring
    load, ring_load = {}, {}
    if mv_nodes is not None and not mv_nodes.empty and "related_hvmv_substation" in mv_nodes:
        rings = mv_nodes["ring_id"] if "ring_id" in mv_nodes else [None] * len(mv_nodes)
        for node, root, ring in zip(
            mv_nodes["dave_name"], mv_nodes["related_hvmv_substation"], rings, strict=True
        ):
            if kind.get(node) in ("mv_lv", "mv_customer"):
                kva = station_load_kva(sim_kw.get(node))
                load[root] = load.get(root, 0.0) + kva
                ring = ring if ring == ring else None
                per_ring = ring_load.setdefault(root, {})
                per_ring[ring] = per_ring.get(ring, 0.0) + kva

    interior = _Interior()
    pitch = dave_settings["station_schematic_pitch_m"]
    for name, at in zip(stations["dave_name"], geographic(stations).geometry, strict=True):
        scale = _metres_per_degree(at.y) if lonlat is not None else (1.0, 1.0)
        upright = _Frame(at, (1.0, 0.0), (0.0, 1.0), pitch, *scale)
        if kind[name] == "mv_lv":
            station_units = units.pop(name, [])
            _mvlv_station(
                interior,
                name,
                _mvlv_frame(upright, drawn.get(name), lv_at.get(name, [])),
                station_units,
                mv_at.get(name, []),
                lv_at.get(name, []),
                own[name],
                drawn.get(name),
                along.get(name, {}),
            )
            interior.units.extend(station_units)
        elif kind[name] == "mv_customer":
            _customer_station(
                interior, name, upright, sim_kw.get(name), mv_at.get(name, []), own[name]
            )
        elif kind[name] == "hv_mv":
            _hvmv_station(
                interior,
                name,
                upright,
                load.get(name, 0.0),
                mv_at.get(name, []),
                own[name],
                ring_load.get(name, {}),
            )
    # the units of a station not among the stations stay as they are
    interior.units.extend(unit for rest in units.values() for unit in rest)

    def drawn_layer(rows):
        layer = _layer(rows, lonlat or crs)
        return layer.to_crs(crs) if layer is not None and lonlat is not None else layer

    every = drawn_layer(interior.switches)
    if switches is not None and not switches.empty:
        kept = switches[~switches["dave_name"].isin(interior.taken)].copy()
        if "switch_type" in kept:
            kept["switch_type"] = kept["switch_type"].map(lambda t: _TYPE_NAMES.get(t, t))
            fuses, parallel = _grid_fuses(kept, lines)
            kept["fuse_rating_a"] = pd.Series(fuses, index=kept.index, dtype=float)
            # only where a line has several cables, so that an export without them stays as it was
            if any(n is not None for n in parallel):
                kept["parallel"] = pd.Series(parallel, index=kept.index, dtype=float)
        every = gpd.GeoDataFrame(
            pd.concat([kept, every], ignore_index=True), geometry="geometry", crs=crs
        )
    return drawn_layer(interior.busbars), every, drawn_layer(interior.units)
