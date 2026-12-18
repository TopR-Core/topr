.. _lv_structure:

============================
LV grid structure references
============================

TopR's LV topology is calibrated against structural statistics of real distribution grids:
how many cables leave a station, how many of them form rings, where the open points and
cable distributors (KVS) sit. ``tools/lv_structure.py`` measures these on a TopR run with the
same definitions, so the two can be compared directly::

    python tools/lv_structure.py <run_dir> [<run_dir> ...]

The reference values come from the LV grids of three German DSOs, labelled DSO-A, DSO-B
and DSO-C. They are kept in
``tools/lv_structure_reference.json``, which holds only ratios, shares and medians, nothing
that sizes the grids. Both topologies were reconstructed from GIS data. DSO-B's was audited
against the operator's own records, which removed most of its apparent closed rings and
multi-station islands: B builds rings physically but operates them open at a cabinet, and
is the reference for a radially operated grid. DSO-A has not been audited the same way, so
its closed rings and multi-station islands are an upper bound for deliberate meshing. A
third operator, DSO-C, runs most of its LV grid normally meshed: islands fed by two or more
stations, with many loops within a station's area too. Its topology comes from its
network-calculation model. It is not TopR's default; it is the reference for
``lv_operation = "meshed"`` (see below).

Definitions
===========

All measures are taken in the normal operating state, with open switches open.

Abgang
    A cable leaving a station's LV busbar and supplying at least one building. Each cable
    counts, so a ring leaving and returning to the busbar is two Abgänge.
Feeder group
    The Abgänge that stay connected once the busbars are removed. A radial feeder is a
    group of one; a ring closed at the busbar is a group of two or more from one station.
Island
    A galvanically connected area, bounded by open switches and transformers. A
    multi-station island is fed by more than one station.
Loop
    Independent cycle (cables - buses + components). A loop "away from the busbar" survives
    when the busbar is removed; street-side parallel cables are left out.
Open point
    A normally-open switch with both sides supplied. Its position between two stations is
    the cable distance to the nearer station divided by the sum of both distances.
KVS
    Cable distributor (Kabelverteilerschrank). Pass-through: exactly two cables.
Density
    The median, over a station's buildings, of the number of other buildings within 100 m.

Reference values
================

.. list-table::
   :header-rows: 1

   * - Measure
     - DSO-A
     - DSO-B
     - DSO-C
   * - Abgänge per station, median (p10-p90)
     - 6 (2-9)
     - 5 (2-8)
     - 7 (4-11)
   * - Abgänge supplying one building
     - 16 %
     - 24 %
     - 13 %
   * - Radial feeders: reach / cable length, median
     - 178 / 215 m
     - 239 / 360 m
     - 88 / 111 m
   * - Abgänge in rings closed at the busbar
     - 45 %
     - 3 %
     - 31 %
   * - Shortest loop through the busbar, median
     - 241 m
     - 477 m
     - 206 m
   * - Station areas with a loop away from the busbar
     - 49 %
     - 2 %
     - 60 %
   * - Stations in multi-station islands
     - 14 %
     - 1 %
     - 72 %
   * - Open points per station / per Abgang
     - 7.8 / 1.4
     - 5.5 / 1.1
     - 5.2 / 0.7
   * - Opened rings (open point between two feeder groups of one station) per station
     - 0.84
     - 0.84
     - 0.05
   * - Open point position between two stations, median
     - 0.37
     - 0.37
     - 0.37
   * - Open point position in an opened ring, median
     - 0.42
     - 0.47
     - 0.39
   * - KVS per station / per km of cable
     - 3.6 / 1.2
     - 3.0 / 1.4
     - 5.2 / 1.6
   * - KVS with two cables (pass-through)
     - 2 %
     - 4 %
     - 0 %
   * - KVS holding an open point
     - 58 %
     - 63 %
     - 17 %
   * - Cable per building, stations of density 30-50
     - 36 m
     - 36 m
     - 21 m
   * - Abgänge in radial feeders
     - 48 %
     - 96 %
     - 21 %
   * - Buildings in multi-station islands
     - 14 %
     - under 1 %
     - 75 %
   * - Abgänge in meshes between stations
     - 5 %
     - under 1 %
     - 49 %
   * - Multi-station islands of two stations
     - 80 %
     - 100 %
     - 65 %

Further observations from the same data:

- Single-building Abgänge supply large customers: a median annual consumption of
  8-14 MWh against 3-4 MWh for a typical connection.
- In DSO-B, 96 % of Abgänge are radial in operation. Its rings exist physically and are
  opened at a cabinet, near the middle of the ring.
- Most rings closed at the busbar have two Abgänge.
- A KVS is almost never a pass-through box: it sits where three to seven cables meet,
  typically at a street crossing. Closed branching KVS sit at about a third of a feeder's
  reach. In both operators about 60 % of KVS hold an open point, to a neighbouring station
  or opening a ring.
- Open points between two stations sit roughly midway, slightly towards one.
- Density drives load per Abgang (about 3 buildings in rural areas, 14 in dense ones) and
  cable per building far more than the number of Abgänge (5 rural, 7 dense).

By building density
-------------------

``tools/lv_structure.py`` prints a second table that breaks the measures down by density, in
four classes of other buildings within 100 m: under 15 (rural; times 31.8 gives buildings
per km²), 15-30 (village, suburb), 30-50 (suburb, small town) and 50 or more (dense). Only
stations with at least five buildings are classed. Per class it gives the means over the
class's stations of Abgänge, buildings per Abgang, cable per building, the share of Abgänge
that are not radial and KVS per station; the share of islands fed by several stations; and
the median loops per km of cable in single-station islands. A cable or KVS goes to its
station's subgrid; one without a subgrid is shared equally: a tie between two stations
between the subgrids of its two ends, a KVS on the boundary of two subgrids between the
islands it touches through its own node and its open switches, each to its nearest
station.

.. list-table:: Means per density class (rural / village / suburban / dense)
   :header-rows: 1

   * - Measure
     - DSO-A
     - DSO-B
     - DSO-C
   * - Abgänge per station
     - 4.0 / 5.5 / 6.0 / 6.5
     - 4.2 / 5.0 / 5.7 / 6.9
     - 6.2 / 7.2 / 8.1 / 8.0
   * - Buildings per Abgang
     - 6.8 / 13.4 / 22.4 / 16.7
     - 4.5 / 11.3 / 15.4 / 12.0
     - 2.5 / 7.5 / 13.2 / 15.2
   * - Cable per building (m)
     - 104 / 46 / 36 / 32
     - 125 / 54 / 36 / 32
     - 112 / 29 / 21 / 17
   * - KVS per station
     - 2.3 / 2.8 / 4.4 / 4.0
     - 1.4 / 3.1 / 4.3 / 4.5
     - 3.1 / 4.8 / 6.8 / 7.2
   * - Islands fed by several stations
     - 6 / 17 / 3 / 11 %
     - 0 / 0 / 1 / 0 %
     - 21 / 56 / 58 / 44 %

Density mainly drives buildings per Abgang and cable per building; the number of Abgänge
and of KVS grow less. Meshing rises with density in DSO-A and DSO-C. DSO-B is radial at
every density.

Bad Honnef's radial grid follows DSO-B in cable per building (102 / 43 / 32 / 25 m) and KVS
per station (1.1 / 3.5 / 3.2 / 4.8), and its Abgänge per station match from the village
class up. Its feeders do not follow density as DSO-B's do: about 9 to 12 buildings per
Abgang in every class (DSO-B 4.5 to 15.4). Rural feeders carry too many buildings and
suburban ones too few. In the meshed grid, multi-station islands rise with density
(0 / 39 / 75 / 80 %), more steeply than DSO-C's.

Calibration targets
===================

- Abgänge: about five to six per station. ``split_station_feeders`` splits feeders with more
  than ``lv_feeder_max_buildings`` connections at a fork in their first half, and gives
  buildings above ``lv_dedicated_feeder_min_kw`` within ``lv_dedicated_feeder_max_m`` of the
  busbar a cable of their own, up to ``lv_max_feeders_per_station``. Parallel cables leaving
  a station take a busbar bay of their own only while one is free.
- Rings: within one station's area only, so that no two stations are joined into one
  island. By default TopR follows DSO-B, which builds rings and operates them open at a
  cabinet near the middle (0.84 per station) and closes 3 % of its Abgänge at the busbar;
  DSO-A's 45 % closed is an upper bound. ``close_rings_and_place_open_points`` finds where
  two cables of one station meet, at a crossing or at a street loop cut during loop
  pruning. It closes rings of two or three cables there until ``lv_ring_share`` of the
  Abgänge are in rings. Only
  loops through the busbar of ``lv_ring_min_m`` to ``lv_ring_max_m`` are closed, closest to
  ``lv_ring_target_m`` first. Every other meeting stays an opened ring, with its open point
  where the cable distances from the station meet. Rings are built only along streets, so
  how many there are depends on the loops the street network offers. For a grid run with
  closed rings, raise ``lv_ring_share`` and ``lv_internal_loop_share``.
- Loops away from the busbar: one per station in ``lv_internal_loop_share`` of the stations
  (2 % by default), where the street network has one within a cable's area.
- Open points in branching distributors: every open point moves along its cable to the
  nearer street junction within ``lv_open_point_snap_max_m``, whose node becomes a
  distributor (``cable_dist_type = "open_point"``). A junction can hold several.
- Tie cables (``add_tie_cables``): a feeder group is joined to the nearest other cable
  along streets that carry none, at most ``lv_tie_cable_max_m`` (150 m), and the tie is left
  open, in a cabinet at the end where more cables meet. Each feeder group's nearest tie to
  a neighbouring station is laid, searched apart from its nearest within its own station's
  area, so that a nearer cable of its own station cannot hide it; within a station's area
  ``lv_tie_rings_per_station`` (0.2) per station, those
  joining the feeder groups farthest from the station first. With the opened rings found
  where two cables of a station meet, this gives DSO-B's 0.84 opened rings per station.
- Voltage drop: no building may lose more than ``lv_max_voltage_drop`` (5 %) between its
  station's busbar and its connection at peak load, measured on the finished grid with a
  linearised power flow (``subgrid_voltage_drops``). Where one would, a relief station is
  placed beside the street among those buildings and the grid is designed again, up to
  ``lv_voltage_relief_rounds`` times. Relief stations are not merged away for being small:
  a remote hamlet or an industrial estate at the end of a long cable gets a station of its
  own, as a DSO would build one.
- Service lines: sized for the building's own coincident peak, NAYY 4x50 for a house up to
  NAYY 4x150, laid in parallel above that (``lv_service_std_types``).

Meshed operation
================

``create_grid(..., lv_operation="meshed")`` builds a grid operated like DSO-C's; the default,
``"radial"``, follows DSO-B. In meshed operation ``lv_meshed_settings`` replaces the settings
of the same name, and four steps are added:

- Tie cables (``add_tie_cables``). Most of TopR's feeders otherwise meet no other cable: their
  ends lie at the end of a street. Each feeder group still on its own is joined to the
  nearest other cable along streets that carry none, at most ``lv_tie_cable_max_m`` (150 m),
  from any point of the group. A tie within a station's area is closed; one to another
  station gets an open point and is laid only if the two stations are meshed.
- Meshes between stations (``mesh_neighbouring_stations``). Neighbouring stations are joined
  into islands by closing the open points between them, until ``lv_mesh_station_share``
  (72 %) of the stations share an island, in islands whose sizes follow
  ``lv_mesh_island_sizes`` (65 % of two stations, then three to five). Each station carries
  its island in ``lv_island``, and the MV rings keep an island's stations on one side of one
  ring's open point, so that no current circulates through MV. An island has at most
  ``mv_ring_max_stations`` stations. One that the MV rings still cannot take whole, above a
  ring's load limit or with no HV/MV substation reaching all its stations, is split up
  again with a warning (``separate_lv_islands``): its ties open and its stations run
  radially. A share of 0 meshes no stations.
- In-line switches (``mark_inline_switches``). The open points left between subgrids are
  switches in the cable (``node_type = "cable_switch"``), not cabinets, as DSO-C's are.
- Branching cabinets (``add_branching_distributors``). Street junctions where three or more
  cables meet get a closed cabinet, up to ``lv_kvs_per_km`` (1.6) per km of cable.

Rings closed at the busbar and loops within a station's area follow ``lv_ring_share``
(0.31) and ``lv_internal_loop_share`` (0.6), with up to ``lv_internal_loops_per_station``
(5) loops in an area and the ring length window widened to 50-1500 m.

On Bad Honnef (TopR / DSO-C): stations in multi-station islands 72 / 72 %, buildings in them
78 / 75 %, Abgänge in meshes between stations 46 / 49 %, radial 18 / 21 %, in rings closed at
the busbar 35 / 31 %; islands of two stations 65 / 65 %; open points per Abgang 0.86 / 0.7;
KVS per km 1.6 / 1.6, none of them a pass-through box. Still apart: loops away from the
busbar in 34 % of single-station areas (60 %), open points at 0.49 of the way between two
stations rather than 0.37 (they stay where the cable distances meet), 3.7 KVS per station
rather than 5.2, and cable per building, which follows the street layout and is 32 m against
DSO-C's 21 m.
