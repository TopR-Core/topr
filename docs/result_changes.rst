.. _result_changes:

=======================
Changes to model output
=======================

This page records every code change since version 1.0.0 that moves the generated grid, so that
numbers produced before and after a change can be told apart. Each entry states what changed,
which direction the effect was expected to go, and what was measured on the reference case.

How changes are measured
========================

**Reference case.** Bad Honnef (postal code 53604, semi-urban), run with
``python paper/run_city.py badhonnef``: an LV run, an MV run on the LV run's substations and the
combined export, with TopR's default settings.

**Metrics.** ``python tools/grid_metrics.py compare <baseline_dir> <candidate_dir>`` compares the
node, line, substation and transformer counts and the line lengths of two output folders.

**Holding OSM fixed.** OpenStreetMap answers are cached in ``~/.topr_osm_cache`` for 30 days.
Baseline and candidate runs must share that cache, otherwise edits to OpenStreetMap show up as
model changes.

**Run-to-run differences.** Two runs of the same code give the same grid. Only the names of some
LV nodes and the direction of some MV lines can differ, so compare runs by their content, not by
names or line direction.

Baseline (version 1.0.0)
========================

Bad Honnef on the code of version 1.0.0, the code of the paper's results.

.. list-table::
   :header-rows: 1

   * - Metric
     - Value
   * - MV/LV substations (new / from OpenStreetMap)
     - 104 (99 / 5)
   * - MV/LV transformers 630 / 400 / 250 kVA, installed capacity
     - 24 / 41 / 39, 41.9 MVA
   * - LV building connections
     - 7,595
   * - LV main-feeder cable, service cable (each parallel cable counted)
     - 205.29 km, 74.19 km
   * - MV customer stations
     - 6
   * - HV/MV substations, MV rings
     - 4, 9
   * - MV cable
     - 122.86 km

Changes
=======

None yet.
