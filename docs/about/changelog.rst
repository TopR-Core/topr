.. _changelog:

==========
What's new
==========

TopR follows `semantic versioning <https://semver.org>`_. Changes that move the generated grid
are also recorded, with their measured effect, in :ref:`result_changes`.

1.0.0
=====

The first public release, and the version of the paper's results: ``paper/`` reproduces them.
TopR is derived from DAVE_core 1.3.3 and keeps only its medium- and low-voltage electricity part;
DAVE's own history is in the `DAVE_core repository <https://github.com/DaveFoss/DAVE_core>`_.

Compared with DAVE_core 1.3.3:

**LV grid**

* MV/LV substations as mapped in OpenStreetMap, with Mean Shift placing new ones where none
  are mapped.
* Outgoing cables per station: large feeders split, large customers on cables of their own.
* Rings within a station's area, open points in junction distributors, and open tie cables to
  neighbouring stations in radial operation.
* A meshed operating mode (``lv_operation="meshed"``), calibrated against a normally-meshed DSO.
* Service lines sized for their building; LV voltage drop kept within 5 %, with relief
  stations where needed.
* Busbars at every station and distributor, cables in a shared trench drawn side by side.

**MV grid**

* Feeders planned as open rings within a load and station limit, the backbone from the road
  network.
* Large customers connected to MV through customer stations of their own.
* A station whose road the MV road selection cuts off is joined over the shortest way of
  another type (steps, a cycleway).
* An MV-only run takes its MV/LV substations from the LV run (``mvlv_substation_file``) and
  stops with a message without it.

**Loads**

* Households per residential building from the 2022 census: each 100 m cell's private
  households, shared among its buildings by floor area. The census grid is downloaded on first
  use; ``households="osm"`` keeps the estimate from the buildings alone.
* Households counted in the coincidence factor; each load category diversified on its own.
* Non-residential peaks estimated from floor area and use.
* The parameters of the paper, each from the planning literature or the practice of the DSOs
  whose grid data informed it: a household peak of 14.5 kW (DIN 18015-1) diversified as in
  Kerber (2011), transformers and cables planned at 70 % of their rating, feeders split above
  30 connections, MV rings of at most 20 stations.

**Export**

* A complete, loadable combined LV + MV export (``topr_core.io.combine_outputs``), with
  switches and transformers.
* Station interiors in the combined export: ``busbars.geojson``, and every station's bays in
  ``switches.geojson`` with switch type, rating and state. Cable and transformer bays, HV HRC
  and NH fuses, earthing switches, LV busbar sections and a coupler at two-unit stations, and
  the HV/MV substations' transformers, double busbar and coupler bay. ``transformers.geojson``
  has one row per unit, with the switch next to each winding.
* The station interiors are drawn in the stations' places as single-line diagrams: busbars as
  lines, bays ``station_schematic_pitch_m`` apart, with true north up.
* A station's cable to each of its taps has the type of the street cable it leads into.

**Tools, scripts and robustness**

* Structure metrics against DSO references (``tools/lv_structure.py``), grid comparison
  (``tools/grid_metrics.py``) and a standalone map viewer (``tools/grid_viewer.py``).
* ``paper/``: the scripts that reproduce the paper's validation and sensitivity results;
  ``examples/``: one ready-to-run script per area type.
* Distances, nearest neighbours and Voronoi cells computed in metres.
* The datapool bundled as Parquet, so a run does not depend on a third-party download; network
  failures fail cleanly, and the LV topology test runs offline.
* ``create_grid`` stops with a message when given nothing to build or an unknown voltage level.

**Removed**

* Gas networks, the gas converter and the extra-high/high-voltage levels, with their data and
  the ``pandapipes`` dependency.
* The Open Energy Platform's synthetic MV/LV substations (eGo project) as a substation source.
