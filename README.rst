####
TopR
####

TopR generates realistic, switchable medium- and low-voltage (MV and LV) distribution grids for
any German region from open data: OpenStreetMap, the Open Energy Platform and the 2022 census. The
grids are geo-referenced and can be exported as GeoJSON or as a pandapower network.

Simulations such as fault restoration and automated target grid planning need realistic grids,
but real network data is confidential and benchmark grids are not region-specific. Tools that
generate region-specific grids from open data exist, yet each makes its modelling choices in its
own way, rarely checks them against real networks, and none reproduces the switchable connections
between feeders that real LV grids rely on. TopR is the open-source implementation of the method
described in the paper below, which addresses these gaps:

- **Eight steps that anyone can follow.** The method reconstructs a grid in eight steps, from
  selecting the buildings to connect to joining the MV and LV levels. For each step, the paper
  reviews existing practice, shows where it falls short of real grids and makes a recommendation.
- **Grounded in real grids.** Many of the recommendations rest on the grid data of three German
  distribution system operators (DSOs) rather than on rules of thumb alone, which makes the
  generated grids more realistic in, for example, the number of house connections per substation
  and the geometric plausibility of the cables.
- **The switching structure of real LV grids.** Most generators build each substation's LV grid
  as an isolated, purely radial subgrid. TopR adds the cable distributors and normally open
  switches that connect neighbouring feeders, and sometimes neighbouring substations, in real
  German LV grids. Its grids can therefore be reconfigured: load shifted from an overloaded feeder
  to its neighbour, supply restored behind a cable fault from the other side, or the switching
  state changed instead of reinforcing the grid.
- **MV and LV in one network.** The LV grids are joined to open MV rings fed from the HV/MV
  substations.
- **Validated against real grids.** TopR was validated against eight German cities, with all
  values fixed before the five cities not used for calibration were run. In these five cities,
  the installed MV/LV capacity averages 89 % of the operators' published figures and the LV
  main-feeder cable length 84 %.

.. image:: docs/images/badhonnef_grid.png
   :alt: TopR's grid of Bad Honnef: MV rings from the HV/MV substations over the LV cables, with
         the MV/LV substations and the open switches of the LV grid

*TopR's grid of Bad Honnef: MV rings, one colour per ring, over the LV cables, with the MV/LV
substations and the LV grid's open switches.*

Installation
============

TopR needs Python 3.11 or later. It is not on PyPI yet; install it from this repository::

    pip install git+https://github.com/TopR-Core/topr.git

or, to work on the code::

    git clone https://github.com/TopR-Core/topr.git
    cd topr
    pip install -e ".[dev]"

Quickstart
==========

Build the LV and MV grid of Bad Honnef (postal code 53604) and export it as GeoJSON::

    from topr_core.create import create_grid

    grid_data = create_grid(
        postalcode=["53604"],
        power_levels=["lv", "mv"],
        area_type="semi-urban",      # "rural", "semi-urban" or "urban" (paper, Table III)
        output_format="geojson",
        output_folder="topr_output",
    )

The first run downloads the area's data and takes some minutes; OpenStreetMap answers are cached
for 30 days. ``convert_power=["pandapower"]`` also returns the grid as a pandapower network.

``python tools/grid_viewer.py topr_output/<run>`` draws a run as a standalone HTML map.

What a run produces
-------------------

GeoJSON layers per level: buildings and their connections, LV and MV cables (with type, length and
number of parallel cables), MV/LV substations and their transformers, HV/MV substations, cable
distributors, busbars and switches (with their normal state, open or closed). The combined export
(``topr_core.io.combine_outputs``) joins the LV and MV levels into one connected network.

The method in eight steps
=========================

.. list-table::
   :header-rows: 1

   * - Step (paper, Section III)
     - Where in the code
   * - 1. Select the buildings to connect
     - ``topology/low_voltage.py``
   * - 2. Build the graph along streets and footways
     - ``topology/low_voltage.py``
   * - 3. Estimate loads (census households, DIN 18015-1, Kerber's coincidence)
     - ``analysis/aggregation.py``
   * - 4. Place substations and assign buildings
     - ``topology/greenfield_substations.py``, ``topology/lv_subgrid_clustering.py``,
       ``topology/lv_voltage.py``
   * - 5. Define feeders
     - ``topology/lv_subgrid_clustering.py``
   * - 6. Switching structure (radial or meshed profile)
     - ``topology/lv_subgrid_clustering.py``, ``topology/lv_meshing.py``
   * - 7. Size cables and transformers
     - ``topology/lv_voltage.py``, ``components/transformers.py``
   * - 8. MV and LV in one network (open rings)
     - ``topology/medium_voltage.py``, ``topology/mv_rings.py``, ``topology/mv_backbone.py``

All parameters, with their sources, are in ``src/topr_core/settings.py``.

Examples and the paper's scripts
================================

The repository has two folders of scripts that run TopR. They have different purposes.

``examples/``: using TopR on your own area
------------------------------------------

Three ready-to-run scripts, one per area type: Bad Honnef (semi-urban), Offenbach am Main (urban)
and Hellenthal (rural). Each builds the LV grid with its loads, then the MV grid on the LV grid's
substations, and joins both into one network, with TopR's default settings. Copy one, change the
area and the area type, and you have a grid of your own region. The outputs go to
``~/Desktop/topr_output`` unless you change ``output_folder``.

``paper/``: reproducing the paper
---------------------------------

The scripts behind the paper's results, for anyone who wants to check them: the validation runs of
the five independent cities with the figure comparing TopR to the operators' published figures,
the sensitivity analysis on Bad Honnef with its figure, and the check of the load model against
DIN 18015-1. They run fixed areas with the paper's settings and write the metrics the paper
quotes. ``paper/README.rst`` explains each script, lists the sources of the reference values, and
says what cannot be reproduced: the three calibration areas and the calibration of the building
filter, whose data is confidential, and two analyses for which no script is included.

How to cite
===========

If you use TopR, please cite the paper:

    Y. Komenan, J. Steggemann, T. Kneiske, "A Method for Generating Reconfigurable Synthetic
    Distribution Grids, Validated on Real Grid Data", submitted for publication, 2026.

and the software version you used (``CITATION.cff``; DOI on Zenodo).

Data and licences
=================

TopR is published under the BSD 3-Clause licence (``LICENSE``). The data it downloads or ships
keeps its own licence: OpenStreetMap data (ODbL), the 2022 census grid (dl-de/by-2-0), and the
postal-code areas (ODbL) and federal states (dl-de/by-2-0) shipped with TopR; ``NOTICE`` gives the
attribution these require.

The structural statistics of real LV grids in ``tools/lv_structure_reference.json`` come from three
German distribution system operators. They hold ratios and distributions only, nothing that
identifies an operator or sizes its grid.

Attribution and funding
=======================

TopR is derived from `DAVE_core <https://github.com/DaveFoss/DAVE_core>`_, the open-source data
fusion tool for automated energy network generation developed at Fraunhofer IEE, and keeps its
BSD 3-Clause licence; ``AUTHORS.rst`` lists the upstream contributors. TopR keeps only DAVE's MV
and LV electricity part.

This work has received funding from the European Union's Horizon Europe research and innovation
programme under the Marie Skłodowska-Curie Grant Agreement No. 101120278 (DENSE).
