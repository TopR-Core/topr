=========================
Reproducing the paper
=========================

The scripts in this folder reproduce the validation and sensitivity results of the paper that
describes TopR's method. They use the TopR code of this repository; install it first
(``pip install -e .`` from the repository root) and run every script from this folder.

What each script reproduces
===========================

.. list-table::
   :header-rows: 1

   * - Script
     - Reproduces
     - Run time
   * - ``run_city.py``
     - The validation runs of the five independent cities (Bad Honnef, Emsdetten, Freiberg,
       Erlangen, Bonn): an LV run, an MV run on its stations and the combined export per city,
       and their metrics in ``results/summary.csv``.
       ``python run_city.py badhonnef emsdetten freiberg erlangen bonn``
     - minutes (Bad Honnef) to hours (Bonn) per city
   * - ``plot_validation.py``
     - The validation figure (TopR as a percentage of the reference, eight cities) and the means,
       standard deviations and ranges quoted in the paper, from ``results/summary.csv``.
     - seconds
   * - ``sweep_sensitivity.py``
     - The 22 LV runs of the sensitivity analysis on Bad Honnef (r, hc_max and hc_min varied
       one at a time around the semi-urban preset), in ``results/sweep.csv``.
     - about 10 minutes per run
   * - ``plot_sensitivity.py``
     - The sensitivity figure and the changes against the baseline quoted in the paper.
     - seconds
   * - ``din_check.py``
     - The comparison of the load model with DIN 18015-1 (supplementary material, Step 3).
     - seconds

``results/`` holds the metrics of the runs behind the paper; a new run adds its own row, so the
plots use each city's latest run. Runs write their grids to ``output/`` and the plots to
``figures/``; both are left out of version control. All runs need network access the first time
(OpenStreetMap through Overpass, the Open Energy Platform, the 2022 census grid); OSM answers are
cached for 30 days in ``~/.topr_osm_cache``.

References of the independent cities
====================================

Each operator's network structure data, published under §23c EnWG ("Netzstrukturdaten"). The
capacity is the installed power of the MV/LV transformation level, the cable length the LV
cable circuit length without overhead lines.

.. list-table::
   :header-rows: 1

   * - City (operator)
     - Capacity (MVA)
     - LV cable (km)
     - Source
   * - Bad Honnef (Bad Honnef AG)
     - 43.41
     - 233.18
     - https://www.bhag.de/stromnetz/ (previous year's figures; year not stated)
   * - Emsdetten (Stadtwerke Emsdetten)
     - 74.14
     - 526.06, including house-connection cables
     - https://www.stadtwerke-emsdetten.de/wp-content/uploads/Netzstrukturdaten-Strom_2025.pdf
   * - Freiberg (Freiberger Stromversorgung)
     - 81
     - 316
     - https://www.stadtwerke-freiberg.de/fileadmin/sw_downloads/Netz/Strom/1_2025_Netzdaten_Strom.pdf
   * - Erlangen (ESTW)
     - 259
     - 1111.13
     - https://netze.estw.de/de/Stromnetz/Netzstrukturdaten/ (2025)
   * - Bonn (Bonn-Netz)
     - 631.29
     - 2711.77
     - https://www.bonn-netz.de/unser-netz/netzkennzahlen/strukturmerkmale-strom (31.12.2025)

Only Emsdetten states that its cable length includes the house-connection cables; for
Emsdetten, ``plot_validation.py`` adds TopR's house-connection cables to its main-feeder
length. The other publications do not say.

What cannot be reproduced here
==============================

- **The three calibration areas (DSO-A, DSO-B, DSO-C).** Their references are the grid data of
  three German distribution system operators, made available on condition of confidentiality.
  Their areas and references are therefore not included; ``plot_validation.py`` shows them with
  the ratios the paper publishes.
- **The calibration of the building filter** (minimum footprint of 70 m²): it compares TopR's
  connection counts with the operators' confidential connection registers.
- **The fault-restoration test on Bad Honnef** (share of house connections resupplied through
  an open switch after a cable fault) and **the minimum transformer rating test for urban areas**
  (every urban station with at least 630 kVA): no script for them is included in this version.

Bad Honnef's HV/MV substations
==============================

For the paper's run of Bad Honnef, the two HV/MV substations that supply the town were taken
from a hand-checked file prepared from internal data, which cannot be shared. Without it, TopR
selects the HV/MV substations from the Open Energy Platform's table, as it does for the other
cities and as the paper's Step 8 describes. This affects only the MV level, which the paper does
not report for Bad Honnef: the LV grid, the installed MV/LV capacity, the main-feeder cable
length and the sensitivity analysis are unchanged. In the MV level, four HV/MV substations are
used instead of two, and the MV cable length is 122.9 km instead of 99.6 km.

Data
====

``areas/bonn_polygon.geojson`` is the city boundary "Fläche Stadtgebiet Bonn" of the City of
Bonn (https://opendata.bonn.de), published under the Creative Commons CC Zero licence.
