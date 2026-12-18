##########################
About TopR
##########################

.. |br| raw:: html

    <br />

|br|
|br|
|br|

TopR generates realistic, switchable medium- and low-voltage (MV and LV) distribution grids for
any German region from open data: OpenStreetMap, the Open Energy Platform and the 2022 census.

TopR is derived from `DAVE_core <https://github.com/DaveFoss/DAVE_core>`_, the open source data
fusion tool for automated energy network generation developed at Fraunhofer IEE, and remains under
the same BSD 3-Clause licence. The gas and extra-high/high-voltage levels DAVE covers are outside
TopR's scope and have been removed.

.. start-badges

.. Badges reporting build status, coverage, PyPI release and download counts
   were removed. They pointed at DaveFoss/DAVE_core and so displayed the
   upstream project's figures as though they were TopR's. TopR has no published
   PyPI package and no hosted documentation yet, so there is nothing to point
   them at. Restore them once those exist.

.. list-table::
    :stub-columns: 1

    * - package
      - |licence|
    * - code style
      - |ruff|

.. |licence| image:: https://img.shields.io/badge/License-BSD%203--Clause-blue.svg
   :alt: BSD 3-Clause

.. |ruff| image:: https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json
    :target: https://github.com/astral-sh/ruff
    :alt: Ruff

.. end-badges

Upstream project
================

DAVE's code and history are in the `DAVE_core repository <https://github.com/DaveFoss/DAVE_core>`_.
DAVE is described in T. Banze and T. M. Kneiske, "Open data for energy networks: introducing
DAVE—a data fusion tool for automated network generation", Scientific Reports 14, 1938 (2024),
`doi:10.1038/s41598-024-52199-w <https://doi.org/10.1038/s41598-024-52199-w>`_.

.. toctree::
    :maxdepth: 1

    about/authors
    about/changelog
    about/license
    about/contributing
