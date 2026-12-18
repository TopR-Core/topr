.. _transformation:

#############################
Transformation
#############################

TopR provides functions to create substations for each transformation level

.. autofunction:: topr_core.components.substations.create_hv_mv_substations
.. autofunction:: topr_core.components.substations.create_mv_lv_substations

Customers whose own coincident peak exceeds ``mv_customer_min_kw`` (200 kW) are connected to
the MV grid through a customer station of their own instead of to the LV grid

.. autofunction:: topr_core.components.substations.create_mv_customer_stations

Furthermore, the diffrent transformators can be generated

.. autofunction:: topr_core.components.transformers.create_mv_lv_trafos

Station interiors
=================

The combined export (``topr_core.io.combine_outputs``) opens every station up into its
switchgear: busbars, bays and their switches with fuses, ratings and earthing switches, and
the HV/MV substations' transformers and double busbar. The grid and its pandapower model stay
as they are.

.. automodule:: topr_core.components.station_interiors
    :members: station_interiors, hvmv_units
