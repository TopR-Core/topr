.. _medium_voltage:

#############################
Medium Voltage
#############################

The ``create_mv_topology`` function allows users to generate a medium voltage level topology.

.. autofunction:: topr_core.topology.create_mv_topology

By default (``mv_feeder_structure = "open_rings"``) the MV feeders are open rings planned for
their load: every MV/LV and customer station is supplied from its network-nearest HV/MV
substation, whose stations are grouped into rings within ``mv_ring_max_load_fraction`` of the
cable rating and ``mv_ring_max_stations``. Each ring is operated open at the station where
its two halves carry the most equal load, so that either end can supply the whole ring.

.. autofunction:: topr_core.topology.mv_rings.build_mv_rings
