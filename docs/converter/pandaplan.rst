.. _pandaplan:

#############################
Pandaplan
#############################

The Pandaplan converter functions offer the opportunity to create Pandapower
network models from TopR-generated datasets. Furthermore,
There is also the option to adapt the data to fit into definable boundaries


pandapower is a open source network analysis tool for electrical networks.

.. autofunction:: topr_core.converter.create_pandapower
.. autofunction:: topr_core.converter.power_processing

If you already have a Pandapower network model, TopR can be used to integrate additional geographical data into the model. This could be helpful!
for example, when planning network expansion.

.. autofunction:: topr_core.converter.add_geodata
.. autofunction:: topr_core.converter.get_grid_area
.. autofunction:: topr_core.converter.reduce_network
.. autofunction:: topr_core.converter.request_geo_data

..Beschreibung der Tool, Bilder und Links noch mit rein machen
.. zu dem extend ein Bild mit rein machen (aus Folien)
