# Copyright (c) 2022-2024 by Fraunhofer Institute for Energy Economics and Energy System Technology (IEE)
# Kassel and individual contributors (see AUTHORS file for details).
# All rights reserved.
# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.


from copy import deepcopy

from geopandas import GeoDataFrame
from pandapower.auxiliary import ADict
from pandas import DataFrame

from topr_core import __version__


class davestructure(ADict):
    """
    This class is for the davestracture as attributed dictionary and to makes it possible to \
    showing a overview of the DAVE dataset in the python console
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if isinstance(args[0], self.__class__):
            net = args[0]
            self.clear()
            self.update(**deepcopy(net))

    def __repr__(self):  # pragma: no cover
        titel = "This DAVE dataset includes the following parameter tables:"
        for key in list(self.keys()):
            if isinstance(self[key], DataFrame) and not self[key].empty:
                length = len(self[key])
                titel += f"\n   - {key} ({length} {'elements' if length > 1 else 'element'})"
            if isinstance(self[key], davestructure):
                titel += f"\n   - {key}:"
                for key2 in list(self[key].keys()):
                    if isinstance(self[key][key2], DataFrame) and not self[key][key2].empty:
                        length = len(self[key][key2])
                        titel += (
                            f"\n\t   - {key2} ({length} {'elements' if length > 1 else 'element'})"
                        )
                    if isinstance(self[key][key2], davestructure):
                        titel += f"\n\t   - {key2}:"
                        for key3 in list(self[key][key2].keys()):
                            if (
                                isinstance(self[key][key2][key3], DataFrame)
                                and not self[key][key2][key3].empty
                            ):
                                length = len(self[key][key2][key3])
                                titel += f"\n\t\t   - {key3} ({length} {'elements' if length > 1 else 'element'})"
        return titel


def create_empty_dataset():
    """
    This function initializes the dave datastructure and create all possible data categories

    OUTPUT:
        **grid_data** (attrdict) - dave attrdict with empty tables

    EXAMPLE:
        grid_data = create_empty_dataset()

    """
    # define dave structure
    grid_data = davestructure(
        {
            # target data
            "area": GeoDataFrame([]),
            "target_input": DataFrame(),
            "buildings": davestructure(
                {
                    "commercial": GeoDataFrame([]),
                    "residential": GeoDataFrame([]),
                    "other": GeoDataFrame([]),
                }
            ),
            "roads": davestructure(
                {
                    "roads": GeoDataFrame([]),
                    "road_junctions": GeoDataFrame([]),
                }
            ),
            "landuse": GeoDataFrame([]),
            "railways": GeoDataFrame([]),
            "waterways": GeoDataFrame([]),
            # power grid data
            "mv_data": davestructure(
                {
                    "mv_nodes": GeoDataFrame([]),
                    "mv_lines": GeoDataFrame([]),
                    # the open point of every MV ring, see build_mv_rings
                    "mv_switches": GeoDataFrame([]),
                }
            ),
            "lv_data": davestructure(
                {
                    "lv_nodes": GeoDataFrame([]),
                    "lv_lines": GeoDataFrame([]),
                    "lv_switches": GeoDataFrame([]),
                    "lv_busbars": GeoDataFrame([]),
                }
            ),
            "components_power": davestructure(
                {
                    "loads": GeoDataFrame([]),
                    "transformers": davestructure(
                        {
                            "mv_lv": GeoDataFrame([]),
                        }
                    ),
                    "substations": davestructure(
                        {
                            # HV/MV = the upstream boundary points of the MV grid
                            # (Umspannwerk, becomes a pandapower ext_grid). Kept because
                            # the MV pipeline places these as its Dijkstra roots.
                            "hv_mv": GeoDataFrame([]),
                            "mv_lv": GeoDataFrame([]),
                            # customer stations: a large customer's own connection to the MV
                            # grid, see create_mv_customer_stations
                            "mv_customer": GeoDataFrame([]),
                        }
                    ),
                }
            ),
            # building height data
            "building_height": GeoDataFrame([]),
            # eubucco building characteristic
            "eubucco": davestructure(
                {
                    "building_height": GeoDataFrame([]),
                    "building_age": GeoDataFrame([]),
                    "building_type": GeoDataFrame([]),
                }
            ),
            # census data
            "census_data": davestructure(
                {
                    "population": GeoDataFrame([]),
                }
            ),
            # analysis results
            "analysis": davestructure(
                {
                    "lv_feeder_summary": GeoDataFrame([]),
                }
            ),
            # auxillary
            "dave_version": __version__,
            "meta_data": {},
        }
    )
    return grid_data
