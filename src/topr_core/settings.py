# Copyright (c) 2022-2024 by Fraunhofer Institute for Energy Economics and Energy System Technology (IEE)
# Kassel and individual contributors (see AUTHORS file for details).
# All rights reserved.
# Copyright (c) 2024-2025 DAVE_core contributors
# Use of this source code is governed by a BSD-style license that can be found in the LICENSE file.


from os import cpu_count
from os import path
from pathlib import Path


def set_dave_settings():
    """
    This function returns a dictonary with the DaVe settings for used data and assumptions
    """
    settings = {
        # main definitions
        "dave_dir": Path(path.realpath(__file__)).parent,
        "dave_output_dir": Path.home().joinpath("Desktop", "topr_output"),
        "oep_cache_dir": Path.home() / ".dave_oep_cache",
        "cpu_number": cpu_count(),
        # structural definitions:
        "bar_format": "{desc:<10}|{bar:30}| {percentage:5.0f}% completed",  # format progress bar
        "sub_bar_format": "{desc:<10} |{bar:30}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
        # geographical defintions:
        "crs_main": "EPSG:4326",  # crs which is based on the unit degree
        "crs_meter": "EPSG:3035",  # crs which is based on the unit meter
        # --- data request
        # fraunhofer ownCloud datapool
        "fhg_oc_url": "https://owncloud.fraunhofer.de/index.php/s/Y5J1lBxeau3N48p",
        # OEP tables (oep_name:(schema, geometry_parameter, latest_version))
        "oep_url": "https://openenergyplatform.org",
        "oep_tables": {
            "ego_pf_hv_bus": ("grid", "geom", "version=v0.4.6"),
            "ego_pf_hv_line": ("grid", "geom", "version=v0.4.6"),
            "ego_dp_ehv_substation": ("grid", "polygon", "version=v0.4.5"),
            "ego_pf_hv_transformer": ("grid", "geom", "version=v0.4.6"),
            "ego_dp_hvmv_substation": ("grid", "polygon", "version=v0.4.5"),
            "ego_dp_mvlv_substation": ("grid", "geom", "version=v0.4.5"),
            "ego_renewable_powerplant": ("supply", None, None),
            "ego_conventional_powerplant": ("supply", None, None),
        },
        # public Overpass instances, tried in turn when one is overloaded. Cache entries are
        # keyed on the query alone, so changing this list keeps the cache valid
        "osm_overpass_urls": [
            "https://overpass-api.de/api/interpreter",
            "https://overpass.kumi.systems/api/interpreter",
            "https://overpass.private.coffee/api/interpreter",
        ],
        # wait between Overpass attempts: osm_retry_base_delay, doubled after each round over
        # the endpoints, capped at osm_time_delay (seconds)
        "osm_retry_base_delay": 5,
        "osm_time_delay": 60,
        # attempts per Overpass query before giving up on 5xx, 429 and network errors. With
        # the backoff above the waits add up to about 20 min; if every attempt also runs into
        # the 180 s request timeout it is about 1.5 hours longer
        "osm_max_retries": 30,
        # local cache for raw Overpass responses, so re-running the same area does not
        # query OSM again. Entries older than the max age are re-downloaded (None = never)
        "osm_cache_dir": Path.home() / ".topr_osm_cache",
        # local copy of the census grid data (see households)
        "zensus_cache_dir": Path.home() / ".topr_zensus_cache",
        "osm_cache_max_age_days": 30,
        # osm considered area (data for this area will be downloaded and impplemented in database)
        "osm_area": "germany",
        # osm buffer for geodata to add to area to get some informations around the area (not for buildings)
        "osm_area_buffer": 0.01,
        # osm tags: (type: (osm key, osm tags, osm type, parameter))
        "osm_tags": {
            "road": (
                "highway",
                True,
                ["way"],
                ["geometry", "name", "highway", "surface", "sidewalk", "id"],
                "id",
            ),
            "landuse": (
                "landuse",
                True,
                ["way", "relation"],
                ["landuse", "geometry", "name", "id", "surface"],
            ),
            "leisure": (
                "leisure",
                ["golf_course", "garden", "park"],
                ["way", "relation"],
                [
                    "leisure",
                    "landuse",
                    "natural",
                    "name",
                    "geometry",
                    "id",
                    "surface",
                ],
            ),
            "natural": (
                "natural",
                ["scrub", "grassland", "water", "wood"],
                ["way", "relation"],
                [
                    "natural",
                    "landuse",
                    "leisure",
                    "name",
                    "geometry",
                    "id",
                    "surface",
                ],
            ),
            "building": (
                "building",
                True,
                ["way"],
                [
                    "addr:housenumber",
                    "addr:street",
                    "addr:suburb",
                    "amenity",
                    "building",
                    "building:levels",
                    "geometry",
                    "name",
                    "id",
                ],
            ),
            "railway": (
                "railway",
                [
                    "construction",
                    "disused",
                    "light_rail",
                    "monorail",
                    "narrow_gauge",
                    "rail",
                    "subway",
                    "tram",
                ],
                ["way"],
                [
                    "name",
                    "railway",
                    "geometry",
                    "tram",
                    "train",
                    "usage",
                    "voltage",
                    "id",
                ],
            ),
            "waterway": (
                "waterway",
                [
                    "river",
                    "stream",
                    "canal",
                    "tidal_channel ",
                    "pressurised",
                    "drain",
                ],
                ["way"],
                ["name", "waterway", "geometry", "depth", "width", "id"],
            ),
        },
        # osm categories
        "buildings_residential": [
            "apartments",
            "detached",
            "dormitory",
            "dwelling_house",
            "farm",
            "house",
            "residential",
            "semidetached_house",
            "terrace",
            "yes",
        ],
        "buildings_commercial": [
            "civic",
            "college",
            "commercial",
            "fire_station",
            "government",
            "hall",
            "hospital",
            "hotel",
            "industrial",
            "kindergarten",
            "kiosk",
            "manufacture",
            "office",
            "public",
            "retail",
            "school",
            "sports_hall",
            "supermarket",
            "train_station",
            "transportation",
            "university",
            "warehouse",
        ],
        # the non-residential buildings of public use, coincidence category "public"; the rest
        # of buildings_commercial is "commercial"
        "buildings_public": [
            "civic",
            "college",
            "fire_station",
            "government",
            "hall",
            "hospital",
            "kindergarten",
            "public",
            "school",
            "sports_hall",
            "train_station",
            "transportation",
            "university",
        ],
        # roads relevant for power grids
        # "footway" is included because LV cable is laid in the Gehweg and LV is the level
        # that has to reach every building. "track" and "path" stay out: in this terrain they
        # are forest and field routes, not cable corridors.
        "roads_lv": [
            "primary",
            "secondary",
            "tertiary",
            "residential",
            "living_street",
            "unclassified",
            "service",
            "footway",
        ],
        "roads_mv": [
            "primary",
            "secondary",
            "tertiary",
            "unclassified",
            "residential",
            "living_street",
            "footway",
            "track",
            "path",
            "service",
        ],
        # --- assumptions at power grid generating:
        # mv level
        "mv_voltage": 20,
        # hours per year
        "h_per_a": 8760,
        # power factors for loads
        # the power factor commonly used by the German DSOs that provided the validation data
        # (Kerber 2011 assumes 0.9, more conservative)
        "cos_phi_residential": 0.95,  # induktiv
        "cos_phi_industrial": 0.75,  # induktiv
        "cos_phi_commercial": 0.75,  # induktiv
        # avarage load values for ehv, hv, and mv loads
        "residential_load": 2,  # in MW/km²
        "industrial_load": 10,  # in MW/km²
        "commercial_load": 3,  # in MW/km²
        # --- assumptions at pandapower convert:
        # lines standard types
        # MV cable of the rings and the export: the 20 kV cable the DSOs whose grid data informed
        # TopR use. 421 A in pandapower, so at mv_ring_max_load_fraction 0.6 a ring carries at
        # most about 8.7 MVA
        "mv_line_std_type": "NA2XS2Y 1x240 RM/25 12/20 kV",
        "lv_line_std_type": "NAYY 4x150 SE",  # main feeder (road junctions)
        "lv_service_std_type": "NAYY 4x50 SE",  # service connection (building → road)
        # service lines are sized for their building's own coincident peak: the smallest of
        # these whose rating times lv_line_threshold_fraction carries it, above the largest
        # that type in parallel (size_service_lines)
        "lv_service_std_types": ["NAYY 4x50 SE", "NAYY 4x120 SE", "NAYY 4x150 SE"],
        # share of the nominal voltage the LV grid may lose between the station busbar and a
        # building at peak load; a subgrid where a building would lose more gets a relief
        # station (create_lv_topology). The rest of the voltage band is left to the MV grid
        # and the transformer
        "lv_max_voltage_drop": 0.05,
        # how often the LV grid is designed again with relief stations at most
        "lv_voltage_relief_rounds": 3,
        # trafo standard types
        "mvlv_trafo_std_type": "0.4 MVA 20/0.4 kV",  # 400 kVA default (production code rule)
        # --- assumptions at model utils:
        "min_number_nodes": 4,
        # --- lv subgrid validation thresholds:
        # area_type lookup table — source: Table II in Step 4 of the paper (tab:hyperparams),
        # set from 18 reference LV grids of Kerber (2011), SimBench and pylovo (supplement,
        # Table S1)
        "area_type": "semi-urban",  # default; options: 'rural', 'semi-urban', 'urban'
        "area_type_params": {
            "rural": {"min": 8, "max": 120, "radius_m": 700},
            "semi-urban": {"min": 30, "max": 150, "radius_m": 450},
            "urban": {"min": 50, "max": 175, "radius_m": 360},
        },
        # MV/LV transformer ratings (kVA) for a single unit, ascending. These three are
        # the only 20/0.4 kV ratings pandapower ships as standard types, so every
        # transformer TopR selects maps onto real manufacturer data and the pandapower
        # export cannot fail on an unknown std_type.
        "mvlv_trafo_ratings_kva": [250, 400, 630],
        # Transformers permitted in one substation. Capacity above a single 630 kVA unit
        # is reached by installing identical units in parallel, which is what DSOs
        # actually build: in DSO-C, every station rated "1260 kVA" is 2 x 630.
        # Measured from two DSO reference exports — DSO-A has no station above
        # 630 kVA, so semi-urban needs only one unit, while 19 % of DSO-C's stations
        # are above it. Urban is held at 2 rather than the 4 DSO-C occasionally uses: 4 units
        # would raise the ceiling to 1764 kVA, at which point almost no subgrid is ever
        # split and oversized urban subgrids survive unchanged.
        "mvlv_trafo_max_units": {
            "rural": 1,  # ceiling 0.70 x 1 x 630 = 441 kVA
            "semi-urban": 1,  # ceiling 0.70 x 1 x 630 = 441 kVA
            "urban": 2,  # ceiling 0.70 x 2 x 630 = 882 kVA
        },
        # Units a station may actually receive. Placement plans with mvlv_trafo_max_units
        # above; a station whose final subgrid exceeds that keeps its planned units while
        # they are not overloaded and only then gets another (see _pick_mvlv_trafo). DSOs
        # build such two-unit stations occasionally in semi-urban towns too: a handful
        # per town of 10 000-30 000 inhabitants, not tens.
        # a station's planned units carry at most this share of their rating at peak; above
        # it the station gets a further unit, where mvlv_trafo_max_units_installed allows
        "mvlv_trafo_max_loading": 0.95,
        "mvlv_trafo_max_units_installed": {
            "rural": 1,
            "semi-urban": 2,
            "urban": 2,
        },
        # Belastungsgrad m — the share of rated power a distribution transformer is
        # planned to carry: the upper end of the DSOs' 60-70 % planning practice, used for
        # transformers and cables alike (lv_line_threshold_fraction)
        "lv_subgrid_max_utilisation": 0.70,
        # scalar fallbacks (used when area_type is not passed); set to semi-urban values
        "min_lv_subgrid_buildings": 30,
        "max_lv_subgrid_buildings": 150,
        "lv_subgrid_radius_m": 450,
        # minimum building footprint area (m²) for explicitly-tagged buildings
        # (house, detached, apartments, etc.) — sanity-check to remove tiny fragments.
        "min_building_area_m2": 30,
        # stricter threshold for buildings tagged only building=yes, which is a catch-all
        # that includes outbuildings, sheds and other non-residential structures.
        "min_building_area_yes_m2": 70,
        # maximum service line length (km) — buildings requiring a longer connection are dropped
        "max_lv_service_line_km": 0.030,
        # where a building's service line starts. "edge" measures from the nearest point on the
        # building outline, which is where the house connection physically sits; "centroid" is
        # the legacy behaviour, kept so earlier calibration runs stay reproducible. Measuring
        # from the centroid overstates the connection length by roughly half the building
        # depth, which drops large footprints at the max_lv_service_line_km filter.
        "lv_service_line_from": "edge",
        # how far inside the outline the connection node is placed (m). Keeps the node strictly
        # within its own footprint, so the building/node joins in analysis/aggregation.py and
        # components/loads.py cannot match a neighbouring building across a shared wall.
        "lv_service_point_inset_m": 0.5,
        # --- LV cable distributors and normally-open switches: a cabinet's outlets and the open
        # points are NH fuse switch strips (NH-Sicherungslastschaltleisten), as cable
        # distribution cabinets hold them; an open point is a strip with its fuses out. The
        # combined export gives each its NH fuse by its cable (components/station_interiors.py);
        # pandapower, which has no code for it, gets its switch part, LBS. "LBS" here makes them
        # load-break switches without fuses
        "lv_switch_type": "fused_switch",
        # --- MV feeders (build_mv_rings): "open_rings" groups each HV/MV substation's stations
        # into rings operated open at a station, "shortest_path_tree" keeps the earlier
        # radial forest of shortest road paths, which is not planned for any load
        "mv_feeder_structure": "open_rings",
        # for debugging the MV level: write the MV cables after each step of create_mv_topology
        # to <output folder>/grid_snapshot/ (mv_lines_01_backbone ... mv_lines_06_after_orientation)
        "mv_line_snapshots": False,
        # a ring's load may reach this share of its cable's rating (mv_line_std_type), so
        # that one end can supply the whole ring when the other fails (n-1)
        "mv_ring_max_load_fraction": 0.6,
        # and it supplies at most this many stations: "The maximum number of substations per
        # ring is 20" (Heuck et al., Elektrische Energieversorgung, 2010, as used in DINGO,
        # Amme et al. 2018)
        "mv_ring_max_stations": 20,
        # load of a station without a load estimate (no sim_kw), e.g. from an
        # mvlv_substation_file made outside TopR
        "mv_station_default_kw": 250,
        "mv_switch_type": "LBS",  # the open point of a ring, a load-break switch in a station
        # --- station interiors (io/station_interiors.py, the combined export): bays,
        # busbar sections, fuses and earthing switches of every station, as DSOs build them.
        # The HV HRC fuse of an MV/LV transformer bay by transformer rating (kVA): the
        # smallest of the range SIBA recommends at 20-24 kV for protection to DIN VDE 0670-402
        # (HHD fuses, type A), about 2.2 times the transformer's rated current
        "mvlv_trafo_hv_fuse_a": {250: 16, 400: 25, 630: 40},
        # the LV fuse of an outgoing feeder (NH, gG): the largest at or below the cable's rated
        # current, I_n <= I_z (DIN VDE 0100-430)
        "lv_feeder_fuse_ratings_a": [63, 80, 100, 125, 160, 200, 250, 315, 355, 400, 500, 630],
        # an LV switch-disconnector (transformer incomer, busbar coupler): the smallest at or
        # above the transformer's rated current
        "lv_switch_ratings_a": [250, 400, 630, 800, 1000, 1250, 1600, 2000, 2500],
        # MV and HV switchgear: the smallest standard rated current (IEC 62271-1, R10 series)
        # at or above what the bay carries
        "switchgear_ratings_a": [400, 630, 800, 1250, 1600, 2000, 2500, 3150],
        # HV/MV substations: transformers per substation, each able to carry the substation's
        # whole load when the other fails (n-1), in the ratings pandapower ships
        "hvmv_trafo_units": 2,
        "hvmv_trafo_ratings_mva": [25, 40, 63],
        # the station interiors drawn in the stations' places as single-line diagrams, as a DSO's
        # GIS draws them: bays this far apart (m) along the busbars, a bay's devices as far apart
        "station_schematic_pitch_m": 0.5,
        "lv_distributor_min_degree": 2,  # min road-to-road degree for a boundary junction to qualify as CD
        # Minimum spacing between inter-feeder cable distributors serving the same pair of
        # feeders. The boundary between two feeders is a graph cut, so it severs every
        # cable that crosses it — in a dense street grid that can be several cables within
        # a few tens of metres. One distributor per cluster of crossings is placed instead
        # of one per crossing, since a DSO would not build two cabinets side by side to
        # separate the same two feeders.
        "lv_interfeeder_cd_min_separation_m": 50.0,
        "lv_cd_snap_radius_m": 25,  # DBSCAN eps: only junctions within this distance share one CD (meters)
        "lv_cd_feeder_offset_deg": 5e-6,  # perpendicular visual offset per feeder line (degrees, ~0.5 m)
        "lv_substation_shift_m": 2.5,  # distance to keep between shifted substation and its road junction
        # minimum building_connection count for a feeder to be kept as its own segment;
        # feeders below this threshold are merged into the nearest neighbouring feeder.
        # Source: Kerber (2011) Bild 5.11 p.48 — 25th-percentile connections per Netzstrahl in
        # Dorfnetzen
        "min_feeder_buildings": 4,
        # --- outgoing cables (Abgänge) per station, see split_station_feeders. The three DSO
        # grids that informed TopR have a median of 5-7 per station (p10-p90 2-11), and 13-24 %
        # of their Abgänge supply a single building (supplement, Table S5; docs/lv_structure.rst).
        # a feeder holding more building connections than this is split at a fork in its
        # first half, the branch moving onto a cable that shares the trench up to the fork.
        # 30 is close to the median (31) of the 90th percentiles of connections per feeder in
        # the three DSO grids (DSO-A 48, DSO-B 27, DSO-C 31)
        "lv_feeder_max_buildings": 30,
        # busbar bays: no station gets more outgoing cables than this
        "lv_max_feeders_per_station": 10,
        # a building with at least this installed peak gets its own cable from the busbar when it
        # lies within lv_dedicated_feeder_max_m along the cables. A judgement call, just below
        # pylovo's 100 kW; with these values 29-54 % of the Abgänge of the paper's calibration
        # runs supply one building, above the 13-24 % of the DSO grids
        "lv_dedicated_feeder_min_kw": 80,
        "lv_dedicated_feeder_max_m": 250,
        # a building whose own coincident peak exceeds this is connected to the MV grid through
        # a customer station of its own instead of to the LV grid (DSO practice: 150-200 kW).
        # None keeps every building on LV
        "mv_customer_min_kw": 200,
        # --- rings and open points, see close_rings_and_place_open_points. A radially
        # operated DSO builds rings but opens them at a cabinet near the middle, about 0.8
        # per station; 3 % of its outgoing cables are in rings closed at the busbar and 2 % of
        # station areas have a loop away from the busbar. For a grid with closed rings, raise
        # lv_ring_share (up to about 0.45) and lv_internal_loop_share.
        "lv_ring_share": 0.03,
        "lv_ring_min_m": 120,
        "lv_ring_max_m": 700,
        "lv_ring_target_m": 300,
        "lv_internal_loop_share": 0.02,
        # and at most this many such loops in one station's area
        "lv_internal_loops_per_station": 1,
        # tie cables between feeder groups (add_tie_cables), along streets without a cable: all
        # to a neighbouring station, and this many per station within a station's area
        "lv_tie_cable_max_m": 150,
        "lv_tie_rings_per_station": 0.2,
        # at peak load a cable carries at most this share of its rating; above it the section
        # is laid in parallel (size_lv_cables). The margin covers the linearised power flow
        "lv_cable_max_loading": 0.9,
        # an open point moves at most this far along the cable into a junction distributor
        "lv_open_point_snap_max_m": 100,
        # --- operating mode of the LV grid (create_grid(lv_operation=...)). "radial" is how
        # most German DSOs run LV and the default. "meshed" follows a normally-meshed DSO
        # (DSO-C, docs/lv_structure.rst): many rings closed at the busbar and loops within
        # a station's area, most stations meshed with one to four neighbours through closed
        # ties, and the remaining open points left as switches on the cables. In that mode
        # the settings below replace those of the same name
        "lv_operation": "radial",
        "lv_meshed_settings": {
            "lv_ring_share": 0.31,
            "lv_internal_loop_share": 0.6,
            "lv_internal_loops_per_station": 5,
            # a meshed DSO's loops are shorter: DSO-C's shortest loop through the busbar is
            # 112 to 427 m (p10-p90)
            "lv_ring_min_m": 50,
            "lv_ring_max_m": 1500,
            "lv_ring_target_m": 200,
            "lv_open_point_snap_max_m": 0,
            # share of stations in an island with neighbours, and the share of those islands
            # by their number of stations (DSO-C)
            "lv_mesh_station_share": 0.72,
            "lv_mesh_island_sizes": {2: 0.65, 3: 0.26, 4: 0.06, 5: 0.03},
            # closed branching cabinets at street junctions, per km of LV cable
            "lv_kvs_per_km": 1.6,
            # a feeder end is joined to the nearest other cable this close along the streets
            "lv_tie_cable_max_m": 150,
        },
        # --- aggregation (pylovo / Kerber methodology):
        # individual household peak, diversified by g(n) with g_inf 0.07. 14.5 kW is the peak of
        # one dwelling without electric hot water in DIN 18015-1:2020-05 Annex A (also pylovo's
        # value); g(n) and g_inf from Kerber (2011) §3.4.1, Eq. 3.2
        "peak_load_household_kw": 14.5,
        # floor area per household for the "osm" fallback below. Not backed by Destatis 2022,
        # which reports an average living area of 96.0 m2 per household; assumed value
        "avg_apartment_size_m2": 80,
        # private households per residential building. "zensus": the private households of its
        # 100 m cell in the 2022 census (one per occupied dwelling), shared among the cell's
        # residential buildings by floor area. "osm": estimated from the building alone, its
        # floor area over avg_apartment_size_m2, one for building=yes, at most two for a house;
        # against the census that is off by -39 % (Offenbach) to +35 % (Hellenthal). Without
        # the census data (a failed download), "osm" is used, with a warning
        "households": "zensus",
        # Zensus 2022, private households by size in grid cells; (c) Statistische Aemter des
        # Bundes und der Laender, Datenlizenz Deutschland - Namensnennung - Version 2.0
        # (dl-de/by-2-0). Downloaded once (24 MB) and kept in zensus_cache_dir
        "zensus_households_url": (
            "https://www.destatis.de/static/DE/zensus/gitterdaten/"
            "Zensus2022_Groesse_des_privaten_Haushalts_in_Gitterzellen.zip"
        ),
        # peak demand per m2 of floor area of a non-residential building, by its use (OSM
        # building tag): the midpoint of the range in Siemens, Planning of Electric Power
        # Distribution - Technical Principles, Tab. 2/3 (average power demand of buildings by
        # type of use), which refers to the usable area; applied to footprint x floors, so on
        # the high side. Uses the table does not list count as offices ("default")
        # The densities give the summed demand of the usable area. The building peak takes
        # Siemens' simultaneity factor g = 0.6 (Tab. 2/3) and the ratio of usable or net to
        # gross floor area, 0.60-0.85 (Vujicic 2020; BMWi/BMI 2021), giving 0.36-0.51; 0.5 is
        # at the upper end, so non-residential loads lean high rather than low
        "nonresidential_peak_factor": 0.5,
        "peak_load_nonresidential_w_m2": {
            "office": 40,  # office 30-50
            "government": 40,
            "commercial": 40,
            "retail": 45,  # shopping centre 30-60
            "kiosk": 45,
            "supermarket": 45,  # department store 30-60
            "hotel": 45,  # hotel 30-60
            "hospital": 100,  # hospital of 200-500 beds 80-120
            "school": 20,  # school 10-30
            "college": 20,
            "university": 20,
            "kindergarten": 20,
            "sports_hall": 22.5,  # gym hall 15-30
            "industrial": 55,  # production plant 30-80
            "manufacture": 55,
            "warehouse": 11,  # warehouse without cooling 2-20
            "default": 40,
        },
        # floors of a non-residential building without building:levels, which OSM has for
        # about one in ten. Assumed defaults by use; no published table of storeys by use
        # exists for Germany
        "nonresidential_floors": {
            "office": 3,
            "government": 3,
            "hotel": 3,
            "school": 3,
            "college": 3,
            "university": 3,
            "hospital": 4,
            "kindergarten": 1,
            "sports_hall": 1,
            "hall": 1,
            "industrial": 1,
            "manufacture": 1,
            "warehouse": 1,
            "supermarket": 1,
            "kiosk": 1,
            "train_station": 1,
            "transportation": 1,
            "default": 2,
        },
        # asymptotic coincidence factor per load category (aggregation.load_category), each
        # taken over its own units and the category loads added. Residential 0.07 from Kerber
        # (2011) §3.4.1; commercial 0.5 and public 0.6 as used in pylovo (SIM_FACTOR), Kerber
        # gives no values for them
        "cf_g_inf_residential": 0.07,
        "cf_g_inf_commercial": 0.5,
        "cf_g_inf_public": 0.6,
        # rated power of standard MV/LV distribution transformer
        # derived from mvlv_trafo_std_type "0.4 MVA 20/0.4 kV"
        "mvlv_trafo_rated_kva": 400,
        # thermal current limit for the default LV cable (NAYY 4x150 SE) in the ground: its
        # rating in pandapower, close to the 275 A of DIN VDE 0276-603
        "lv_line_max_i_ka": 0.270,
        # share of the cable's rated current a feeder is planned to carry before it is split
        # onto a further outgoing cable. Same Belastungsgrad m = 0.7 as
        # "lv_subgrid_max_utilisation" (Kerber 2011 p.61), kept as its own key so that
        # calibrating cable thresholds does not move the transformer ceilings as well.
        "lv_line_threshold_fraction": 0.70,
        # visual offset of a crossroads cable distributor from its junction (metres in EPSG:3035)
        "lv_crossroads_cd_offset_m": 3.0,
        # cables sharing a trench, and cables entering a busbar, are drawn this far apart, as
        # DSO GIS systems do, so that each can be selected on its own (one DSO's GIS: 0.35 m)
        "lv_trench_cable_spacing_m": 0.35,
        # shortest line length handed to the power flow; shorter lines are electrically the
        # same but leave the admittance matrix too ill-conditioned to solve
        "min_line_length_km": 0.001,
    }
    return settings


# load dave settings
dave_settings = set_dave_settings()
