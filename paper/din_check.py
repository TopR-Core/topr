"""The DIN 18015-1 check of the load model (supplementary material, Step 3): the coincident peak
of n dwellings without electric hot water from DIN 18015-1 against TopR's household peak and
Kerber's coincidence factor, g(n) = g_inf + (1 - g_inf) * n^-3/4.

    python din_check.py

Needs no grid run. The DIN values are read off DIN 18015-1:2020-05, Annex A, for dwellings
without electric hot water.
"""

from topr_core.analysis.aggregation import coincidence_factor
from topr_core.settings import dave_settings

# n dwellings -> coincident peak (kW), DIN 18015-1:2020-05, Annex A
DIN_18015 = {1: 14.5, 5: 41, 10: 55, 20: 72, 50: 95, 100: 108}


def main():
    p_hh = dave_settings["peak_load_household_kw"]
    g_inf = dave_settings["cf_g_inf_residential"]
    print(f"household peak {p_hh} kW, g_inf {g_inf}")
    print(f"{'n':>4} {'DIN 18015-1':>12} {'TopR':>8} {'TopR/DIN':>9}")
    for n, din in DIN_18015.items():
        topr = n * p_hh * coincidence_factor(n, "residential")
        print(f"{n:>4} {din:>12.1f} {topr:>8.1f} {100 * (topr / din - 1):>+8.0f}%")


if __name__ == "__main__":
    main()
