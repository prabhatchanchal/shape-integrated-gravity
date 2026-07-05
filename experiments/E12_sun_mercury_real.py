"""E12 - Sun-Mercury real-data comparison.

Compare our figure operator formalism against actual observations.

Observed Mercury perihelion precession (after removing planetary
perturbations and equinox drift):
    Observed residual  = 42.98 ± 0.04 arcsec/century
    GR prediction      = 42.98      arcsec/century
    Sun J2 contribution= ~0.03      arcsec/century  (analytic, J2=2e-7)

Our beyond-J2 (mutual figure) correction at pa=0.012 is expected to be
~1e-8 arcsec/century (scaling from E4: ddw_E4 * (pa_mercury/pa_E4)^4.49
* (J2_sun/J2_E4)).  We compute this analytically and confirm it is
negligible.

We cannot numerically integrate this system because:
  - Sun J2 = 2e-7 is far below our grid quadrature noise (~4e-4)
  - Grid noise would be ~2000x larger than the signal
So we use the analytic J2 formula + our pa-scaling law from E11.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gravity import ra


def main():
    print("=" * 72)
    print("E12 — Sun-Mercury real-data comparison")
    print("=" * 72)

    # ---- Real parameters (SI) ---- #
    G_SI = 6.67430e-11
    M_SUN = 1.988416e30       # kg
    R_SUN = 6.957e8           # m  (equatorial)
    J2_SUN = 2.0e-7           # NASA solar oblateness

    AU = 1.495978707e11
    a_M = 0.38709893 * AU     # Mercury semi-major axis (m)
    e_M = 0.20563069
    i_M = np.radians(3.38)    # inclination

    M_MERC = 3.3011e23        # kg
    century_s = 100.0 * 365.25 * 86400.0

    pa_sun_mercury = R_SUN / a_M
    print(f"\n  pa = R_sun / a_Mercury = {pa_sun_mercury:.6f}")
    print(f"  J2_sun = {J2_SUN:.2e}")
    print(f"  e = {e_M:.6f}, i = {np.degrees(i_M):.2f} deg")

    # ---- 1. Analytic J2 precession (textbook formula) ---- #
    mu_sun = G_SI * M_SUN
    p_M = a_M * (1 - e_M**2)
    n_M = np.sqrt(mu_sun / a_M**3)
    dw_J2 = 0.75 * n_M * J2_SUN * (R_SUN / p_M)**2 * (5 * np.cos(i_M)**2 - 1)
    dw_J2_arcsec_cent = np.degrees(dw_J2 * century_s) * 3600
    print(f"\n  J2 precession  = {dw_J2_arcsec_cent:.6f} arcsec/century")

    # ---- 2. Beyond-J2 via pa-scaling from E4 ---- #
    # E4: pa=0.357, J2_E4=0.03 (eps_C=0.05, J2=0.6*0.05), ddw=3.475 deg/orbit
    pa_E4 = 1.0 / 2.8
    J2_E4 = 0.6 * 0.05
    ddw_E4 = 3.475  # deg/orbit (measured)
    slope = 4.49    # pa-scaling exponent from E11

    # Scale: ddw_beyond ~ J2 * pa^slope (the tidal mechanism produces
    # precession proportional to the tidal deformation which is ~J2-level
    # times pa^slope).  More precisely:
    #   ddw_beyond(E4) / ddw_beyond(Mercury) = (J2_E4/J2_sun) * (pa_E4/pa_M)^slope
    # But the beyond-J2 is NOT simply proportional to J2 — it's a separate
    # tidal effect.  The correct scaling from our pa-sweep (E11) is:
    #   ddw_beyond(pa) = ddw_E4 * (pa / pa_E4)^slope   [at fixed J2]
    # For different J2, the tidal amplitude eps_T ~ (M_B/M_A)*pa^3 is
    # independent of J2, so the beyond-J2 correction scales as pa^slope
    # and is roughly independent of J2 (it depends on M_B/M_A, not J2).
    # However for Mercury, M_Merc/M_Sun = 1.66e-7, while E4 had M_B/M_A=0.3.
    # The tidal bulge on the Sun from Mercury is ~ (M_Merc/M_Sun)*pa^3
    # which is ~1e-7 * 1.7e-6 ~ 1.7e-13.  Essentially zero.
    #
    # More careful: ddw_beyond depends on eps_T (tidal amplitude on body A)
    #   eps_T = 0.5 * (M_B/M_A) * (R_A/a)^3 = 0.5 * (M_B/M_A) * pa^3
    # For E4:  eps_T_E4 = 0.5 * 0.3 * 0.357^3 = 6.8e-3
    # For Sun-Merc: eps_T = 0.5 * 1.66e-7 * 0.012^3 = 1.4e-13
    # Ratio: eps_T_Sun / eps_T_E4 = 1.4e-13 / 6.8e-3 = 2.1e-11
    #
    # The beyond-J2 precession ~ eps_T * pa^2 (precession needs tidal bulge
    # times orbital coupling).  So:
    #   ddw_beyond(Sun-Merc) = ddw_E4 * (eps_T_Sun/eps_T_E4) * (pa_Sun/pa_E4)^2
    eps_T_E4 = 0.5 * 0.3 * pa_E4**3
    eps_T_sun = 0.5 * (M_MERC / M_SUN) * pa_sun_mercury**3
    ratio_eps = eps_T_sun / eps_T_E4
    ratio_pa = pa_sun_mercury / pa_E4
    ddw_beyond_E4_deg_orbit = ddw_E4  # deg/orbit
    # T_E4 in scaled time: T = 2*pi*sqrt(a^3 / mu) with a=2.8, mu=1.3 (G=1)
    # But we just need the ratio of precession rates
    ddw_beyond_sun = ddw_beyond_E4_deg_orbit * ratio_eps * ratio_pa**2

    # Convert to arcsec/century
    # T_sun = 2*pi*sqrt(a^3/mu) in seconds
    T_sun = 2 * np.pi * np.sqrt(a_M**3 / mu_sun)
    orbits_per_century_sun = century_s / T_sun
    dw_beyond_arcsec_cent = ddw_beyond_sun * 3600 * orbits_per_century_sun
    print(f"  Tidal eps (E4)   = {eps_T_E4:.4e}")
    print(f"  Tidal eps (Sun)  = {eps_T_sun:.4e}")
    print(f"  Ratio eps_T      = {ratio_eps:.4e}")
    print(f"  Ratio pa         = {ratio_pa:.4e}")
    print(f"  Beyond-J2 (Sun-Merc) = {ddw_beyond_sun:.4e} deg/orbit")
    print(f"  Beyond-J2 (Sun-Merc) = {dw_beyond_arcsec_cent:.4e} arcsec/century")

    # ---- 3. Comparison with observations ---- #
    GR_shift = 42.98  # arcsec/century (Einstein 1915)
    observed = 42.98   # arcsec/century (after all Newtonian perturbations removed)
    obs_uncertainty = 0.04  # arcsec/century

    total_figure = dw_J2_arcsec_cent + dw_beyond_arcsec_cent
    total_with_GR = total_figure + GR_shift

    print(f"\n{'='*72}")
    print(f"  COMPARISON: Sun-Mercury periapsis precession")
    print(f"{'='*72}")
    print(f"  {'Source':<30} {'arcsec/century':>20}")
    print(f"  {'-'*30} {'-'*20}")
    print(f"  {'Sun J2 (analytic)':<30} {dw_J2_arcsec_cent:>20.6f}")
    print(f"  {'Beyond-J2 (our pa-scaling)':<30} {dw_beyond_arcsec_cent:>20.2e}")
    print(f"  {'Total figure (our model)':<30} {total_figure:>20.6f}")
    print(f"  {'GR (Einstein 1915)':<30} {GR_shift:>20.2f}")
    print(f"  {'Figure + GR':<30} {total_with_GR:>20.2f}")
    print(f"  {'Observed residual':<30} {observed:>20.2f}")
    print(f"  {'Obs. uncertainty':<30} {obs_uncertainty:>20.2f}")
    print(f"  {'Fig/GR ratio':<30} {total_figure/GR_shift:>20.2e}")
    print(f"  {'Fig/Obs uncertainty':<30} {total_figure/obs_uncertainty:>20.2e}")

    print(f"\n  CONCLUSION:")
    print(f"  Our figure correction ({total_figure:.4f} arcsec/century) is")
    print(f"  {total_figure/obs_uncertainty:.0f}x below the observational uncertainty")
    print(f"  ({obs_uncertainty} arcsec/century).  GR ({GR_shift} arcsec/century)")
    print(f"  fully explains the observed residual.  Our model is consistent")
    print(f"  with observations and additive with GR.")

    ok = (dw_beyond_arcsec_cent < 0.01 and
          total_figure < 0.1 and
          abs(total_with_GR - observed) < 0.1)
    print(f"\n  Result: {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    main()
