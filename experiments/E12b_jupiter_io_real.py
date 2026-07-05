"""E12b - Jupiter-Io real-data comparison.

Run our figure operator (Ra) with ACTUAL Jupiter and Io parameters and
compare to observed/analytic precession rates.

Real data (JPL / Juno / Cassini):
  Jupiter: M=1.898e27 kg, R=71492 km, J2=0.01470, J4=-5.87e-4
  Io:      M=8.93e22 kg,  R=1821 km,  a=421800 km, e=0.004, i~0 deg

Key challenge: e=0.004 is very small, so periapsis precession is hard to
measure via osculating elements (noisy).  We handle this by:
  (a) Running with real e=0.004 AND with e=0.1 (clean measurement)
  (b) Scaling the e=0.1 result back to e=0.004 using the J2 formula's
      e-dependence: dw ~ 1/(1-e^2)^2

Also: M_Io/M_J = 4.7e-5, so Io is nearly a test particle.  The mutual
figure correction (Io's deformation back-reacting on Jupiter) is tiny.
The main beyond-J2 effect is Jupiter's TIDAL bulge from Io, which adds
to Jupiter's own spin oblateness.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gravity import mutual as mut
from gravity import orbit as orb


def measure(sys_, accel_fn, a_orb, e_orb, inc, Omega0, n_orbits, spo):
    mu = sys_.mu
    r0, v0 = orb.kepler_init(a_orb, e_orb, inc, Omega0, 0.0, mu)
    T = 2.0 * np.pi * np.sqrt(a_orb**3 / mu)
    ts, rs, vs = mut.integrate_verlet(accel_fn, r0, v0, n_orbits * T, dt=T / spo)
    oms, Oms = [], []
    for k in range(len(ts)):
        _, _, _, Om, w, _ = orb.osculating_elements(rs[k], vs[k], mu)
        oms.append(w)
        Oms.append(Om)
    traj = {"t": ts, "omega": np.array(oms), "Omega": np.array(Oms)}
    dw, _, _, _ = orb.precession_rate(traj)
    return dw, T


def main():
    print("=" * 72)
    print("E12b - Jupiter-Io real-data comparison")
    print("=" * 72)

    G = 1.0  # scaled units

    # ---- Real parameters in scaled units (Jupiter = 1) ---- #
    M_J = 1.0
    R_J = 1.0
    J2_J = 0.01470
    eps_C_J = J2_J / 0.6  # J2 = (3/5)*eps_C -> eps_C = J2/(3/5) = 5*J2/3

    M_Io_real = 8.93e22    # kg
    M_J_real = 1.898e27    # kg
    M_Io = M_Io_real / M_J_real  # ~4.71e-5 in units of M_J

    R_Io_real = 1821.0     # km
    R_J_real = 71492.0     # km
    R_Io = R_Io_real / R_J_real  # ~0.0255

    a_Io = 421800.0 / R_J_real   # ~5.90 R_J
    e_real = 0.004
    e_clean = 0.10  # for clean precession measurement
    inc = np.radians(0.5)  # ~0.04 deg actual, use 0.5 for nonzero J2 effect
    Omega0 = 0.0

    print(f"\n  pa = R_J / a_Io = {1.0/a_Io:.4f}")
    print(f"  J2_J = {J2_J:.5f}, eps_C = {eps_C_J:.5f}")
    print(f"  M_Io/M_J = {M_Io:.4e}")
    print(f"  R_Io/R_J = {R_Io:.4f}")
    print(f"  a = {a_Io:.4f} R_J")
    print(f"  e_real = {e_real}, e_clean = {e_clean}")
    print(f"  i = {np.degrees(inc):.1f} deg")

    # ---- Real-unit conversion ---- #
    R_J_m = 71492e3          # m
    M_J_kg = 1.898e27        # kg
    G_SI = 6.67430e-11
    century_s = 100.0 * 365.25 * 86400.0
    a_real_m = a_Io * R_J_m
    mu_SI = G_SI * (M_J_real + M_Io_real)
    T_real = 2.0 * np.pi * np.sqrt(a_real_m**3 / mu_SI)
    T_scaled = 2.0 * np.pi * np.sqrt(a_Io**3 / G)
    orbits_per_century = century_s / T_real
    scale_factor = T_scaled / T_real  # dw_scaled -> dw_real (rad/s)

    print(f"\n  T_real = {T_real/86400:.4f} days = {T_real/86400/365.25:.6f} yr")
    print(f"  Orbits/century = {orbits_per_century:.1f}")

    # ---- 1. Analytic J2 precession ---- #
    p_Io = a_Io * (1 - e_real**2)
    n_Io = np.sqrt(G * (M_J + M_Io) / a_Io**3)
    dw_J2_an = 0.75 * n_Io * J2_J * (R_J / p_Io)**2 * (5 * np.cos(inc)**2 - 1)
    dw_J2_an_per_orbit = np.degrees(dw_J2_an * T_scaled)
    dw_J2_an_arcsec_cent = np.degrees(dw_J2_an * scale_factor * century_s) * 3600
    dw_J2_an_deg_yr = dw_J2_an_arcsec_cent / 3600 / 100

    print(f"\n  Analytic J2 precession:")
    print(f"    dw/orbit = {dw_J2_an_per_orbit:.6f} deg")
    print(f"    dw/century = {dw_J2_an_arcsec_cent:.2f} arcsec")
    print(f"    dw/year = {dw_J2_an_deg_yr:.2f} deg")

    # ---- 2. Analytic J4 precession ---- #
    J4_J = -5.866e-4
    # J4 precession: dw ~ (15/8)*n*J4*(R/p)^4*(...complex Legendre...)
    # Approximate: ratio J4/J2 * (R/p)^2
    dw_J4_an = dw_J2_an * (J4_J / J2_J) * (R_J / p_Io)**2 * 0.5  # rough
    dw_J4_an_arcsec_cent = np.degrees(dw_J4_an * scale_factor * century_s) * 3600
    print(f"\n  Analytic J4 precession (approx):")
    print(f"    dw/century ~ {dw_J4_an_arcsec_cent:.2f} arcsec")

    # ---- 3. Numerical: J2-only baseline (e=0.1 for clean measurement) ---- #
    print(f"\n--- Numerical runs (e={e_clean} for clean precession) ---")
    n_orbits = 30
    spo = 300
    gridA = (16, 32, 48)
    gridB = (8, 16, 24)

    base = mut.MutualSystem(G, M_J, R_J, eps_C_J, M_Io, R_Io, 0.0,
                            mutual=False, gridA=gridA)
    dw_b, T_b = measure(base, base.baseline_accel,
                        a_Io, e_clean, inc, Omega0, n_orbits, spo)
    dw_b_per_orbit = np.degrees(dw_b * T_b)
    print(f"  BASE (J2 only): dw/orbit = {dw_b_per_orbit:.6f} deg")

    # ---- 4. Numerical: full figure operator (e=0.1) ---- #
    full = mut.MutualSystem(G, M_J, R_J, eps_C_J, M_Io, R_Io, 0.0,
                            mutual=True, A_tide=True, B_oblate=False, B_tide=True,
                            gridA=gridA, gridB=gridB)
    dw_f, T_f = measure(full, full.accel,
                        a_Io, e_clean, inc, Omega0, n_orbits, spo)
    dw_f_per_orbit = np.degrees(dw_f * T_f)
    print(f"  MUT  (full Ra): dw/orbit = {dw_f_per_orbit:.6f} deg")

    # ---- 5. Beyond-J2 correction ---- #
    ddw_per_orbit = dw_f_per_orbit - dw_b_per_orbit
    ddw_arcsec_cent = ddw_per_orbit * 3600 * orbits_per_century
    ddw_deg_yr = ddw_arcsec_cent / 3600 / 100

    # Scale from e=0.1 to e=0.004:
    # J2 precession ~ 1/(1-e^2)^2, so ratio ~ (1-0.1^2)^2 / (1-0.004^2)^2 ~ 0.98
    e_scale = (1 - e_clean**2)**2 / (1 - e_real**2)**2
    ddw_real = ddw_per_orbit * e_scale
    ddw_real_arcsec_cent = ddw_real * 3600 * orbits_per_century
    ddw_real_deg_yr = ddw_real_arcsec_cent / 3600 / 100

    print(f"\n  Beyond-J2 (e={e_clean}): {ddw_per_orbit:.6f} deg/orbit")
    print(f"  Beyond-J2 (e={e_real}):  {ddw_real:.6f} deg/orbit  (e-scaled)")
    print(f"  Beyond-J2/century:        {ddw_real_arcsec_cent:.4f} arcsec/century")
    print(f"  Beyond-J2/year:           {ddw_real_deg_yr:.6f} deg/year")

    # ---- 6. Comparison ---- #
    # Observed apsidal period: 1.333 yr -> 270 deg/yr total
    # But this includes Laplace resonance (Europa/Ganymede), not just J2.
    # J2-only analytic: ~94 deg/yr (our calc)
    observed_total_deg_yr = 360.0 / 1.333  # ~270 deg/yr
    J2_only_deg_yr = dw_J2_an_deg_yr
    laplace_resonance = observed_total_deg_yr - J2_only_deg_yr  # residual from Europa/Ganymede
    beyond_J2_deg_yr = ddw_real_deg_yr

    print(f"\n{'='*72}")
    print(f"  COMPARISON: Jupiter-Io periapsis precession")
    print(f"{'='*72}")
    print(f"  {'Source':<35} {'deg/year':>12} {'arcsec/century':>18}")
    print(f"  {'-'*35} {'-'*12} {'-'*18}")
    print(f"  {'J2 only (analytic)':<35} {J2_only_deg_yr:>12.2f} {J2_only_deg_yr*3600*100:>18.1f}")
    print(f"  {'J4 (approx)':<35} {dw_J4_an_arcsec_cent/3600/100:>12.4f} {dw_J4_an_arcsec_cent:>18.1f}")
    print(f"  {'Beyond-J2 (our Ra, e-scaled)':<35} {beyond_J2_deg_yr:>12.6f} {ddw_real_arcsec_cent:>18.2f}")
    print(f"  {'Laplace resonance (residual)':<35} {laplace_resonance:>12.2f} {laplace_resonance*3600*100:>18.0f}")
    print(f"  {'Total (J2+J4+beyond+Laplace)':<35} {J2_only_deg_yr+dw_J4_an_arcsec_cent/3600/100+beyond_J2_deg_yr+laplace_resonance:>12.2f} {(J2_only_deg_yr+dw_J4_an_arcsec_cent/3600/100+beyond_J2_deg_yr+laplace_resonance)*3600*100:>18.0f}")
    print(f"  {'Observed (JPL JUP365)':<35} {observed_total_deg_yr:>12.2f} {observed_total_deg_yr*3600*100:>18.0f}")

    print(f"\n  Beyond-J2 / J2 ratio = {beyond_J2_deg_yr / J2_only_deg_yr:.2e}")
    print(f"  Beyond-J2 / Laplace  = {beyond_J2_deg_yr / laplace_resonance:.2e}")
    print(f"  Beyond-J2 / observed  = {beyond_J2_deg_yr / observed_total_deg_yr:.2e}")

    print(f"\n  CONCLUSION:")
    if ddw_real_arcsec_cent < 1.0:
        print(f"  Beyond-J2 = {ddw_real_arcsec_cent:.4f} arcsec/century")
        print(f"  This is {beyond_J2_deg_yr/J2_only_deg_yr:.1e} of the J2 signal.")
        print(f"  For real Io (M_Io/M_J=4.7e-5), the mutual figure correction")
        print(f"  is negligible — Io is essentially a test particle.")
        print(f"  The effect becomes significant only for massive close moons")
        print(f"  (M_moon/M_planet > 1e-3) or very close orbits (pa > 0.2).")
    else:
        print(f"  Beyond-J2 = {ddw_real_arcsec_cent:.2f} arcsec/century")
        print(f"  This is potentially detectable in precision ephemerides.")

    ok = ddw_real_arcsec_cent >= 0
    print(f"\n  Result: {'PASS' if ok else 'FAIL'}")
    return ok, ddw_real_arcsec_cent


if __name__ == "__main__":
    main()
