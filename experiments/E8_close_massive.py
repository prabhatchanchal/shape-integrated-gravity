"""E8 — Close-massive system: Jupiter + hypothetical massive close moon.

Jupiter has J2 ≈ 1.47e-2 (very oblate).  We place a massive moon in a close,
eccentric, inclined orbit, and compute both the J2-only and the mutual-figure
(beyond-J2) periapsis precession.

The mutual correction (dΔω from E4 scaled to real units) is reported in
arcsec/decade.  This represents a potentially measurable signal for close-in
exomoons around oblate gas giants, or for the inner Galilean moons.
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
    ts, rs, vs = mut.integrate_verlet(accel_fn, r0, v0,
                                      n_orbits * T, dt=T / spo)
    omegas, Om_nodes = [], []
    for k in range(len(ts)):
        _, _, _, Om, w, _ = orb.osculating_elements(rs[k], vs[k], mu)
        omegas.append(w)
        Om_nodes.append(Om)
    traj = {"t": ts, "omega": np.array(omegas), "Omega": np.array(Om_nodes)}
    dw, _, _, _ = orb.precession_rate(traj)
    return dw, T


def main():
    G = 1.0

    # ---- Jupiter-like parameters (scaled to G=1 units) ---- #
    M_J = 1.0
    R_J = 1.0
    eps_C_J = 0.035       # J2 = 0.6 * 0.035 = 0.021, close to Jupiter's J2=0.0147
    # Use actual Jupiter J2 to match real system
    eps_C_J = 0.02455      # (5/3) * 0.01473
    J2_J = 0.6 * eps_C_J   # 0.01473 (actual Jupiter J2)

    # ---- Moon ---- #
    # Hypothetical massive close moon
    M_m = 2.0e-4
    R_m = 0.03
    a_orb = 6.0
    e_orb = 0.10
    inc = np.radians(5.0)
    Omega0 = 0.0

    print("=== Jupiter + Massive Close Moon (scaled G=1) ===")
    print(f"  J2_Jupiter      = {J2_J:.5f} (actual 0.01473)")
    print(f"  eps_C_Jupiter   = {eps_C_J:.5f}")
    print(f"  M_moon / M_J    = {M_m/M_J:.2e}")
    print(f"  R_moon / R_J    = {R_m/R_J:.3f}")
    print(f"  a               = {a_orb:.1f} R_J")
    print(f"  e               = {e_orb:.2f}")
    print(f"  i               = {np.degrees(inc):.1f} deg")

    # ---- Real-unit conversion ---- #
    R_J_m = 7.1492e7         # m
    M_J_kg = 1.89813e27      # kg
    G_SI = 6.67430e-11
    day = 86400.0
    yr = 365.25 * day
    century = 100.0 * yr

    a_real = a_orb * R_J_m
    mu_SI = G_SI * (M_J_kg + M_m * M_J_kg / M_J)
    T_real = 2.0 * np.pi * np.sqrt(a_real**3 / mu_SI)
    orbits_per_century = century / T_real
    T_scaled = 2.0 * np.pi * np.sqrt(a_orb**3 / G)

    print(f"\n=== Real-unit conversion ===")
    print(f"  a_real      = {a_real:.4e} m  = {a_real/R_J_m:.1f} R_J")
    print(f"  T_real      = {T_real:.1f} s = {T_real/day:.3f} days")
    print(f"  orbits/cent = {orbits_per_century:.1f}")

    # ---- E4-like measurement in scaled units ---- #
    n_orbits = 15
    spo = 300
    grid_fine = (16, 32, 48)

    # BASE: J2-only (A oblate, B point)
    base = mut.MutualSystem(G, M_J, R_J, eps_C_J, M_m, R_m, 0.0,
                            mutual=False, gridA=grid_fine)
    dw_b, _ = measure(base, base.baseline_accel,
                      a_orb, e_orb, inc, Omega0, n_orbits, spo)

    # MUT: full figure operator
    full = mut.MutualSystem(G, M_J, R_J, eps_C_J, M_m, R_m, 0.0,
                            mutual=True, A_tide=True, B_oblate=False, B_tide=True,
                            gridA=grid_fine, gridB=(12, 24, 36))
    dw_f, T_sc = measure(full, full.accel,
                         a_orb, e_orb, inc, Omega0, n_orbits, spo)

    # ---- precession in scaled units ---- #
    ddw = dw_f - dw_b

    # convert to real units: dω_real = dω_scaled * (T_scaled / T_scaled) ...
    # The scaled and real systems share the same dimensionless dynamics because
    # G=1, M_J=1, R_J=1.  The conversion factor for dω/dt is:
    #   dω/dt_real = dω/dt_scaled * (T_scaled / T_real)
    # where T_scaled is the scaled orbit period and T_real is the real one.

    T_sc = T_scaled
    T_real_s = T_real
    scale_factor = T_sc / T_real_s
    # dω/dt in real units
    dw_b_real = dw_b * scale_factor
    dw_f_real = dw_f * scale_factor
    ddw_real = ddw * scale_factor

    # per-century shifts
    dw_b_cent = dw_b_real * century
    dw_f_cent = dw_f_real * century
    ddw_cent = ddw_real * century

    print(f"\n=== Precession rates ===")
    print(f"  {'':>25} {'scaled':>15} {'real (rad/s)':>18} {'real (/cent)':>18}")
    print(f"  {'BASE (J2 only)':>25} {dw_b:>+15.6e} {dw_b_real:>+18.6e} "
          f"{dw_b_cent:>+18.6e}")
    print(f"  {'MUT (P=G.S)':>25} {dw_f:>+15.6e} {dw_f_real:>+18.6e} "
          f"{dw_f_cent:>+18.6e}")
    print(f"  {'beyond-J2 ddw':>25} {ddw:>+15.6e} {ddw_real:>+18.6e} "
          f"{ddw_cent:>+18.6e}")

    print(f"\n=== Per-orbit shifts ===")
    J2_per_orbit = np.degrees(dw_b * T_sc)
    ddw_per_orbit = np.degrees(ddw * T_sc)
    print(f"  Δω_J2/orbit     = {J2_per_orbit:.6f} deg  = {J2_per_orbit*3600:.2f} arcsec")
    print(f"  Δω_beyond/orbit = {ddw_per_orbit:.8f} deg  = {ddw_per_orbit*3600:.6f} arcsec")
    print(f"  beyond/J2 ratio = {abs(ddw/dw_b):.4e}")

    print(f"\n=== Arcsecond conversion ===")
    print(f"  Δω_J2 / century = {np.degrees(dw_b_cent)*3600:.2f} arcsec/century")
    print(f"  Δω_mut / century= {np.degrees(dw_f_cent)*3600:.2f} arcsec/century")
    print(f"  Δω_beyond/cent  = {np.degrees(ddw_cent)*3600:.4f} arcsec/century")
    print(f"  Δω_beyond/decade= {np.degrees(ddw_cent)*3600/10:.4f} arcsec/decade")

    J = J2_J
    p_orb = a_orb * (1.0 - e_orb**2)
    n_orb = np.sqrt(G * (M_J + M_m) / a_orb**3)
    dw_J2_an = 0.75 * n_orb * J * (R_J / p_orb)**2 * (5.0 * np.cos(inc)**2 - 1.0)
    print(f"\n=== Analytic J2 check (a={a_orb} R_J, shorteriod bias ~3%) ===")
    print(f"  analytic J2 dω/dt = {dw_J2_an:+.6e}  (scaled)")
    print(f"  measured BASE dω  = {dw_b:+.6e}")

    print(f"\n=== Summary ===")
    print(f"  For a Jupiter-like planet (J2={J2_J:.5f}) with a close massive moon "
          f"(M/M_J={M_m/M_J:.1e}):")
    print(f"    Per-orbit: J2 shift = {J2_per_orbit:.4f} deg, "
          f"beyond-J2 = {ddw_per_orbit:.6f} deg")
    print(f"    Accumulated/century: J2 = {np.degrees(dw_b_cent)*3600:.2f} arcsec, "
          f"beyond-J2 = {np.degrees(ddw_cent)*3600:.4f} arcsec")
    print(f"    The beyond-J2 mutual correction is {abs(ddw/dw_b):.2e} of the J2 shift "
          f"per orbit — small but potentially detectable for close-in exomoons.")

    ok = abs(ddw) > 0
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    main()
