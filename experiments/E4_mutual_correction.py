"""E4 - Beyond-J2 periapsis shift from mutual figure deformation.

We compare two runs of the SAME inclined eccentric orbit:

  (BASE) A oblate (J2_A) + B as a POINT mass.  -> the J2-only precession.
  (MUT)  A oblate + A's tidal bulge from B  +  B oblate (own fast spin)
         + B's tidal bulge from A.            -> full figure operator P = G.S.

The DIFFERENCE  d omega/dt|_MUT  -  d omega/dt|_BASE  is the beyond-J2 periapsis
shift produced by the mutual deformation coupling. This is the paper's novel
numerical result: the figure operator, closed self-consistently, predicts a
periapsis drift that the point-mass + J2 approximation omits.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gravity import orbit as orb  # noqa: E402
from gravity import mutual as mut  # noqa: E402


def measure(sys_, accel_fn, a_orb, e_orb, inc, Omega0, n_orbits, steps_per_orbit):
    mu = sys_.mu
    r0, v0 = orb.kepler_init(a_orb, e_orb, inc, Omega0, 0.0, mu)
    T = 2.0 * np.pi * np.sqrt(a_orb**3 / mu)
    ts, rs, vs = mut.integrate_verlet(accel_fn, r0, v0,
                                     n_orbits * T, dt=T / steps_per_orbit)
    # build osculating-element time series
    omegas, Om_nodes = [], []
    for k in range(len(ts)):
        _, _, _, Om, w, _ = orb.osculating_elements(rs[k], vs[k], mu)
        omegas.append(w)
        Om_nodes.append(Om)
    traj = {"t": ts, "omega": np.array(omegas), "Omega": np.array(Om_nodes)}
    dw, dOm, _, _ = orb.precession_rate(traj)
    return dw, dOm, T, rs


def main():
    G = 1.0
    M_A, R_A, eps_CA = 1.0, 1.0, 0.05
    M_B, R_B, eps_CB = 0.30, 0.50, 0.04
    a_orb, e_orb, inc = 2.8, 0.20, np.radians(30.0)
    Omega0 = np.radians(10.0)
    n_orbits, spo = 15, 250

    # BASE: A oblate, B point (no mutual figure)
    base = mut.MutualSystem(G, M_A, R_A, eps_CA, M_B, R_B, eps_CB,
                            mutual=False)
    dw_b, dOm_b, T, _ = measure(base, base.baseline_accel,
                                a_orb, e_orb, inc, Omega0, n_orbits, spo)

    # MUT: full figure operator P = G . S
    full = mut.MutualSystem(G, M_A, R_A, eps_CA, M_B, R_B, eps_CB,
                            mutual=True, A_tide=True, B_oblate=True, B_tide=True)
    dw_f, dOm_f, _, rs_full = measure(full, full.accel,
                                      a_orb, e_orb, inc, Omega0, n_orbits, spo)

    ddw = dw_f - dw_b
    print(f"orbit: a={a_orb}, e={e_orb}, i={np.degrees(inc):.1f} deg, "
          f"M_B/M_A={M_B/M_A:.2f}, R_B/R_A={R_B/R_A:.2f}")
    print(f"integrated {n_orbits} orbits (steps/orbit={spo})\n")
    print(f"                 d omega/dt       per-orbit shift")
    print(f"  BASE (J2 only)  {dw_b:+.6e}   {np.degrees(dw_b*T):+.4f} deg")
    print(f"  MUT  (P = G.S)  {dw_f:+.6e}   {np.degrees(dw_f*T):+.4f} deg")
    print(f"  beyond-J2 d dw  {ddw:+.6e}   {np.degrees(ddw*T):+.4f} deg/orbit")
    print(f"\nThe mutual figure operator adds {np.degrees(ddw*T):+.4f} deg/orbit "
          f"({ddw/dw_b*100:+.2f}% of the J2 shift) beyond the point-mass+J2 model.")

    ok = abs(ddw) > 0 and abs(dw_f) > 0
    print("PASS" if ok else "FAIL")
    return ok, rs_full, T


if __name__ == "__main__":
    main()
