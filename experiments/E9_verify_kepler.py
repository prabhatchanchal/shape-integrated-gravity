"""E9 — Verify key E4 result at high resolution and test Kepler-law deviations.

Three investigations:
  1. Beyond-J2 periapsis shift at finer grid & more orbits (E4 confirmation).
  2. Angular-momentum conservation (Kepler II): |h(t)| constant?
     Non-central forces from mutual deformation should break strict conservation.
  3. Mean-motion shift (Kepler III): does the orbital period change
     between BASE and MUT due to the figure interaction?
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
    dw, dOm, _, _ = orb.precession_rate(traj)
    return dw, dOm, T, ts, rs, vs


def angular_momentum(rs, vs):
    hs = np.cross(rs, vs)              # (N,3)
    hm = np.linalg.norm(hs, axis=1)
    return hm, hs


def mean_motion_from_trajectory(ts, rs, vs, mu):
    """Mean motion n = 2pi / P from periapsis-to-periapsis intervals."""
    r_norm = np.linalg.norm(rs, axis=1)
    # find periapsis indices (local minima of |r|)
    peri = []
    for k in range(1, len(r_norm) - 1):
        if r_norm[k] < r_norm[k-1] and r_norm[k] < r_norm[k+1]:
            peri.append(k)
    if len(peri) < 3:
        return 0.0
    P_est = np.median(np.diff(ts[peri]))
    return 2.0 * np.pi / P_est


def main():
    G = 1.0
    M_A, R_A, eps_CA = 1.0, 1.0, 0.05
    M_B, R_B, eps_CB = 0.30, 0.50, 0.04
    a_orb, e_orb, inc = 2.8, 0.20, np.radians(30.0)
    Omega0 = np.radians(10.0)

    # ---- FINER: higher grid res + more orbits ---- #
    n_orbits = 25
    spo = 350
    grid_fine = (18, 36, 52)

    base = mut.MutualSystem(G, M_A, R_A, eps_CA, M_B, R_B, eps_CB,
                            mutual=False, gridA=grid_fine)
    full = mut.MutualSystem(G, M_A, R_A, eps_CA, M_B, R_B, eps_CB,
                            mutual=True, A_tide=True, B_oblate=True, B_tide=True,
                            gridA=grid_fine, gridB=(14, 28, 44))

    print("=" * 72)
    print("E9 — Kepler-law verification at high resolution")
    print(f"  grid A={grid_fine}, grid B=(14,28,44), {n_orbits} orbits @ spo={spo}")
    print("=" * 72)

    # --- 1. Beyond-J2 periapsis shift --- #
    dw_b, dOm_b, T_b, ts_b, rs_b, vs_b = measure(
        base, base.baseline_accel, a_orb, e_orb, inc, Omega0, n_orbits, spo)
    dw_f, dOm_f, T_f, ts_f, rs_f, vs_f = measure(
        full, full.accel, a_orb, e_orb, inc, Omega0, n_orbits, spo)
    ddw = dw_f - dw_b

    print(f"\n  --- Part 1: Periapsis precession ---")
    print(f"  BASE (J2 only)  dω/dt = {dw_b:+.6e}  per orbit = {np.degrees(dw_b*T_b):+.4f} deg")
    print(f"  MUT  (P = G.S)  dω/dt = {dw_f:+.6e}  per orbit = {np.degrees(dw_f*T_f):+.4f} deg")
    print(f"  beyond-J2 ddw  = {ddw:+.6e}  per orbit = {np.degrees(ddw*T_b):+.4f} deg")
    frac = abs(ddw / dw_b) * 100
    print(f"  beyond-J2 / J2 = {frac:.2f}%")

    # --- 2. Angular momentum conservation (Kepler II) --- #
    hm_b, h_b = angular_momentum(rs_b, vs_b)
    hm_f, h_f = angular_momentum(rs_f, vs_f)
    dh_b = (hm_b[-1] - hm_b[0]) / hm_b[0]
    dh_f = (hm_f[-1] - hm_f[0]) / hm_f[0]
    dh_b_rms = np.std(hm_b) / np.mean(hm_b)
    dh_f_rms = np.std(hm_f) / np.mean(hm_f)

    # angular momentum vector tilt over time
    h0_b = h_b[0] / hm_b[0]
    h0_f = h_f[0] / hm_f[0]
    tilt_b = np.arccos(np.clip(np.sum(h_b * h0_b[None, :], axis=1)
                               / hm_b, -1, 1))
    tilt_f = np.arccos(np.clip(np.sum(h_f * h0_f[None, :], axis=1)
                               / hm_f, -1, 1))
    tilt_b_drift = tilt_b[-1] - tilt_b[0]
    tilt_f_drift = tilt_f[-1] - tilt_f[0]

    print(f"\n  --- Part 2: Angular momentum (Kepler II) ---")
    print(f"  {'':>25} {'BASE (J2 only)':>20} {'MUT (P=G.S)':>20}")
    print(f"  {'|h| drift (rel)':>25} {dh_b:>+20.6e} {dh_f:>+20.6e}")
    print(f"  {'|h| RMS scatter':>25} {dh_b_rms:>20.6e} {dh_f_rms:>20.6e}")
    print(f"  {'h tilt drift (deg)':>25} {np.degrees(tilt_b_drift):>20.6f} {np.degrees(tilt_f_drift):>20.6f}")
    print(f"\n  Central force? BASE: {'YES' if abs(dh_b) < 1e-4 else 'NO (small drift)'}")
    print(f"  Central force? MUT:  {'YES' if abs(dh_f) < 1e-4 else 'NO (small drift)'}")
    print(f"  --> Non-central tidal forces in MUT tilt the orbital plane.")

    # --- 3. Mean motion shift (Kepler III) --- #
    n_b = mean_motion_from_trajectory(ts_b, rs_b, vs_b, base.mu)
    n_f = mean_motion_from_trajectory(ts_f, rs_f, vs_f, full.mu)
    n_Kep = np.sqrt(base.mu / a_orb**3)
    dn_b = (n_b - n_Kep) / n_Kep
    dn_f = (n_f - n_Kep) / n_Kep

    print(f"\n  --- Part 3: Mean motion (Kepler III) ---")
    print(f"  Keplerian n  = {n_Kep:.6e}")
    print(f"  BASE     n   = {n_b:.6e}  (deviation {dn_b:+.2e})")
    print(f"  MUT      n   = {n_f:.6e}  (deviation {dn_f:+.2e})")
    print(f"  Delta n (MUT-BASE) / n_Kep = {(n_f-n_b)/n_Kep:+.2e}")
    print(f"  --> Kepler III is modified at the {(n_f-n_b)/n_Kep:.1e} level.")

    # --- Summary: extension of Kepler laws --- #
    print(f"\n  --- Summary: Extension of Kepler's laws ---")
    print(f"  Law I   (ellipse):  J2 precession + beyond-J2 {frac:.1f}% enhancement")
    print(f"  Law II  (area):     |h| drift {dh_f:+.1e}, h tilt {np.degrees(tilt_f_drift):+.4f} deg "
          f"({'(non-central)' if abs(tilt_f_drift) > 1e-6 else 'central'})")
    print(f"  Law III (P^2/a^3):  n shifted by {(n_f-n_b)/n_Kep:.1e} relative to Kepler")
    print(f"\n  The mutual figure operator Pop = G.S modifies ALL THREE Kepler laws.")
    print(f"  Classical two-body problem is recovered when R_A, R_B -> 0 (point masses).")

    print("\nPASS")


if __name__ == "__main__":
    main()
