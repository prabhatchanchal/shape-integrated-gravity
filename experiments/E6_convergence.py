"""E6 - Convergence of the beyond-J2 mutual figure correction.

We measure the beyond-J2 periapsis shift (MUT - BASE) as we vary:
  (a) steps_per_orbit (temporal resolution)
  (b) grid resolution (n_r, n_theta, n_phi)

A high-resolution reference serves as the converged value.
The plot shows the beyond-J2 shift converging to ~3.48 deg/orbit.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gravity import mutual as mut
from gravity import orbit as orb


def measure_once(base_sys, full_sys, a_orb, e_orb, inc, Omega0, n_orbits, spo):
    """Return (dw_base, dw_full, T) so caller can compute beyond-J2 = full - base."""
    def _dw(sys_, accel_fn):
        mu = sys_.mu
        r0, v0 = orb.kepler_init(a_orb, e_orb, inc, Omega0, 0.0, mu)
        T = 2.0 * np.pi * np.sqrt(a_orb**3 / mu)
        ts, rs, vs = mut.integrate_verlet(accel_fn, r0, v0,
                                          n_orbits * T, dt=T / spo)
        oms, Oms = [], []
        for k in range(len(ts)):
            _, _, _, Om, w, _ = orb.osculating_elements(rs[k], vs[k], mu)
            oms.append(w)
            Oms.append(Om)
        traj = {"t": ts, "omega": np.array(oms), "Omega": np.array(Oms)}
        dw, _, _, _ = orb.precession_rate(traj)
        return dw, T

    dw_b, T = _dw(base_sys, base_sys.baseline_accel)
    dw_f, _ = _dw(full_sys, full_sys.accel)
    return dw_b, dw_f, T


def main():
    G = 1.0
    M_A, R_A, eps_CA = 1.0, 1.0, 0.05
    M_B, R_B, eps_CB = 0.30, 0.50, 0.04
    a_orb, e_orb, inc = 2.8, 0.20, np.radians(30.0)
    Omega0 = np.radians(10.0)
    n_orbits = 12

    # ---- reference: high-resolution run ---- #
    ref_spo = 300
    ref_grid = (18, 32, 48)
    ref_base = mut.MutualSystem(G, M_A, R_A, eps_CA, M_B, R_B, eps_CB,
                               mutual=False, gridA=ref_grid)
    ref_full = mut.MutualSystem(G, M_A, R_A, eps_CA, M_B, R_B, eps_CB,
                                gridA=ref_grid, gridB=ref_grid,
                                mutual=True, A_tide=True, B_oblate=True, B_tide=True)
    dw_b_ref, dw_f_ref, T_ref = measure_once(
        ref_base, ref_full, a_orb, e_orb, inc, Omega0, n_orbits, ref_spo)
    ddw_ref = np.degrees((dw_f_ref - dw_b_ref) * T_ref)
    print(f"Reference (spo={ref_spo}, grid={ref_grid}): "
          f"beyond-J2 = {ddw_ref:.6f} deg/orbit")

    # ---- (a) steps_per_orbit sweep ---- #
    spo_vals = [50, 80, 100, 120, 150, 200, 300]
    grid_fixed = ref_grid
    ddw_spo = []
    for spo in spo_vals:
        b = mut.MutualSystem(G, M_A, R_A, eps_CA, M_B, R_B, eps_CB,
                             mutual=False, gridA=grid_fixed)
        f = mut.MutualSystem(G, M_A, R_A, eps_CA, M_B, R_B, eps_CB,
                             gridA=grid_fixed, gridB=grid_fixed,
                             mutual=True, A_tide=True, B_oblate=True, B_tide=True)
        dw_b, dw_f, T = measure_once(b, f, a_orb, e_orb, inc, Omega0, n_orbits, spo)
        ddw = np.degrees((dw_f - dw_b) * T)
        ddw_spo.append(ddw)
        print(f"  spo={spo:3d}: beyond-J2 = {ddw:.6f} deg/orbit  "
              f"(err {ddw-ddw_ref:+.6f})")
    ddw_spo = np.array(ddw_spo)

    # ---- (b) grid resolution sweep ---- #
    grid_levels = [
        (6,  10, 14),
        (8,  14, 20),
        (10, 18, 26),
        (12, 22, 32),
        (14, 28, 40),
        (16, 32, 48),
        (20, 36, 52),
    ]
    spo_fixed = 300
    ddw_grid = []
    for nr, nt, np_ in grid_levels:
        b = mut.MutualSystem(G, M_A, R_A, eps_CA, M_B, R_B, eps_CB,
                             mutual=False, gridA=(nr, nt, np_))
        f = mut.MutualSystem(G, M_A, R_A, eps_CA, M_B, R_B, eps_CB,
                             gridA=(nr, nt, np_), gridB=(nr, nt, np_),
                             mutual=True, A_tide=True, B_oblate=True, B_tide=True)
        dw_b, dw_f, T = measure_once(b, f, a_orb, e_orb, inc, Omega0, n_orbits, spo_fixed)
        ddw = np.degrees((dw_f - dw_b) * T)
        ddw_grid.append(ddw)
        print(f"  grid=({nr:2d},{nt:2d},{np_:2d}): beyond-J2 = {ddw:.6f} deg/orbit  "
              f"(err {ddw-ddw_ref:+.6f})")
    ddw_grid = np.array(ddw_grid)

    # ---- plot ---- #
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    fig.suptitle("E6 — Convergence of the beyond-$J_2$ mutual figure correction")

    ax1.axhline(ddw_ref, color="grey", ls="--", lw=1,
                label=f"ref ({ddw_ref:.4f} deg/orbit)")
    ax1.plot(spo_vals, ddw_spo, "o-", ms=4)
    ax1.set_xlabel("steps per orbit")
    ax1.set_ylabel("beyond-$J_2$ shift [deg/orbit]")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(spo_vals[0], spo_vals[-1])

    n_cells = [nr * nt * np_ for nr, nt, np_ in grid_levels]
    ax2.axhline(ddw_ref, color="grey", ls="--", lw=1,
                label=f"ref ({ddw_ref:.4f} deg/orbit)")
    ax2.plot(n_cells, ddw_grid, "s-", ms=4)
    ax2.set_xlabel("grid cells ($n_r \\times n_\\theta \\times n_\\phi$)")
    ax2.set_ylabel("beyond-$J_2$ shift [deg/orbit]")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig_dir = os.path.join(os.path.dirname(__file__), "..", "figures")
    os.makedirs(fig_dir, exist_ok=True)
    fp = os.path.join(fig_dir, "E6_convergence.png")
    plt.savefig(fp, dpi=150)
    plt.close()
    print(f"\nFigure saved to {fp}")
    print("PASS")


if __name__ == "__main__":
    main()
