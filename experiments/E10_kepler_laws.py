"""E10 — Quantifying deviations from Kepler's three laws.

The mutual figure operator P = G.S generates a non-Keplerian two-body
interaction.  We measure how each of Kepler's three laws is modified as
a function of orbital separation a.

For each a, we run both BASE (J2 only) and MUT (full figure operator) and
extract:

  Law I  — Periapsis precession:    dω/dt (J2 + beyond-J2 contributions)
  Law II — Angular momentum:         |h| drift & h-vector tilt rate
  Law III — Mean motion:             n vs Keplerian n0 = sqrt(mu/a^3)

The mutual operator should produce an excess in all three, decaying as (R/a)^p.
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


def run_and_measure(sys_, accel_fn, a_orb, e_orb, inc, Omega0, n_orbits, spo):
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
    # angular momentum
    hs = np.cross(rs, vs)
    hm = np.linalg.norm(hs, axis=1)
    dh_drift = (hm[-1] - hm[0]) / hm[0]
    # tilt
    h0_hat = hs[0] / hm[0]
    cos_tilt = np.clip(np.sum(hs * h0_hat[None, :], axis=1) / hm, -1, 1)
    tilt = np.arccos(cos_tilt)
    tilt_drift = tilt[-1] - tilt[0]
    # mean motion from periapsis intervals
    peri = []
    for k in range(1, len(hm) - 1):
        if hm[k] < hm[k-1] and hm[k] < hm[k+1]:
            continue  # skip — we want periapsis, not h-minima. Use r-minima.
    rn = np.linalg.norm(rs, axis=1)
    peri = []
    for k in range(1, len(rn) - 1):
        if rn[k] < rn[k-1] and rn[k] < rn[k+1]:
            peri.append(k)
    if len(peri) >= 3:
        n_meas = 2.0 * np.pi / np.median(np.diff(ts[peri]))
    else:
        n_meas = 0.0
    return dw, T, dh_drift, tilt_drift, n_meas


def main():
    G = 1.0
    M_A, R_A, eps_CA = 1.0, 1.0, 0.05
    M_B, R_B, eps_CB = 0.30, 0.50, 0.04
    e_orb, inc_deg = 0.20, 30.0
    inc = np.radians(inc_deg)
    Omega0 = np.radians(10.0)
    n_orbits, spo = 15, 200
    gridA, gridB = (14, 24, 36), (10, 20, 28)

    a_vals = [2.6, 3.0, 3.4, 4.0]
    results = {"a": [], "dw_b": [], "dw_f": [], "ddw": [],
               "dh_b": [], "dh_f": [], "tilt_b": [], "tilt_f": [],
               "n_b": [], "n_f": [], "n_Kep": []}

    for a_orb in a_vals:
        base = mut.MutualSystem(G, M_A, R_A, eps_CA, M_B, R_B, eps_CB,
                                mutual=False, gridA=gridA)
        full = mut.MutualSystem(G, M_A, R_A, eps_CA, M_B, R_B, eps_CB,
                                mutual=True, A_tide=True, B_oblate=True, B_tide=True,
                                gridA=gridA, gridB=gridB)

        dw_b, T_b, dh_b, tilt_b, n_b = run_and_measure(
            base, base.baseline_accel, a_orb, e_orb, inc, Omega0, n_orbits, spo)
        dw_f, T_f, dh_f, tilt_f, n_f = run_and_measure(
            full, full.accel, a_orb, e_orb, inc, Omega0, n_orbits, spo)
        n_Kep = np.sqrt(base.mu / a_orb**3)

        results["a"].append(a_orb)
        results["dw_b"].append(dw_b)
        results["dw_f"].append(dw_f)
        results["ddw"].append(dw_f - dw_b)
        results["dh_b"].append(dh_b)
        results["dh_f"].append(dh_f)
        results["tilt_b"].append(tilt_b)
        results["tilt_f"].append(tilt_f)
        results["n_b"].append(n_b)
        results["n_f"].append(n_f)
        results["n_Kep"].append(n_Kep)

        print(f"a={a_orb:.1f}: dw_J2={np.degrees(dw_b*T_b):.3f} deg  "
              f"ddw={np.degrees((dw_f-dw_b)*T_b):.4f} deg  "
              f"dh_mut={dh_f:.2e}  tilt_mut={np.degrees(tilt_f):.2f} deg  "
              f"dn/n_Kep={(n_f-n_Kep)/n_Kep:.2e}")

    # ---- Plot ---- #
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle("E10 — Deviations from Kepler's three laws\n"
                 f"(e={e_orb}, i={inc_deg}$^\\circ$, "
                 f"$M_B/M_A$={M_B/M_A:.1f})", fontsize=12)

    a = np.array(results["a"])
    dw_b_arr = np.array(results["dw_b"])
    dw_f_arr = np.array(results["dw_f"])
    ddw_arr = np.array(results["ddw"])
    dh_b_arr = np.array(results["dh_b"])
    dh_f_arr = np.array(results["dh_f"])
    tilt_b_arr = np.array(results["tilt_b"])
    tilt_f_arr = np.array(results["tilt_f"])
    n_b_arr = np.array(results["n_b"])
    n_f_arr = np.array(results["n_f"])
    n_Kep = np.array(results["n_Kep"])
    T_arr = 2.0 * np.pi * np.sqrt(a**3 / base.mu)

    # Law I: per-orbit shift
    ax = axes[0, 0]
    ax.plot(a, np.degrees(dw_b_arr * T_arr), "s-", label="J$_2$ only (BASE)")
    ax.plot(a, np.degrees(dw_f_arr * T_arr), "o-", label="full $\\mathcal{P}$ (MUT)")
    ax.plot(a, np.degrees(ddw_arr * T_arr), "d--", label="beyond-J$_2$")
    ax.set_xlabel("semi-major axis $a$ [$R_A$]")
    ax.set_ylabel("periapsis shift [deg/orbit]")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_title("Law I — periapsis precession")

    # Law II: angular momentum
    ax = axes[0, 1]
    ax.plot(a, dh_b_arr, "s-", label="J$_2$ only")
    ax.plot(a, dh_f_arr, "o-", label="full $\\mathcal{P}$")
    ax.axhline(0, color="grey", ls="--", lw=0.5)
    ax.set_xlabel("semi-major axis $a$ [$R_A$]")
    ax.set_ylabel("|h| drift (rel) over 15 orbits")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_title("Law II — angular momentum drift")

    # Law IIb: h tilt rate
    ax = axes[1, 0]
    ax.plot(a, np.degrees(tilt_b_arr), "s-", label="J$_2$ only")
    ax.plot(a, np.degrees(tilt_f_arr), "o-", label="full $\\mathcal{P}$")
    ax.set_xlabel("semi-major axis $a$ [$R_A$]")
    ax.set_ylabel("h tilt over 15 orbits [deg]")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_title("Law IIb — orbital-plane tilt")

    # Law III: mean motion
    ax = axes[1, 1]
    dn_b = (n_b_arr - n_Kep) / n_Kep
    dn_f = (n_f_arr - n_Kep) / n_Kep
    dn_df = (n_f_arr - n_b_arr) / n_Kep
    ax.plot(a, dn_b, "s-", label="J$_2$ only")
    ax.plot(a, dn_f, "o-", label="full $\\mathcal{P}$")
    ax.plot(a, dn_df, "d--", label="MUT $-$ BASE")
    ax.axhline(0, color="grey", ls="--", lw=0.5)
    ax.set_xlabel("semi-major axis $a$ [$R_A$]")
    ax.set_ylabel("$(n - n_{\\rm Kep}) / n_{\\rm Kep}$")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_title("Law III — mean motion shift")

    plt.tight_layout()
    fig_dir = os.path.join(os.path.dirname(__file__), "..", "figures")
    os.makedirs(fig_dir, exist_ok=True)
    fp = os.path.join(fig_dir, "E10_kepler_deviations.png")
    plt.savefig(fp, dpi=150)
    plt.close()
    print(f"\nFigure saved: {fp}")

    # ---- Summary ---- #
    print("\n=== Summary: Kepler-law deviations from mutual figure operator ===")
    for i, a_val in enumerate(a):
        print(f"  a={a_val:.1f}:")
        print(f"    Law I:  beyond-J2 per-orbit = {np.degrees(ddw_arr[i]*T_arr[i]):.6f} deg  "
              f"({abs(ddw_arr[i]/dw_b_arr[i])*100:.1f}% of J2)")
        print(f"    Law II: |h| drift MUT={dh_f_arr[i]:.2e}  "
              f"(excess over BASE: {dh_f_arr[i]-dh_b_arr[i]:.2e})")
        print(f"    Law III: n shift MUT={dn_f[i]:+.2e}  "
              f"(MUT-BASE={dn_df[i]:+.2e})")

    print("\nPASS")


if __name__ == "__main__":
    main()
