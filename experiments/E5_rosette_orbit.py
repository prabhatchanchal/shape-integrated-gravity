"""E5 - Precessing rosette orbit: the periapsis marches each closest approach.

Visualises the central picture: the inclined, eccentric orbit of the
secondary around the oblate primary, with the mutual figure operator
P = G.S turned on, so the periapsis advances every orbit -> a rosette.
Two panels: (a) J2-only baseline, (b) full mutual P = G.S.

Delta-omega is measured via osculating elements (same method as E4) so
the displayed values are consistent with the paper's reported numbers.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gravity import orbit as orb
from gravity import mutual as mut

HERE = os.path.dirname(__file__)
FIGS = os.path.join(HERE, "..", "figures")


def run_orbit(sys_, accel_fn, a_orb, e_orb, inc, Omega0, n_orbits, spo):
    mu = sys_.mu
    r0, v0 = orb.kepler_init(a_orb, e_orb, inc, Omega0, 0.0, mu)
    T = 2.0 * np.pi * np.sqrt(a_orb**3 / mu)
    ts, rs, vs = mut.integrate_verlet(accel_fn, r0, v0,
                                      n_orbits * T, dt=T / spo)
    # osculating elements
    oms, Oms = [], []
    for k in range(len(ts)):
        _, _, _, Om, w, _ = orb.osculating_elements(rs[k], vs[k], mu)
        oms.append(w)
        Oms.append(Om)
    traj = {"t": ts, "omega": np.array(oms), "Omega": np.array(Oms)}
    dw, _, _, _ = orb.precession_rate(traj)
    dw_per_orbit = np.degrees(dw * T)
    return ts, rs, vs, mu, T, dw_per_orbit


def periapsides(rs):
    r = np.linalg.norm(rs, axis=1)
    idx = []
    for k in range(1, len(r) - 1):
        if r[k] < r[k - 1] and r[k] < r[k + 1]:
            idx.append(k)
    return idx


def project_to_plane(rs, vs):
    h = np.cross(rs, vs)
    h_mean = np.mean(h, axis=0)
    h_hat = h_mean / np.linalg.norm(h_mean)
    ref = np.array([1.0, 0.0, 0.0]) if abs(h_hat[0]) < 0.9 else np.array([0, 1, 0])
    e1 = np.cross(h_hat, ref); e1 /= np.linalg.norm(e1)
    e2 = np.cross(h_hat, e1)
    x = rs @ e1
    y = rs @ e2
    return x, y, e1, e2


def main():
    G = 1.0
    M_A, R_A, eps_CA = 1.0, 1.0, 0.05
    M_B, R_B, eps_CB = 0.30, 0.50, 0.04
    a_orb, e_orb, inc = 2.8, 0.20, np.radians(30.0)
    Omega0 = np.radians(10.0)
    n_orbits, spo = 15, 250

    base = mut.MutualSystem(G, M_A, R_A, eps_CA, M_B, R_B, eps_CB, mutual=False)
    full = mut.MutualSystem(G, M_A, R_A, eps_CA, M_B, R_B, eps_CB,
                            mutual=True, A_tide=True, B_oblate=True, B_tide=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    results = []
    for ax, (label, sys_, accel_fn) in zip(axes, [
            ("$J_2$ only (point mass + $J_2$)", base, base.baseline_accel),
            ("mutual figure operator  $\\mathcal{P}=\\mathcal{G}\\!\\circ\\!\\mathcal{S}$",
             full, full.accel)]):
        ts, rs, vs, mu, T, dw_per_orbit = run_orbit(
            sys_, accel_fn, a_orb, e_orb, inc, Omega0, n_orbits, spo)
        results.append(dw_per_orbit)
        x, y, e1, e2 = project_to_plane(rs, vs)
        ax.plot(x, y, lw=0.5, color="0.6")
        pidx = periapsides(rs)
        px = rs[pidx] @ e1
        py = rs[pidx] @ e2
        ax.scatter(px, py, color="crimson", s=35, zorder=5, label="periapsides")
        ax.scatter([0], [0], color="orange", s=180, marker="o", zorder=6, label="A")
        ax.set_aspect("equal")
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("in-plane $x'$")
        ax.set_ylabel("in-plane $y'$")
        ax.text(0.02, 0.02,
                f"$\\Delta\\omega$/orbit $= {dw_per_orbit:.2f}$ deg",
                transform=ax.transAxes, fontsize=10,
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="0.7"))
        ax.legend(loc="upper right", fontsize=9)

    dw_base, dw_mut = results
    beyond = dw_mut - dw_base
    fig.suptitle(
        f"Precessing rosette orbit  "
        f"(BASE $={dw_base:.2f}^\\circ$, MUT $={dw_mut:.2f}^\\circ$, "
        f"beyond-$J_2 = {beyond:.2f}^\\circ$/orbit)",
        fontsize=11)
    fig.tight_layout()
    out = os.path.join(FIGS, "E5_rosette_orbit.png")
    os.makedirs(FIGS, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close()
    print(f"saved {out}")
    print(f"  BASE dw/orbit = {dw_base:.4f} deg")
    print(f"  MUT  dw/orbit = {dw_mut:.4f} deg")
    print(f"  beyond-J2     = {beyond:.4f} deg")
    return out


if __name__ == "__main__":
    main()
