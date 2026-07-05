"""E1 - Sphere sanity: a spherical body (eps_C=0, no tide) must reproduce the
exact point-mass field  g = -G M / r^2  (radial) and  Phi = -G M / r  outside.

This validates the dm-quadrature: the sum over mass elements of the deformed
sphere collapses (as it must) to the inverse-square law when the shape is a
sphere. We use dimensionless units G=M=R0=1.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gravity.quadrature import mass_grid, gravity_at, potential_at, total_mass  # noqa: E402


def main():
    G, M_target, R0 = 1.0, 1.0, 1.0
    rho = M_target / ((4.0 / 3.0) * np.pi * R0**3)
    xs, dm = mass_grid(R0, eps_C=0.0, tidal_terms=[],
                       n_r=24, n_theta=40, n_phi=60, rho=rho)
    M_num = total_mass(dm)
    print(f"sphere: grid N={len(dm)}  M_num={M_num:.6f}  (target {M_target})")

    rs = np.linspace(1.5, 6.0, 9)
    print("\n r      |g|/r^2   (expect G M)   |Phi|*r   (expect G M)   rel err g")
    g_errs = []
    for r in rs:
        x = np.array([r, 0.0, 0.0])
        g = gravity_at(x, xs, dm, G=G)
        phi = potential_at(x, xs, dm, G=G)
        g_mag = np.linalg.norm(g)
        phi_abs = abs(phi)
        eg = abs(g_mag - G * M_num / r**2) / (G * M_num / r**2)
        ep = abs(phi_abs - G * M_num / r) / (G * M_num / r)
        g_errs.append(eg)
        print(f" {r:4.2f}   {g_mag*r**2/G:.5f}   "
              f"{phi_abs*r/G:.5f}   {ep:.2e}   g_err={eg:.2e}")

    max_err = max(g_errs)
    print(f"\nmax relative gravity error = {max_err:.2e}")
    ok = max_err < 5e-3
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    main()
