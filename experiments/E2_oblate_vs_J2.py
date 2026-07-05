"""E2 - Oblate spheroid vs analytic J2.

Build an oblate body using the P2 centrifugal deformation in shape.py, compute
its external potential by direct dm-quadrature, and extract J2 from the
pole/equator potential difference:

    Phi(r, theta) = -(G M / r) [1 - J2 (R0/r)^2 P2(cos theta) + ...]
    Phi_pole - Phi_eq = (3/2) G M R0^2 J2 / r^3
    =>  J2 = (2/3) (Phi_pole - Phi_eq) r^3 / (G M R0^2)

We compare the extracted J2 to:
  (a) the leading-order figure result  J2 = (3/5) eps_C  (our P2-truncated body),
  (b) the exact uniform-Maclaurin  J2(f)  for the matching flattening.
Because our surface is P2-truncated (not a true ellipsoid), (a) is the target at
O(eps_C); (b) includes the ellipsoid's higher harmonics and agrees to O(eps_C^2).
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gravity.quadrature import mass_grid, potential_at, gravity_at, total_mass  # noqa: E402
from gravity import maclaurin as ml  # noqa: E402
from gravity import shape as shp  # noqa: E402


def extract_J2(xs, dm, R0, G, r):
    """Extract J2 from pole/equator potential difference at radius r."""
    M = total_mass(dm)
    pole = np.array([0.0, 0.0, r])      # cos theta = 1,  P2 = 1
    eq = np.array([r, 0.0, 0.0])        # cos theta = 0,  P2 = -1/2
    phi_p = potential_at(pole, xs, dm, G=G)
    phi_e = potential_at(eq, xs, dm, G=G)
    J2 = (2.0 / 3.0) * (phi_p - phi_e) * r**3 / (G * M * R0**2)
    return J2, M, phi_p, phi_e


def main():
    G, R0 = 1.0, 1.0
    eps_C = 0.05
    rho = 1.0 / ((4.0 / 3.0) * np.pi * R0**3)
    xs, dm = mass_grid(R0, eps_C=eps_C, tidal_terms=[],
                       n_r=28, n_theta=48, n_phi=72, rho=rho)

    # geometric flattening of this P2 figure
    a_eq = R0 * (1.0 + 0.5 * eps_C)
    c_pol = R0 * (1.0 - eps_C)
    f = (a_eq - c_pol) / a_eq
    J2_lead = (3.0 / 5.0) * eps_C          # our P2-figure leading-order result
    J2_maclaurin = ml.J2_uniform_maclaurin(f)

    print(f"oblate P2 figure: eps_C={eps_C}, f={f:.5f}")
    print(f"  J2 leading (3/5 eps_C) = {J2_lead:.6f}")
    print(f"  J2 uniform-Maclaurin   = {J2_maclaurin:.6f}")
    print(f"  (true ellipsoid differs at O(eps_C^2) ~ {eps_C**2:.4f})\n")

    print(" r     J2(extracted)    vs leading       vs Maclaurin")
    J2s = []
    for r in [1.6, 2.0, 2.6, 3.2, 4.0, 5.0]:
        J2, M, _, _ = extract_J2(xs, dm, R0, G, r)
        J2s.append(J2)
        print(f" {r:4.2f}   {J2:+.6f}    "
              f"{J2 - J2_lead:+.2e}     {J2 - J2_maclaurin:+.2e}")

    J2_med = np.median(J2s)
    err_lead = abs(J2_med - J2_lead)
    print(f"\nmedian extracted J2 = {J2_med:.6f}")
    print(f"|J2 - (3/5 eps_C)| = {err_lead:.2e}   (target ~ O(eps_C^2) = {eps_C**2:.2e})")
    ok = err_lead < 2 * eps_C**2 + 1e-3
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    main()
