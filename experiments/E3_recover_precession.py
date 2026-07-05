"""E3 - Recover the J2 apsidal precession formula from the figure-integral force.

We build an oblate primary A as a dm-grid, define the force on the secondary B
as the direct gravity of that grid (no point-mass collapse, no multipole
expansion), integrate an inclined eccentric orbit, extract the osculating
elements, and measure the periapsis precession rate d omega/dt and the nodal
rate d Omega/dt. We compare to the textbook J2 secular rates

    d omega  /dt =  (3/4) n J2 (R0/p)^2 (5 cos^2 i - 1)
    d Omega_n/dt = -(3/2) n J2 (R0/p)^2 cos i

with J2 = (3/5) eps_C (the leading-order figure result verified in E2) and
p = a (1 - e^2), n = sqrt(mu / a^3).  Agreement confirms the operator formalism
reproduces the known limit -> credibility for the beyond-J2 study in E4.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gravity.quadrature import mass_grid, gravity_at, total_mass  # noqa: E402
from gravity import orbit as orb  # noqa: E402


def main():
    G, R0 = 1.0, 1.0
    eps_C = 0.05
    rho = 1.0 / ((4.0 / 3.0) * np.pi * R0**3)
    xs, dm = mass_grid(R0, eps_C=eps_C, tidal_terms=[],
                       n_r=18, n_theta=32, n_phi=44, rho=rho)
    M = total_mass(dm)
    mu = G * M
    J2 = (3.0 / 5.0) * eps_C

    a_orb, e_orb, inc = 3.5, 0.25, np.radians(30.0)
    p = a_orb * (1.0 - e_orb**2)
    n_motion = np.sqrt(mu / a_orb**3)
    T = 2.0 * np.pi / n_motion
    # analytic J2 secular rates
    dw_an = 0.75 * n_motion * J2 * (R0 / p) ** 2 * (5 * np.cos(inc) ** 2 - 1)
    dO_an = -1.5 * n_motion * J2 * (R0 / p) ** 2 * np.cos(inc)

    r0, v0 = orb.kepler_init(a_orb, e_orb, inc,
                             Omega_node=np.radians(10.0), omega=0.0, mu=mu)

    soft = 1e-4
    def force(r):
        return gravity_at(r, xs, dm, G=G, softening=soft)

    n_orbits = 12
    traj = orb.integrate(force, r0, v0, mu, n_orbits * T, dt=T / 600)
    dw, dOm, w, Om = orb.precession_rate(traj)

    print(f"oblate primary: M={M:.5f}, eps_C={eps_C}, J2(fig)=(3/5)eps_C={J2:.5f}")
    print(f"orbit: a={a_orb} R0, e={e_orb}, i={inc:.3f} rad, p={p:.4f}, T={T:.3f}")
    print(f"integrated {n_orbits} orbits, {len(traj['t'])} samples\n")
    print(f"            measured        analytic        ratio")
    print(f"d omega/dt  {dw:+.6e}   {dw_an:+.6e}   {dw/dw_an:.4f}")
    print(f"d Omega/dt  {dOm:+.6e}   {dO_an:+.6e}   {dOm/dO_an:.4f}")
    print(f"\nperiapsis shift per orbit = {dw*T:+.5f} rad = {np.degrees(dw*T):+.3f} deg")
    print(f"  (analytic {np.degrees(dw_an*T):+.3f} deg)")

    ok = abs(dw / dw_an - 1.0) < 0.05 and abs(dOm / dO_an - 1.0) < 0.10
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    main()
