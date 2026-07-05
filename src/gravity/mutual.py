"""Mutual two-body figure coupling  P = G . S  on the pair (A, B).

Both bodies are massive and both deform:
  A : oblate from its own rotation (eps_CA, axis = z)  +  tidal bulge from B,
      the bulge pointing along the instantaneous line of centres to B.
  B : oblate from its own independent fast rotation (eps_CB, axis = B's spin
      axis, here taken along z for the baseline)  +  tidal bulge from A, pointing
      back along the line of centres to A.  Equilibrium tide (no lag, no
      dissipation): the bulge is always aligned with the perturber.

The relative acceleration  r_ddot = a_B - a_A  is computed by direct dm-quadrature
of BOTH deformed figures:

    a_B = G[rho_A]( r_B )            (A's deformed field at B's centre)
    a_A = G[rho_B]( 0 )              (B's deformed field at A's centre)

with the grids rebuilt each evaluation so the tidal bulges track the motion
(the figure operator P closed with the shape operator S). B's own deformation
does not net-force B's own CoM, so a_B uses A's field only (B's finite extent
samples only A's tidal gradient, an O(R_B/D)^2 correction we neglect, as for a
small body). The back-reaction a_A uses B's *deformed* field, so B's tidal and
rotational figure enters the relative orbit through a_A. This is the faithful
realisation of the user's "both have gravity, both deform, far side / near side
differ -> orbit shifts each closest approach."
"""
from __future__ import annotations

import numpy as np

from .quadrature import mass_grid, gravity_at, total_mass


def _A_tidal_eps(M_A, M_B, R_A, D):
    return 0.5 * (M_B / M_A) * (R_A / D) ** 3


def _B_tidal_eps(M_A, M_B, R_B, D):
    return 0.5 * (M_A / M_B) * (R_B / D) ** 3


class MutualSystem:
    def __init__(self, G, M_A, R_A, eps_CA, M_B, R_B, eps_CB,
                 gridA=(16, 28, 40), gridB=(12, 20, 28),
                 mutual=True, A_tide=True, B_oblate=True, B_tide=True,
                 B_spin_axis=(0.0, 0.0, 1.0)):
        self.G = G
        self.M_A, self.R_A, self.eps_CA = M_A, R_A, eps_CA
        self.M_B, self.R_B, self.eps_CB = M_B, R_B, eps_CB
        self.gridA, self.gridB = gridA, gridB
        self.A_tide, self.B_oblate, self.B_tide = A_tide, B_oblate, B_tide
        self.B_spin = np.asarray(B_spin_axis, dtype=float)
        self.B_spin = self.B_spin / np.linalg.norm(self.B_spin)
        self.mutual = mutual
        # uniform densities
        self.rho_A = M_A / ((4.0 / 3.0) * np.pi * R_A**3)
        self.rho_B = M_B / ((4.0 / 3.0) * np.pi * R_B**3)
        self.mu = G * (M_A + M_B)

    # -- grid builders ---------------------------------------------------- #
    def _A_grid(self, r_B):
        D = np.linalg.norm(r_B)
        n = r_B / D
        tidal = []
        if self.A_tide and self.mutual:
            tidal.append((_A_tidal_eps(self.M_A, self.M_B, self.R_A, D), n))
        return mass_grid(self.R_A, self.eps_CA, tidal,
                         n_r=self.gridA[0], n_theta=self.gridA[1],
                         n_phi=self.gridA[2], rho=self.rho_A)

    def _B_grid(self, r_B):
        """B's deformed grid, returned centred at B's position r_B (inertial)."""
        D = np.linalg.norm(r_B)
        n = r_B / D                       # A -> B direction
        toward_A = -n                     # from B toward A
        # express the tidal direction in B's body frame (B spin axis = z by
        # default; if B's spin axis is inclined we rotate into the body frame).
        if abs(np.dot(self.B_spin, [0, 0, 1.0]) - 1.0) < 1e-9:
            tidal_dir_body = toward_A
            eps_C_body = self.eps_CB
        else:
            # rotate inertial -> B body frame so that B's spin axis maps to z
            Rmat = _rot_to_z(self.B_spin)
            tidal_dir_body = Rmat @ toward_A
            eps_C_body = self.eps_CB
        tidal = []
        if self.B_tide and self.mutual:
            eps_T = _B_tidal_eps(self.M_A, self.M_B, self.R_B, D)
            tidal.append((eps_T, tidal_dir_body))
        eps_C = eps_C_body if self.B_oblate else 0.0
        xs_local, dm_B = mass_grid(self.R_B, eps_C, tidal,
                                   n_r=self.gridB[0], n_theta=self.gridB[1],
                                   n_phi=self.gridB[2], rho=self.rho_B)
        # rotate body-frame grid back to inertial if B spin is inclined
        if abs(np.dot(self.B_spin, [0, 0, 1.0]) - 1.0) >= 1e-9:
            Rmat = _rot_to_z(self.B_spin)
            xs_local = xs_local @ Rmat.T
        xs_B = xs_local + r_B             # translate to B's position
        return xs_B, dm_B

    # -- relative acceleration ------------------------------------------- #
    # The relative coordinate r = r_B - r_A obeys (reduced-mass Lagrangian)
    #   r_ddot = -G mu r/r^3 + g_fig_A(r) * mu/M_A - g_fig_B(-r) * mu/M_B
    # where mu = M_A + M_B and g_fig_* are the FIGURE-ONLY (non-point-mass)
    # fields. In terms of the full grid fields this is
    #   r_ddot = g_A_at_B*(mu/M_A) - g_B_at_A*(mu/M_B) + G*mu*r/|r|^3
    # The (mu/M_A) and (mu/M_B) factors are the recoil (Newton 3rd-law)
    # enhancement of each body's figure on the relative orbit; they vanish
    # (->1) in the test-particle limit M_B -> 0, recovering E3.
    def _renorm(self, g, M_grid, M_true, r_B, D):
        """Remove the grid's monopole error: replace G*M_grid*r/D^3 with G*M_true*r/D^3."""
        return g + self.G * (M_grid - M_true) * r_B / D**3

    def accel(self, r_B):
        G = self.G
        mu = self.M_A + self.M_B
        D = np.linalg.norm(r_B)
        xs_A, dm_A = self._A_grid(r_B)
        M_A_grid = total_mass(dm_A)
        g_A_at_B = gravity_at(r_B, xs_A, dm_A, G=G)              # a_B from A
        g_A_at_B = self._renorm(g_A_at_B, M_A_grid, self.M_A, r_B, D)
        if not self.mutual:
            g_B_at_A = G * self.M_B * r_B / D**3
        else:
            xs_B, dm_B = self._B_grid(r_B)
            M_B_grid = total_mass(dm_B)
            g_B_at_A = gravity_at(np.zeros(3), xs_B, dm_B, G=G)   # a_A from B fig
            g_B_at_A = self._renorm(g_B_at_A, M_B_grid, self.M_B, -r_B, D)
        return (g_A_at_B * (mu / self.M_A)
                - g_B_at_A * (mu / self.M_B)
                + G * mu * r_B / D**3)

    # -- baseline: A oblate, B point mass (no B figure, no A tide) ------- #
    def baseline_accel(self, r_B):
        return self.accel(r_B)   # mutual=False path in accel() handles point B


def _rot_to_z(spin):
    """Rotation matrix mapping inertial frame -> frame whose z-axis is `spin`."""
    sx, sy, sz = spin
    s = np.sqrt(sx * sx + sy * sy + sz * sz)
    # rotate about axis (spin x z) by angle acos(sz/s)
    if abs(sz - 1.0) < 1e-12:
        return np.eye(3)
    if abs(sz + 1.0) < 1e-12:
        return np.diag([1.0, -1.0, -1.0])
    axis = np.cross(spin, [0, 0, 1.0])
    axis = axis / np.linalg.norm(axis)
    ang = np.arccos(np.clip(sz, -1.0, 1.0))
    c, s_ = np.cos(ang), np.sin(ang)
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + s_ * K + (1 - c) * (K @ K)


def integrate_verlet(accel_fn, r0, v0, T_total, dt):
    """Velocity-Verlet with a position-dependent (grid-rebuilding) force."""
    r = np.array(r0, dtype=float)
    v = np.array(v0, dtype=float)
    nsteps = int(np.ceil(T_total / dt))
    dt = T_total / nsteps
    ts, rs, vs = [], [], []
    a = accel_fn(r)
    for k in range(nsteps + 1):
        ts.append(k * dt)
        rs.append(r.copy())
        vs.append(v.copy())
        if k == nsteps:
            break
        v_half = v + 0.5 * dt * a
        r_new = r + dt * v_half
        a_new = accel_fn(r_new)
        v = v_half + 0.5 * dt * a_new
        r, a = r_new, a_new
    return np.array(ts), np.array(rs), np.array(vs)
