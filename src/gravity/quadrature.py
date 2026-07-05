"""Direct `dm`-element quadrature of the gravity figure operator G.

This is the numerical realisation of the user's core idea: do NOT collapse the
body to a point mass; instead fill the deformed volume with mass elements dm and
sum each one's contribution to the field at the evaluation point.

We sample the body in spherical coordinates (r, theta, phi) clipped to the
deformed boundary R(theta, phi) from shape.py, and place point mass elements
dm = rho * dV at the grid centres. The gravitational acceleration at an
external point x is

    g(x) = G_N * sum_i dm_i * (x - x_i) / |x - x_i|^3     (-> integral in limit)

This is a Riemann sum realisation of  G[rho](x). It is deliberately brute-force
and kernel-exact (no multipole expansion), so it serves as the ground truth that
the operator formalism and the J2 analytic limit are checked against.

Quadrature rule: Gauss-Legendre in r (mapped to [0, R(theta,phi)]), uniform in
cos theta, uniform in phi. Convergence is verified in experiment E6.
"""
from __future__ import annotations

import numpy as np

from . import shape as shp


def mass_grid(R0, eps_C, tidal_terms, n_r=16, n_theta=24, n_phi=32, rho=1.0):
    """Build a grid of mass elements filling the deformed body (vectorised).

    Returns
    -------
    xs : (N,3) array of element positions (body frame, z = spin axis)
    dm : (N,)  array of element masses
    """
    # Gauss-Legendre nodes/weights on [0,1] for the radial fraction u
    u, w = np.polynomial.legendre.leggauss(n_r)
    u = 0.5 * (u + 1.0)
    w = 0.5 * w

    # colatitude cells in cos(theta) (so sin theta d theta = d cos theta)
    ct_edges = np.linspace(-1.0, 1.0, n_theta + 1)
    ct = 0.5 * (ct_edges[:-1] + ct_edges[1:])            # (T,)
    d_ct = np.diff(ct_edges)                               # (T,)
    st = np.sqrt(np.clip(1.0 - ct * ct, 0.0, None))
    theta_c = np.arccos(ct)

    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    d_phi = 2.0 * np.pi / n_phi

    CT, PH = np.meshgrid(theta_c, phi, indexing="ij")      # (T,P)
    ST, _ = np.meshgrid(st, phi, indexing="ij")
    CTc, PHc = np.meshgrid(ct, phi, indexing="ij")         # cos theta (T,P)
    SINP, COSP = np.sin(PH), np.cos(PH)

    # boundary radius on the (theta, phi) mesh
    Rb = shp.surface_R(CT, PH, R0, eps_C, tidal_terms)     # (T,P)

    # accumulate over radial nodes: for each u_k, rr = u_k * Rb
    U = u[:, None, None]                                    # (r,1,1)
    RR = U * Rb[None, :, :]                                 # (r,T,P)
    X = RR * ST[None, :, :] * COSP[None, :, :]
    Y = RR * ST[None, :, :] * SINP[None, :, :]
    Z = RR * CTc[None, :, :]
    # dV = r^2 * dr * d(cos theta) * d phi ; dr = Rb * du ; du weight = w_k
    W = w[:, None, None]
    DCT = d_ct[:, None]
    dV = (RR * RR) * (Rb[None, :, :] * W) * (DCT * d_phi)[None, :, :]
    dm_arr = rho * dV

    xs = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
    dm = dm_arr.reshape(-1)
    return xs, dm


def gravity_at(x_eval, xs, dm, G=1.0, softening=0.0):
    """Gravitational acceleration at x_eval, attractive (toward the masses):

        g(x) = G * sum_i dm_i (x_i - x) / |x - x_i|^3
    """
    dx = xs - x_eval[None, :]                 # (N,3) mass relative to field pt
    r2 = np.sum(dx * dx, axis=1) + softening**2
    r3 = r2 * np.sqrt(r2)
    return G * np.sum(dm[:, None] * dx / r3[:, None], axis=0)


def potential_at(x_eval, xs, dm, G=1.0, softening=0.0):
    """Phi(x_eval) = -G * sum_i dm_i / |x_eval - x_i|."""
    dx = x_eval[None, :] - xs
    r = np.sqrt(np.sum(dx * dx, axis=1) + softening**2)
    return -G * np.sum(dm / r)


def total_mass(dm):
    return float(np.sum(dm))


def bounding_radius(R0, eps_C):
    """Largest radius of the deformed body (for 'outside' checks)."""
    # equatorial bulge: R0 (1 + eps_C/2)
    return R0 * (1.0 + 0.5 * abs(eps_C) + 1.0)
