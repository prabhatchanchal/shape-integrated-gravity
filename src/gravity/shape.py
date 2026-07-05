"""Deformed-body surface parametrization.

A body is modelled as a deformed sphere whose boundary is

    R(theta, phi) = R0 * (1 + delta(theta, phi))

where delta is small. delta is built from:
  - a centrifugal (zonal P2) flattening about the body's own spin axis
  - a tidal P2 bulge along the instantaneous line of centres to the perturber

We work in the body's co-rotating body frame: z along the body's spin axis.
The centrifugal part is static in this frame; the tidal part is oriented by the
instantaneous direction to the perturber (equilibrium tide, no lag).

This module provides both SymPy (symbolic) and NumPy (numeric) realisations so
the same shape definition feeds the operator algebra and the quadrature.
"""
from __future__ import annotations

import numpy as np

try:
    import sympy as sp
    _HAVE_SYMPY = True
except Exception:
    _HAVE_SYMPY = False


# --------------------------------------------------------------------------- #
# Dimensionless flattening amplitudes (small-parameter form)
# --------------------------------------------------------------------------- #
# For a uniform body of mean radius R0, mass M, spinning at angular speed Omega
# about z, the centrifugal-to-self-gravity ratio at the equator is
#   q := Omega^2 R0^3 / (G M)        (dimensionless)
# The gravity-equilibrium (zero-rigidity) surface gives, to leading order, a
# zonal P2 deformation
#   delta_C(theta) = - eps_C * P2(cos theta),   eps_C = (1/2) q
# (negative at the poles (cos theta = +-1, P2=1) => R shrinks at poles => oblate;
#  positive at equator (cos theta = 0, P2 = -1/2) => R grows => bulge.)
# This is the leading term of the Maclaurin equilibrium; see maclaurin.py for the
# exact relation and the higher-order corrections we recover symbolically.
#
# The equilibrium tide raised by an external perturber of mass Mp at distance D
# along direction n_hat has, to leading order, a P2(along n_hat) deformation
#   delta_T = + eps_T * P2(cos psi),   eps_T = (1/2) (Mp/M) (R0/D)^3
# (positive along the line of centres => two-sided tidal bulge; psi = angle to
#  n_hat). eps_T is the standard tidal "height" amplitude in the fluid limit.


def centrifugal_amplitude(M, R0, Omega, G=1.0):
    """eps_C = (1/2) q  with q = Omega^2 R0^3 / (G M)."""
    q = Omega * Omega * R0**3 / (G * M)
    return 0.5 * q


def tidal_amplitude(M, Mp, R0, D, G=1.0):
    """eps_T = (1/2) (Mp/M) (R0/D)^3."""
    return 0.5 * (Mp / M) * (R0 / D) ** 3


def P2(x):
    """Legendre P2(x) = (3 x^2 - 1)/2, numeric or symbolic (works for both)."""
    return (3.0 * x * x - 1.0) / 2.0


# --------------------------------------------------------------------------- #
# Numeric surface (used by quadrature.py)
# --------------------------------------------------------------------------- #
def surface_R(theta, phi, R0, eps_C, tidal_terms):
    """Numeric boundary radius R(theta, phi).

    theta : colatitude from body spin axis (z)
    phi   : longitude in body frame
    R0    : mean radius
    eps_C : centrifugal flattening amplitude (zonal, about z)
    tidal_terms : list of (eps_T, n_hat) with n_hat a unit 3-vector giving the
                  direction to the perturber in the body frame. Each contributes
                  eps_T * P2(cos psi) with psi the angle to n_hat.

    The combined deformation is kept to leading order (linear in eps). Because
    the tidal bulge is an equilibrium (no-lag) figure it is taken to point at the
    perturber instantaneously; orientation is supplied by the caller through
    n_hat, so no time dependence lives here.
    """
    ct = np.cos(theta)
    delta = -eps_C * P2(ct)
    for eps_T, n_hat in tidal_terms:
        # cos psi = n_hat . r_hat(theta, phi)
        nx, ny, nz = n_hat
        rhat_x = np.sin(theta) * np.cos(phi)
        rhat_y = np.sin(theta) * np.sin(phi)
        rhat_z = ct
        cos_psi = nx * rhat_x + ny * rhat_y + nz * rhat_z
        delta = delta + eps_T * P2(cos_psi)
    return R0 * (1.0 + delta)


# --------------------------------------------------------------------------- #
# Symbolic surface (used by operators.py)
# --------------------------------------------------------------------------- #
def symbolic_surface():
    """Return SymPy symbols and the symbolic boundary R(theta, phi).

    Returns
    -------
    syms : dict of symbols  (R0, theta, phi, eps_C, eps_T, psi)
    R    : sympy expression for R(theta, phi)  (one tidal term, angle psi)
    """
    if not _HAVE_SYMPY:
        raise RuntimeError("sympy is required for the symbolic surface")
    R0, theta, phi = sp.symbols("R0 theta phi", positive=True)
    eps_C, eps_T = sp.symbols("eps_C eps_T")
    psi = sp.Symbol("psi")  # angle from spin axis to perturber (tidal axis)
    P2c = (3 * sp.cos(theta) ** 2 - 1) / 2
    # tidal axis direction expressed via psi (perturber in the x-z plane, no loss
    # of generality by azimuthal symmetry of the centrifugal part):
    # cos_psi = sin(theta)cos(phi) sin(psi) + cos(theta) cos(psi)
    cos_psi = sp.sin(theta) * sp.cos(phi) * sp.sin(psi) + sp.cos(theta) * sp.cos(psi)
    P2t = (3 * cos_psi**2 - 1) / 2
    R = R0 * (1 - eps_C * P2c + eps_T * P2t)
    syms = dict(R0=R0, theta=theta, phi=phi, eps_C=eps_C, eps_T=eps_T, psi=psi)
    return syms, R
