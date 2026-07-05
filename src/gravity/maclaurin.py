"""Maclaurin spheroid reference (equilibrium oblate rotating fluid body).

A uniform-density body of mass M and equatorial radius a, rotating at angular
speed Omega about z, has an equilibrium oblate figure (Maclaurin spheroid) with
polar radius c < a. We use this as the exact reference against which the
leading-order (eps_C) centrifugal deformation in shape.py is checked, and to
extract the textbook J2 we must recover in the operator limit.

Key relations (uniform density):
  eccentricity e = sqrt(1 - c^2/a^2)
  flattening  f = (a - c)/a, and to leading order e^2 ~ 2 f
  J2 = (1/5) e^2 - (5/14) e^4 + ...        (uniform Maclaurin, zonal harmonic)
       also  J2 = (C - A) / (M a^2)        (C, A = polar/equatorial MoI)
  Maclaurin rotation law:
       Omega^2 / (pi G rho) = 2 sqrt(1-e^2) / e^3 * (1 - e^2)^(1/2)
                              * [ (3 - 2 e^2) * asin(e)/e - 3 (1 - e^2) ]
  (See e.g. Tassoul, "Theory of Rotating Stars", or Chandrasekhar 1969.)

This module is intentionally lightweight: it gives the exact J2(f) we expect the
shape-integral numerics to match, and the Maclaurin Omega<->e relation used to
set eps_C self-consistently. No new physics here --- it is the known benchmark.
"""
from __future__ import annotations

import numpy as np


def flattening_to_e2(f):
    """Eccentricity squared vs. flattening f=(a-c)/a for an oblate spheroid."""
    # c = a (1 - f)  ->  e^2 = 1 - (c/a)^2 = 1 - (1 - f)^2
    return 1.0 - (1.0 - f) ** 2


def J2_uniform_maclaurin(f):
    """J2 of a uniform Maclaurin spheroid as a function of flattening f.

    Exact for the quadrupole of a uniform oblate ellipsoid:
        J2 = (1/5) e^2 - (5/14) e^4 + (3/7) e^6 - ...
    We keep terms through e^6 (more than enough for the small flattenings used).
    """
    e2 = flattening_to_e2(f)
    e4 = e2 * e2
    e6 = e4 * e2
    return (1.0 / 5.0) * e2 - (5.0 / 14.0) * e4 + (3.0 / 7.0) * e6


def eps_C_from_flattening(f):
    """The centrifugal amplitude eps_C in shape.py that reproduces flattening f.

    shape.py uses delta_C = - eps_C P2(cos theta), so the polar radius is
    R_pol = R0 (1 - eps_C * 1) = R0 (1 - eps_C)
    and the equatorial radius is R0 (1 - eps_C * (-1/2)) = R0 (1 + eps_C/2).
    Hence a - c = R0(1 + eps_C/2) - R0(1 - eps_C) = (3/2) R0 eps_C, and
    f = (a - c)/a ~ (3/2) eps_C / (1 + eps_C/2) ~ (3/2) eps_C to leading order.
    """
    return (2.0 / 3.0) * f


def flattening_from_eps_C(eps_C):
    """Inverse of eps_C_from_flattening (leading order)."""
    return (3.0 / 2.0) * eps_C


def maclaurin_omega2(e, G, rho):
    """Dimensionless Omega^2/(pi G rho) for a Maclaurin spheroid of ecc. e.

    Omega^2 / (pi G rho) =
        (2 sqrt(1-e^2) / e^3) * sqrt(1-e^2) * [ (3 - 2e^2) asin(e)/e - 3(1-e^2) ]
    Returns Omega^2 (not the ratio) given G and rho.
    """
    if e <= 0:
        return 0.0
    s = np.sqrt(1.0 - e * e)
    bracket = (3.0 - 2.0 * e * e) * np.arcsin(e) / e - 3.0 * (1.0 - e * e)
    ratio = (2.0 * s / e**3) * s * bracket
    return ratio * np.pi * G * rho


def mean_density(M, a):
    """Mean density of a spheroid: M / (4/3 pi a^2 c). c = a(1-f); uses a as scale."""
    # caller supplies a (=R0 scale); for a sphere c=a. We expose this as a helper;
    # exact mean density needs c too, but for setting eps_C we only need a rough
    # rho so the Maclaurin law is self-consistent at leading order.
    return M / ((4.0 / 3.0) * np.pi * a**3)
