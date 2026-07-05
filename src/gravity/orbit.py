"""Orbit integration driven by a figure-integral force, and osculating-element
extraction to measure periapsis (and node) precession.

The force on the secondary is whatever the caller supplies -- in E3 it is the
field of a precomputed oblate dm-grid (gravity_at); in E4 (mutual) it additionally
includes the secondary's own deformation contribution to the mutual potential
gradient. The integrator is integrator-agnostic to the force; it only needs
a(r) -> acceleration.

Osculating elements are computed from the state vector so that the argument of
periapsis omega (measured from the ascending node, in the orbital plane) and the
node Omega can be tracked separately -- this isolates the apsidal (periapsis)
precession, which is the quantity the J2 formula predicts.
"""
from __future__ import annotations

import numpy as np


def osculating_elements(rvec, vvec, mu):
    """Return (a, e, i, Omega_node, omega, nu) from state vectors."""
    r = np.asarray(rvec, dtype=float)
    v = np.asarray(vvec, dtype=float)
    rmag = np.linalg.norm(r)
    vmag = np.linalg.norm(v)
    h = np.cross(r, v)
    hmag = np.linalg.norm(h)
    n = np.cross([0.0, 0.0, 1.0], h)            # node vector
    nmag = np.linalg.norm(n)
    evec = np.cross(v, h) / mu - r / rmag
    e = np.linalg.norm(evec)
    energy = 0.5 * vmag * vmag - mu / rmag
    a = -mu / (2.0 * energy) if energy < 0 else np.inf
    inc = np.arccos(np.clip(h[2] / hmag, -1.0, 1.0))
    # node longitude (undefined if i=0; our orbits are inclined)
    if nmag > 1e-12:
        Omega_n = np.arctan2(n[1], n[0])
    else:
        Omega_n = 0.0
    # argument of periapsis
    if e > 1e-12 and nmag > 1e-12:
        cos_w = np.dot(n, evec) / (nmag * e)
        sin_w = evec[2] / (e * np.sin(inc)) if np.sin(inc) > 1e-12 else 0.0
        omega = np.arctan2(sin_w, np.clip(cos_w, -1.0, 1.0))
    else:
        omega = 0.0
    # true anomaly
    if e > 1e-12:
        cos_nu = np.dot(evec, r) / (e * rmag)
        sin_nu = np.dot(h, np.cross(evec, r)) / (e * hmag) \
            if hmag > 1e-12 else 0.0
        nu = np.arctan2(sin_nu, np.clip(cos_nu, -1.0, 1.0))
    else:
        nu = 0.0
    return a, e, inc, Omega_n, omega, nu


def _wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def integrate(force, r0, v0, mu, T_total, dt, record_every=1):
    """RK4 integrate ddot r = force(r). Returns dict of time series."""
    r = np.array(r0, dtype=float)
    v = np.array(v0, dtype=float)
    nsteps = int(np.ceil(T_total / dt))
    dt = T_total / nsteps

    ts, rs, vs = [], [], []
    a_s, e_s, i_s, Om_s, w_s = [], [], [], [], []
    for k in range(nsteps + 1):
        t = k * dt
        if k % record_every == 0:
            a, e, i, Om, w, nu = osculating_elements(r, v, mu)
            ts.append(t)
            rs.append(r.copy())
            vs.append(v.copy())
            a_s.append(a)
            e_s.append(e)
            i_s.append(i)
            Om_s.append(Om)
            w_s.append(w)
        # RK4 step
        a1 = force(r)
        k1v = v
        k1r = v
        a2 = force(r + 0.5 * dt * k1r)
        k2v = v + 0.5 * dt * a1
        k2r = v + 0.5 * dt * a1
        a3 = force(r + 0.5 * dt * k2r)
        k3v = v + 0.5 * dt * a2
        k3r = v + 0.5 * dt * a2
        a4 = force(r + dt * k3r)
        k4v = v + dt * a3
        k4r = v + dt * a3
        r = r + (dt / 6.0) * (k1r + 2 * k2r + 2 * k3r + k4r)
        v = v + (dt / 6.0) * (a1 + 2 * a2 + 2 * a3 + a4)
    out = {
        "t": np.array(ts),
        "r": np.array(rs),
        "v": np.array(vs),
        "a": np.array(a_s),
        "e": np.array(e_s),
        "i": np.array(i_s),
        "Omega": np.array(Om_s),
        "omega": np.array(w_s),
    }
    return out


def unwrap_angle(a):
    """Unwrap an angle time series (radians) to a continuous line."""
    out = np.array(a, dtype=float)
    for k in range(1, len(out)):
        out[k] = out[k - 1] + _wrap(out[k] - out[k - 1])
    return out


def precession_rate(traj):
    """Linear-fit slopes of omega(t) and Omega(t) (rad per unit time)."""
    t = traj["t"]
    w = unwrap_angle(traj["omega"])
    Om = unwrap_angle(traj["Omega"])
    dw = np.polyfit(t, w, 1)[0]
    dOm = np.polyfit(t, Om, 1)[0]
    return dw, dOm, w, Om


def kepler_init(a, e, inc, Omega_node, omega, mu):
    """State vector at periapsis (true anomaly 0) for given elements."""
    # periapsis direction in orbital plane = x'_axis after rotations
    # position at nu=0: r = a(1-e) along periapsis direction
    rp = a * (1.0 - e)
    # periapsis direction in inertial frame:
    cosO, sinO = np.cos(Omega_node), np.sin(Omega_node)
    cosi, sini = np.cos(inc), np.sin(inc)
    cosw, sinw = np.cos(omega), np.sin(omega)
    # periapsis unit vector (nu=0 direction):
    rhat = np.array([
        cosO * cosw - sinO * sinw * cosi,
        sinO * cosw + cosO * sinw * cosi,
        sinw * sini,
    ])
    # velocity direction at periapsis (perpendicular, in orbital plane)
    vhat = np.array([
        -cosO * sinw - sinO * cosw * cosi,
        -sinO * sinw + cosO * cosw * cosi,
        cosw * sini,
    ])
    r = rp * rhat
    vp = np.sqrt(mu * (1.0 + e) / (a * (1.0 - e)))
    v = vp * vhat
    return r, v
