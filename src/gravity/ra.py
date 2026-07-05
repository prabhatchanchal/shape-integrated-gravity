"""The Extended Newton operator र and the figure coupling constant प.

We define a new gravitational operator that generalises Newton's point-mass
force law to finite, rotating, deformable bodies. The kernel 1/r^2 is
unchanged — the extension is in the NON-LOCAL evaluation over the
self-consistently deformed volume, closed by the figure operator Pop = G∘S.

DEFINITIONS
-----------

1. Figure coupling constant प (Devanagari "pa"):

       प = R_A / a        (dimensionless; ratio of body radius to orbital scale)

   This is the FUNDAMENTAL new coupling constant. All figure corrections to
   Newton's laws vanish as प → 0 (point-mass limit). Classical Newton/Kepler
   is recovered exactly at प = 0.

   Physical regimes:
     प ~ 0.004  (Sun–Mercury)     → negligible (point-mass limit)
     प ~ 0.02   (Earth–Moon)      → small (J2 only)
     प ~ 0.17   (Jupiter–Io)      → significant (mutual figure matters)
     प ~ 0.36   (close binary)    → large (this paper's regime)

2. Extended Newton operator र (Devanagari "ra"):

       र[ρ_A, ρ_B](r) := G_N ∫∫_{V_A,V_B} ρ_A(r') ρ_B(r'') (r'-r'')/|r'-r''|^3 d^3r' d^3r''

   with V_A, V_B = S[ρ] (equipotential shapes). This replaces

       F_Newton = -G_N M_A M_B / r^2  r̂

   with the full two-body volume integral. The 1/r^2 kernel is preserved.

3. Effective force law (expansion in प):

       F_र = F_Newton × [1 + प^2 f_J2(θ) + प^3 f_tide(θ,φ; q, ε_T) + ...]

   where the प^2 term is the known J2 quadrupole, and the प^3+ terms are the
   mutual figure corrections — the novel contribution of this work.

4. Kepler-law deviation operators:

       𝒦₁  (Law I — ellipse precession):
            ω(t) = ω_0 + [ω̇_J2 + ω̇_र] t
            ω̇_र / ω̇_J2 ~ C₁ प^p q^m   (beyond-J2 enhancement)

       𝒦₂  (Law II — angular momentum):
            dh/dt = τ_figure ≠ 0
            Δh/h ~ C₂ प^p'                (non-central tidal torque)

       𝒦₃  (Law III — period):
            n = n_Kep × [1 + δ_J2(प²) + δ_र(प³,...)]
            Δn/n_Kep ~ C₃ प^p''           (mean-motion shift)

   Each operator maps the figure state (ρ, ∂V) to the corresponding Kepler-law
   deviation. They are all derived from the single operator र.

5. Limiting behaviour:

       प → 0  (point masses):  र → F_Newton,  𝒦_i → 0  (Kepler exact)
       प small (J2 only):     र ≈ F_Newton + J2 correction
       प finite (this work):  र includes mutual deformation (all 3 laws modified)

NUMERICAL VERIFICATION (from E11)
---------------------------------
  प = R_A / a,  fixed e=0.2, i=30°, q=M_B/M_A=0.3:

    प=0.42:  Δω_र = 7.44 deg/orbit  (beyond-J2)
    प=0.36:  Δω_र = 3.48 deg/orbit
    प=0.31:  Δω_र = 1.89 deg/orbit
    प=0.28:  Δω_र = 1.14 deg/orbit
    प=0.25:  Δω_र = 0.75 deg/orbit

  Power-law fit:  Δω_र ∝ प^(4.49)

  The प^4.5 scaling is consistent with the tidal mechanism:
    ε_T ∝ (R_A/a)^3  (tidal deformation amplitude)
    precession ∝ ε_T × (R_A/a)^2  (J2-like rate from tidal bulge)
    => total ∝ प^5   (measured 4.5, slightly lower due to B-body contributions)
"""
from __future__ import annotations

import numpy as np

# --- Constants --- #

# The figure coupling constant प (Devanagari "pa")
#   प = R_A / a
# This is the single fundamental parameter controlling the strength of
# all figure-mediated corrections to Newton's laws.
#
# Physical regimes:
#   प ~ 0.004  (Mercury/Sun)  → negligible
#   प ~ 0.02   (Moon/Earth)   → small
#   प ~ 0.17   (Io/Jupiter)   → significant
#   प ~ 0.4    (close binary) → large (this paper)


def figure_coupling_constant(R_A, a):
    """प = R_A / a — the fundamental figure coupling constant."""
    return R_A / a


# --- Operator definitions (symbolic) --- #
# These are stated as mathematical definitions; the numerical realisation
# is in quadrature.py (volume integral) and mutual.py (two-body coupling).

def extended_newton_operator():
    """र[ρ_A, ρ_B](r) — the Extended Newton operator.

    Replaces F_Newton = -G M_A M_B / r^2 with the full volume integral
    over both deformed bodies. The 1/r^2 kernel is preserved.

        र = G_N ∫∫ ρ_A(r') ρ_B(r'') (r'-r'') / |r'-r''|^3 d^3r' d^3r''

    with V_A, V_B = S[ρ] (equipotential shapes from the shape operator).

    Expansion in प = R_A / a:

        र / F_Newton = 1 + प^2 f_J2(θ) + प^3 f_tide(θ,φ; q, ε_T) + O(प^4)

    The प^2 term is the classical J2 quadrupole.
    The प^3+ terms are the mutual figure corrections (novel).
    """
    return {
        "symbol": "र",
        "name": "Extended Newton operator",
        "kernel": "1/r^2 (unchanged)",
        "definition": "G ∫∫ ρ_A ρ_B (r'-r'')/|r'-r''|^3 d^3r' d^3r''",
        "expansion": "1 + प^2 f_J2 + प^3 f_tide + O(प^4)",
        "limit_pa0": "F_Newton (classical, point masses)",
    }


def kepler_deviation_operators():
    """The three Kepler-law deviation operators 𝒦₁, 𝒦₂, 𝒦₃.

    Each maps the figure state to the corresponding Kepler-law deviation.
    All are derived from the single operator र.
    """
    return {
        "K1": {
            "symbol": "𝒦₁",
            "name": "Ellipse precession operator (Law I)",
            "definition": "ω(t) = ω_0 + (ω̇_J2 + ω̇_र) t",
            "scaling": "Δω_र / ω̇_J2 ~ C₁ प^p q^m",
            "measured_exponent": 4.49,
        },
        "K2": {
            "symbol": "𝒦₂",
            "name": "Angular momentum operator (Law II)",
            "definition": "dh/dt = τ_figure ≠ 0",
            "scaling": "Δh/h ~ C₂ प^p'",
            "note": "Non-central tidal forces break h conservation",
        },
        "K3": {
            "symbol": "𝒦₃",
            "name": "Period operator (Law III)",
            "definition": "n = n_Kep × [1 + δ_J2(प²) + δ_र(प³,...)]",
            "scaling": "Δn/n_Kep ~ C₃ प^p''",
            "note": "Figure interaction shifts the mean motion",
        },
    }


def main():
    print("=" * 72)
    print("EXTENDED NEWTON OPERATOR र  (ra.py)")
    print("=" * 72)

    ra = extended_newton_operator()
    print(f"\n  Symbol:     {ra['symbol']}")
    print(f"  Name:       {ra['name']}")
    print(f"  Kernel:     {ra['kernel']}")
    print(f"  Definition: {ra['definition']}")
    print(f"  Expansion:  {ra['expansion']}")
    print(f"  प → 0:      {ra['limit_pa0']}")

    Ks = kepler_deviation_operators()
    print(f"\n  Kepler-law deviation operators:")
    for key, K in Ks.items():
        print(f"\n    {K['symbol']}  — {K['name']}")
        print(f"      {K['definition']}")
        print(f"      Scaling: {K['scaling']}")
        if "measured_exponent" in K:
            print(f"      Measured: प^{K['measured_exponent']}")
        if "note" in K:
            print(f"      Note: {K['note']}")

    # प for known systems
    print(f"\n  Figure coupling constant प = R_A / a for known systems:")
    systems = [
        ("Sun–Mercury", 6.957e8, 0.387 * 1.496e11),
        ("Jupiter–Io", 7.149e7, 5.9 * 7.149e7),
        ("Earth–Moon", 6.371e6, 3.844e8),
        ("E4 binary", 1.0, 2.8),
        ("E8 Jupiter+moon", 1.0, 6.0),
    ]
    for name, R, a in systems:
        pa = figure_coupling_constant(R, a)
        print(f"    {name:25s}  प = {pa:.4e}")
        if pa < 0.01:
            print(f"      → negligible (point-mass limit)")
        elif pa < 0.1:
            print(f"      → small (J2 dominant)")
        else:
            print(f"      → large (mutual figure correction significant)")

    print(f"\n  The classical Newton/Kepler theory is the प = 0 limit of र.")
    print(f"  For प ≳ 0.1, the mutual figure operator र predicts corrections")
    print(f"  to ALL THREE Kepler laws simultaneously — a genuinely extended")
    print(f"  two-body problem.")


if __name__ == "__main__":
    main()
