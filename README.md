# Shape-Integrated Gravity of Mutually-Deforming Rotating Bodies

Research project: a **non-local gravitational figure operator** formalism for the
gravity of rotating, centrifugally+tidally deformed bodies, applied to the
mutual two-body problem with an inclined orbit, measuring the periapsis shift
(apsidal precession) beyond the point-mass and J2 approximations.

## The new operator

The textbook writes gravity pointwise as `nabla^2 Phi = 4 pi G rho` and collapses
a body to a point mass `Phi = -GM/r`. Collapsing the mass throws away the **shape**.
We instead keep the **non-local gravity figure operator**

    G[rho](r) := G integral_{V[rho]} rho(r') (r - r') / |r - r'|^3  d^3 r'

acting on the full density field over its **actual deformed support**, and close
the system with a **shape-equilibrium operator** `S` (surface = equipotential of
self-gravity + centrifugal + tidal) into the coupled fixed-point operator
`P = G composed with S` on the `(rho, boundary V)` pair. The 1/r^2 kernel is
preserved; nothing in Newtonian gravity is modified. The contribution is the
operator formalism, the mutual two-body coupling, and the beyond-J2 periapsis
shift measured numerically by direct `dm`-element integration.

## Layout

- `src/gravity/`        - operator/shape/quadrature/orbit modules (SymPy + NumPy/SciPy)
- `experiments/`        - E1..E8 numerical experiments producing figures
- `figures/`            - generated plots
- `paper/`              - LaTeX draft

## Environment

    /opt/homebrew/bin/python3.12 -m venv venv
    venv/bin/pip install -r requirements.txt
    venv/bin/python -m gravity.<module>   (run experiments from repo root)

## Experiments

- E1 sphere -> exact 1/r^2            (validates the dm quadrature)
- E2 oblate spheroid -> analytic J2   (validates shape integration)
- E3 inclined orbit -> recovers J2 apsidal precession formula
- E4 mutual deformation -> periapsis shift beyond J2 (the novel result)
- E5 precessing rosette orbit visualization
- E6 dm-grid convergence
- E7 Sun-Mercury real scale (anchor + GR-honesty benchmark; Newtonian-only term)
- E8 close-massive system (where the mutual-deformation shift is large)
