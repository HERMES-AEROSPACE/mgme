"""Configuration for the 1-D wall-bounded driver (drivers/boltzmann_couette.py):
planar Couette and Fourier flow between two parallel plates.

x is wall-normal (the 1-D physical coordinate); the walls move in y.

Nondimensionalization (the same scheme as the shock driver):
  velocity  c_ref = sqrt(2 k T_ref / m),  T_ref = 273 K (the VHS reference
            temperature: the cross section is sigma_ref = pi d_ref^2 at T_ref,
            which is what collide()'s sigma_coeff_hat assumes)
  density   n_ref = the mean gas density (the shock uses the freestream n1)
  length    lambda_ref = 1 / (n_ref sigma_ref)
  time      lambda_ref / c_ref
So T = 1 is 273 K, a velocity of 1 is c_ref (~337 m/s for argon), and the gap
is measured in lambda_ref: Kn_ref = 1 / GAP. lambda_ref is NOT the hard-sphere
or VHS mean free path; the driver prints the VHS one (c_bar / nu, about
lambda_ref / sqrt(2) at T = 1) and the Kn that goes with it. Convert before
comparing with published Couette/Fourier data.
"""

# ---- gas: uniform rest Maxwellian at t = 0 (n = 1 defines n_ref)
GAS = {
    'n0': 1.0,
    'T0': 1.0,
    'omega': 1.0,      # VHS exponent: 1.0 pseudo-Maxwell, 0.5 hard sphere, 0.81 argon
    'alpha': 1.0,      # VSS scattering exponent (1 = isotropic, VHS)
}

# ---- walls. kind: 'specular', 'diffuse' or 'maxwell' (needs alpha, the
# accommodation coefficient). T_w and u_w (wall velocity in y) are used by
# diffuse and maxwell walls. Couette: equal T_w, opposite u_w. Fourier:
# u_w = 0, different T_w.
WALLS = {
    'left':  {'kind': 'diffuse', 'T_w': 1.0, 'u_w': -0.5},
    'right': {'kind': 'diffuse', 'T_w': 1.0, 'u_w': +0.5},
}

# ---- physical space: N interior cells across the gap, plus one ghost cell at
# each end. The walls sit on the ghost/interior faces at x = 0 and x = GAP.
PHYS_SPACE = {
    'gap': 10.0,          # in lambda_ref (Kn_ref = 0.1)
    'num_cells': 50,
}

# ---- velocity space. Symmetric in vx (the wall BC needs a vx-mirror-symmetric
# partition). Size the box to the hottest wall/gas temperature: cx to
# ~5 sqrt(T_max), cy to |u_w| + ~5 sqrt(T_max).
VELOCITY_SPACE = {
    'cx_range': (-5.0, 5.0),
    'cy_range': (-6.0, 6.0),
    'cz_range': (-5.0, 5.0),
}

# ---- fixed vx partition: interior cuts, mirror-symmetric, must include 0.
# [0.0] is two groups, the Lees two-stream ansatz; it is exact in the
# free-molecular limit.
PARTITION = {
    'vx_cuts': [-1.0, 0.0, 1.0],
}

SIMULATION_PARAMS = {
    'collisions': 'mc',   # 'mc' (collide()), 'slab' (network; Fourier only) or 'off' (free-molecular)
    'n_coll': 10000,
    'n_fine': 30,         # per-axis sample nodes per group (collide()'s partners)
    'n_sigma': 4.0,       # sample window, group thermal speeds
    'cfl': 0.5,           # dt = cfl * min(collision time, dx / max|vx|)
    't_end': 200.0,
    'theta': 1.0,         # KT minmod limiter
    'flux': 'upwind',     # interior flux: 'upwind' (per group) or 'kt' (Rusanov,
                          # global a = max|vx|). Measured Kn 0.1 4g: KT's dissipation
                          # carried 7% of the shear at the wall, upwind 2.3%.
    'rho_floor': 1e-5,    # per-(cell, group) fit density floor
    'ic': 'rest',         # 'rest' (uniform Maxwellian at rest) or 'linear'
                          # (uy linear between the wall velocities; shortens the transient)
    'output_every': 100,  # steps between dumps / history samples
    'n_jobs': 32,         # joblib workers for the per-cell collide (MGME_NJOBS overrides)
}
