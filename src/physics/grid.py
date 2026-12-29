"""Velocity-space grid helpers shared by the 0-D and 1-D drivers."""
import numpy as np


def midpoints(lo, hi, n):
    """n cell-centre nodes spanning [lo, hi] (equal-weight quadrature nodes).

    Midpoints, NOT linspace endpoints: the maxent weights are summed with
    equal weight, so endpoint nodes make it a rectangle rule. The truncated
    Maxwellian does not vanish at a split-axis slab edge, so that rule carries
    an O(1/n_fine) error in the second moment -> spurious tau_xx downstream.
    """
    h = (hi - lo) / n
    return lo + h * (np.arange(n) + 0.5)


def clipped_sample_window(U_g, lam4, box, n_sigma):
    """Per-axis [lo, hi] sample window for one group's maxent fit: the group
    box `box` = [xlo, xhi, ylo, yhi, zlo, zhi], clipped to u_g +/- n_sigma*v_th.

    v_th = sqrt(-1/lam4) is the thermal speed of the fitted Gaussian (lam4 its
    v^2 multiplier), i.e. the true spread along an axis the box does not cut.
    The group temperature sqrt(T_g) is NOT: it averages in the axes that are
    cut, so a box narrow in vx and vy lost 0.5% of its vz variance at
    n_sigma = 4 and read a false stress. lam4 >= 0: the whole box.

    Returns None when the group is unfittable (non-positive mass, mean outside
    the box, or a degenerate/empty window), else the 6-tuple.

    No wall epsilon is applied, and none is needed as long as the nodes come
    from midpoints(): those are strictly interior to (lo, hi) -- hitting lo
    needs k=-0.5, hitting hi needs k=n-0.5, neither reachable for
    k in [0, n-1] -- and since the groups partition velocity space, the only
    walls touching a group's box are its own lo/hi. So no node can ever land on
    a group wall. That matters because collide.find_group is closed-closed and
    returns the FIRST matching group, so a node exactly on a shared wall would
    route to the LOWER group regardless of which group's weights own it.
    generate_regular_samples used to nudge its window by 1e-10 to dodge exactly
    that, back when the nodes were linspace endpoints. Reintroduce the nudge if
    the nodes ever go back to including their endpoints.

    SHARED DEFINITION -- do not inline a copy. lam[0] is normalized against
    sum(exp(lam.phi)) over the nodes this window generates (see
    shock_helper.generate_regular_samples), so lam[0] is only meaningful on
    this exact grid. Any other consumer that reconstructs w = exp(lam.phi) and
    sums it -- notably amr.shock_amr.partition_leaf_moments_per_cell, which
    redistributes a parent's moments to its children at a split -- MUST build
    the identical window and nodes or its sum will not recover the group's
    mass. A 3-sigma-vs-4-sigma mismatch here cost ~110% mass error at a split.
    """
    n = U_g[0]
    if n <= 0.0:
        return None

    ux = U_g[1] / n
    uy = U_g[2] / n
    uz = U_g[3] / n

    if not (box[0] <= ux <= box[1] and box[2] <= uy <= box[3]
            and box[4] <= uz <= box[5]):
        return None

    v_th = np.sqrt(-1.0 / lam4) if lam4 < 0.0 else np.inf

    xlo = max(ux - n_sigma * v_th, box[0])
    xhi = min(ux + n_sigma * v_th, box[1])
    ylo = max(uy - n_sigma * v_th, box[2])
    yhi = min(uy + n_sigma * v_th, box[3])
    zlo = max(uz - n_sigma * v_th, box[4])
    zhi = min(uz + n_sigma * v_th, box[5])

    if xhi <= xlo or yhi <= ylo or zhi <= zlo:
        return None

    return xlo, xhi, ylo, yhi, zlo, zhi


def sample_nodes(window, n_fine):
    """Ravelled (x_s, y_s, z_s) midpoint nodes for a clipped_sample_window."""
    xlo, xhi, ylo, yhi, zlo, zhi = window
    GX, GY, GZ = np.meshgrid(midpoints(xlo, xhi, n_fine),
                             midpoints(ylo, yhi, n_fine),
                             midpoints(zlo, zhi, n_fine), indexing='ij')
    return GX.ravel(), GY.ravel(), GZ.ravel()


def calculate_velocity_grid(velocity_space):
    # Helper function to get velocity space grid
    cx_vec = np.linspace(*velocity_space['cx_range'], velocity_space['num_cx'])
    cy_vec = np.linspace(*velocity_space['cy_range'], velocity_space['num_cy'])
    cz_vec = np.linspace(*velocity_space['cz_range'], velocity_space['num_cz'])
    cx, cy, cz = np.meshgrid(cx_vec, cy_vec, cz_vec, indexing='ij')

    return cx_vec, cy_vec, cz_vec, cx, cy, cz
