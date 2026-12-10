import numpy as np
from ..banner import print_banner
from ..shock_helper import ic, ic_analytic, KT_central2, KT_central2_v2, generate_regular_samples
from ..shock_helper import calc_flux_analytical, calc_flux_int
from ..shock_helper import cell_stress_heatflux
from ..physics.grid import calculate_velocity_grid
from ..physics.collide import collide
from ..physics.maxent_batch import fit_cells_analytic
from ..config_1d import (CONSTANTS, FREESTREAM_PARAMS, PHYS_SPACE,
                          VELOCITY_SPACE, SIMULATION_PARAMS, AMR, MASTER_GRID,
                          THRESHOLDS, CONVERGENCE)
from ..amr import VelocityGroup, fit_maxent_weights
from ..amr.shock_amr import (bounds_list_from_leaves, apply_splits,
                              apply_coarsens)
import itertools
from scipy import special
from joblib import Parallel, delayed, parallel_backend
import time, sys, cProfile, io, pstats, csv, os
from numba import types
from scipy.stats import qmc
from matplotlib import pyplot as plt


def _print_timing(tim, n_jobs, numXj, skip=5):
    """Mean per-step wall-time breakdown, skipping the first `skip` (JIT) steps."""
    rows = tim[skip:]
    m = lambda k: float(np.mean([r.get(k, 0.0) for r in rows]))
    tot = m('total')
    print(f'\n=== TIMING: {len(rows)} steps (first {skip} skipped), numXj={numXj}, '
          f'n_jobs={n_jobs}, groups {rows[0]["groups"]}->{rows[-1]["groups"]} ===')
    print(f'{"phase":42s}{"ms/step":>10s}{"% step":>9s}')
    named = [
        ('bc (boundary conditions)',            'bc'),
        ('AMR: per-leaf refit + KL signals',    'amr_fit'),
        ('AMR: apply splits/coarsens + reshape','amr_split'),
        ('batched maxent Newton (all cells)',   'fit_batch'),
        ('PARALLEL BLOCK (fit+collide+flux per cell)', 'parallel'),
        ('unpack per-cell results',             'unpack'),
        ('transport (KT_central2_v2) + update', 'transport'),
        ('I/O + convergence check',             'io'),
    ]
    for lab, k in named:
        print(f'{lab:42s}{1e3*m(k):10.1f}{100*m(k)/tot:8.1f}%')
    print(f'{"TOTAL":42s}{1e3*tot:10.1f}{100.0:8.1f}%')
    print('  inside the parallel block, summed over cells (CPU-time, not wall):')
    cs = {k: m(k) for k in ('c_fit', 'c_coll', 'c_flux', 'c_diag')}
    csum = sum(cs.values())
    ideal = csum / max(1, min(n_jobs, numXj))
    for lab, k in [('maxent fit + sample grid', 'c_fit'), ('collide()', 'c_coll'),
                   ('calc_flux_analytical', 'c_flux'), ('Tx/stress/heat-flux diagnostics', 'c_diag')]:
        print(f'    {lab:38s}{1e3*cs[k]:10.1f}{100*cs[k]/csum:8.1f}% of cell time')
    print(f'    cell-time sum {1e3*csum:.1f} ms; ideal wall at {min(n_jobs, numXj)} workers '
          f'{1e3*ideal:.1f} ms vs measured block {1e3*m("parallel"):.1f} ms '
          f'=> dispatch/IPC/contention {1e3*(m("parallel")-ideal):.1f} ms', flush=True)


def run_simulation():
    print_banner()
    print("---------------------------CALCULATING SHOCK QUANTITIES---------------------------")

    gamma = CONSTANTS['gamma']
    R = CONSTANTS['R']
    d = CONSTANTS['d']
    T1 = FREESTREAM_PARAMS['T1']
    P1 = FREESTREAM_PARAMS['P1']
    Ma1 = FREESTREAM_PARAMS['Ma1']
    m = CONSTANTS['m']
    k = CONSTANTS['k']
    omega = FREESTREAM_PARAMS['omega']

    alpha = SIMULATION_PARAMS['alpha']
    n_coll = SIMULATION_PARAMS['n_coll']
    CX_LB, CX_UB = VELOCITY_SPACE['cx_range']
    CY_LB, CY_UB = VELOCITY_SPACE['cy_range']
    CZ_LB, CZ_UB = VELOCITY_SPACE['cz_range']
    key_type = types.UniTuple(types.int64, 2)

    # Some pre-shock quantities.
    a1 = np.sqrt(gamma * R * T1)
    u1 = Ma1 * a1
    rho1 = P1/(R * T1)
    n1 = P1/(R * T1) * 1/m
    m_r = 0.5  # reduced mass

    # Post shock quantities.
    T2 = T1 * (((gamma - 1) * Ma1**2 + 2) * (2 * gamma * Ma1**2 - (gamma - 1)))/((gamma + 1)**2 * Ma1**2)
    P2 = P1 * ((2 * gamma * Ma1**2) - (gamma - 1))/(gamma + 1)
    rho2 = P2/(R * T2)
    a2 = np.sqrt(gamma * R * T2)
    u2 = u1 * rho1/rho2
    Ma2 = Ma1 * u2/u1 * (T1/T2)**0.5
    n2 = P2/(R * T2) * 1/m
    print('Free stream parameters:', rho1, T1, Ma1)
    print('Post shock parameters:', rho2, T2, Ma2)

    # Set up reference variables.
    m_ref = m
    n_ref = n1
    T_ref = 273
    d_ref = d
    c_ref = np.sqrt((2 * k * T_ref)/m_ref)
    print(u1/c_ref, n2/n_ref, T2/T_ref)
    sigma_ref = np.pi * d_ref**2
    lam_ref = 1/(n_ref * sigma_ref)
    L_ref = lam_ref
    Kn = lam_ref / L_ref
    t_ref = L_ref / c_ref
    sigma_coeff_hat = m_r**(0.5 - omega) / special.gamma(5/2 - omega)
    print('Reference mean free path:', lam_ref, '[m]')
    print('Characteristic length:', L_ref, '[m]')
    print('Knudsen number:', Kn)
    print('Collision cross section omega:', omega)

    print("---------------------------SETTING UP INITIAL CONDITION---------------------------")
    # Set up velocity and physical space grid.
    cx_vec, cy_vec, cz_vec, cx, cy, cz = calculate_velocity_grid(VELOCITY_SPACE)
    xj_vec = np.linspace(PHYS_SPACE['xj_range'][0], PHYS_SPACE['xj_range'][1], PHYS_SPACE['num_xj'])
    dx = np.abs(xj_vec[1] - xj_vec[0])
    dcx = np.abs(cx_vec[1] - cx_vec[0])
    dcy = np.abs(cy_vec[1] - cy_vec[0])
    dcz = np.abs(cz_vec[1] - cz_vec[0])
    Xj_l = PHYS_SPACE['xj_range'][0]
    Xj_u = PHYS_SPACE['xj_range'][1]
    numXj = PHYS_SPACE['num_xj']

    # Set up time step and simulation parameters.
    cfl = SIMULATION_PARAMS['cfl']
    t_end = float(os.environ.get('MGME_TEND', SIMULATION_PARAMS['t_end']))
    theta = SIMULATION_PARAMS['theta']
    # KT dissipation-speed A/B knobs (env-overridable, no committed-config change):
    #   MGME_APLUS_MODE = 'uniform' (default) | 'pergroup'
    #   MGME_APLUS_SCALE = float multiplier on a_plus (default 1.0)
    aplus_uniform = os.environ.get('MGME_APLUS_MODE', 'uniform') != 'pergroup'
    aplus_scale = float(os.environ.get('MGME_APLUS_SCALE', '1.0'))
    print(f'KT a_plus: {"uniform" if aplus_uniform else "PER-GROUP"} scale={aplus_scale}')
    T_local = T2 / T_ref   # downstream temperature, nondimensional
    T_d = 273 / T_ref           # reference temperature used to calculate species diameter
    v_max = np.max([np.abs(CX_UB), np.abs(CX_LB)])

    tc_vhs = 1 / (2 * (d/d_ref)**2 * (n2/n_ref) * np.sqrt(2 * T_d / np.pi) * (T_local/T_d)**(1-omega))
    tc_conv = dx / v_max

    dt = np.round(cfl * np.min([tc_vhs, tc_conv]), 3)

    print('CFL number:', cfl)
    print('Collision time scale:', tc_vhs * t_ref, '[s]')
    print('nd tc_vhs, tc_conv:', tc_vhs, tc_conv)
    print('Time step:', dt)
    print('dx:', dx)

    # IC cosine-ramp span. Kept well inside xj_range so the inlet/outlet BC
    # cells sit on the pure freestream/RH states (not mid-ramp). Widened from
    # +/-5 to +/-10: the blended ramp is not a consistent shock state, so the
    # solver must relax it during startup; a narrower ramp gives sharper startup
    # fluxes that, at finer dx (num_xj high), push groups past T_CAP into
    # runaway-hot realizability collapses. Wider ramp halves the startup gradient.
    transition_start = -10
    transition_end = 10
    ramp_length = transition_end - transition_start

    t_ramp = (xj_vec - transition_start) / ramp_length
    t_ramp = np.clip(t_ramp, 0, 1)
    cosine_factor = 0.5 * (1 - np.cos(np.pi * t_ramp))

    T_val = (T1 + cosine_factor * (T2 - T1)) / T_ref
    u_val = (u1 + cosine_factor * (u2 - u1)) / c_ref
    n_val = (n1 + cosine_factor * (n2 - n1)) / n_ref

    # ── AMR setup: install shock-side knobs and the master grid, then build
    # a single-leaf root spanning the entire velocity domain. Runtime AMR
    # develops the partition as drift signals build up; we skip
    # initial_refine since the IC is Maxwellian everywhere (KL ≈ 0).
    VelocityGroup.set_amr_config(AMR)
    VelocityGroup.set_master_grid(MASTER_GRID)
    root = VelocityGroup(
        bounds=np.array([[CX_LB, CX_UB], [CY_LB, CY_UB], [CZ_LB, CZ_UB]]),
        depth=0, max_depth=AMR['max_depth'],
        split_axes=AMR['split_axes'],
        split_mode=AMR['split_mode'],
    )

    # Single-group analytic IC integration: ic_analytic computes per-leaf
    # Maxwellian moments via erf-based integrals, exact for the Maxwellian
    # IC and conservative across arbitrary leaf partitions.
    root_leaf_bounds = np.array([[CX_LB, CX_UB, CY_LB, CY_UB, CZ_LB, CZ_UB]])
    restart = 0
    U0 = ic_analytic(n_val, u_val, T_val, numXj, root_leaf_bounds)
    f = None  # legacy return — not used downstream (kept None for clarity)
    if restart:
        data = np.load('simulation_data/U2000.npy')
        print('Restarting from...')
        U = data
    else:
        U = U0.copy()
    # IC distribution plot — skipped under analytic IC (f is None) since
    # we no longer materialize the discrete distribution.
    if f is not None:
        plt.plot(cy_vec, np.trapezoid(np.trapezoid(f[0], cz_vec, axis=2), cx_vec, axis=0))
        plt.plot(cy_vec, np.trapezoid(np.trapezoid(n_val[-1] * f[-1], cz_vec, axis=2), cx_vec, axis=0))
        plt.savefig('plots/icdist.pdf')

    # Output dir: overridable via MGME_OUTDIR so an A/B run writes to a
    # separate directory instead of clobbering the default simulation_data/.
    outdir = os.environ.get('MGME_OUTDIR', 'simulation_data')
    os.makedirs(outdir, exist_ok=True)

    initial_f = os.path.join(outdir, 'U{}.npy'.format(0))
    with open(initial_f, 'wb') as file:
        np.save(file, U)

    # ── Seed the tree's per-leaf state from the IC. The first
    # update_shadows() seeds the drift baseline used by accumulate_kl;
    # without it, kl_accum would stay at 0 and the root would never split.
    def _refit_and_seed_leaves(U_now):
        """Set leaf.mu = cell-summed moments and refit Maxent on the
        master grid. Tolerant: leaves whose moments are infeasible inside
        their bounds (e.g., tail leaves with near-zero cell-summed mass)
        are marked is_empty rather than raising. This matches the 0-D
        driver's fallback behavior."""
        ll = root.get_leaves()
        for g, leaf in enumerate(ll):
            leaf.mu = U_now[:, g, :].sum(axis=0)
            if leaf.mu[0] < leaf.n_threshold:
                leaf.is_empty = True
                continue
            result = fit_maxent_weights(leaf.mu, leaf.xbounds, leaf.ybounds,
                                        leaf.zbounds, leaf.lam)
            if result is None:
                # Geometrically infeasible (e.g., cell-summed mean velocity
                # outside leaf bounds) or Newton diverged. Mark empty so
                # collide() can still route particles into this leaf and
                # reactivate() picks it up later.
                print(f'  warning: fit failed on initial leaf {g} '
                      f'bounds=(x={leaf.xbounds},y={leaf.ybounds},z={leaf.zbounds}), '
                      f'mu={leaf.mu} — marking is_empty')
                leaf.is_empty = True
                continue
            leaf.is_empty = False
            leaf.w, leaf.lam, leaf.x_s, leaf.y_s, leaf.z_s = result
            leaf.update_shadows()
        return ll

    leaves_list = _refit_and_seed_leaves(U)

    # ── Pre-loop bisection. With a single root leaf collide() always
    # returns zero (every collision pair stays in the only group, so
    # loss and gain cancel exactly) — kl_accum/rate_ema would never
    # build drift and runtime AMR would never fire. Bisect the root a
    # few times along axis 0 to give collide somewhere to scatter to,
    # then runtime AMR takes over.
    #
    # Each pass: bisect every current leaf at its midpoint. NO refit is
    # done inside the loop — leaf.split() already populates each child's
    # mu / w / lam / x_s / shadows from its share of the parent's
    # master-grid Maxent fit, which is geometrically consistent with the
    # child's bounds. (Refitting on cell-summed mu inside the loop would
    # try to fit FULL-domain moments into a HALF-domain leaf, which is
    # geometrically infeasible whenever the cell-summed mean velocity
    # falls outside the half-leaf — Newton fails.)
    n_initial = AMR.get('initial_splits', 0)
    for _ in range(n_initial):
        for leaf in root.get_leaves():
            if leaf.can_split(leaf.split_dim):
                leaf.split(0)

    # Force a permanent group boundary at vx=0 so NO group straddles zero. This
    # lets outflow_mode='kinetic' classify every group as purely incoming
    # (vx>0) or outgoing (vx<0) at each boundary. Runtime AMR only bisects
    # (which preserves an existing boundary) and coarsening is disabled, so this
    # one-time split persists for the whole run. At most one leaf straddles 0.
    if AMR.get('force_zero_split', False):
        for leaf in root.get_leaves():
            if leaf.xbounds[0] < 0.0 < leaf.xbounds[1]:
                leaf.split_at(0.0, dim=0)
                break

    # Build leaf-bounds → grid-index slices for ic(), which expects integer
    # index ranges. Boundary leaves whose upper bound matches the grid wall
    # need to be promoted to the full count (searchsorted returns the
    # interior index otherwise).
    def _leaf_index_bounds(leaves):
        out = []
        for leaf in leaves:
            xlo_i = int(np.searchsorted(cx_vec, leaf.xbounds[0]))
            xhi_i = int(np.searchsorted(cx_vec, leaf.xbounds[1]))
            ylo_i = int(np.searchsorted(cy_vec, leaf.ybounds[0]))
            yhi_i = int(np.searchsorted(cy_vec, leaf.ybounds[1]))
            zlo_i = int(np.searchsorted(cz_vec, leaf.zbounds[0]))
            zhi_i = int(np.searchsorted(cz_vec, leaf.zbounds[1]))
            if leaf.xbounds[1] >= cx_vec[-1] - 1e-9:
                xhi_i = VELOCITY_SPACE['num_cx']
            if leaf.ybounds[1] >= cy_vec[-1] - 1e-9:
                yhi_i = VELOCITY_SPACE['num_cy']
            if leaf.zbounds[1] >= cz_vec[-1] - 1e-9:
                zhi_i = VELOCITY_SPACE['num_cz']
            out.append([[xlo_i, xhi_i], [ylo_i, yhi_i], [zlo_i, zhi_i]])
        return np.array(out)

    def _reintegrate_ic(leaves):
        """Re-integrate the (cosine-ramped Maxwellian) IC onto the current
        partition. Cell 0 of the result is the freestream-Maxwellian
        inflow used by the per-step BC; the remaining cells aren't read,
        but the full array keeps shapes aligned with U.

        Uses ic_analytic so the result is mass-conservative under arbitrary
        AMR partitions — the prior np.trapezoid path lost ~1 grid-cell of
        mass per partition boundary."""
        lb = bounds_list_from_leaves(leaves)  # (n_groups, 6) continuous bounds
        return ic_analytic(n_val, u_val, T_val, numXj, lb)

    # After all initial splits: re-integrate the IC over the new bounds,
    # then refit leaves on the freshly-integrated cell-summed moments.
    leaves_list = root.get_leaves()
    if len(leaves_list) > 1:
        U0 = _reintegrate_ic(leaves_list)
        U = U0.copy()
        with open(initial_f, 'wb') as file:
            np.save(file, U)
        leaves_list = _refit_and_seed_leaves(U)

    bounds_list = bounds_list_from_leaves(leaves_list)
    num_groups  = len(leaves_list)
    print(f'Initial partition: {num_groups} leaves')
    for g, leaf in enumerate(leaves_list):
        empty = ' (EMPTY)' if leaf.is_empty else ''
        print(f'  leaf {g}: x={leaf.xbounds}, y={leaf.ybounds}, z={leaf.zbounds}, '
              f'cell-summed rho={leaf.mu[0]:.3f}{empty}')

    print("--------------------------------BEGIN SIMULATION----------------------------------")
    # Cache distribution parameters for Newton solver.
    lam_cache = np.zeros((numXj, num_groups, 5))
    # k1_c from the previous step — feeds the next step's AMR signal pass.
    # Initialized to zeros so step 1's update_rate sees no drive (rate_ema
    # gets seeded on step 2).
    k1_c_prev = np.zeros((numXj, num_groups, 5))
    pr = cProfile.Profile()

    def step(i, U_i, bounds_list, num_groups, CX_LB, CX_UB, CY_LB, CY_UB, CZ_LB, CZ_UB, key_type, sigma_coeff_hat, omega, alpha, lam_cache_i, do_diag,
             lam_fit_i=None, fit_ok_i=None):
        _t0 = time.perf_counter()
        # Calculate weights through optimization.
        weights, num_valid_samples, lam_out, x_s, y_s, z_s, offsets = generate_regular_samples(i, U_i, num_groups, bounds_list, lam_cache_i, n_sigma=SIMULATION_PARAMS['n_sigma'], n_fine=SIMULATION_PARAMS['n_fine'], analytic_fit=SIMULATION_PARAMS['analytic_fit'],
                                                                                              lam_fit=lam_fit_i, fit_ok=fit_ok_i)

        _t1 = time.perf_counter()
        # Advance the collision and flux forward.
        coll = collide(x_s, y_s, z_s, weights, num_valid_samples, bounds_list, num_groups, \
                        n_coll, CX_LB, CX_UB, CY_LB, CY_UB, CZ_LB, CZ_UB, key_type, sigma_coeff_hat, omega, alpha)
        _t2 = time.perf_counter()
        # flux = calc_flux_int(num_groups, weights, offsets, x_s, y_s, z_s)
        # Flux from THIS step's fit (lam_out), not lam_cache_i (last step's):
        # only the current lam reproduces U_i's moments, which is what makes
        # the analytic flux consistent with the transported state. lam[0] is
        # ignored (A comes from U_i[g,0]); a group whose fit failed this step
        # has lam_out = 0 and contributes no flux.
        flux = calc_flux_analytical(lam_out, bounds_list, num_groups, U_i)
        _t3 = time.perf_counter()

        # Tx / tau / q are output-only diagnostics (nothing in the step reads
        # them) and were ~21% of cell time, so compute them only on dump steps.
        if not do_diag:
            _t4 = time.perf_counter()
            return i, coll, flux, lam_out, 0.0, np.zeros((3, 3)), np.zeros(3), \
                (_t1 - _t0, _t2 - _t1, _t3 - _t2, _t4 - _t3)

        second_moment_x = 0.0
        rho  = np.sum(U_i[:, 0])          # cell total density
        rhou = np.sum(U_i[:, 1])          # cell total x-momentum
        ux   = rhou / rho if rho > 0 else 0.0
        for j in range(num_groups):
            start = int(offsets[j])
            end   = int(offsets[j+1])
            w_i   = weights[start:end]     # f * dv for this group
            vx_i  = x_s[start:end]
            second_moment_x += np.sum(vx_i**2 * w_i)
        Tx = second_moment_x / rho - ux**2 if rho > 0 else 0.0

        tau, q, _ = cell_stress_heatflux(num_groups, weights, offsets, x_s, y_s, z_s)

        _t4 = time.perf_counter()
        # Per-cell wall times (s): maxent fit+sampling, collide, flux, diagnostics.
        return i, coll, flux, lam_out, Tx, tau, q, (_t1 - _t0, _t2 - _t1, _t3 - _t2, _t4 - _t3)

    n_iters = int(np.ceil(int(t_end / dt) / 100) * 100) + 1
    # Steps between dumps of U/Tx/tau/q/bounds; also the convergence-check
    # cadence, and the only steps on which step() computes Tx/tau/q.
    OUTPUT_EVERY = 50

    # Realizability limiter: lowest translational T a (cell, group) is allowed
    # to carry after the Euler update. Groups below this are projected back by
    # raising e (mass + momentum untouched). Cumulative repair is tracked so we
    # can confirm it stays negligible vs. domain totals.
    REAL_T_FLOOR = 1e-8
    # Upper realizability bound. The disc>=0 limiter only guards NEGATIVE
    # effective T; a tail group that collide loads with a far-out-of-box
    # scattered velocity (unclamped deposit) gets a mean OUTSIDE its box and a
    # huge +T -> Newton can't fit it -> flux frozen -> a_plus (box-bounded)
    # under-dissipates it -> forward-Euler blows it up (saw cell-E -> 1e5,
    # domain E -> 2e6). No truncated state with all mass in the velocity box
    # can have effective T above ~(half the box span)^2, so cap there: any
    # group past it is a runaway and is collapsed to rest like a starved one.
    T_CAP = ((CX_UB - CX_LB) / 2.0) ** 2
    rl_dener   = 0.0    # cumulative energy added by the (bounded) e-floor
    rl_dmass   = 0.0    # cumulative mass adjustment from clamping n<0
    rl_eener   = 0.0    # cumulative energy change from collapsing starved groups
    rl_pshrink = 0.0    # cumulative |p| removed by the conservative momentum shrink
    rl_hot     = 0.0    # cumulative energy removed by collapsing runaway-hot groups

    # Convergence auto-stop: rolling history of the downstream T plateau (see
    # CONVERGENCE in config_1d). Runs can't be restarted, so we halt when T_down
    # stops evolving rather than at a fixed t_end.
    Tdown_hist = []
    th_hist = []        # per-snapshot shock thickness, for the thickness gate

    # Optional timing breakdown. MGME_TIMING=1 prints a table at the end;
    # MGME_MAXSTEPS stops early; MGME_NJOBS overrides the joblib worker count
    # (1 = in-process, no IPC, no contention: the cleanest per-component split).
    TIMING = os.environ.get('MGME_TIMING', '0') == '1'
    MAXSTEPS = int(os.environ.get('MGME_MAXSTEPS', '0'))
    N_JOBS = int(os.environ.get('MGME_NJOBS', '32'))
    # Batched compiled maxent Newton (analytic_fit only). MGME_BATCHED_FIT=0
    # restores the per-group Python solver for A/B.
    BATCHED_FIT = (SIMULATION_PARAMS['analytic_fit']
                   and SIMULATION_PARAMS.get('batched_fit', True)
                   and os.environ.get('MGME_BATCHED_FIT', '1') != '0')
    tim = []            # one dict per step

    for t in range(1, n_iters):
        if MAXSTEPS and t > MAXSTEPS:
            break
        _P0 = time.perf_counter()
        # 1. Boundary conditions (use current U shape).
        # outflow_mode overridable at runtime via env MGME_OUTFLOW (A/B without
        # editing the committed config).
        outflow = os.environ.get('MGME_OUTFLOW', SIMULATION_PARAMS.get('outflow_mode', 'zerograd'))
        if outflow == 'kinetic':
            # Kinetic (group) upwinding BC. A group is INCOMING at a boundary if
            # its velocity slab points into the domain; with the forced vx=0
            # boundary (AMR['force_zero_split']) every group is purely vx>=0 or
            # vx<=0, so the classification is exact. INLET (left, into-domain =
            # vx>0): incoming = rightward groups (xlo>=0) -> set to freestream
            # reservoir U0[0]; outgoing -> zero-gradient. OUTLET is handled in
            # the chain below using outlet_incoming. This is the kinetic-correct
            # BC: it pins only the incoming half (a restoring force) without the
            # full-moment over-specification that gives 'dirichlet' its outlet
            # boundary layer. Reduces to the legacy fixed inlet when the inflow
            # is fully supersonic (all groups rightward -> inlet_incoming all True).
            xlo = bounds_list[:, 0]
            xhi = bounds_list[:, 1]
            inlet_incoming  = xlo >= 0.0
            outlet_incoming = xhi <= 0.0
            U[0,  inlet_incoming] = U0[0,  inlet_incoming]
            U[0, ~inlet_incoming] = U[1,  ~inlet_incoming]
        else:
            U[0, :] = U0[0, :]
        if outflow == 'dirichlet':
            # Pin all 5 moments to the RH downstream Maxwellian. Anchors the
            # drift but OVER-specifies a subsonic outflow (forces the two
            # outgoing characteristics) -> density boundary layer at the outlet.
            U[-1, :] = U0[-1, :]
        elif outflow == 'kinetic':
            # OUTLET (right, into-domain = vx<0): incoming = leftward groups
            # (xhi<=0) -> set to the RH downstream reservoir U0[-1]; outgoing
            # (rightward) -> zero-gradient free outflow. Masks computed in the
            # inlet block above from the same bounds_list.
            U[-1,  outlet_incoming] = U0[-1,  outlet_incoming]
            U[-1, ~outlet_incoming] = U[-2,  ~outlet_incoming]
        else:  # 'zerograd'
            U[-1, :] = U[-2, :]

        _P1 = time.perf_counter()
        # 2. AMR signal update + decisions, BEFORE collide. Tree's view
        # of the system is cell-summed moments; refit on master grid so
        # accumulate_kl has up-to-date leaf.w / leaf.lam to work with.
        #
        # Rate signal: max over cells of per-cell rate, where each cell's
        # contribution is leaf g's collision change normalized by THAT
        # cell's total moment norm. The most-active cell (shock layer)
        # drives the AMR gate; equilibrium freestream / post-shock cells
        # don't dilute it via cross-cell cancellation. Excess groups in
        # quiet cells are accepted as the cost of shock-layer fidelity.
        leaves_list = root.get_leaves()
        cell_mu_norm = np.linalg.norm(U.sum(axis=1), axis=1)  # (numXj,)
        g_ema = AMR['rate_ema_gamma']
        for g, leaf in enumerate(leaves_list):
            leaf.mu = U[:, g, :].sum(axis=0)
            result = fit_maxent_weights(leaf.mu, leaf.xbounds, leaf.ybounds,
                                        leaf.zbounds, leaf.lam)
            if result is not None:
                leaf.w, leaf.lam, leaf.x_s, leaf.y_s, leaf.z_s = result
            # else: keep previous fit; matches 0-D fallback behavior.

            num = np.linalg.norm(k1_c_prev[:, g, :] * dt, axis=1)  # (numXj,)
            safe = cell_mu_norm > 1e-12
            per_cell_r = np.zeros_like(num)
            per_cell_r[safe] = num[safe] / cell_mu_norm[safe]
            r = float(per_cell_r.max()) if per_cell_r.size else 0.0

            if not np.isfinite(leaf.rate_ema):
                leaf.rate_ema = r
            else:
                leaf.rate_ema = g_ema * leaf.rate_ema + (1.0 - g_ema) * r

            leaf.accumulate_kl()
            # print(f't={t} g={g} rate_ema={leaf.rate_ema:.3e} '
            #       f'kl_accum={leaf.kl_accum:.3e} '
            #       f'r_cellmax={r:.3e} '
            #       f'argmax_cell={int(per_cell_r.argmax()) if per_cell_r.size else -1}')

        _P2 = time.perf_counter()
        n_leaves_before = U.shape[1]
        U, lam_cache = apply_splits(root, U, lam_cache, AMR, t)
        U, lam_cache = apply_coarsens(root, U, lam_cache, AMR, t)

        # 3. Refresh dynamic shape after AMR.
        leaves_list = root.get_leaves()
        num_groups  = len(leaves_list)
        bounds_list = bounds_list_from_leaves(leaves_list)
        # If AMR changed the partition, U0 (the inflow BC reference) needs
        # to be re-partitioned onto the new leaf set; otherwise next step's
        # `U[0, :] = U0[0, :]` broadcast-fails. (k1_c_prev is reassigned
        # to the new-shape k1_c at the bottom of the loop, so no resize
        # needed for it here.)
        if num_groups != n_leaves_before:
            U0 = _reintegrate_ic(leaves_list)

        k1_c = np.zeros((numXj, num_groups, 5))
        F1   = np.zeros((numXj, num_groups, 5))

        _P3 = time.perf_counter()
        dump = (t % OUTPUT_EVERY == 0)
        # 3b. Maxent Newton for every (cell, group) in one compiled call; the
        #     per-cell step then only builds sample grids for collide().
        if BATCHED_FIT:
            lam_fit, fit_ok = fit_cells_analytic(
                U, lam_cache, bounds_list, THRESHOLDS['cell_rho_floor'],
                SIMULATION_PARAMS['n_sigma'])
        _P3b = time.perf_counter()
        # 4. Per-cell parallel collide + flux on the new partition.
        with parallel_backend('loky', inner_max_num_threads=1):
            step_dt = Parallel(n_jobs=N_JOBS)(
                delayed(step)(i, U[i], bounds_list, num_groups, CX_LB, CX_UB, CY_LB, CY_UB, CZ_LB, CZ_UB, \
                            key_type, sigma_coeff_hat, omega, alpha, lam_cache[i], dump,
                            lam_fit[i] if BATCHED_FIT else None,
                            fit_ok[i] if BATCHED_FIT else None)
                for i in range(0, numXj)
            )

        _P4 = time.perf_counter()
        Tx_hist  = np.zeros(numXj)
        tau_hist = np.zeros((numXj, 3, 3))
        q_hist   = np.zeros((numXj, 3))
        cell_t   = np.zeros(4)

        for i, coll, flux, lam_out, Tx, tau, q, ct in step_dt:
            cell_t += ct
            k1_c[i, :, 0] = coll[0]
            k1_c[i, :, 1] = coll[1]
            k1_c[i, :, 2] = 0.0#coll[2]
            k1_c[i, :, 3] = 0.0#coll[3]
            k1_c[i, :, 4] = coll[4]
            F1[i] = flux
            lam_cache[i] = lam_out
            Tx_hist[i]  = Tx
            tau_hist[i] = tau
            q_hist[i]   = q

        # 5. Transport on the same new partition. KT_central2_v2 is the
        #    interface-loop form (behavior-identical to KT_central2 to ~1e-13,
        #    pinned by tests/test_kt_interface_equiv.py); it isolates the single
        #    interface flux so the spatially-adaptive partition work can splice
        #    overlay-remapped face states at a mismatched-partition seam.
        _P5 = time.perf_counter()
        k1_f = KT_central2_v2(U, F1, numXj, num_groups, dt, dx, bounds_list, theta,
                              aplus_uniform, aplus_scale)

        U += (k1_f + k1_c) * dt

        # --- Realizability limiter (conservative) ----------------------
        # Forward-Euler can push a (cell, group) out of the realizable set
        # e*n - |p|^2 >= 0 (negative effective T), which corrupts the cell
        # temperature and spreads on fine partitions. The earlier "raise e to
        # the boundary" repair was NON-conservative and self-amplifying: adding
        # thermal energy grows velocities -> more violations -> more injection
        # -> runaway (blew domain E to 1e9). Instead project CONSERVATIVELY:
        #   (1) sub-floor / negative-density groups carry only noise -> collapse
        #       to a rest state at the floor T (keep n for mass; drop p; e->floor).
        #   (2) real groups: floor e to the (tiny) thermal minimum, then SHRINK
        #       |p| onto the realizable boundary holding (n, e) fixed. Shrinking
        #       directed momentum can only REMOVE spurious KE, so it cannot
        #       inject energy or run away.
        # Either way the *stored* state stays realizable -- which guarding only
        # the fit (generate_regular_samples) never achieved.
        rho_floor = THRESHOLDS['cell_rho_floor']
        n_u = U[..., 0]
        # (1) sub-floor / negative density -> rest state at floor T
        starved = n_u < rho_floor
        if starved.any():
            n_s = np.maximum(n_u[starved], 0.0)
            rl_dmass += float((n_s - n_u[starved]).sum())
            rl_eener += float((1.5 * n_s * REAL_T_FLOOR - U[..., 4][starved]).sum())
            U[..., 0][starved] = n_s
            U[..., 1][starved] = 0.0
            U[..., 2][starved] = 0.0
            U[..., 3][starved] = 0.0
            U[..., 4][starved] = 1.5 * n_s * REAL_T_FLOOR
        # (1b) runaway-hot groups -> collapse to rest like starved. Catches the
        # box-inconsistent blowup the disc>=0 test misses (huge +T, not -T):
        # T_eff = 2/3*(e/n - |p|^2/n^2) > T_CAP means a non-physical state that
        # the fit cannot represent and forward-Euler will amplify. Collapse
        # keeps mass (n), drops directed p, floors e -> removes the spurious
        # energy before it spreads. Non-conservative by design (that energy is
        # itself spurious), tracked in rl_hot.
        n_u  = U[..., 0]
        real = n_u >= rho_floor
        with np.errstate(divide='ignore', invalid='ignore'):
            T_eff = (2.0 / 3.0) * (U[..., 4] / n_u
                                   - (U[..., 1]**2 + U[..., 2]**2 + U[..., 3]**2) / n_u**2)
        hot = real & np.isfinite(T_eff) & (T_eff > T_CAP)
        if hot.any():
            rl_hot += float((U[..., 4][hot] - 1.5 * n_u[hot] * REAL_T_FLOOR).sum())
            U[..., 1][hot] = 0.0
            U[..., 2][hot] = 0.0
            U[..., 3][hot] = 0.0
            U[..., 4][hot] = 1.5 * n_u[hot] * REAL_T_FLOOR
        # (2) real groups: bounded energy floor, then conservative |p| shrink
        n_u     = U[..., 0]
        real    = n_u >= rho_floor
        e_floor = 1.5 * n_u * REAL_T_FLOOR
        lowE    = real & (U[..., 4] < e_floor)
        if lowE.any():
            rl_dener += float((e_floor[lowE] - U[..., 4][lowE]).sum())
            U[..., 4] = np.where(lowE, e_floor, U[..., 4])
        p2     = U[..., 1]**2 + U[..., 2]**2 + U[..., 3]**2
        p2_max = n_u * (U[..., 4] - 1.5 * n_u * REAL_T_FLOOR)     # |p|^2 for T>=T_floor
        bad    = real & (p2 > p2_max) & (p2 > 0.0)
        if bad.any():
            s_full = np.where(bad, np.sqrt(np.maximum(p2_max, 0.0) / np.where(p2 > 0.0, p2, 1.0)), 1.0)
            rl_pshrink += float((np.sqrt(p2[bad]) * (1.0 - s_full[bad])).sum())
            U[..., 1] = U[..., 1] * s_full
            U[..., 2] = U[..., 2] * s_full
            U[..., 3] = U[..., 3] * s_full

        # Carry k1_c forward for next step's AMR signal update.
        k1_c_prev = k1_c
        _P6 = time.perf_counter()

        if dump:
            f1 = os.path.join(outdir, 'U{}.npy'.format(t + 0))
            with open(f1, 'wb') as file:
                np.save(file, U)

            f2 = os.path.join(outdir, 'Tx{}.npy'.format(t + 0))
            with open(f2, 'wb') as file:
                np.save(file, Tx_hist)
            print(t * dt, t + 0, f'num_groups={num_groups}',
                  f'| realizability repair (cum): +E_floor={rl_dener:.3e} '
                  f'p_shrunk={rl_pshrink:.3e} starve_dE={rl_eener:.3e} '
                  f'hot_dE={rl_hot:.3e} '
                  f'(domain E={float(U[..., 4].sum()):.2f})', flush=True)

            f3 = os.path.join(outdir, 'tau{}.npy'.format(t + 0))
            with open(f3, 'wb') as file:
                np.save(file, tau_hist)

            f4 = os.path.join(outdir, 'q{}.npy'.format(t + 0))
            with open(f4, 'wb') as file:
                np.save(file, q_hist)

            # Per-step leaf partition — lets collision_diagnostic.py
            # reconstruct collide()/KT_central2() offline from a saved U.
            f5 = os.path.join(outdir, 'bounds{}.npy'.format(t + 0))
            with open(f5, 'wb') as file:
                np.save(file, bounds_list)

            # ---- Convergence auto-stop: T_down plateau and/or shock thickness ----
            if CONVERGENCE.get('enable', False):
                cc = U.sum(axis=1)
                nn = cc[:, 0]
                ux = cc[:, 1] / nn
                TT = 2.0 / 3.0 * (cc[:, 4] / nn - ux**2)   # scalar T per cell
                T_down = float(np.median(TT[-25:-5]))       # deep post-shock, skip BC
                Tdown_hist.append(T_down)

                # Per-snapshot shock thickness, same definition the sweep
                # reports: max|d(n_scaled)/dx| with n_scaled normalized on the
                # domain end cells. NOT averaged over snapshots here -- this is
                # the raw, noisy per-step value; the split-half test below does
                # the averaging.
                n_scaled = (nn - nn[0]) / (nn[-1] - nn[0])
                thickness = float(np.max(np.abs(np.gradient(n_scaled, xj_vec))))
                th_hist.append(thickness)

                metric = CONVERGENCE.get('metric', 'both')
                use_T = metric in ('T_down', 'both')
                use_th = metric in ('thickness', 'both')

                if t >= CONVERGENCE['min_steps']:
                    ok_T, ok_th = not use_T, not use_th
                    msg = []

                    if use_T:
                        w = CONVERGENCE['window']
                        if len(Tdown_hist) >= w:
                            recent = Tdown_hist[-w:]
                            rel = (max(recent) - min(recent)) / abs(T_down)
                            ok_T = rel < CONVERGENCE['rel_tol']
                            msg.append(f'T_down={T_down:.4f} p2p/T={rel:.2e}'
                                       f'{"*" if ok_T else " "}')

                    if use_th:
                        wth = CONVERGENCE['th_window']
                        if len(th_hist) >= wth:
                            recent = np.asarray(th_hist[-wth:])
                            h = wth // 2
                            m1 = recent[:h].mean()
                            m2 = recent[h:].mean()
                            mall = recent.mean()
                            rel_th = abs(m2 - m1) / abs(mall)
                            ok_th = rel_th < CONVERGENCE['th_rel_tol']
                            msg.append(f'thick={mall:.4f} dhalf/mean={rel_th:.2e}'
                                       f'{"*" if ok_th else " "}')

                    if msg:
                        print(f'  [conv] {"  ".join(msg)}', flush=True)

                    if ok_T and ok_th:
                        print(f'*** CONVERGED at step {t} (t={t*dt:.2f}): '
                              f'metric={metric} ***', flush=True)
                        break

        if TIMING:
            _P7 = time.perf_counter()
            tim.append(dict(
                groups=num_groups,
                bc=_P1 - _P0, amr_fit=_P2 - _P1, amr_split=_P3 - _P2,
                fit_batch=_P3b - _P3, parallel=_P4 - _P3b, unpack=_P5 - _P4 - 0.0,
                transport=_P6 - _P5, io=_P7 - _P6, total=_P7 - _P0,
                c_fit=cell_t[0], c_coll=cell_t[1], c_flux=cell_t[2], c_diag=cell_t[3]))

    if TIMING and len(tim) > 10:
        _print_timing(tim, N_JOBS, numXj)

if __name__ == '__main__':
    run_simulation()
