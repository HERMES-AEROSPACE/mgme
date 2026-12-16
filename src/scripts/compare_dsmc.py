"""Mach 2 MGME vs DSMC (Panesi rshock) shock-profile comparison.

Both series are placed on a common length unit: the (16/5) Chapman-Enskog
/ Alsmeyer viscosity mean free path computed from the SAME VHS model
viscosity the two codes share (omega=0.7, d_ref=3.974e-10, T_ref=273 ->
VIS1 = 2.1535e-5 Pa.s at T1=300 K). See uplot.py / shock_thick.py for why
this is the apples-to-apples convention.

  - MGME x is stored in lam_ref = 1/(n1*pi*d_ref^2) (geometric mfp).
    Convert: x_alsm = x * lam_ref/lam_alsmeyer.
  - DSMC dsmc.dat x is in whatever mfp rshocko used to scale the grid;
    that exact value is printed into shock.out ("Mean Free Path= ...m").
    Convert: x_alsm = x * lam_dsmc/lam_alsmeyer.

Run:  python3 -m src.scripts.compare_ma2_dsmc
Output: plots/ma2_mgme_vs_dsmc.pdf  + printed thickness comparison.
"""
import glob
import os
import re

import numpy as np
from matplotlib import pyplot as plt
from scipy.interpolate import CubicSpline, interp1d

from ..config_1d import CONSTANTS, FREESTREAM_PARAMS, PHYS_SPACE

# ---------------------------------------------------------------- references
R = CONSTANTS['R']
m = CONSTANTS['m']
d_ref = CONSTANTS['d']
gamma = CONSTANTS['gamma']
T1 = FREESTREAM_PARAMS['T1']
P1 = FREESTREAM_PARAMS['P1']
rho1 = P1 / (R * T1)
n_ref = rho1 / m
lam_ref = 1.0 / (n_ref * np.pi * d_ref**2)            # geometric mfp (MGME unit)

# Shared VHS model viscosity at T1 (= DSMC rshock VIS1; NOT real argon).
# Recompute if omega or d_ref change (Bird VHS formula, see rshock.f).
mu_vhs_300K = 2.1535e-5
lam_alsmeyer = 16/5 * mu_vhs_300K / (rho1 * np.sqrt(2 * np.pi * R * T1))

# MGME's moment temperature T = 2/3(e/n - u^2) equals T/T_ref (T_ref=273,
# matching the driver).
T_ref = 273.0
T1_nd = T1 / T_ref


def _set_mach(mach):
    """Bind the Mach-dependent reference quantities (RH endpoints n2/n1 & T2,
    upstream u1_nd in c_ref units, and the DSMC sweep dir) as module globals.
    Lets the script target any Mach for a per-Mach sweep comparison; defaults
    to config Ma1. RH endpoints use the ANALYTIC jump (matches DSMC dsmc.dat,
    which rshocko normalizes by analytic DENS(2)/T(2)). u1_nd
    (=u1/sqrt(2 R T_ref)) feeds the heat-flux/stress normalizations
    (qx/q0=2*qx_nd/u1_nd^3, tau/(rho1 u1^2)=tau_nd/u1_nd^2)."""
    global Ma1, n2_over_n1, T2_over_T1, T2_nd, u1_nd, DSMC_DIR
    Ma1 = float(mach)
    n2_over_n1 = (gamma + 1) * Ma1**2 / ((gamma - 1) * Ma1**2 + 2)
    T2_over_T1 = (((gamma - 1) * Ma1**2 + 2) * (2 * gamma * Ma1**2 - (gamma - 1))
                  / ((gamma + 1)**2 * Ma1**2))
    T2_nd = T2_over_T1 * T1 / T_ref
    u1_nd = (Ma1 * np.sqrt(gamma * R * T1)) / np.sqrt(2 * R * T_ref)
    DSMC_DIR = f'/home/achang/Panesi/dsmc_sweep/Ma{int(round(Ma1))}'


_set_mach(FREESTREAM_PARAMS['Ma1'])

# Number of trailing snapshots to average (average-then-measure: average the
# raw moment fields first, then take one max|gradient| on the smoothed field;
# less noise-biased than measuring each noisy snapshot then averaging).
N_AVG = 10

# MGME snapshot directory (overridable via main() --datadir for a per-Mach
# archived sweep dir, e.g. simulation_data/Ma4). DSMC_DIR is set by _set_mach.
DATADIR = 'simulation_data'


# ----------------------------------------------------------------- MGME load
def last_n_steps(n_avg):
    steps = sorted(int(re.search(r'U(\d+)\.npy', os.path.basename(p)).group(1))
                   for p in glob.glob(os.path.join(DATADIR, 'U*.npy')))
    return steps[-n_avg:]


def load_mgme(n_avg=N_AVG, step=None):
    """Return (x_alsm_centered, n_norm, T_norm) from the average of the last
    n_avg MGME snapshots (or a single `step` if given). Density and
    temperature are normalized by the ANALYTIC Rankine-Hugoniot jump to match
    DSMC's dsmc.dat convention."""
    steps = [step] if step is not None else last_n_steps(n_avg)
    U = np.mean([np.load(os.path.join(DATADIR, f'U{s}.npy')) for s in steps], axis=0)
    cell = U.sum(axis=1)                                # sum over groups
    n = cell[:, 0]
    ux = cell[:, 1] / n
    T = 2/3 * (cell[:, 4] / n - ux**2)                  # nondim translational T (= T/T_ref)

    x = np.linspace(*PHYS_SPACE['xj_range'], PHYS_SPACE['num_xj'])
    x_alsm = x * (lam_ref / lam_alsmeyer)

    # Own-asymptote (shock-frame) normalization: scale each profile by ITS OWN
    # upstream/downstream plateau instead of the analytic RH jump. Rationale:
    # with a well-posed (non-pinning) 'characteristic' outlet the shock
    # translates slowly (drift w~-0.013), so the lab-frame downstream BULK sits
    # ~1% below RH purely KINEMATICALLY (shock-frame mass flux n*(u-w) is
    # conserved; verified). Normalizing by the analytic RH then shows the
    # plateau under 1.0, which reads like a conservation/RH failure even though
    # the physics is sound. Own-asymptote norm (standard Alsmeyer/Mott-Smith
    # convention) puts the plateau at 1.0 and isolates SHAPE/THICKNESS, which is
    # what this comparison is about. CAVEAT: rescales the gradient by
    # ~(n2_RH-1)/(n_bulk-1) ~ +1%, so the reported thickness shifts slightly vs
    # the analytic-RH convention; the load print reports n_bulk and its
    # kinematic % deficit so that shift stays traceable.
    #
    # Downstream plateau via a TRIMMED-BULK median: median over a deep
    # post-shock window that EXCLUDES the last TRIM_BC cells. Those outlet
    # cells are pulled toward true RH by the 'characteristic' BC (it imposes
    # p=p2), so they sit ABOVE the bulk plateau (which itself sits ~1% below RH
    # from the kinematic drift). Anchoring "1.0" on the last-5 cells made the
    # bulk read ~0.99 and "creep up" to the edge. The bulk median instead puts
    # the physical plateau flat at 1.0; the BC cells then show a small (~1%)
    # uptick at the very outlet (trim the plot x-range if undesired). Median
    # (not mean) de-noises the MC scatter. Upstream is the clean Dirichlet
    # freestream (mean of the first cells).
    TRIM_BC, BULK_WIN = 5, 30
    n_up = n[:5].mean()
    T_up = T[:5].mean()
    n_dn = float(np.median(n[-(TRIM_BC + BULK_WIN):-TRIM_BC]))
    T_dn = float(np.median(T[-(TRIM_BC + BULK_WIN):-TRIM_BC]))
    n_norm = (n - n_up) / (n_dn - n_up)
    T_norm = (T - T_up) / (T_dn - T_up)

    # Analytic-RH normalization for the THICKNESS METRIC, kept SEPARATE from the
    # trimmed-bulk plot normalization above. The metric divides the gradient by
    # the TRUE physical jump (1 -> n2_RH), the same denominator DSMC uses, so the
    # comparison is apples-to-apples. Using the trimmed-bulk plot curve instead
    # would divide by MGME's drift-deflated bulk (~1% low) and inflate the
    # reported delta by ~1.5% -- a kinematic artifact, not shock structure.
    n_norm_RH = (n - 1.0) / (n2_over_n1 - 1.0)
    T_norm_RH = (T - T1_nd) / (T2_nd - T1_nd)

    x_c = _center_on_half(x_alsm, n_norm)
    print(f'MGME avg steps {steps[0]}..{steps[-1]} (N={len(steps)}): '
          f'n_bulk={n_dn:.3f} (RH={n2_over_n1:.3f}, '
          f'{100*(n_dn-n2_over_n1)/n2_over_n1:+.2f}% kinematic), '
          f'n_outlet={n[-1]:.3f}, {U.shape[1]} groups')
    print(f'  plot norm: trimmed-bulk n=[{n_up:.3f},{n_dn:.3f}] '
          f'T=[{T_up:.3f},{T_dn:.3f}] (bulk plateau -> 1.0); '
          f'thickness metric uses analytic-RH jump (1->{n2_over_n1:.3f})')
    return x_c, n_norm, T_norm, n_norm_RH, T_norm_RH


# ----------------------------------------------------------------- DSMC load
def dsmc_lambda(dsmc_dir):
    """mfp that rshock used to scale dsmc.dat's x grid.

    rshock.stdout prints THREE mean free paths at setup, in order:
      1) Chapman-Enskog mfp   (== the "Mean Free Path=" line in shock.out)
      2) VHS-viscosity mfp    <- dsmc.dat's x column is normalized by THIS
      3) Alsmeyer mfp
    The grid is scaled by (2), NOT the Chapman-Enskog value in shock.out, so
    that is what we must divide by to undo and re-express x in lam_alsmeyer.
    (Using shock.out's CE value compresses the DSMC profile ~17% and inflates
    its gradient -- e.g. Ma3 DSMC reads 0.329 instead of the correct 0.280.)"""
    vals = []
    with open(os.path.join(dsmc_dir, 'rshock.stdout')) as fh:
        for line in fh:
            m = re.match(r'^\s*([-+]?\d+\.\d+E[-+]\d+)\s*$', line)
            if m:
                vals.append(float(m.group(1)))
            if len(vals) == 3:
                break
    if len(vals) < 2:
        raise ValueError(f'Expected >=2 RMFP values in {dsmc_dir}/rshock.stdout')
    return vals[1]                                       # VHS-viscosity mfp


def load_dsmc(dsmc_dir=None):
    dsmc_dir = dsmc_dir or DSMC_DIR
    arr = np.loadtxt(os.path.join(dsmc_dir, 'dsmc.dat'), skiprows=2)
    x, rho, Tt = arr[:, 0], arr[:, 1], arr[:, 2]       # already 0->1 normalized
    order = np.argsort(x)
    x, rho, Tt = x[order], rho[order], Tt[order]
    lam_dsmc = dsmc_lambda(dsmc_dir)
    x_alsm = x * (lam_dsmc / lam_alsmeyer)
    x_c = _center_on_half(x_alsm, rho)
    print(f'DSMC: lam_dsmc={lam_dsmc*1e3:.4f} mm -> rescaled by '
          f'{lam_dsmc/lam_alsmeyer:.4f} to Alsmeyer units')
    return x_c, rho, Tt


# --------------------------------------------------------------- velocity (u)
def load_mgme_velocity(n_avg=N_AVG, step=None):
    """Return (x_centered, v_norm) — axial bulk velocity ux = (n ux)/n averaged
    over the last n_avg snapshots, normalized own-asymptote to [0,1] (0
    upstream -> 1 downstream) so it matches DSMC dsmc.dat's
    VVNORM = (V - U1)/(U2 - U1). Same x rescale/centering as load_mgme."""
    steps = [step] if step is not None else last_n_steps(n_avg)
    U = np.mean([np.load(os.path.join(DATADIR, f'U{s}.npy')) for s in steps], axis=0)
    cell = U.sum(axis=1)
    n = cell[:, 0]
    ux = cell[:, 1] / n
    x = np.linspace(*PHYS_SPACE['xj_range'], PHYS_SPACE['num_xj']) * (lam_ref / lam_alsmeyer)
    # Own-asymptote endpoints, same TRIM_BC/BULK_WIN trimmed-bulk median as
    # load_mgme: upstream = clean Dirichlet freestream mean, downstream = deep
    # post-shock median excluding the BC-pulled outlet cells.
    TRIM_BC, BULK_WIN = 5, 30
    u_up = ux[:5].mean()
    u_dn = float(np.median(ux[-(TRIM_BC + BULK_WIN):-TRIM_BC]))
    v_norm = (ux - u_up) / (u_dn - u_up)
    n_up = n[:5].mean()
    n_dn = float(np.median(n[-(TRIM_BC + BULK_WIN):-TRIM_BC]))
    x_c = _center_on_half(x, (n - n_up) / (n_dn - n_up))
    print(f'MGME velocity: u_up={u_up:.3f} -> u_dn={u_dn:.3f} (nondim, /c_ref)')
    return x_c, v_norm


def load_dsmc_velocity(dsmc_dir=None):
    """Return (x_centered, v_norm) — DSMC axial velocity normalized 0->1, read
    from dsmc.dat column 5 (VVNORM). Same x rescale/centering as load_dsmc."""
    dsmc_dir = dsmc_dir or DSMC_DIR
    arr = np.loadtxt(os.path.join(dsmc_dir, 'dsmc.dat'), skiprows=2)
    x, rho, v = arr[:, 0], arr[:, 1], arr[:, 4]
    order = np.argsort(x)
    x, rho, v = x[order], rho[order], v[order]
    x_alsm = x * (dsmc_lambda(dsmc_dir) / lam_alsmeyer)
    x_c = _center_on_half(x_alsm, rho)
    return x_c, v


# ------------------------------------------- x-direction temperature (Tx)
def load_mgme_Tx(n_avg=N_AVG, step=None):
    """Return (x_centered, Tx_norm) — MGME x-direction translational temperature,
    own-asymptote normalized to [0,1] (same trimmed-bulk convention as load_mgme;
    the shock interior overshoots above 1).

    Reads the driver's Tx{}.npy diagnostic (boltzmann_shock.step, line ~307):
    Tx_file = <vx^2>_samples - ux^2 = <cx^2>, the sampled x-variance in c_ref
    velocity units. Because c_ref=sqrt(2 R T_ref), the per-axis variance is T/2,
    so Tx_file is HALF the physical directional temperature (Tx_phys = 2*<cx^2>,
    equals T at equilibrium). Own-asymptote normalization cancels the factor 2,
    so Tx_file normalizes to exactly the physical directional-temperature shape,
    matching DSMC's (full-variance) Tx*.

    NB: do NOT use T + tau_xx/n here — that mixes the full-scale T with the
    half-scale sampled stress and yields (T + Tx_phys)/2, which under-shows the
    overshoot by ~2x. See project_dsmc_tx_comparison."""
    steps = [step] if step is not None else last_n_steps(n_avg)
    U  = np.mean([np.load(os.path.join(DATADIR, f'U{s}.npy'))  for s in steps], axis=0)
    Tx = np.mean([np.load(os.path.join(DATADIR, f'Tx{s}.npy')) for s in steps], axis=0)
    n = U.sum(axis=1)[:, 0]

    x = np.linspace(*PHYS_SPACE['xj_range'], PHYS_SPACE['num_xj']) * (lam_ref / lam_alsmeyer)
    TRIM_BC, BULK_WIN = 5, 30
    Tx_up = Tx[:5].mean()
    Tx_dn = float(np.median(Tx[-(TRIM_BC + BULK_WIN):-TRIM_BC]))
    Tx_norm = (Tx - Tx_up) / (Tx_dn - Tx_up)
    n_up = n[:5].mean()
    n_dn = float(np.median(n[-(TRIM_BC + BULK_WIN):-TRIM_BC]))
    x_c = _center_on_half(x, (n - n_up) / (n_dn - n_up))
    print(f'MGME Tx: <cx^2> up={Tx_up:.3f} dn={Tx_dn:.3f} (=T/2, c_ref units); '
          f'peak Tx*={Tx_norm.max():.3f}')
    return x_c, Tx_norm


def load_dsmc_Tx(dsmc_dir=None):
    """Return (x_centered, Tx_norm) — DSMC x-direction translational temperature,
    normalized 0->1 by the SAME analytic-RH endpoints as dsmc.dat's T_t (so it
    is directly comparable to load_dsmc's T curve; the interior overshoots >1).

    Reconstructed from existing files (NO rshocko re-run):
      Tx = T_t + (RMASS/BLTZ)(2Sx-Sy-Sz)/3, and heat.dsmc col 19 stores
      txxn = n*(2Sx-Sy-Sz)/(3*dens1*U1^2). Eliminating the raw variances,
        Tx* = T_t* + txxn * [Ma1^2 * gamma / (T2/T1 - 1)] / rho_ratio,
      with rho_ratio = n/n1 = 1 + rho*(n2/n1 - 1), and T_t*, rho* the analytic-RH
      normalized columns of dsmc.dat. Both shock endpoints are equilibrium
      (txxn->0) so Tx* -> T_t* there. U1^2*RMASS/BLTZ = Ma1^2*gamma*T1 folds the
      absolute units away, leaving only known RH ratios."""
    dsmc_dir = dsmc_dir or DSMC_DIR
    # dsmc.dat: x, rho*, T_t*, T_r*, V*  (all analytic-RH normalized)
    d = np.loadtxt(os.path.join(dsmc_dir, 'dsmc.dat'), skiprows=2)
    xd, rho_s, Tt_s = d[:, 0], d[:, 1], d[:, 2]
    od = np.argsort(xd); xd, rho_s, Tt_s = xd[od], rho_s[od], Tt_s[od]
    # heat.dsmc: col 0 = x (same xzero/fp centering), col 18 = txxn
    H = np.loadtxt(os.path.join(dsmc_dir, 'heat.dsmc'))
    xh, txxn = H[:, 0], H[:, 18]
    oh = np.argsort(xh); xh, txxn = xh[oh], txxn[oh]
    # rho*/T_t* live on dsmc.dat's grid; interpolate onto heat.dsmc's x (txxn's).
    rho_s_h = np.interp(xh, xd, rho_s)
    Tt_s_h = np.interp(xh, xd, Tt_s)
    rho_ratio = 1.0 + rho_s_h * (n2_over_n1 - 1.0)
    K = Ma1**2 * gamma / (T2_over_T1 - 1.0)
    Tx_norm = Tt_s_h + txxn * K / rho_ratio
    x_alsm = xh * (dsmc_lambda(dsmc_dir) / lam_alsmeyer)
    x_c = _center_on_half(x_alsm, rho_s_h)
    print(f'DSMC Tx: K={K:.3f}, peak Tx*={Tx_norm.max():.3f}')
    return x_c, Tx_norm


# ------------------------------------------------ heat flux + stress (fluxes)
def load_mgme_fluxes(n_avg=N_AVG):
    """MGME axial heat flux qx/q0 (q0=1/2 rho1 u1^3) and normal viscous stress
    tau_xx/(rho1 u1^2), centered on the density midpoint (same x convention as
    load_mgme). Averaged over the same last n_avg snapshots. tau_xx = P_xx - p
    is the deviatoric xx-stress straight from cell_stress_heatflux."""
    steps = last_n_steps(n_avg)
    U   = np.mean([np.load(os.path.join(DATADIR, f'U{s}.npy'))   for s in steps], axis=0)
    q   = np.mean([np.load(os.path.join(DATADIR, f'q{s}.npy'))   for s in steps], axis=0)
    tau = np.mean([np.load(os.path.join(DATADIR, f'tau{s}.npy')) for s in steps], axis=0)
    n = U.sum(axis=1)[:, 0]
    qx  = 2.0 * q[:, 0] / u1_nd**3        # -> q/q0  (matches DSMC normalization)
    txx = tau[:, 0, 0] / u1_nd**2         # -> tau_xx/(rho1 u1^2)
    x = np.linspace(*PHYS_SPACE['xj_range'], PHYS_SPACE['num_xj']) * (lam_ref / lam_alsmeyer)
    n_norm = (n - n[:5].mean()) / (np.median(n[-35:-5]) - n[:5].mean())
    x_c = _center_on_half(x, n_norm)
    print(f'MGME fluxes: qx/q0 peak={qx.min():+.3f}, tau_xx peak={txx.max():+.3f}')
    return x_c, qx, txx


def load_dsmc_fluxes(dsmc_dir=None):
    dsmc_dir = dsmc_dir or DSMC_DIR
    """DSMC axial heat flux qx/q0 and normal stress tau_xx/(rho1 u1^2) from the
    patched heat.dsmc (19 cols). qx is rebuilt from the sampled third-moment
    tensor: qx/q0 = 1/2 (q111 + q122 + q133), undoing the file's write-scalings
    (col2=5/6 q111, col5=5/2 q122, col7=5/2 q133). tau_xx is col 19 (sampled
    P_xx-p, already normalized by rho1 u1^2 in rshocko.f). x is already centered
    on the density midpoint (grid-xzero) and only needs the Alsmeyer rescale."""
    H = np.loadtxt(os.path.join(dsmc_dir, 'heat.dsmc'))
    if H.shape[1] < 19:
        raise ValueError(f'{dsmc_dir}/heat.dsmc has {H.shape[1]} cols; need 19 '
                         '(re-run the stress-patched rshocko to add tau_xx).')
    x = H[:, 0]
    q111 = H[:, 1] * 6.0/5.0
    q122 = H[:, 4] * 2.0/5.0
    q133 = H[:, 6] * 2.0/5.0
    qx  = 0.5 * (q111 + q122 + q133)      # q/q0
    txx = H[:, 18]                        # tau_xx/(rho1 u1^2)
    x_alsm = x * (dsmc_lambda(dsmc_dir) / lam_alsmeyer)
    print(f'DSMC fluxes: qx/q0 peak={qx.min():+.3f}, tau_xx peak={txx.max():+.3f}')
    return x_alsm, qx, txx


def plot_fluxes():
    xm, qxm, txm = load_mgme_fluxes()
    xd, qxd, txd = load_dsmc_fluxes()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(xm, qxm, '-', color='black', lw=1.8, label='MGME')
    ax1.scatter(xd[::2], qxd[::2], facecolors='none', edgecolors='red',
                marker='o', s=28, label='DSMC (rshock)')
    ax1.axhline(0, color='gray', lw=0.6)
    ax1.set_xlabel(r'$x / \lambda_{\rm alsm}$')
    ax1.set_ylabel(r'$q_x / (\frac{1}{2}\rho_1 u_1^3)$')
    ax1.set_title(f'Ma {Ma1:.0f} axial heat flux')
    ax1.set_xlim(-15, 15); ax1.legend()

    ax2.plot(xm, txm, '-', color='black', lw=1.8, label='MGME')
    ax2.scatter(xd[::2], txd[::2], facecolors='none', edgecolors='red',
                marker='o', s=28, label='DSMC (rshock)')
    ax2.axhline(0, color='gray', lw=0.6)
    ax2.set_xlabel(r'$x / \lambda_{\rm alsm}$')
    ax2.set_ylabel(r'$\tau_{xx} / (\rho_1 u_1^2)$')
    ax2.set_title(f'Ma {Ma1:.0f} normal viscous stress')
    ax2.set_xlim(-15, 15); ax2.legend()

    fig.tight_layout()
    out = 'plots/mgme_vs_dsmc_fluxes.pdf'
    fig.savefig(out)
    print(f'Wrote {out}')


# ----------------------------------------------------------------- helpers
def _center_on_half(x, rho_norm):
    """Shift x so the rho_norm=0.5 crossing sits at x=0."""
    f = interp1d(rho_norm, x, bounds_error=False, fill_value='extrapolate')
    return x - float(f(0.5))


def inverse_thickness(x, rho_norm, method='raw'):
    """max|d(rho_norm)/dx| in the x units supplied (= lam_alsmeyer/delta).

    method='raw' (default, what every published number used): central
    differences, max over the nodes. That reads LOW by O((dx/delta)^2) plus
    the peak falling between nodes: measured on one 601-cell MGME profile
    sampled at coarser spacing, -0.31% at 301 nodes and -1.16% at 151
    (delta/dx ~ 14); DSMC's dsmc.dat (delta/dx ~ 12.7) reads ~1% low the same
    way, so MGME-151 vs DSMC roughly cancel, but a finer MGME grid does not.
    method='spline': max |d/dx| of a cubic spline through the nodes, on a 20x
    finer grid: -0.06% at 151 nodes, and the 8-seed Ma3 DSMC scatter only
    goes 0.49% -> 0.56%, so it does not amplify DSMC noise materially.
    Both skip two nodes at each end."""
    if method == 'raw':
        g = np.abs(np.gradient(rho_norm, x))[2:-2]
        return float(g.max())
    if method != 'spline':
        raise ValueError(f"method must be 'raw' or 'spline', not {method!r}")
    cs = CubicSpline(x, rho_norm)
    xf = np.linspace(x[2], x[-3], 20 * (len(x) - 5) + 1)
    return float(np.abs(cs(xf, 1)).max())


# ----------------------------------------------------------------- main
def main():
    import argparse
    ap = argparse.ArgumentParser(description='MGME vs DSMC shock comparison')
    ap.add_argument('--mach', type=float, default=None,
                    help='Mach number (default: config Ma1). Sets RH endpoints '
                         'and the DSMC sweep dir.')
    ap.add_argument('--datadir', default=None,
                    help='MGME snapshot dir (default: simulation_data; for a '
                         'sweep run point at e.g. simulation_data/Ma4).')
    ap.add_argument('--fluxes', action='store_true',
                    help='also make the heat-flux/stress figure (needs a '
                         'stress-patched heat.dsmc with 19 columns).')
    args = ap.parse_args()


    plt.rcParams.update({
        'font.family': 'serif',
        'mathtext.fontset': 'cm',   # Computer Modern serif for math ($\lambda$, etc.)
    })
    global DATADIR
    if args.mach is not None:
        _set_mach(args.mach)
    if args.datadir is not None:
        DATADIR = args.datadir
    mtag = f'{int(round(Ma1))}'
    print(f'Ma1 = {Ma1}   datadir = {DATADIR}   DSMC = {DSMC_DIR}')
    print(f'lam_ref = {lam_ref*1e3:.4f} mm,  lam_alsmeyer = {lam_alsmeyer*1e3:.4f} mm,'
          f'  n2/n1 (RH) = {n2_over_n1:.4f}')

    xm, nm, Tm, nm_RH, Tm_RH = load_mgme()
    xd, nd, Td = load_dsmc()

    # Thickness METRIC uses the analytic-RH-normalized profile (nm_RH), NOT the
    # trimmed-bulk plot curve (nm). DSMC's dsmc.dat is already analytic-RH
    # normalized and reaches 1.0, so its own curve is the metric. The own-bulk
    # number is printed too, for transparency, but is drift-inflated and is NOT
    # the one to report.
    inv_m = inverse_thickness(xm, nm_RH)            # REPORTED (analytic-RH)
    inv_d = inverse_thickness(xd, nd)
    inv_m_bulk = inverse_thickness(xm, nm)          # own-bulk, reference only
    print('\n  Shock thickness (Alsmeyer units; inv = lam_alsm/delta)')
    print(f'    DSMC                 = {inv_d:.4f}  -> delta = {1/inv_d:.3f}')
    print(f'    MGME (analytic-RH)   = {inv_m:.4f}  -> delta = {1/inv_m:.3f}'
          f'   [REPORT] rel vs DSMC = {100*(inv_m-inv_d)/inv_d:+.2f}%')
    print(f'    MGME (own-bulk norm) = {inv_m_bulk:.4f}  -> delta = {1/inv_m_bulk:.3f}'
          f'   rel = {100*(inv_m_bulk-inv_d)/inv_d:+.2f}%  (drift-inflated; not reported)')
    # Same comparison with the spline metric (no node-sampling bias on either side).
    inv_m_s = inverse_thickness(xm, nm_RH, 'spline')
    inv_d_s = inverse_thickness(xd, nd, 'spline')
    print(f'    spline metric: DSMC = {inv_d_s:.4f}, MGME = {inv_m_s:.4f}'
          f'   [SPLINE] rel vs DSMC = {100*(inv_m_s-inv_d_s)/inv_d_s:+.2f}%')

    # Density and temperature on a SINGLE axes: both are normalized to [0,1]
    # (own-asymptote for MGME, analytic-RH for DSMC), so they share a y-scale.
    # MGME = solid lines, DSMC = open markers; density blue, temperature red.
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(xm, nm, '-', color='tab:blue', lw=1.8, label=r'MGME $\rho$')
    ax.plot(xm, Tm, '-', color='tab:red', lw=1.8, label=r'MGME $T$')
    ax.scatter(xd[::3], nd[::3], facecolors='none', edgecolors='tab:blue',
               marker='o', s=28, label=r'DSMC $\rho$')
    ax.scatter(xd[::3], Td[::3], facecolors='none', edgecolors='tab:red',
               marker='s', s=28, label=r'DSMC $T$')
    ax.set_xlabel(r'$x / \lambda_{\rm ref}$', fontsize=18)
    ax.set_ylabel(r'$\rho^*, T^*$', fontsize=18)
    ax.tick_params(axis='both', labelsize=14)
    ax.set_xlim(-15, 15)

    fig.tight_layout()
    out = f'plots/mgme_vs_dsmc_Ma{mtag}.pdf'
    fig.savefig(out)
    print(f'\nWrote {out}')

    # Heat flux + normal stress comparison (separate figure; opt-in).
    if args.fluxes:
        print()
        plot_fluxes()
        # rename the fluxes figure per Mach
        if os.path.exists('plots/mgme_vs_dsmc_fluxes.pdf'):
            os.replace('plots/mgme_vs_dsmc_fluxes.pdf',
                       f'plots/mgme_vs_dsmc_fluxes_Ma{mtag}.pdf')
            print(f'Wrote plots/mgme_vs_dsmc_fluxes_Ma{mtag}.pdf')


if __name__ == '__main__':
    main()
