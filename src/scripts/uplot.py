import glob
import os
import re
import numpy as np
from matplotlib import pyplot as plt
from ..config_1d import CONSTANTS, FREESTREAM_PARAMS, PHYS_SPACE, GROUP_PARAMS, VELOCITY_SPACE
from ..shock_helper import calculate_velocity_grid
from ..physics.moments import invert
from scipy.interpolate import interp1d
from scipy import special


# data = np.load('simulation_data/U20.npy')
data1 = np.load('simulation_data/U1000.npy')

# Average the last N saved snapshots for a cleaner profile. Each series
# (U, Tx, tau, q) is averaged independently over its own trailing N steps —
# they share the same save cadence but step indices may not line up 1:1 if
# any series started/stopped at different times. Requires the trailing N
# snapshots in each series to share a shape (no mid-window grid refinement).
N_AVG = 1


def _avg_last_n(prefix, n_avg=N_AVG):
    pat = re.compile(rf'{prefix}(\d+)\.npy$')
    steps = sorted(
        int(pat.search(os.path.basename(p)).group(1))
        for p in glob.glob(f'simulation_data/{prefix}*.npy')
        if pat.search(os.path.basename(p))
    )
    if not steps:
        raise FileNotFoundError(f'No simulation_data/{prefix}*.npy frames found.')
    last_steps = steps[-n_avg:]
    frames = [np.load(f'simulation_data/{prefix}{s}.npy') for s in last_steps]
    ref_shape = frames[-1].shape
    if any(f.shape != ref_shape for f in frames):
        bad = [(s, f.shape) for s, f in zip(last_steps, frames) if f.shape != ref_shape]
        raise ValueError(
            f'Cannot average last {n_avg} {prefix} snapshots — shape mismatch '
            f'vs latest {ref_shape}: {bad}. Pick a window after the last refinement.'
        )
    avg = np.mean(frames, axis=0)
    print(f'{prefix:<5} = mean of steps {last_steps[0]}..{last_steps[-1]} '
          f'(N={len(last_steps)}), shape {avg.shape}')
    return avg


data2  = _avg_last_n('U')
Tx     = _avg_last_n('Tx')
tau_xx = _avg_last_n('tau')
qx     = _avg_last_n('q')
data3 = np.load('simulation_data/U100.npy')
data2 = np.load('simulation_data/U4300.npy')
THICK_STEP_RANGE = (0, 4300)
# dsmc = np.loadtxt('plots/dsmc.txt')
# dsmcT = np.loadtxt('plots/dsmcT.txt')
# dsmc_hard = np.loadtxt('plots/dsmc_hard.txt')
# dsmcT_hard = np.loadtxt('plots/dsmcT_hard.txt')
# dsmc_vhs = np.loadtxt('plots/dsmc_vhs.txt')
# dsmcT_vhs = np.loadtxt('plots/dsmcT_vhs.txt')
clarke_n = np.loadtxt('plots/clarkemach9n.npy')
clarke_T = np.loadtxt('plots/clarkemach9T.npy')
clarke_Tx = np.loadtxt('plots/clarkemach9Tx.npy')


alsmeyer_205 = np.loadtxt('plots/alsmeyer_205.txt')
# alsmeyer_9 = np.loadtxt('plots/alsmeyer_9.txt')
# plt.plot([1, 2, 4, 8, 14], [65.3/65.3, 65.3/37.7, 65.3/24.8, 65.3/22.1, 65.3/19.9], '^-', color='black')
# plt.xlabel('Threads', fontsize=16)
# plt.ylabel('Relative speedup', fontsize=16)
# plt.show()

x = np.linspace(*PHYS_SPACE['xj_range'], PHYS_SPACE['num_xj'])
# x = np.linspace(-20, 20, 201)
x2 = np.linspace(-15, 15, 151)

R = CONSTANTS['R']
m = CONSTANTS['m']
T1 = FREESTREAM_PARAMS['T1']
P1 = FREESTREAM_PARAMS['P1']
d_ref = CONSTANTS['d']
gamma = CONSTANTS['gamma']
rho1    = P1 / (R * T1)
n_ref = P1/(R * T1) * 1/m
sigma_ref = np.pi * d_ref**2
lam_ref = 1/(n_ref * sigma_ref)

# Normalize the shock thickness by the MODEL's own upstream viscosity, i.e.
# the viscosity of the VHS gas actually simulated -- NOT real argon's.
# MGME uses a VHS kernel (d_ref=3.974e-10, T_ref=273, omega_visc=0.7), the same
# parametrization as the Panesi DSMC code, whose Chapman-Enskog viscosity at
# T1=300 K is VIS1 = 2.1535e-5 Pa.s (printed by rshocko). Real argon is
# ~2.27-2.29e-5, ~6% higher; using it would inflate lam/delta by ~6% and break
# consistency with the DSMC points (which normalize by VIS1). The (16/5)
# Chapman-Enskog form is Alsmeyer's convention; only the viscosity value changes.
# NOTE: recompute VIS1 if d_ref or omega change (Bird VHS formula, see rshock.f).
mu_vhs_300K = 2.1535e-5   # Pa.s  -- DSMC VIS1 (model viscosity, not real argon)
lam_alsmeyer  = 16/5 * mu_vhs_300K / (rho1 * np.sqrt(2 * np.pi * R * T1))
print(f'lam_ref      = {lam_ref*1000:.4f} mm')
print(f'lam_alsmeyer = {lam_alsmeyer*1000:.4f} mm  (model VIS1; real-argon would give 1.086-1.098 mm)')

x_scale = x #* lam_ref/0.001098
x2_scale = x2 * (lam_ref / lam_alsmeyer)

# ── DSMC (Panesi rshock) shock thickness, converted into the lam_alsmeyer
# convention used throughout this script so it overlays the MGME/Alsmeyer
# points directly. dsmc.dat's x-axis is in whatever upstream mfp rshocko used
# to scale the grid; rshocko prints that exact mfp into shock.out
# ("Mean Free Path=...m"). We read it from there and rescale, so this is
# robust to the rshock mfp convention (VHS kinetic, viscosity, 16/5, ...).
DSMC_DIR = '/home/achang/Panesi'   # directory holding dsmc.dat and shock.out


def _dsmc_lambda(shock_out):
    """Upstream mfp (m) rshocko used to scale dsmc.dat's x-axis."""
    with open(shock_out) as fh:
        for line in fh:
            mobj = re.search(r'Mean Free Path=\s*([0-9.+\-Ee]+)\s*m', line)
            if mobj:
                return float(mobj.group(1))
    raise ValueError(f'No "Mean Free Path=" line in {shock_out}')


def dsmc_shock_thickness(dsmc_dir=DSMC_DIR):
    """max|d(rho_norm)/dx| from dsmc.dat, converted to lam_alsmeyer units.

    dsmc.dat cols: x [lam_dsmc], rho_norm (0->1), T_t, T_r, V. The native
    gradient is lam_dsmc/delta; multiply by lam_alsmeyer/lam_dsmc to express
    the same physical thickness in the (16/5) Chapman-Enskog / Alsmeyer mfp.
    Returns (thick_alsmeyer, thick_native, lam_dsmc_m).
    """
    arr = np.loadtxt(os.path.join(dsmc_dir, 'dsmc.dat'), skiprows=2)
    xq, rho = arr[:, 0], arr[:, 1]
    order = np.argsort(xq)
    xq, rho = xq[order], rho[order]
    grad = np.abs(np.gradient(rho, xq))[2:-2]   # trim boundary noise
    thick_native = float(grad.max())            # = lam_dsmc / delta
    lam_dsmc = _dsmc_lambda(os.path.join(dsmc_dir, 'shock.out'))
    thick_alsmeyer = thick_native * (lam_alsmeyer / lam_dsmc)
    return thick_alsmeyer, thick_native, lam_dsmc


try:
    dsmc_thick, dsmc_thick_native, dsmc_lam = dsmc_shock_thickness()
    print(f'DSMC (rshock): lam_dsmc={dsmc_lam*1e3:.4f} mm  '
          f'native max|dn/dx|={dsmc_thick_native:.4f} (lam_dsmc/delta)  '
          f'-> {dsmc_thick:.4f} (lam_alsmeyer/delta)')
except (OSError, ValueError) as exc:
    dsmc_thick = 0.2285
    print(f'DSMC load failed ({exc}); falling back to hardcoded {dsmc_thick}')

# y = np.sum(data, axis=1)[:, 0]
n1 = np.sum(data1, axis=1)[:, 0]
n2 = np.sum(data2, axis=1)[:, 0]
n3 = np.sum(data3, axis=1)[:, 0]
u1 = np.sum(data1, axis=1)[:, 1]
u2 = np.sum(data2, axis=1)[:, 1]
T1 = np.sum(data1, axis=1)[:, 4]
T2 = np.sum(data2, axis=1)[:, 4]
temperature1 = 2/3 * ((T1 / n1) - (u1 / n1)**2)
temperature2 = 2/3 * ((T2 / n2) - (u2 / n2)**2)
vel2 = u2 / n2

# Analytic Rankine-Hugoniot downstream ratios for the current Mach number
# (was hardcoded to the Mach 2 values, which inflated the thickness metric at
# any other Mach -- normalize by the RH jump for the Ma1 actually configured).
_Ma1 = FREESTREAM_PARAMS['Ma1']
n2_true = (gamma + 1) * _Ma1**2 / ((gamma - 1) * _Ma1**2 + 2)
T2_true = (((gamma - 1) * _Ma1**2 + 2) * (2 * gamma * _Ma1**2 - (gamma - 1))) \
    / ((gamma + 1)**2 * _Ma1**2)
n1_scale = (n1 - n1[0]) / (n2[-1] - n1[0])
n2_scale = (n2 - n2[0]) / (n2_true - n2[0])
n3_scale = (n3 - n3[0]) / (n3[-1] - n3[0])
u2_scale = (u2 - u2[0]) / (u2[-1] - u2[0])
T1_scale = (T1 - T1[0]) / (T1[-1] - T1[0])
T2_scale = (T2 - T2[0]) / (T2[-1] - T2[0])
Tx_scale = (Tx - Tx[0]) / (Tx[-1] - Tx[0])
temperature1_scale = (temperature1 - temperature1[0]) / (temperature1[-1] - temperature1[0])
temperature2_scale = (temperature2 - temperature2[0]) / (T2_true - temperature2[0])
vel2_scale = (vel2 - vel2[-1]) / (vel2[0] - vel2[-1])

shock_thick  = np.max(np.abs(np.gradient(n2, x2_scale))) / (n2_true - 1)
shock_thick_als  = np.max(np.abs(np.gradient(alsmeyer_205[:, 1], alsmeyer_205[:, 0])))
print(f'  Alsmeyer: max|dn/dx|={abs(shock_thick_als):.4f}')
print(f'  Current : max|dn/dx|={abs(shock_thick):.4f}')

# Interpolate to get smooth curves of the DSMC data.
f = interp1d(x2_scale, n2_scale, kind='cubic')
ft = interp1d(x2_scale, temperature2_scale, kind='cubic')
x_new = np.linspace(0.00, 1.0, 48)


plt.rcParams.update({
    'font.family': 'serif',
    'text.usetex': False,
    'mathtext.fontset': 'cm',   # Computer Modern — same font as LaTeX
})
interp    = interp1d(n2_scale, x2_scale)
x_center  = interp(0.5)

x_centered = x2_scale - x_center
mask = (x_centered >= -7.8) & (x_centered <= 9.1)
mask = (x_centered >= -27) & (x_centered <= 25)
idx  = np.where(mask)[0]
f_als       = interp1d(alsmeyer_205[:, 0], alsmeyer_205[:, 1],
                        kind='cubic', bounds_error=False, fill_value=(0.0, 1.0))
x_als_fine  = np.linspace(alsmeyer_205[0, 0], alsmeyer_205[-1, 0], 300)
y_als_fine  = f_als(x_als_fine)

print(x_centered[np.argmax(np.abs(np.gradient(n2_scale, x_centered)))])

# dn/dx
dndx = np.gradient(n2_scale, x2_scale)
fig3 = plt.figure(figsize=(6, 6))
ax3 = fig3.add_subplot(111)
ax3.plot(n2_scale, dndx)
# ax3.plot(x_centered, data2[:, 8, 0], label='[7.7, 9.8]')
# ax3.plot(x_centered, data2[:, 9, 0], label='[9.8, 11.8]')
# ax3.vlines(0.30244495796895343, 0.0, 1.0)
ax3.set_ylabel('dn/dx')
ax3.set_xlabel('rho*')
# ax3.legend()
plt.savefig('plots/dndx.pdf')


fig = plt.figure(figsize=(7, 6))
ax1 = fig.add_subplot(111)
# ax1.plot(x_centered[idx], n1_scale[idx], '--', color='black', linewidth=1.6, label=r'$\omega = 0.811$')
ax1.plot(x_centered[idx], n2_scale[idx], color='black', linewidth=1.6, label=r'$n$')
# ax1.plot(x_centered[idx], n3_scale[idx], '-.', color='black', linewidth=1.6, label=r'$\omega = 0.5$')
ax1.plot(x_centered[idx], temperature2_scale[idx], color='red', linewidth=1.6, label=r'$T$')
# ax1.plot(x_centered[idx], Tx_scale[idx], color='blue', linewidth=1.6, label=r'$T_x$')
# ax1.scatter(x_als_fine[0::10], y_als_fine[0::10],  color='black', marker='s', s=30, linewidths=1.1, facecolors='none', label=r'Alsmeyer')
# ax1.vlines(1., 0.0, 1.0)
# ax1.hlines(0.743, -10.0, 10.0)
# ax1.plot(x2_scale + 0.07, n1_scale, color='purple')
# ax1.plot(x2_scale + 0.055, temperature1_scale, color='indigo')
# ax1.plot(x_scale, vel2_scale, color='blue')
# ax1.scatter(x_plot, y_plot, color='black', marker='o', facecolors='none', s=60, linewidths=1.3, zorder=5)
# ax1.plot(1 - dsmc[:, 0], dsmc[:, 1], color='black', linewidth=1.3)
# ax1.plot(1 - dsmc_hard[:, 0], dsmc_hard[:, 1], '--', color='green')
# ax1.plot(1 - dsmc_vhs[:, 0], dsmc_vhs[:, 1], '--', color='green')
# ax1.scatter(x_plot, y_plot, color='red', marker='o', facecolors='none', s=60, linewidths=1.3, zorder=5)
# ax1.plot(1 - dsmcT[:, 0], dsmcT[:, 1], color='red', linewidth=1.3)
# ax1.plot(1 - dsmcT_hard[:, 0], dsmcT_hard[:, 1], '--', color='red')
# ax1.plot(1 - dsmcT_vhs[:, 0], dsmcT_vhs[:, 1], '--', color='red')
# interp    = interp1d(clarke_n[:, 1], 1 - clarke_n[:, 0])
# x_center_clarke  = interp(0.5)

# ax1.scatter(1 - clarke_n[:, 0] - x_center_clarke, clarke_n[:, 1], color='black', facecolors='none')
# ax1.scatter(1 - clarke_T[:, 0] - x_center_clarke, clarke_T[:, 1], color='red', facecolors='none')
# ax1.scatter(1 - clarke_Tx[:, 0] - x_center_clarke, clarke_Tx[:, 1], color='blue', facecolors='none')


ax1.set_xlabel(r'$\mathbf{x/\lambda_{ref}}$ ', fontsize=18)
# ax1.set_xlabel(r'$\mathbf{x} [m]$ ', fontsize=18)
ax1.set_ylabel(r'$\mathbf{\rho_n}, \mathbf{T_n}$', fontsize=18)
ax1.tick_params(axis='both',labelsize=16)
ax1.legend(fontsize=16, frameon=False)
ax1.tick_params(axis='both', which='major', direction='in', length=6, width=1.4)
ax1.tick_params(axis='both', which='minor', direction='in')
ax1.set_title(r'$\omega = 0.7, \alpha = 1.0$', fontsize=18)
ax1.minorticks_on()
# ax1.grid()
# ax1.set_xlim(-10, 10)
ax1.spines[['top', 'right']].set_visible(False)
ax1.spines[['left', 'bottom']].set_linewidth(1.2)
plt.tight_layout()
plt.savefig('plots/profile.pdf')

# fig2 = plt.figure(figsize=(6, 6))
# ax2 = fig2.add_subplot(111)
# ax2.plot(x_centered, tau_xx[:, 0, 0], color='black')
# ax2.set_xlabel('x/lam_ref', fontsize=18)
# ax2.set_ylabel('shear stress', fontsize=18)
# plt.savefig('plots/tauxx.pdf')

# fig4 = plt.figure(figsize=(6, 6))
# ax4 = fig4.add_subplot(111)
# ax4.plot(x_centered, qx[:, 0], color='black')
# ax4.set_xlabel('x/lam_ref', fontsize=18)
# ax4.set_ylabel('heat flux', fontsize=18)
# plt.savefig('plots/qx.pdf')

# ── Shock-thickness trend: max|dn/dx| per saved U snapshot over a step range.
# Tracks convergence to steady state. Set THICK_STEP_RANGE = (lo, hi) to bound
# the steps included; None on either side means "open-ended".


_pat = re.compile(r'U(\d+)\.npy$')
_all_steps = sorted(
    int(_pat.search(os.path.basename(p)).group(1))
    for p in glob.glob('simulation_data/U*.npy')
    if _pat.search(os.path.basename(p))
)
_lo = THICK_STEP_RANGE[0] if THICK_STEP_RANGE[0] is not None else _all_steps[0]
_hi = THICK_STEP_RANGE[1] if THICK_STEP_RANGE[1] is not None else _all_steps[-1]
thick_steps = [s for s in _all_steps if _lo <= s <= _hi]

thick_trend = []
for s in thick_steps:
    Us = np.load(f'simulation_data/U{s}.npy')
    n_s = np.sum(Us, axis=1)[:, 0]                       # group-summed density
    n_s_norm = (n_s - n_s[0]) / (n2_true - n_s[0])
    # Build this snapshot's own x-grid (numXj may differ across the range).
    x_s = np.linspace(*PHYS_SPACE['xj_range'], Us.shape[0]) * (lam_ref / lam_alsmeyer)
    thick_trend.append(np.max(np.abs(np.gradient(n_s_norm, x_s))))
thick_trend = np.array(thick_trend)

print(f'Shock-thickness trend over steps {thick_steps[0]}..{thick_steps[-1]} '
      f'(N={len(thick_steps)}): max|dn/dx| last={thick_trend[-1]:.4f}, '
      f'mean(last 10)={thick_trend[-10:].mean():.4f}')

fig5 = plt.figure(figsize=(7, 5))
ax5 = fig5.add_subplot(111)
ax5.plot(thick_steps, thick_trend, '-', color='black', linewidth=1.4)
ax5.scatter(thick_steps, thick_trend, s=14, color='black')
ax5.axhline(shock_thick_als, color='blue', linestyle='--', linewidth=1.2,
            label=f'Alsmeyer = {shock_thick_als:.4f}')
ax5.axhline(dsmc_thick, color='green', linestyle='--', linewidth=1.2,
            label=f'DSMC = {dsmc_thick:.4f}')
ax5.set_xlabel('simulation step', fontsize=14)
ax5.set_ylabel(r'max$|dn^*/dx|$ ', fontsize=14)
ax5.set_title('Shock-thickness convergence trend', fontsize=14)
ax5.legend(fontsize=11, frameon=False)
ax5.tick_params(axis='both', labelsize=12)
plt.tight_layout()
plt.savefig('plots/shock_thickness_trend.pdf')

plt.show()