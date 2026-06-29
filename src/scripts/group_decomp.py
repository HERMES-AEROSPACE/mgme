"""Per-group n(x) decomposition for the current shock run.

Plots n_g(x) for every velocity-space group g on top of the total n(x),
with the rho*=0.5 location and the max|dn/dx| location marked. Used to
identify which group(s) carry the residual downstream bias vs Alsmeyer.

Loads the time-averaged U (last N_AVG frames, matching uplot.py) and the
latest bounds. Writes plots/group_decomp.pdf.
"""
import glob
import os
import re

import numpy as np
from matplotlib import pyplot as plt
from scipy.interpolate import interp1d

from ..config_1d import CONSTANTS, FREESTREAM_PARAMS, PHYS_SPACE


N_AVG = 34   # match uplot.py


def _avg_last_n(prefix, n_avg=N_AVG):
    pat = re.compile(rf'{prefix}(\d+)\.npy$')
    paths = glob.glob(f'simulation_data/{prefix}*.npy')
    steps = sorted(int(pat.search(os.path.basename(p)).group(1))
                   for p in paths if pat.search(os.path.basename(p)))
    last = steps[-n_avg:]
    frames = [np.load(f'simulation_data/{prefix}{s}.npy') for s in last]
    ref = frames[-1].shape
    assert all(f.shape == ref for f in frames), \
        f'{prefix} shape mismatch in window {last}'
    print(f'{prefix} averaged over steps {last[0]}..{last[-1]} (N={len(last)})')
    return np.mean(frames, axis=0)


U = np.load('simulation_data/U3100.npy')                               # (numXj, n_groups, 5)
b = np.load(sorted(glob.glob('simulation_data/bounds3100.npy'),
                   key=lambda p: int(re.search(r'(\d+)', p).group(1)))[-1])
numXj, n_groups, _ = U.shape
print(f'n_groups = {n_groups}, numXj = {numXj}')

# Scaled physical x in Alsmeyer-MFP units, same as uplot.py
R = CONSTANTS['R']; m = CONSTANTS['m']
T1 = FREESTREAM_PARAMS['T1']; P1 = FREESTREAM_PARAMS['P1']
rho1 = P1 / (R * T1)
n_ref = rho1 / m
lam_ref = 1 / (n_ref * np.pi * CONSTANTS['d']**2)
mu_argon = 2.2948e-5
lam_als = 16/5 * mu_argon / (rho1 * np.sqrt(2 * np.pi * R * T1))
x = np.linspace(*PHYS_SPACE['xj_range'], numXj) * (lam_ref / lam_als)

# Total n(x) and normalized version
n_tot = U[:, :, 0].sum(axis=1)
n_norm = (n_tot - n_tot[0]) / (n_tot[-1] - n_tot[0])

# Center on rho*=0.5 and find max-gradient location
x_c = float(interp1d(n_norm, x)(0.5))
x_centered = x - x_c
dndx = np.gradient(n_norm, x)
j_max = int(np.argmax(np.abs(dndx)))
x_maxgrad = x_centered[j_max]
print(f'rho*=0.5 at x={x_c:.3f} (lam_als)')
print(f'max|dn/dx| at x_centered={x_maxgrad:.3f}, value={dndx[j_max]:.4f}')

# Alsmeyer reference for context
als = np.loadtxt('plots/alsmeyer_9.txt')

# ── Top panel: per-group n_g(x), with total n(x) and Alsmeyer
fig, axes = plt.subplots(2, 1, figsize=(9, 9), sharex=True)
ax = axes[0]
cmap = plt.cm.viridis(np.linspace(0, 1, n_groups))
for g in range(n_groups):
    label = f'g{g}: [{b[g, 0]:5.2f}, {b[g, 1]:5.2f}]'
    ax.plot(x_centered, U[:, g, 0], color=cmap[g], linewidth=1.2, label=label)
ax.plot(x_centered, n_tot, color='black', linewidth=1.8, linestyle='--', label='total')
ax.axvline(0.0, color='gray', alpha=0.4, linestyle=':')
ax.axvline(x_maxgrad, color='red', alpha=0.6, linestyle=':', label='max|dn/dx|')
ax.set_ylabel('per-group $n_g$ and total $n$')
ax.set_title(f'Per-group n(x) decomposition (12 leaves, theta=1.0)')
ax.legend(fontsize=7, ncol=2, loc='upper right')
ax.set_xlim(-15, 15)

# ── Bottom panel: normalized total n vs Alsmeyer, plus residual
ax = axes[1]
ax2 = ax.twinx()
ax.plot(x_centered, n_norm, color='black', linewidth=1.8, label='sim (normalized)')
ax.scatter(als[::6, 0], als[::6, 1], s=22, facecolor='none',
           edgecolor='blue', linewidth=1.1, label='Alsmeyer')
ax.axvline(0.0, color='gray', alpha=0.4, linestyle=':')
ax.axvline(x_maxgrad, color='red', alpha=0.6, linestyle=':')

# Residual sim - Alsmeyer
f_als = interp1d(als[:, 0], als[:, 1], kind='cubic',
                 bounds_error=False, fill_value=(0.0, 1.0))
resid = n_norm - f_als(x_centered)
ax2.plot(x_centered, resid, color='magenta', linewidth=1.2, alpha=0.7,
         label='sim − Alsmeyer')
ax2.axhline(0.0, color='magenta', alpha=0.3, linewidth=0.7)
ax2.set_ylabel('residual (sim − Alsmeyer)', color='magenta')
ax2.tick_params(axis='y', labelcolor='magenta')

ax.set_xlabel(r'x − $x_{\rho^*=0.5}$  [$\lambda_{Alsmeyer}$]')
ax.set_ylabel('normalized n')
ax.legend(loc='upper left', fontsize=9)
ax2.legend(loc='lower right', fontsize=9)
ax.set_xlim(-15, 15)
ax.set_ylim(-0.05, 1.1)

plt.tight_layout()
os.makedirs('plots', exist_ok=True)
plt.savefig('plots/group_decomp.pdf')
print('Wrote plots/group_decomp.pdf')

# Print per-group n_g at upstream (cell 0), max-grad cell, and downstream (cell -1)
print('\nPer-group n_g at upstream / max-grad / downstream:')
print(f'  {"group":<3} {"xbounds":<18} {"n_up":>8} {"n_mg":>8} {"n_dn":>8} '
      f'{"Δ_dn":>8}')
n_up = U[0, :, 0]
n_mg = U[j_max, :, 0]
n_dn = U[-1, :, 0]
for g in range(n_groups):
    print(f'  {g:<3} [{b[g,0]:6.3f},{b[g,1]:6.3f}] {n_up[g]:8.4f} '
          f'{n_mg[g]:8.4f} {n_dn[g]:8.4f} {n_dn[g]-n_up[g]:8.4f}')

# Quantify: which groups deposit the most density between max-grad and downstream?
# This isolates the "downstream bias" region — groups that gain mass after the
# shock front are the ones whose post-shock plateau may be too high.
print('\nMass gain from max-grad cell to outlet (per group):')
gain = n_dn - n_mg
order = np.argsort(-np.abs(gain))
for g in order:
    print(f'  g{g:<2} [{b[g,0]:6.3f},{b[g,1]:6.3f}]  Δ={gain[g]:+.4f}')
