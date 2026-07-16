"""Shock position vs time from saved snapshots — drift / anchor diagnostic.

Reads U{step}.npy from one or more run dirs, computes the shock position
x_s(t) = physical-x crossing of the mid density (n_up+n_dn)/2 (the same
quantity the driver's shock_anchor tracks), and plots it vs sim-time. Overlay
multiple dirs to compare an anchored run against the un-anchored baseline.

  python3 -m src.scripts.shock_position simulation_data/Ma9_12g
  python3 -m src.scripts.shock_position simulation_data:anchored \
      simulation_data/Ma9_12g:baseline
  # 'dir:label' sets the legend label; bare 'dir' uses the basename.

Output: plots/shock_position.pdf  (+ printed drift rate per series).
"""
import glob
import os
import re
import sys

import numpy as np
from matplotlib import pyplot as plt

from ..config_1d import PHYS_SPACE, SIMULATION_PARAMS, CONSTANTS, FREESTREAM_PARAMS

R = CONSTANTS['R']; m = CONSTANTS['m']; d_ref = CONSTANTS['d']
T1 = FREESTREAM_PARAMS['T1']; P1 = FREESTREAM_PARAMS['P1']
rho1 = P1 / (R * T1); n_ref = rho1 / m
lam_ref = 1.0 / (n_ref * np.pi * d_ref**2)


def _dt():
    """Reconstruct the driver's dt so the x-axis is sim-time, not step index.
    dt = round(cfl*min(tc_vhs,tc_conv),3); we don't have tc here, so fall back
    to a step-index axis if it can't be inferred. The driver prints t*dt, but
    the filenames are step indices; we return None and label by step."""
    return None   # keep it simple + robust: x-axis is step index


def load_positions(datadir):
    steps = sorted(int(re.search(r'U(\d+)\.npy', os.path.basename(p)).group(1))
                   for p in glob.glob(os.path.join(datadir, 'U*.npy')))
    steps = [s for s in steps if s > 0]
    x = np.linspace(*PHYS_SPACE['xj_range'], PHYS_SPACE['num_xj'])
    xs = []
    for s in steps:
        U = np.load(os.path.join(datadir, f'U{s}.npy'))
        n = U.sum(axis=1)[:, 0]
        n_up = n[:5].mean()
        n_dn = float(np.median(n[-35:-5]))
        nmid = 0.5 * (n_up + n_dn)
        pos = np.nan
        for i in range(len(n) - 1):
            d0, d1 = n[i] - nmid, n[i + 1] - nmid
            if d0 * d1 <= 0.0 and n[i + 1] != n[i]:
                frac = (nmid - n[i]) / (n[i + 1] - n[i])
                pos = x[i] + frac * (x[i + 1] - x[i])
                break
        xs.append(pos)
    return np.array(steps), np.array(xs)


def main():
    argv = sys.argv[1:]
    if not argv:
        argv = ['simulation_data']
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm'})
    fig, ax = plt.subplots(figsize=(8, 5))
    for spec in argv:
        datadir, _, label = spec.partition(':')
        label = label or os.path.basename(datadir.rstrip('/'))
        steps, xs = load_positions(datadir)
        if len(steps) < 2:
            print(f'{datadir}: <2 snapshots, skipping'); continue
        # drift rate: linear fit over the LAST HALF (skip the forming transient)
        h = len(steps) // 2
        slope = np.polyfit(steps[h:], xs[h:], 1)[0]
        ax.plot(steps, xs, '-o', ms=3, label=f'{label} (late drift={slope:+.2e}/step)')
        print(f'{label:20s}: x_s {xs[0]:+.3f} -> {xs[-1]:+.3f} '
              f'(range {np.nanmax(xs)-np.nanmin(xs):.3f}), '
              f'late-half drift = {slope:+.3e} x-units/step')
    ax.axhline(0.0, color='gray', lw=0.7, ls=':', label='x_target = 0')
    ax.set_xlabel('step')
    ax.set_ylabel(r'shock position $x_s$  (physical grid units)')
    ax.set_title('Shock position vs time')
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = 'plots/shock_position.pdf'
    fig.savefig(out)
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
