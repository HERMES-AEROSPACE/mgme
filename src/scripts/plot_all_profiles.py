"""All-profile MGME vs DSMC panel: rho, T, Tx, qx, tau_xx.
Reuses the loaders in compare_dsmc.py (Tx and fluxes loaders are defined there
but not wired into its default figure). Run:
    PYTHONPATH=. python3 -m src.scripts.plot_all_profiles --mach 3 --datadir <dir>
Writes plots/mgme_vs_dsmc_all_Ma<M>.pdf
"""
import os, argparse
import numpy as np
from matplotlib import pyplot as plt
import src.scripts.compare_dsmc as C

ap = argparse.ArgumentParser()
ap.add_argument('--mach', type=float, default=3)
ap.add_argument('--datadir', default='simulation_data_ma3_12g_fix')
a = ap.parse_args()

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm'})
C._set_mach(a.mach)
C.DATADIR = a.datadir
mtag = f'{int(round(C.Ma1))}'
print(f'Ma1={C.Ma1}  datadir={C.DATADIR}  DSMC={C.DSMC_DIR}')

# --- load everything ---
xm, nm, Tm, nm_RH, Tm_RH = C.load_mgme()
xd, nd, Td               = C.load_dsmc()
xtx_m, txm               = C.load_mgme_Tx()
xtx_d, txd               = C.load_dsmc_Tx()
xf_m, qxm, tauxm         = C.load_mgme_fluxes()
xf_d, qxd, tauxd         = C.load_dsmc_fluxes()

fig, ax = plt.subplots(2, 2, figsize=(12, 9))

# (0,0) density + total temperature
ax[0,0].plot(xm, nm, '-', color='tab:blue', lw=1.8, label=r'MGME $\rho$')
ax[0,0].plot(xm, Tm, '-', color='tab:red',  lw=1.8, label=r'MGME $T$')
ax[0,0].scatter(xd[::3], nd[::3], facecolors='none', edgecolors='tab:blue', marker='o', s=26, label=r'DSMC $\rho$')
ax[0,0].scatter(xd[::3], Td[::3], facecolors='none', edgecolors='tab:red',  marker='s', s=26, label=r'DSMC $T$')
ax[0,0].set_ylabel(r'$\rho^*,\ T^*$'); ax[0,0].set_title('Density & total temperature')

# (0,1) directional temperature Tx
ax[0,1].plot(xtx_m, txm, '-', color='tab:purple', lw=1.8, label='MGME')
ax[0,1].scatter(xtx_d[::3], txd[::3], facecolors='none', edgecolors='tab:purple', marker='^', s=30, label='DSMC')
ax[0,1].set_ylabel(r'$T_x^*$'); ax[0,1].set_title(r'x-directional temperature $T_x$')

# (1,0) axial heat flux
ax[1,0].plot(xf_m, qxm, '-', color='black', lw=1.8, label='MGME')
ax[1,0].scatter(xf_d[::2], qxd[::2], facecolors='none', edgecolors='red', marker='o', s=26, label='DSMC')
ax[1,0].axhline(0, color='gray', lw=0.6)
ax[1,0].set_ylabel(r'$q_x/(\frac{1}{2}\rho_1 u_1^3)$'); ax[1,0].set_title('Axial heat flux')

# (1,1) normal viscous stress
ax[1,1].plot(xf_m, tauxm, '-', color='black', lw=1.8, label='MGME')
ax[1,1].scatter(xf_d[::2], tauxd[::2], facecolors='none', edgecolors='red', marker='o', s=26, label='DSMC')
ax[1,1].axhline(0, color='gray', lw=0.6)
ax[1,1].set_ylabel(r'$\tau_{xx}/(\rho_1 u_1^2)$'); ax[1,1].set_title('Normal viscous stress')

for a_ in ax.ravel():
    a_.set_xlabel(r'$x/\lambda_{\rm alsm}$'); a_.set_xlim(-15, 15); a_.legend(fontsize=9)

fig.suptitle(f'Ma {C.Ma1:.0f} MGME (12g) vs DSMC — all profiles', fontsize=14)
fig.tight_layout(rect=[0, 0, 1, 0.98])
out = f'plots/mgme_vs_dsmc_all_Ma{mtag}.pdf'
fig.savefig(out); print(f'Wrote {out}')
