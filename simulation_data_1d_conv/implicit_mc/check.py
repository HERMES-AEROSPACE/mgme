"""Checks of the parts, on the explicit run's last state: conservation, BGK zero at a Maxwellian, nu against the MC loss."""
import sys, os; sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, numba; numba.set_num_threads(24)
from implicit_mc import *
S = Shock('simulation_data_1d_conv/amr_3x3/M3', 3., 100000)
U = S.Uref[1:-1]; T, lam, ok = S.transport(U, np.zeros_like(U))
nu = loss_frequency(U, S.sigma, S.omega, S.B); K, bad = bgk_rates(U, nu, S.B)
print('BGK: Newton residual %.1e, conservation (n px py pz e)' % bad, np.abs(K.sum(1)).max(0) / np.abs(K).sum(1).max(0))
mc = S.mc(U, lam, ok); print('MC conservation', np.abs(mc.sum(1)).max(0) / np.abs(mc).sum(1).max(0))
M = S.U0[[0, -1]]; print('BGK at the end states, max|K|/(nu n)', np.abs(bgk_rates(M, loss_frequency(M, S.sigma, S.omega, S.B), S.B)[0][..., 0]).max())
# exact nu of a few cells: sample pairs from the groups' fits is what half_rates does, so use its total loss instead
mc = np.mean([S.mc(U, lam, ok, 400000) for _ in range(4)], 0)
for i in (120, 150, 170, 180, 200):
    c = np.abs(mc[i, :, 0]).sum(); d = np.abs(mc[i, :, 0] - K[i, :, 0]).sum()
    print(f'cell {i} rho {U[i,:,0].sum():.2f}  |C_MC| {c:.4f}  |C_MC - C_BGK| {d:.4f}  nu mass-mean {(nu[i]*U[i,:,0]).sum()/U[i,:,0].sum():.3f}')
print('steady residual of the explicit state, transport + MC: sum|R| / sum|T|', np.abs((T + mc)[..., 0]).sum() / np.abs(T[..., 0]).sum())
