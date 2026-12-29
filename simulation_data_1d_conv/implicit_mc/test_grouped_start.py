"""kernel_grouped on the 2-slab start, where one group can hold most of the gas: mean rates against kernel. Run also with NUMBA_BOUNDSCHECK=1."""
import sys, os; sys.path[:0] = [os.getcwd(), 'simulation_data_1d_conv/implicit_mc']
from implicit_amr import *
import kernel, kernel_grouped as kg
numba.set_num_threads(8)
for M in (2., 3., 8., 10.):
    S = AmrShock(M); U = S.U0[1:-1]; T, lam, ok = S.transport(U, np.zeros_like(U)); s = slice(0, 299, 13); a = (U[s].copy(), lam[s].copy(), ok[s].copy(), S.B, *S.edges)
    m, v = zip(*[(X.mean(0), X.var(0, ddof=1)) for X in (np.array([K.half_rates_s(*a, 4001, S.sigma, S.omega)[0] for _ in range(100)]) for K in (kernel, kg))])
    use = v[0] > 1e-10 * v[0].max((1, 2), keepdims=True); z = ((m[1] - m[0]) / np.sqrt((v[0] + v[1]) / 100 + 1e-300))[use]
    print(f'Ma{M:.0f}: largest group {(U[..., 0].max(1) / U[..., 0].sum(1)).max():.2f} of the gas, z rms {z.std():.3f} max {abs(z).max():.1f} of {z.size}', flush=True)
