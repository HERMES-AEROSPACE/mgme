"""kernel_grouped against kernel on a converged state: speed (1 thread), mean rates, noise, conservation. test_grouped.py MACH (repo root)"""
import sys, os, time; sys.path[:0] = [os.getcwd(), 'simulation_data_1d_conv/implicit_mc']
from implicit_amr import *
import kernel, kernel_grouped as kg
M = sys.argv[1]; numba.set_num_threads(1)
S = AmrShock(float(M)); z = np.load(f'simulation_data_timing/implicit_mc_vs_cubic3_2026_12_28/mcamr_M{M}/last.npz'); S.partition(z['ex']); U = z['U']
T, lam, ok = S.transport(U, np.zeros_like(U)); s = slice(100, 200, 10); a = (U[s].copy(), lam[s].copy(), ok[s].copy(), S.B, *S.edges); N = len(a[0])
for nm, K in (('old', kernel), ('new', kg)):
    K.half_rates_s(*a, 100, S.sigma, S.omega); t = []
    for n in (25000, 100000):
        q = []
        for _ in range(3): c = time.perf_counter(); r = K.half_rates_s(*a, n, S.sigma, S.omega); q.append(time.perf_counter() - c)
        t.append(min(q) / N)
    print(f'Ma{M} {nm}: {1e3*t[0]:.2f} ms/cell at 2.5e4, {1e3*t[1]:.2f} at 1e5; {1e9*(t[1]-t[0])/75000:.0f} ns/pair', 'conservation %.0e' % (abs(r[0].sum(1)) / abs(r[0]).sum(1)).max(), flush=True)
numba.set_num_threads(12); n = 25000; E = {}
for nm, K in (('old', kernel), ('new', kg)):
    X = np.array([K.half_rates_s(*a, n, S.sigma, S.omega) for _ in range(150)]); E[nm] = X.mean(0), X.var(0, ddof=1)
m0, v0 = E['old']; m1, v1 = E['new']
for q, nm in enumerate(('rates', 'partners')):
    use = v0[q] > 1e-12 * v0[q].max((1, 2), keepdims=True); zz = ((m1[q] - m0[q]) / np.sqrt((v0[q] + v1[q]) / 150 + 1e-300))[use]
    print(f'Ma{M} {nm}: z-score rms {zz.std():.3f} (1 = same mean), max {abs(zz).max():.1f} of {zz.size}; variance new/old median %.2f' % np.median((v1[q] / v0[q])[use]),
          '| cell sums rel diff %.1e' % (abs(m1[q].sum(1) - m0[q].sum(1)).max() / abs(m0[q]).sum(1).max()))
