"""One dt = 10 step from the explicit state, collisions averaged over m samples: does noise break the groups? argv: cv(0/1)"""
import sys, os; sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, numba; numba.set_num_threads(24)
from implicit_mc import *
cv = int(sys.argv[1]); S = Shock('simulation_data_1d_conv/amr_3x3/M3', 3., 100000)
# mean of the last dumps is a quieter steady state than the last state
U = S.Uref[1:-1]; T, lam, ok = S.transport(U, np.zeros_like(U)); nu = loss_frequency(U, S.sigma, S.omega, S.B)
st = StripStep(S.B, S.dx, 1., S.pos, S.B[:, 2] >= 0, shift=0, threads=24)
f = (lambda: S.mc_cv(U, lam, ok, nu)) if cv else (lambda: S.mc(U, lam, ok))
acc = 0; m = 0; smp = []
for tgt in (1, 4, 16, 48):
    while m < tgt:
        r = f(); acc = acc + r; m += 1
        if m <= 8: smp.append(r)
    K = acc / m; R = T + K
    dU, _, sw = st(U[:, None], lam, ok, R[:, None], 10., K[:, None], nu[:, None]); V = U + dU[:, 0]
    _, _, o2 = S.transport(V, lam)
    lost = np.where(o2, 0, V[..., 0]).sum(1) / V[..., 0].sum(1)
    print(f'cv {cv} m {m}: change {np.abs(dU[...,0]).sum()/U[...,0].sum():.2e} neg {(V[...,0]<0).sum()} unfit {(~o2).sum()} (before {(~ok).sum()}) lost worst {lost.max():.1e} mean {lost.mean():.1e} slope %.4f' % S.slope(V)[0], flush=True)
s = np.array(smp); mean = acc / m
print('cv', cv, 'conservation', np.abs(s[0].sum(1)).max(), 'single-sample noise, cells 150 170 180 200:', [round(float(np.abs(s[:, i, :, 0] - s[:, i, :, 0].mean(0)).sum(1).mean() / np.abs(mean[i, :, 0]).sum() * (8/7)**.5), 3) for i in (150, 170, 180, 200)])
np.save(os.path.dirname(os.path.abspath(__file__)) + f'/mean_cv{cv}.npy', mean)
