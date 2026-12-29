"""Follow run C (start ref) up to the blow-up and show which groups move most. argv: seed-free, stops at change > 2e-3."""
import sys, os; sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, numba; numba.set_num_threads(24)
from implicit_mc import *
S = Shock('simulation_data_1d_conv/amr_3x3/M3', 3., 100000); B = S.B
st = StripStep(B, S.dx, 1., S.pos, B[:, 2] >= 0, shift=0, threads=24)
U = S.Uref[1:-1].copy(); lam = np.zeros_like(U); D = 0; dt = 1.; prev = None
np.set_printoptions(precision=3, linewidth=170)
for k in range(1, 45):
    T, lam, ok = S.transport(U, lam); nu = loss_frequency(U, S.sigma, S.omega, S.B); bgk, _ = bgk_rates(U, nu, B)
    D = D + (S.mc_cv(U, lam, ok, nu) - bgk - D) / min(k, 30); K = bgk + D
    R = T + K + st.frame(U[:, None])[:, 0]
    dU, _, sw = st(U[:, None], lam, ok, R[:, None], dt, K[:, None], nu[:, None]); dU = dU[:, 0]
    moved, dn = st.drift(U[:, None], dU[:, None])
    if dt >= 10: st.speed += moved / dt / k
    ch = np.abs(dU[..., 0]).sum() / U[..., 0].sum(); wide = ok & (lam[..., 4] >= -1e-9)
    # largest eigenvalue modulus and smallest real part of the flux Jacobians, in the flow direction
    if k % 3 == 0 or ch > 1.5e-3:
        A = st.jac[0] * np.where(S.pos, 1, -1)[None, :, None, None]; w = np.linalg.eigvals(A)
        i, g = np.unravel_index(np.argmax(np.abs(dU[..., 0])), dU.shape[:2])
        j, h = np.unravel_index(np.argmin(w.real.min(-1)), dU.shape[:2])
        print(f'k {k} dt {dt} change {ch:.1e} sweeps {sw} wide {wide.sum()} mass {(U[...,0]*wide).sum()/U[...,0].sum():.1e} | biggest dn: cell {i} g {g} box {B[g]} n {U[i,g,0]:.2e} dn {dU[i,g,0]:.1e} ok {ok[i,g]} wide {wide[i,g]} l4 {lam[i,g,4]:.2e} | min Re eig {w.real.min():.2e} at cell {j} g {h} max|eig| {abs(w).max():.2e} max|A| {abs(A).max():.1e}', flush=True)
        if ch > 1.5e-3:
            top = np.argsort(-np.abs(dU[..., 0]).max(1))[:8]; print('  cells with largest dn', top, np.abs(dU[..., 0]).max(1)[top])
            r = np.abs(dU[..., 0]) / np.maximum(U[..., 0], 1e-7); q = np.argsort(-r.ravel())[:8]
            for z in q:
                a, b = divmod(int(z), S.G); print('  rel', a, b, B[b], f'n {U[a,b,0]:.1e} dn {dU[a,b,0]:.1e} ok {ok[a,b]} wide {wide[a,b]} l4 {lam[a,b,4]:.2e} A eig', w[a, b].real)
    if ch > .05: break
    U = U + dU; dt = min(dt * 2, 10.)
