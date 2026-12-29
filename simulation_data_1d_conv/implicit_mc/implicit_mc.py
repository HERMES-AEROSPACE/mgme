"""PROTOTYPE: implicit planar shock with Monte Carlo collisions, fixed partition. Run from the repo root:

    python simulation_data_1d_conv/implicit_mc/implicit_mc.py --ref simulation_data_1d_conv/amr_3x3/M3 --out DIR

Each step k samples D = C_MC(U) - C_BGK(U), averages it, Dbar += theta_k (D - Dbar), and takes one linearized
backward-Euler step (src/implicit_2d.StripStep) on  transport(U) + C_BGK(U) + Dbar = 0.  At convergence the BGK terms
cancel, so BGK sets the path and not the answer. Nothing in src/ is changed. The partition is the last one of the explicit
run --ref; the start is the cosine ramp (--start ramp) or that run's last state (--start ref).
Dumps U{k}.npy (mean of a block of steps, inner cells) in the format of amr_3x3/score.py.
"""
import argparse, glob, json, math, os, re, sys, time
sys.path.insert(0, os.getcwd())
import numba, numpy as np
from numba import njit, prange
from src import config_1d as C
from src.drivers.shock_boxes import shock_states
from src.implicit_2d import StripStep, _axis, _solve, maxwell_gain
from src.physics.box_mc import _mirror, fit_flux, half_rates, mirror_average, mirror_cell, upwind_divergence
from src.shock_helper import ic_analytic
from kernel_grouped import half_rates_s                       # kernel.half_rates_s: the older one, 3x slower, same mean rates

# Compiled code is kept on disk (numba cache). The key is the file of the function itself: after an edit in a file it calls into
# (physics/maxent_batch.py for fit_flux), delete src/physics/__pycache__/*.nb*.
for f in (fit_flux, half_rates, upwind_divergence, _mirror): f.enable_caching()


@njit(parallel=True, error_model='numpy', cache=True)
def loss_frequency(U, sigma, omega, boxes):
    """nu (cells, groups): loss rate per density, with <q^(2-2w)> taken as <q^2>^(1-w). Smooth, no sampling.
    Mean and variance of a group are limited to what its box allows. Nearly empty groups can hold nonsense (n 3e-10, mean vx -4e5):
    their nu then reached 3000 and pulled the BGK Maxwellian of the whole cell away, which blew runs up."""
    N, G = U.shape[:2]
    nu = np.zeros((N, G))
    for i in prange(N):
        n = np.maximum(U[i, :, 0], 0.); u = np.zeros((G, 3)); V = np.zeros(G)
        for g in range(G):
            if n[g] > 1e-14:
                V[g] = U[i, g, 4] / n[g]; most = 0.
                for a in range(3):
                    x = U[i, g, 1+a] / n[g]; V[g] -= x * x
                    u[g, a] = min(max(x, boxes[g, 2*a]), boxes[g, 2*a+1]); most += (boxes[g, 2*a+1] - u[g, a]) * (u[g, a] - boxes[g, 2*a])
                V[g] = min(max(V[g], 0.), most)
        for g in range(G):
            z = 0.
            for h in range(G):
                q2 = V[g] + V[h] + (u[g, 0]-u[h, 0])**2 + (u[g, 1]-u[h, 1])**2 + (u[g, 2]-u[h, 2])**2
                z += n[h] * q2**(1 - omega)
            nu[i, g] = sigma * z
    return nu


@njit(parallel=True, error_model='numpy', cache=True)
def bgk_rates(U, nu, boxes):
    """nu_g (M_g - U_g), M the Maxwellian (uy = uz = 0) that makes the sum conserve n, px, e. Returns rates, worst residual."""
    N, G = U.shape[:2]
    K = np.zeros_like(U); bad = np.zeros(N)
    for i in prange(N):
        m, du, dT = np.empty((3, 5)), np.empty((3, 3)), np.empty((3, 3))
        S = np.zeros(3); W = np.zeros(3); P = np.empty((G, 5)); idx = (0, 1, 4)
        for g in range(G):
            for k in range(3):
                W[k] += U[i, g, idx[k]]; S[k] += nu[i, g] * U[i, g, idx[k]]
        n = W[0]; ux = W[1] / n; T = (W[2] / n - ux * ux) / 3
        for it in range(30):
            J, r = np.eye(5), np.zeros((5, 1))
            for a in range(3): J[a, a] = 0.
            for g in range(G):
                b = boxes[g]
                for a in range(3): _axis(b[2*a], b[2*a+1], ux if a == 0 else 0., T, m[a], du[a], dT[a])
                X, Y, Z = m
                P[g, 0] = X[0]*Y[0]*Z[0]; P[g, 1] = X[1]*Y[0]*Z[0]; P[g, 2] = X[0]*Y[1]*Z[0]; P[g, 3] = X[0]*Y[0]*Z[1]
                P[g, 4] = X[2]*Y[0]*Z[0] + X[0]*Y[2]*Z[0] + X[0]*Y[0]*Z[2]
                w = nu[i, g]
                for k in range(3):
                    r[k, 0] += w * n * P[g, idx[k]]; J[k, 0] += w * P[g, idx[k]]
                x = du[0]
                J[0, 1] += w*n*x[0]*Y[0]*Z[0]; J[1, 1] += w*n*x[1]*Y[0]*Z[0]
                J[2, 1] += w*n*(x[2]*Y[0]*Z[0] + x[0]*Y[2]*Z[0] + x[0]*Y[0]*Z[2])
                for t in range(3):
                    A = dT[0] if t == 0 else X[:3]; B = dT[1] if t == 1 else Y[:3]; D = dT[2] if t == 2 else Z[:3]
                    J[0, 2] += w*n*A[0]*B[0]*D[0]; J[1, 2] += w*n*A[1]*B[0]*D[0]
                    J[2, 2] += w*n*(A[2]*B[0]*D[0] + A[0]*B[2]*D[0] + A[0]*B[0]*D[2])
            for k in range(3): r[k, 0] -= S[k]
            bad[i] = max(abs(r[0, 0]) / S[0], abs(r[1, 0]) / S[0], abs(r[2, 0]) / S[2])
            if bad[i] < 1e-13: break
            _solve(J, r)
            n -= r[0, 0]; ux -= r[1, 0]; T = max(T - r[2, 0], .3 * T)
        for g in range(G):
            for k in range(5): K[i, g, k] = nu[i, g] * (n * P[g, k] - U[i, g, k])
    return K, bad.max()


@njit(parallel=True, error_model='numpy', cache=True)
def fold_rates(Rh, Sh, U, nu, ok, B, nx, ny, nz):
    """mc_cv's work after the sampling. Rh, Sh: rates and partners' moments on the half groups; B: maxwell_gain.
    Returns the group rates and the rates of the slabs' vx halves (cells, slabs, 2, 5)."""
    N, G = U.shape[:2]; nt = ny * nz
    K, half = np.empty_like(U), np.empty((N, nx, 2, 5))
    for i in prange(N):
        r, s = Rh[i].copy(), Sh[i].copy()
        mirror_cell(r, 2 * nx, ny, nz); mirror_cell(s, 2 * nx, ny, nz)
        tot = np.zeros(5)
        for x in range(nx):
            for h in range(2):
                for k in range(5):
                    z = 0.
                    for t in range(nt): z += r[(2 * x + h) * nt + t, k]
                    half[i, x, h, k] = z
            for t in range(nt):
                g, a, b = x * nt + t, 2 * x * nt + t, (2 * x + 1) * nt + t
                for k in range(5):
                    add = nu[i, g] * ((s[a, k] + s[b, k] if ok[i, g] else 0.) - U[i, g, k])
                    tot[k] += add; K[i, g, k] = r[a, k] + r[b, k] + add
        for g in range(G):
            for k in range(5):
                K[i, g, k] -= B[i, g, k, 0] * tot[0] + B[i, g, k, 1] * tot[1] + B[i, g, k, 2] * tot[2] + B[i, g, k, 3] * tot[4]
    return K, half


def load_ref(ref):
    num = lambda f: int(re.findall(r'bounds(\d+)\.', f)[-1])
    B = np.load(max(glob.glob(ref + '/bounds[0-9]*.npy'), key=num))
    cf = json.load(open(ref + '/config.json'))
    edges = [np.unique(B[:, 2*a:2*a+2]) for a in range(3)]
    nx, ny, nz = (len(e) - 1 for e in edges)
    full = [[edges[0][i], edges[0][i+1], edges[1][j], edges[1][j+1], edges[2][k], edges[2][k+1]]
            for i in range(nx) for j in range(ny) for k in range(nz)]
    assert np.allclose(B, full, atol=1e-12)
    return B, edges, np.load(ref + '/state.npy'), cf


class Shock:
    def __init__(self, ref, mach, n_coll):
        self.B, self.edges, self.Uref, self.cf = load_ref(ref)
        B, NX = self.B, len(self.Uref)
        self.NX, self.G, self.n_coll = NX, len(B), n_coll
        self.omega = C.FREESTREAM_PARAMS['omega']
        self.sigma = .5**(.5 - self.omega) / math.gamma(2.5 - self.omega)
        self.x = np.linspace(*C.PHYS_SPACE['xj_range'], NX); self.dx = self.x[1] - self.x[0]
        (_, u1, T1), (n2, _, T2) = shock_states(mach)
        r = .5 * (1 - np.cos(np.pi * np.clip((self.x + 10) / 20, 0, 1)))
        self.U0 = ic_analytic(1 + r*(n2-1), u1*(1 + r*(1/n2-1)), T1 + r*(T2-T1), NX, B)
        self.pos = B[:, 0] >= 0
        self.dt_exp = .5 * self.dx / max(-self.edges[0][0], self.edges[0][-1])
        self.floor = 1e-7

    def ghosts(self, U):
        """Full array from the inner cells: incoming groups get the end state, outgoing ones copy their neighbour."""
        p = self.pos[:, None]
        return np.concatenate([np.where(p, self.U0[0], U[0])[None], U, np.where(p, U[-1], self.U0[-1])[None]])

    def transport(self, U, lam):
        V = self.ghosts(U)
        L = np.concatenate([lam[:1], lam, lam[-1:]])
        L, ok, F = fit_flux(V, L, self.B, self.floor)
        return upwind_divergence(F, self.pos, self.dx)[1:-1], L[1:-1], ok[1:-1]

    def mc(self, U, lam, ok, n_coll=None):
        ex, ey, ez = self.edges
        R = half_rates(U, lam, ok, self.B, ex, ey, ez, n_coll or self.n_coll, self.sigma, self.omega)
        nx, nt = len(ex) - 1, (len(ey) - 1) * (len(ez) - 1)
        R = mirror_average(R, (2*nx, len(ey) - 1, len(ez) - 1))
        return R.reshape(len(U), nx, 2, nt, 5).sum(2).reshape(U.shape)

    def mc_cv(self, U, lam, ok, nu, n_coll=None):
        """mc() + nu (S - U): S are the sampled partners' moments, whose mean is U, so the mean rate is unchanged and most
        of the loss noise cancels. A group without a fit is not sampled and has S = 0: it gets its loss -nu U here. Without it
        nothing acted on a group that noise had made negative (no loss, no flux), and it stayed so. The sum over groups of the added term is handed back in Maxwellian shape (conservation)."""
        ex, ey, ez = self.edges
        R, Sm = half_rates_s(U, lam, ok, self.B, ex, ey, ez, n_coll or self.n_coll, self.sigma, self.omega)
        B = maxwell_gain(U[:, None], nu[:, None], self.B)[:, 0]
        K, self.half = fold_rates(R, Sm, U, nu, ok, B, len(ex) - 1, len(ey) - 1, len(ez) - 1)   # half: the AMR signal
        return K

    def slope(self, U):
        rho = self.ghosts(U)[..., 0].sum(1); y = (rho - rho[0]) / (rho[-1] - rho[0])
        return np.gradient(y, self.dx).max(), np.interp(.5, np.maximum.accumulate(y), self.x)


def main():
    p = argparse.ArgumentParser()
    a = p.add_argument
    a('--ref', default='simulation_data_1d_conv/amr_3x3/M3'); a('--mach', type=float, default=3.); a('--out', required=True)
    a('--n-coll', type=float, default=1e5); a('--steps', type=int, default=60); a('--start', default='ramp')
    a('--dt-max', type=float, default=10.); a('--growth', type=float, default=2.)
    a('--k0', type=int, default=20, help='steps before the averaging starts')
    a('--theta0', type=float, default=1., help='weight of the new sample up to k0'); a('--power', type=float, default=1.)
    a('--theta-min', type=float, default=0.); a('--block', type=int, default=10); a('--threads', type=int, default=24)
    a('--cv', type=int, default=1, help='1: control variate on the loss')
    a = p.parse_args()
    numba.set_num_threads(min(a.threads, numba.config.NUMBA_NUM_THREADS))
    S = Shock(a.ref, a.mach, int(a.n_coll))
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(vars(a), dx=S.dx), open(a.out + '/config.json', 'w')); np.save(a.out + '/bounds.npy', S.B)
    st = StripStep(S.B, S.dx, 1., S.pos, S.B[:, 2] >= 0, shift=0, threads=a.threads)
    U = (S.Uref if a.start == 'ref' else S.U0)[1:-1].copy()
    lam = np.zeros_like(U); D = np.zeros_like(U); dt = 2 * S.dt_exp
    acc, na, hist = np.zeros_like(U), 0, []; clock = np.zeros(4); t0 = time.time()
    print(f'{S.G} groups, {S.NX} cells, explicit dt {S.dt_exp:.5f}, ref slope %.4f x0 %+.3f' % S.slope(S.Uref[1:-1]), flush=True)
    for k in range(1, a.steps + 1):
        c = [time.time()]
        T, lam, ok = S.transport(U, lam)
        c.append(time.time())
        nu = loss_frequency(U, S.sigma, S.omega, S.B)
        mc = S.mc_cv(U, lam, ok, nu) if a.cv else S.mc(U, lam, ok)
        c.append(time.time())
        bgk, bad = bgk_rates(U, nu, S.B)
        theta = a.theta0 if k <= a.k0 else max(a.theta0 * (k - a.k0 + 1.)**-a.power, a.theta_min)
        if k == 1: theta = 1.
        D += theta * (mc - bgk - D)
        K = bgk + D
        R = T + K + st.frame(U[:, None])[:, 0]
        c.append(time.time())
        dU, _, sweeps = st(U[:, None], lam, ok, R[:, None], dt, K[:, None], nu[:, None])
        # Odd (vy, vz) modes: the rates are symmetrized and C_BGK has uy = uz = 0, but the matrix carries py freely,
        # so round-off grew ~20x per step into a sideways flow downstream. Keep the update symmetric.
        dU = mirror_average(dU[:, 0], [len(e) - 1 for e in S.edges])[:, None]
        moved, dn = st.drift(U[:, None], dU)
        if dt >= a.dt_max: st.speed += moved / dt
        # Dbar belongs to the shock, not to the cells: carry it along, or it goes stale when the shock moves.
        D -= np.clip(moved, -S.dx, S.dx) * np.gradient(D, S.dx, axis=0)
        res = np.abs(R[..., 0]).sum() / U[..., 0].sum()
        U = U + dU[:, 0]
        c.append(time.time()); clock += np.diff(c)
        if not np.isfinite(U).all(): print('NON-FINITE at step', k); break
        acc += U; na += 1
        s, x0 = S.slope(U)
        neg = int((U[..., 0] < 0).sum()); lost = (np.where(ok, 0, U[..., 0]).sum(1) / U[..., 0].sum(1)).max()
        hist.append((k, dt, theta, s, x0, res, np.abs(dn).sum() / U[..., 0].sum(), st.speed, neg, lost))
        print(f'{k:4d} dt {dt:7.3f} th {theta:.3f} slope {s:.4f} x0 {x0:+.3f} res {res:.1e} change {hist[-1][6]:.1e} '
              f'speed {st.speed:+.1e} sweeps {sweeps} neg {neg} unfit {int((~ok).sum())} lost {lost:.1e} bgk {bad:.0e} {time.time()-t0:.0f}s', flush=True)
        dt = min(dt * a.growth, a.dt_max)
        if k % a.block == 0:
            np.save(f'{a.out}/U{k}.npy', acc / na); print('   block mean slope %.4f x0 %+.3f' % S.slope(acc / na), flush=True)
            acc[:] = 0; na = 0
    np.save(a.out + '/hist.npy', np.array(hist)); np.savez(a.out + '/last.npz', U=U, D=D, lam=lam)
    print('s: transport+fit %.1f, MC %.1f, BGK+nu %.1f, implicit solve %.1f' % tuple(clock))


if __name__ == '__main__':
    main()
