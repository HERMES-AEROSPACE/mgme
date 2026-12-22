"""Equilibrium-exact (Delta) box collision operator, from a box_delta_*.pt
network pair (box_teacher.py).

    C(f) = sum over couples (b, c) of  w_f [gain - loss](f pair) - w_M [gain - loss](M pair)

M is the cell's Maxwellian (same n, u, T) cut to the same boxes as f, so at
f = M every couple has two identical members and the rate is zero whatever the
network's error (up to the fit tolerance); near equilibrium the error scales
with the departure from it. The exact C(M) is 0, so subtracting it changes nothing.

Per pair the losses are exact (box_fast.pair_loss). Two low-rank networks give
the landing density of the gain, d0 (mass) and dz (vz'^2-weighted mass), in the
pair frame. The in-plane gain is moved by the shift + dilation about its
centroid that makes momentum and in-plane energy exact, and the vz energy is
dz times the exact E[vz'^2]: (n, px, py, e) are conserved per pair.

The networks are trained in torch but evaluated in numpy, from an exported
box_delta_TAG.npz. After training, once, in the torch environment:

    python -m src.collision_table.box_delta export TAG [TAG ...]

Threads: row blocks run in a pool of `threads` threads, for which BLAS itself must be single-threaded (set OPENBLAS_NUM_THREADS=1 or
OMP_NUM_THREADS=1); otherwise the blocks run one by one on BLAS's own threads.

Units and conventions as box_fast. Trained for omega = 0.7.
"""
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit, prange

from . import box_fast as BF
from . import box_density as BD

NN = BF.NNODE
XCLIP = 12.0            # box_teacher.XCLIP
OMEGA_NET = 0.7
MODEL = 'box_delta_pilot'      # results/<MODEL>.npz
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')


def export(tag):
    """results/box_delta_TAG.pt (box_teacher.py) -> .npz for DeltaNet. Needs torch."""
    import torch
    c = torch.load(os.path.join(RES, f'box_delta_{tag}.pt'), weights_only=False)
    out = dict(R_H=c['R_H'], R_Z=c['R_Z'], xmu=c['xmu'].numpy(), xsd=c['xsd'].numpy(), omega=OMEGA_NET)
    for name, st in (('H', c['stateH']), ('Z', c['stateZ'])):
        layers = sorted({int(k.split('.')[0]) for k in st})
        out[f'n_{name}'] = len(layers)
        for i, q in enumerate(layers):
            out[f'{name}W{i}'] = st[f'{q}.weight'].numpy().astype(np.float32)
            out[f'{name}b{i}'] = st[f'{q}.bias'].numpy().astype(np.float32)
    path = os.path.join(RES, f'box_delta_{tag}.npz')
    np.savez(path, **out)
    return path


class DeltaNet:
    """The two exported MLPs (SiLU, float32): X (N, 13) -> raw outputs ZH, ZZ (float64)."""

    def __init__(self, path, threads=1, block=256):
        if not os.path.exists(path):
            tag = os.path.basename(path)[len('box_delta_'):-len('.npz')]
            raise FileNotFoundError(f'{path} not found; export it from the .pt in the torch environment: '
                                    f'python -m src.collision_table.box_delta export {tag}')
        f = np.load(path)
        if abs(float(f['omega']) - OMEGA_NET) > 1e-9:
            raise ValueError('unexpected omega in the network file')
        self.R = int(f['R_H']), int(f['R_Z'])
        self.xmu, self.xsd = f['xmu'].astype(np.float32), f['xsd'].astype(np.float32)
        self.layers = [[(f[f'{n}W{i}'].T.copy(), f[f'{n}b{i}']) for i in range(int(f[f'n_{n}']))] for n in 'HZ']
        self.block = int(block)
        one = '1' in (os.environ.get('OPENBLAS_NUM_THREADS'), os.environ.get('OMP_NUM_THREADS'))
        self.pool = ThreadPoolExecutor(int(threads)) if one and int(threads) > 1 else None

    def __call__(self, X):
        x = (np.clip(X, -XCLIP, XCLIP).astype(np.float32) - self.xmu) / self.xsd
        out = [np.empty((x.shape[0], L[-1][1].size)) for L in self.layers]

        def job(i):
            for L, o in zip(self.layers, out):
                h = x[i:i + self.block]
                for W, b in L[:-1]:
                    h = h @ W
                    h += b
                    e = np.exp(-np.maximum(h, -80.0))          # SiLU h / (1 + e^-h), no float32 overflow
                    e += 1.0
                    h /= e
                W, b = L[-1]
                o[i:i + self.block] = h @ W + b

        blocks = range(0, x.shape[0], self.block)
        list(self.pool.map(job, blocks)) if self.pool else [job(i) for i in blocks]
        return out


@njit(cache=True)
def _ndiff(lo, hi, m, s):
    return math.exp(BF._log_diff_Phi((lo - m) / s, (hi - m) / s))


@njit(parallel=True, cache=True)
def _maxwellian_groups(U, bounds, floor, col, grp, n):
    """Rows (nc, G, 7) and masses of each cell's Maxwellian on the boxes. A
    group with less than the density floor in both f and M is dropped (it
    does not collide in f, so its M counterpart must not either)."""
    nc, G = U.shape[0], U.shape[1]
    for c in prange(nc):
        t = np.zeros(5)
        for g in range(G):
            for m in range(5):
                t[m] += U[c, g, m]
        for g in range(G):
            n[c, g] = 0.0
        if not t[0] > 0.0:
            continue
        ux, uy, uz = t[1] / t[0], t[2] / t[0], t[3] / t[0]
        T = (t[4] / t[0] - ux * ux - uy * uy - uz * uz) / 3.0
        if not T > 0.0:
            continue
        s = math.sqrt(T)
        for g in range(G):
            b = bounds[g]
            grp[c, g, 0] = b[0]; grp[c, g, 1] = b[1]; grp[c, g, 2] = ux
            grp[c, g, 3] = b[2]; grp[c, g, 4] = b[3]; grp[c, g, 5] = uy
            grp[c, g, 6] = T
            v = t[0] * _ndiff(b[0], b[1], ux, s) * _ndiff(b[2], b[3], uy, s)
            if v > 1e-14 * t[0] and (col[c, g] or v > floor):
                n[c, g] = v


@njit(parallel=True, cache=True)
def _prepare_M(first, pc, pb, pg, grp, ix, iy, Kx, Ky, p, glx, glw, tab, Lb, Lc, EC, X, PX, PY, CS):
    """box_fast._prepare for Maxwellian rows. All groups of a cell share one
    (u, T), so a pair's axis nodes depend only on its two intervals on that
    axis: each interval pair is set up once per cell. Rows of cell i are
    first[i]:first[i + 1]; ix, iy = interval index of each group."""
    for i in prange(first.size - 1):
        nx = np.empty((Kx * Kx, 512, 6)); ny = np.empty((Ky * Ky, 512, 6))
        kx = np.full(Kx * Kx, -1); ky = np.full(Ky * Ky, -1)
        for k in range(first[i], first[i + 1]):
            gb, gc = grp[pc[k], pb[k]], grp[pc[k], pg[k]]
            Tb, Tc = gb[6], gc[6]
            a, b = ix[pb[k]] * Kx + ix[pg[k]], iy[pb[k]] * Ky + iy[pg[k]]
            if kx[a] < 0:
                kx[a] = BF._axis_nodes(gb[0], gb[1], gb[2], Tb, gc[0], gc[1], gc[2], Tc, glx, glw, nx[a])
            if ky[b] < 0:
                ky[b] = BF._axis_nodes(gb[3], gb[4], gb[5], Tb, gc[3], gc[4], gc[5], Tc, glx, glw, ny[b])
            BF._pair_loss_sum(Tb, Tc, p, tab, nx[a], kx[a], ny[b], ky[b], Lb[k], Lc[k], EC[k])
            BF._pair_frame(gb, gc, X[k], PX[k], PY[k], CS[k])


@njit(parallel=True, cache=True)
def _gains(ZH, ZZ, RH, RZ, s2H, s2Z, PX, PY, CS, Lb, Lc, EC, use, xe, ye, gx, gw, shift_max, dil_max, G, bad, corr):
    """Gain (Kx, Ky, 4) = (mass, px, py, e) of each used pair. corr[k] =
    (shift / sqrt(S), dilation - 1), the size of the conservation correction;
    a pair needing more than (shift_max, dil_max) is flagged bad."""
    Kx, Ky = xe.size - 1, ye.size - 1
    for k in prange(ZH.shape[0]):
        if not use[k]:
            continue
        M0 = Lb[k, 0] + Lc[k, 0]
        if not (M0 > 0.0 and math.isfinite(M0) and EC[k, 0] > 0.0):
            bad[k] = True
            continue
        fx, fy, sS = CS[k, 0], CS[k, 1], CS[k, 2]
        ax, ay = (Lb[k, 1] + Lc[k, 1]) / M0, (Lb[k, 2] + Lc[k, 2]) / M0
        exn = (xe - fx) / sS
        eyn = (ye - fy) / sS
        exn[0] = -1e300; exn[Kx] = 1e300; eyn[0] = -1e300; eyn[Ky] = 1e300
        th = np.empty(NN)
        X = np.empty((Kx, 5)); Y = np.empty((Ky, 5))
        m = np.zeros((Kx, Ky, 5))                 # mass, x, y, x^2+y^2 about the exact centroid; dz mass
        for net in range(2):
            Z, R, s2 = (ZH[k], RH, s2H) if net == 0 else (ZZ[k], RZ, s2Z)
            zm = Z[:R].max()
            zs = np.exp(Z[:R] - zm).sum()
            for r in range(R):
                a = math.exp(Z[r] - zm) / zs
                BF._theta(Z, R, r, 0, PX[k], s2, th)
                BF._factor_moments(th, PX[k], exn, (ax - fx) / sS, gx, gw, X)
                BF._theta(Z, R, r, R * NN, PY[k], s2, th)
                BF._factor_moments(th, PY[k], eyn, (ay - fy) / sS, gx, gw, Y)
                for i in range(Kx):
                    for j in range(Ky):
                        if net == 1:
                            m[i, j, 4] += a * X[i, 0] * Y[j, 0]
                            continue
                        m[i, j, 0] += a * X[i, 0] * Y[j, 0]
                        m[i, j, 1] += a * X[i, 1] * Y[j, 0]
                        m[i, j, 2] += a * X[i, 0] * Y[j, 1]
                        m[i, j, 3] += a * (X[i, 2] * Y[j, 0] + X[i, 0] * Y[j, 2])
        t = np.zeros(5)
        for i in range(Kx):
            for j in range(Ky):
                for q in range(5):
                    t[q] += m[i, j, q]
        dx, dy = t[1], t[2]
        var = t[3] - dx * dx - dy * dy
        want = ((Lb[k, 3] + Lc[k, 3] - EC[k, 0]) / M0 - ax * ax - ay * ay) / (sS * sS)
        if not (var > 0.0 and want > 0.0 and abs(t[0] - 1.0) < 1e-9 and abs(t[4] - 1.0) < 1e-9):
            bad[k] = True
            continue
        s = math.sqrt(want / var)
        sh = math.sqrt(dx * dx + dy * dy)
        corr[k, 0] = sh; corr[k, 1] = s - 1.0
        if not (sh <= shift_max and abs(s - 1.0) <= dil_max):
            bad[k] = True
            continue
        for i in range(Kx):
            for j in range(Ky):
                m0 = m[i, j, 0]
                x1 = sS * s * (m[i, j, 1] - dx * m0)
                y1 = sS * s * (m[i, j, 2] - dy * m0)
                r2 = sS * sS * s * s * (m[i, j, 3] - 2.0 * (dx * m[i, j, 1] + dy * m[i, j, 2]) + (dx * dx + dy * dy) * m0)
                G[k, i, j, 0] = M0 * m0
                G[k, i, j, 1] = M0 * (ax * m0 + x1)
                G[k, i, j, 2] = M0 * (ay * m0 + y1)
                G[k, i, j, 3] = M0 * ((ax * ax + ay * ay) * m0 + 2.0 * (ax * x1 + ay * y1) + r2) + EC[k, 0] * m[i, j, 4]


class BoxDeltaRates:
    """Collision rates (nc, G, 5) for all cells. bounds: a rectilinear vx-vy grid of boxes, one vz range."""

    def __init__(self, omega, sigma_hat, bounds, rho_floor, threads=None, pair_thr=1e-14, n_loss=4, n_gain=8,
                 chunk=10000, shift_max=0.5, dil_max=0.3):
        if abs(float(omega) - OMEGA_NET) > 1e-9:
            raise ValueError(f'the box networks are trained for omega = {OMEGA_NET}, not {omega}')
        self.net = DeltaNet(os.path.join(RES, f'{MODEL}.npz'), threads or 1)
        (RH, RZ) = self.net.R
        self.s2H, self.s2Z = BD.base_widths(RH) ** 2, BD.base_widths(RZ) ** 2
        self.p, self.sigma_hat = 1.0 - float(omega), float(sigma_hat)
        self.rho_floor, self.pair_thr, self.chunk = float(rho_floor), float(pair_thr), int(chunk)
        self.shift_max, self.dil_max = float(shift_max), float(dil_max)
        b = np.ascontiguousarray(bounds, float)
        self.bounds = b
        self.xe = np.unique(b[:, 0:2]); self.ye = np.unique(b[:, 2:4])
        Kx, Ky = self.xe.size - 1, self.ye.size - 1
        if Kx * Ky != b.shape[0] or np.unique(b[:, 4:6], axis=0).shape[0] != 1:
            raise ValueError('groups must tile a rectilinear vx-vy grid and share one vz range')
        self.rmap = np.empty((Kx, Ky), np.int64)
        for g in range(b.shape[0]):
            self.rmap[np.searchsorted(self.xe, b[g, 0]), np.searchsorted(self.ye, b[g, 2])] = g
        self.ix, self.iy = np.searchsorted(self.xe, b[:, 0]), np.searchsorted(self.ye, b[:, 2])
        self.glx, self.glw = np.polynomial.legendre.leggauss(int(n_loss))
        self.gx, self.gw = np.polynomial.legendre.leggauss(int(n_gain))
        self.tab = BF.k_table(self.p)
        self.timers = dict(prepare=0.0, net=0.0, gains=0.0)
        self.stats = dict(calls=0, couples=0, bad=0, bad_weight_max=0.0, shift_max=0.0, dil_max=0.0)

    def groups(self, lam, ok, U):
        """(nc, G, 7) BoxGroup rows and the collider mask."""
        b = self.bounds
        lam4 = lam[:, :, 4]
        col = ok & (lam4 < -1e-12) & (U[:, :, 0] > self.rho_floor)
        T = np.where(col, -1.0 / (2.0 * np.where(col, lam4, -1.0)), 1.0)
        grp = np.empty(U.shape[:2] + (7,))
        grp[..., 0] = b[None, :, 0]; grp[..., 1] = b[None, :, 1]; grp[..., 2] = lam[:, :, 1] * T
        grp[..., 3] = b[None, :, 2]; grp[..., 4] = b[None, :, 3]; grp[..., 5] = lam[:, :, 2] * T
        grp[..., 6] = T
        return grp, col

    def couples(self, U, nf, nM):
        """Cell, b, c, w_f, w_M of every couple whose f or M weight matters."""
        iu, ju = np.triu_indices(U.shape[1])
        h = np.where(iu == ju, 0.5, 1.0)
        wf, wM = nf[:, iu] * nf[:, ju] * h, nM[:, iu] * nM[:, ju] * h
        keep = (wf > self.pair_thr * wf.sum(1, keepdims=True)) | (wM > self.pair_thr * wM.sum(1, keepdims=True))
        pc, pk = np.nonzero(keep)
        return pc, iu[pk], ju[pk], wf[pc, pk], wM[pc, pk]

    def __call__(self, U, lam, ok):
        U = np.ascontiguousarray(U)
        grp, col = self.groups(lam, ok, U)
        nf = np.where(col, U[:, :, 0], 0.0)
        gM = np.ones_like(grp); nM = np.empty_like(nf)
        _maxwellian_groups(U, self.bounds, self.rho_floor, col, gM, nM)
        pc, pb, pg, wf, wM = self.couples(U, nf, nM)
        out = np.zeros(U.shape)
        Kx, Ky = self.rmap.shape
        bad_w = 0.0
        (RH, RZ), s2H, s2Z = self.net.R, self.s2H, self.s2Z
        for i in range(0, pc.size, self.chunk):
            s = slice(i, i + self.chunk)
            c, b, g = pc[s], pb[s], pg[s]
            res = []
            for rows, w in ((grp, wf[s]), (gM, wM[s])):
                t0 = time.perf_counter()
                use = w > 0.0
                K = c.size
                Lb, Lc, EC = np.zeros((K, 4)), np.zeros((K, 4)), np.zeros((K, 2))
                X, CS = np.zeros((K, 13)), np.ones((K, 3))
                PX, PY = np.zeros((K, BF.NPAN + 1)), np.zeros((K, BF.NPAN + 1))
                q = np.nonzero(use)[0]
                part = [a[q] for a in (Lb, Lc, EC, X, PX, PY, CS)]
                if rows is gM:                       # couples are ordered by cell
                    first = np.concatenate([[0], np.nonzero(np.diff(c[q]))[0] + 1, [q.size]]) if q.size else np.zeros(1, np.int64)
                    _prepare_M(first, c[q], b[q], g[q], gM, self.ix, self.iy, Kx, Ky, self.p, self.glx, self.glw, self.tab, *part)
                else:
                    BF._prepare(c[q], b[q], g[q], rows, self.p, self.glx, self.glw, self.tab, *part)
                for a, v in zip((Lb, Lc, EC, X, PX, PY, CS), part):
                    a[q] = v
                t1 = time.perf_counter()
                ZH, ZZ = self.net(X)
                t2 = time.perf_counter()
                Gn = np.zeros((K, Kx, Ky, 4)); bad = np.zeros(K, np.bool_); corr = np.zeros((K, 2))
                _gains(ZH, ZZ, RH, RZ, s2H, s2Z, PX, PY, CS, Lb, Lc, EC, use, self.xe, self.ye, self.gx, self.gw,
                       self.shift_max, self.dil_max, Gn, bad, corr)
                t3 = time.perf_counter()
                tm = self.timers
                tm['prepare'] += t1 - t0; tm['net'] += t2 - t1; tm['gains'] += t3 - t2
                res.append((w, Gn, Lb, Lc, bad, corr))
            # a couple is dropped whole, so that the f = M cancellation survives
            bad = res[0][4] | res[1][4]
            for sign, (w, Gn, Lb, Lc, _, corr) in zip((1.0, -1.0), res):
                BF._scatter(out, c, b, g, sign * w, self.sigma_hat, Gn, Lb, Lc, self.rmap, bad)
                good = ~bad
                if good.any():
                    self.stats['shift_max'] = max(self.stats['shift_max'], float(corr[good, 0].max()))
                    self.stats['dil_max'] = max(self.stats['dil_max'], float(np.abs(corr[good, 1]).max()))
            self.stats['bad'] += int(bad.sum())
            bad_w += float(wf[s][bad].sum())
        self.stats['calls'] += 1
        self.stats['couples'] += pc.size
        self.stats['bad_weight_max'] = max(self.stats['bad_weight_max'], bad_w / max(float(wf.sum()), 1e-300))
        return out


if __name__ == '__main__':
    if len(sys.argv) < 3 or sys.argv[1] != 'export':
        sys.exit('usage: python -m src.collision_table.box_delta export TAG [TAG ...]')
    for t in sys.argv[2:]:
        print(export(t))
