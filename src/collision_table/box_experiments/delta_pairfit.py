"""Delta form on BOX groups with per-pair fits (no network): is the Delta
evaluation good enough at the accuracy a trained net can reach?

Per cell of the MC 45-deg oblique shock (a45) and mixing level eps,
f_eps = (1 - eps) M_box + eps f (group moments; M_box = the cell Maxwellian
cut to the solver's boxes), every f pair and every M pair (M = the cell
Maxwellian on the same box edges, outer boxes open to an effective window of
+-WIN sigma) gets, from one MC stream (box_mle heated-mixture sampler):

  fit   first N_FIT samples -> two exponential-family densities in the pair's
        S = 1 frame (box_mle.fit_newton_cg): d0 (gain density, mass = the
        exact loss mass) and dz (vz'^2-weighted gain density, mass = the exact
        E[vz'^2] = pair_loss EC[0]). Receiver moments by tensor Gauss on the
        union of panel and receiver edges. Conservation as box_fast: uniform
        Galilean shift to the exact momentum, vz energy = exact energy loss
        - in-plane gain, spread over receivers in proportion to dz.
  ref   the next N_REF samples binned directly into the receivers (unbiased,
        independent of the fit; two halves give its noise).

Cell rates (G, 4) = (n, px, py, e), losses exact (box_fast.pair_loss):
  plain = sum_f w (gain_fit - loss)
  delta = plain - sum_M m (gain_fit,M - loss_M)        (= 0 exactly at f = M)
  truth = sum_f w (gain_ref - loss)
eps = 0 is the fixed point f = M (open outer boxes): truth = delta = 0, plain
= the fitted pairs' equilibrium error, from the M pairs alone.

    python delta_pairfit.py run TAG CELLS EPS [N_FIT N_REF JOBS]
        e.g. run pilot 100 1 ; run main 95,100,104,110 1,0.3,0.1
    python delta_pairfit.py score TAG
"""
import json
import math
import sys
import time
from pathlib import Path as _P

HERE = _P(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
RES = str(HERE.parent / 'results')

import numpy as np
from scipy.special import ndtr

from src.collision_table import box_fast as BF
from src.collision_table import box_mle as M
from src.collision_table.box_labels import BoxGroup
from src.collision_table.box_net import normalize_pair

A45 = HERE.parents[2] / 'simulation_data_2d' / 'oblique_Ma3_36g' / 'a45'
STATE = 'U9296.npy'
WIN = 12.0                   # open outer boxes of M: mean +- WIN sigma (mass beyond ~e^-72)
PAIR_THR = 1e-12             # union pruning: keep (b, c) if the f OR the M weight passes
LT = 10.0                    # layout tails, S = 1 units


# ------------------------------------------------------------ cells and groups

def load_case():
    cfg = json.load(open(A45 / 'config.json'))
    b = np.load(A45 / 'bounds.npy')
    U = np.load(A45 / STATE)[:, 0]
    return cfg, b, U


def tn_moments(a, b, m, s):
    """(P, <v>, <v^2>) of N(m, s^2) truncated to [a, b]."""
    al, be = (a - m) / s, (b - m) / s
    P = ndtr(be) - ndtr(al)
    pa = np.exp(-0.5 * al ** 2) / math.sqrt(2 * math.pi) if np.isfinite(al) else 0.0
    pb = np.exp(-0.5 * be ** 2) / math.sqrt(2 * math.pi) if np.isfinite(be) else 0.0
    if P < 1e-300:
        return 0.0, m, m * m
    r1 = (pa - pb) / P
    ta = al * pa if np.isfinite(al) else 0.0
    tb = be * pb if np.isfinite(be) else 0.0
    r2 = (ta - tb) / P
    mean = m + s * r1
    var = s * s * (1 + r2 - r1 * r1)
    return P, mean, var + mean * mean


def maxwell(U):
    t = U.sum(0)
    N = t[0]; ux = t[1] / N; uy = t[2] / N; uz = t[3] / N
    Tc = (t[4] / N - ux * ux - uy * uy - uz * uz) / 3.0
    return N, ux, uy, Tc


def maxwell_box_moments(N, ux, uy, Tc, b):
    """(G, 5) moments of the cell Maxwellian cut to the solver's boxes."""
    s = math.sqrt(Tc)
    out = np.zeros((b.shape[0], 5))
    for g in range(b.shape[0]):
        Px, mx, x2 = tn_moments(b[g, 0], b[g, 1], ux, s)
        Py, my, y2 = tn_moments(b[g, 2], b[g, 3], uy, s)
        n = N * Px * Py
        out[g] = [n, n * mx, n * my, 0.0, n * (x2 + y2 + Tc)]
    return out


def f_groups(Ue, b, cfg):
    """Fitted f groups of one cell: rows (G, 7) and densities (G,) (0 = not colliding)."""
    from src.physics.maxent_batch import fit_cells_analytic
    sp = cfg['SIMULATION_PARAMS']
    lam, ok = fit_cells_analytic(Ue[None], np.zeros((1,) + Ue.shape), b, sp['rho_floor'], sp['n_sigma'])
    lam, ok = lam[0], ok[0]
    col = ok & (lam[:, 4] < -1e-12) & (Ue[:, 0] > sp['rho_floor'])
    T = np.where(col, -1.0 / (2.0 * np.where(col, lam[:, 4], -1.0)), 1.0)
    rows = np.column_stack([b[:, 0], b[:, 1], lam[:, 1] * T, b[:, 2], b[:, 3], lam[:, 2] * T, T])
    return rows, np.where(col, Ue[:, 0], 0.0)


def m_groups(N, ux, uy, Tc, b):
    """Rows (G, 7) and masses (G,) of the cell Maxwellian on the box edges, outer edges open (window)."""
    s = math.sqrt(Tc)
    xlo, xhi, ylo, yhi = b[:, 0].min(), b[:, 1].max(), b[:, 2].min(), b[:, 3].max()
    rows = np.zeros((b.shape[0], 7)); n = np.zeros(b.shape[0])
    for g in range(b.shape[0]):
        ax = ux - WIN * s if b[g, 0] == xlo else b[g, 0]
        bx = ux + WIN * s if b[g, 1] == xhi else b[g, 1]
        ay = uy - WIN * s if b[g, 2] == ylo else b[g, 2]
        by = uy + WIN * s if b[g, 3] == yhi else b[g, 3]
        if not (bx > ax and by > ay):
            continue
        rows[g] = [ax, bx, ux, ay, by, uy, Tc]
        n[g] = N * (ndtr((bx - ux) / s) - ndtr((ax - ux) / s)) * (ndtr((by - uy) / s) - ndtr((ay - uy) / s))
    n = np.where(n > 1e-14 * N, n, 0.0)
    return rows, n


def pair_list(nf, nM):
    G = nf.size
    iu, ju = np.triu_indices(G)
    h = np.where(iu == ju, 0.5, 1.0)
    wf = nf[iu] * nf[ju] * h
    wm = nM[iu] * nM[ju] * h
    keep = (wf > PAIR_THR * wf.sum()) | (wm > PAIR_THR * wm.sum())
    return iu[keep], ju[keep], wf[keep], wm[keep]


# ------------------------------------------------------------ one pair

def _sub_nodes(pe, edges, q=8):
    """Gauss nodes/weights on the sorted union of panel edges and receiver edges
    (inside the layout), and the receiver index of each node."""
    lo, hi = pe[0], pe[-1]
    e = np.clip(edges, lo, hi)
    br = np.unique(np.concatenate([pe, e]))
    gx, gw = np.polynomial.legendre.leggauss(q)
    a, c = br[:-1], br[1:]
    h = 0.5 * (c - a)
    x = (0.5 * (a + c))[:, None] + h[:, None] * gx
    w = h[:, None] * gw
    x, w = x.ravel(), w.ravel()
    r = np.searchsorted(e, x, side='right') - 1
    r = np.clip(r, 0, e.size - 2)
    return x, w, r


def _receiver_moments(dens, xe_n, ye_n, Kx, Ky):
    """(Kx, Ky, 4) = integrals of d (1, x, y, x^2 + y^2) over each receiver (pair frame)."""
    x, wx, rx = _sub_nodes(dens.pex, xe_n)
    y, wy, ry = _sub_nodes(dens.pey, ye_n)
    X, Y = np.meshgrid(x, y, indexing='ij')
    D = np.exp(dens.log_density(X, Y)) * np.outer(wx, wy)
    out = np.zeros((Kx, Ky, 4))
    for k, v in enumerate((D, D * X, D * Y, D * (X * X + Y * Y))):
        A = np.zeros((Kx, y.size))
        np.add.at(A, rx, v)
        B = np.zeros((Kx, Ky))
        np.add.at(B.T, ry, A.T)
        out[..., k] = B
    return out


def pair_job(rb, rc, omega, xe, ye, n_fit, n_ref, seed, chunk=1_000_000):
    """Fitted and reference gains (Kx, Ky, 5) = (n, px, py, e_inplane + e_vz, e_vz) and diagnostics."""
    gb = BoxGroup(*rb); gc = BoxGroup(*rc)
    p = 1.0 - omega
    nb, nc_, (cx, cy, sS) = normalize_pair(gb, gc)
    pex = M.axis_layout([nb.ax, nb.bx, nc_.ax, nc_.bx], 1.0, LT=LT)
    pey = M.axis_layout([nb.ay, nb.by, nc_.ay, nc_.by], 1.0, LT=LT)
    Q1 = M.Q + 1
    nxn, nyn = (pex.size - 1) * Q1, (pey.size - 1) * Q1
    T0 = np.zeros((nxn, nyn)); Tz = np.zeros((nxn, nyn)); w0 = 0.0; wz = 0.0
    Kx, Ky = xe.size - 1, ye.size - 1
    ref = np.zeros((2, Kx, Ky, 5))
    rng = np.random.default_rng(seed)
    done = 0
    while done < n_fit + n_ref:
        m = min(chunk, n_fit + n_ref - done)
        fit_part = done < n_fit
        if fit_part:
            m = min(m, n_fit - done)
        v, lb = M._sample_group(rng, nb, m)
        w, lc = M._sample_group(rng, nc_, m)
        g = np.linalg.norm(w - v, axis=1)
        W = np.exp(lb + lc) * g ** (2 * p)
        V = 0.5 * (v + w)
        nv = rng.standard_normal((m, 3)); nv /= np.linalg.norm(nv, axis=1)[:, None]
        half = 0 if (done - n_fit) < n_ref // 2 else 1
        for sg in (1.0, -1.0):
            P = V + sg * 0.5 * g[:, None] * nv
            if fit_part:
                for T, wt in ((T0, W), (Tz, W * P[:, 2] ** 2)):
                    ix, Lx = M.basis(pex, P[:, 0])
                    iy, Ly = M.basis(pey, P[:, 1])
                    ok = (ix >= 0) & (iy >= 0)
                    Wk = wt[ok]
                    rx = ix[ok] * Q1; ry = iy[ok] * Q1
                    for a in range(Q1):
                        for bb in range(Q1):
                            T += np.bincount((rx + a) * nyn + (ry + bb), Wk * Lx[ok, a] * Ly[ok, bb],
                                             nxn * nyn).reshape(nxn, nyn)
                    if T is T0:
                        w0 += Wk.sum()
                    else:
                        wz += Wk.sum()
            else:
                # physical frame, direct binning (outer receivers open)
                px_ = cx + sS * P[:, 0]; py_ = cy + sS * P[:, 1]; pz_ = sS * P[:, 2]
                ix = np.clip(np.searchsorted(xe, px_) - 1, 0, Kx - 1)
                iy = np.clip(np.searchsorted(ye, py_) - 1, 0, Ky - 1)
                flat = ix * Ky + iy
                ez = pz_ * pz_
                for k, val in enumerate((W, W * px_, W * py_, W * (px_ * px_ + py_ * py_ + ez), W * ez)):
                    ref[half, ..., k] += np.bincount(flat, val, Kx * Ky).reshape(Kx, Ky)
        done += m
    # sample-space weights carry the S-frame density; physical rates scale by sS^(2p) per unit density
    sc = sS ** (2 * p)
    ref *= sc / (n_ref / 2)
    # exact losses (physical)
    glx, glw = np.polynomial.legendre.leggauss(6)
    Lb = np.empty(4); Lc = np.empty(4); EC = np.empty(2)
    BF.pair_loss(np.asarray(rb, float), np.asarray(rc, float), p, glx, glw, BF.k_table(p), Lb, Lc, EC)
    M0 = Lb[0] + Lc[0]
    t0 = time.perf_counter()
    d0 = M.fit_newton_cg(T0, w0, pex, pey, 1.0)
    dz = M.fit_newton_cg(Tz, wz, pex, pey, 1.0)
    tfit = time.perf_counter() - t0
    xe_n = (xe - cx) / sS; ye_n = (ye - cy) / sS
    xe_n[0], xe_n[-1], ye_n[0], ye_n[-1] = -1e300, 1e300, -1e300, 1e300
    R0 = _receiver_moments(d0, xe_n, ye_n, Kx, Ky)
    Rz = _receiver_moments(dz, xe_n, ye_n, Kx, Ky)[..., 0]
    R0 /= R0[..., 0].sum(); Rz /= Rz.sum()
    gfit = np.zeros((Kx, Ky, 5))
    gfit[..., 0] = M0 * R0[..., 0]
    gfit[..., 1] = M0 * (cx * R0[..., 0] + sS * R0[..., 1])
    gfit[..., 2] = M0 * (cy * R0[..., 0] + sS * R0[..., 2])
    gfit[..., 3] = M0 * (cx * cx * R0[..., 0] + cy * cy * R0[..., 0] + 2 * sS * (cx * R0[..., 1] + cy * R0[..., 2])
                         + sS * sS * R0[..., 3])
    # conservation: Galilean shift to the exact momentum, vz energy from the energy balance
    dux = (Lb[1] + Lc[1] - gfit[..., 1].sum()) / M0
    duy = (Lb[2] + Lc[2] - gfit[..., 2].sum()) / M0
    m_ = gfit[..., 0]
    gfit[..., 3] += 2 * (dux * gfit[..., 1] + duy * gfit[..., 2]) + (dux * dux + duy * duy) * m_
    gfit[..., 1] += dux * m_; gfit[..., 2] += duy * m_
    Ez = Lb[3] + Lc[3] - gfit[..., 3].sum()
    gfit[..., 4] = Ez * Rz
    gfit[..., 3] += gfit[..., 4]
    diag = np.array([math.hypot(dux, duy) / sS, (Ez - EC[0]) / EC[0], tfit])
    return gfit, ref, Lb, Lc, EC, diag


# ------------------------------------------------------------ driver

def run(tag, cells, epss, n_fit=1_000_000, n_ref=20_000_000, jobs=128, crn=False):
    """crn: common random numbers -- the f pair and the M pair on the same (cell, b, c) draw the same
    uniform/normal stream (inverse-CDF sampler), so their fit and reference errors are correlated and
    the f - M bracket can cancel as eps -> 0 the way a smooth network's does."""
    from joblib import Parallel, delayed
    cfg, b, U = load_case()
    omega = float(cfg['GAS']['omega'])
    xe = np.unique(np.concatenate([b[:, 0], b[:, 1]])); ye = np.unique(np.concatenate([b[:, 2], b[:, 3]]))
    rmap = {}
    for g in range(b.shape[0]):
        rmap[g] = (int(np.searchsorted(xe, b[g, 0])), int(np.searchsorted(ye, b[g, 2])))
    tasks, meta, info = [], [], []
    for c in cells:
        N, ux, uy, Tc = maxwell(U[c])
        Mb = maxwell_box_moments(N, ux, uy, Tc, b)
        for eps in epss:
            Ue = (1 - eps) * Mb + eps * U[c]
            rf, nf = f_groups(Ue, b, cfg)
            Ne, uxe, uye, Te = maxwell(Ue)
            rm, nM = m_groups(Ne, uxe, uye, Te, b)
            info.append((c, eps, Ne, uxe, uye, Te))
            pb, pc, wf, wm = pair_list(nf, nM)
            for k in range(pb.size):
                for kind, rows, wt in (('f', rf, wf[k]), ('M', rm, wm[k])):
                    if wt > 0:
                        tasks.append((rows[pb[k]], rows[pc[k]]))
                        meta.append((c, eps, kind, int(pb[k]), int(pc[k]), wt))
            print(f'cell {c} eps {eps}: N {Ne:.4f} u ({uxe:.3f}, {uye:.3f}) T {Te:.4f}  '
                  f'f colliders {int((nf > 0).sum())}  pairs {pb.size}', flush=True)
    print(f'{len(tasks)} pair jobs, N_fit {n_fit:.0e}, N_ref {n_ref:.0e}, {jobs} jobs', flush=True)
    t0 = time.perf_counter()
    rng = np.random.default_rng(12345)
    seeds = rng.integers(2 ** 62, size=len(tasks))
    if crn:
        seeds = [int(np.random.SeedSequence([12345, m[0], m[3], m[4]]).generate_state(1, np.uint64)[0] >> 2)
                 for m in meta]
    out = Parallel(n_jobs=jobs, batch_size=1, verbose=5)(
        delayed(pair_job)(rb, rc, omega, xe, ye, n_fit, n_ref, int(s)) for (rb, rc), s in zip(tasks, seeds))
    print(f'done in {time.perf_counter() - t0:.0f} s', flush=True)
    np.savez(f'{RES}/box_delta_pairfit_{tag}.npz',
             meta=np.array(meta, dtype=object), gfit=np.array([o[0] for o in out]), ref=np.array([o[1] for o in out]),
             Lb=np.array([o[2] for o in out]), Lc=np.array([o[3] for o in out]), EC=np.array([o[4] for o in out]),
             diag=np.array([o[5] for o in out]), xe=xe, ye=ye, bounds=b, info=np.array(info),
             rmap=np.array([rmap[g] for g in range(b.shape[0])]))


def rates(sel, gains, Lb, Lc, w, rmap, G):
    """(G, 4) = (n, px, py, e) rates from pair rows sel."""
    out = np.zeros((G, 4))
    Lcols = [0, 1, 2, 3]
    for k in sel:
        _, _, _, pb, pc, _ = META[k]
        out[pb] -= w[k] * Lb[k][Lcols]
        out[pc] -= w[k] * Lc[k][Lcols]
        for g in range(G):
            i, j = rmap[g]
            out[g] += w[k] * gains[k][i, j, :4]
    return out


def score(tag):
    global META
    d = np.load(f'{RES}/box_delta_pairfit_{tag}.npz', allow_pickle=True)
    META = d['meta']; gfit, ref, Lb, Lc, diag = d['gfit'], d['ref'], d['Lb'], d['Lc'], d['diag']
    rmap = d['rmap']; G = d['bounds'].shape[0]
    w = np.array([m[5] for m in META], float)
    kind = np.array([m[2] for m in META]); cell = np.array([m[0] for m in META]); eps = np.array([m[1] for m in META], float)
    refm = ref.mean(1)                     # two halves -> mean
    print(f'{tag}: {len(META)} pairs; Galilean shift |du|/sqrt(S) med/p99/max '
          f'{np.median(diag[:, 0]):.2e} {np.percentile(diag[:, 0], 99):.2e} {diag[:, 0].max():.2e}; '
          f'vz energy (Ez - exact)/exact med/p99 {np.median(np.abs(diag[:, 1])):.2e} '
          f'{np.percentile(np.abs(diag[:, 1]), 99):.2e}; fit {diag[:, 2].mean():.1f} s/pair')
    cols = ['n', 'px', 'py', 'e']
    for c in np.unique(cell):
        for e in np.unique(eps[cell == c])[::-1]:
            sf = np.nonzero((cell == c) & (eps == e) & (kind == 'f'))[0]
            sm = np.nonzero((cell == c) & (eps == e) & (kind == 'M'))[0]
            plain = rates(sf, gfit, Lb, Lc, w, rmap, G)
            dlt = plain - rates(sm, gfit, Lb, Lc, w, rmap, G)
            truth = rates(sf, refm, Lb, Lc, w, rmap, G)
            noise = 0.5 * np.abs(rates(sf, ref[:, 0], Lb, Lc, w, rmap, G) - rates(sf, ref[:, 1], Lb, Lc, w, rmap, G))
            # eps = 0 (fixed point): M pairs alone, truth 0
            plain0 = rates(sm, gfit, Lb, Lc, w, rmap, G)
            # CRN truth: exact rates at M are 0, so truth = ref(f) - ref(M) with correlated sampling noise
            truthc = truth - rates(sm, refm, Lb, Lc, w, rmap, G)
            noisec = 0.5 * np.abs((rates(sf, ref[:, 0], Lb, Lc, w, rmap, G) - rates(sm, ref[:, 0], Lb, Lc, w, rmap, G))
                                  - (rates(sf, ref[:, 1], Lb, Lc, w, rmap, G) - rates(sm, ref[:, 1], Lb, Lc, w, rmap, G)))
            # per-group scale: own loss (mass), times sqrt(T) / T for px, py / e
            own = np.zeros(G)
            for k in sf:
                _, _, _, pb, pc, _ = META[k]
                own[pb] += w[k] * Lb[k][0]; own[pc] += w[k] * Lc[k][0]
            ci = [r for r in d['info'] if r[0] == c and r[1] == e][0]
            u2, Tc = ci[3] ** 2 + ci[4] ** 2, ci[5]
            # mass, momentum (|u| + thermal speed), energy (<|v|^2>) units
            scale = np.maximum(own, 1e-300)[:, None] * np.array([1, math.sqrt(u2 + Tc), math.sqrt(u2 + Tc), u2 + 3 * Tc])
            act = own > 1e-8 * own.sum()
            f = lambda X: np.abs(X)[act] / scale[act]
            print(f'  cell {c} eps {e:<4}  ({act.sum()} groups)   max over groups (median) per column {cols}')
            for name, X in (('plain', plain - truth), ('delta', dlt - truth), ('ref noise', noise),
                            ('plain @ f=M', plain0), ('delta vs dref', dlt - truthc),
                            ('dref noise', noisec), ('plain vs dref', plain - truthc)):
                v = f(X)
                print(f'    {name:12s} ' + '  '.join(f'{v[:, j].max():.2e} ({np.median(v[:, j]):.1e})' for j in range(4)))


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        cells = [int(x) for x in sys.argv[3].split(',')]
        epss = [float(x) for x in sys.argv[4].split(',')]
        kw = {}
        if len(sys.argv) > 5:
            kw['n_fit'] = int(float(sys.argv[5])); kw['n_ref'] = int(float(sys.argv[6])); kw['jobs'] = int(sys.argv[7])
        if len(sys.argv) > 8:
            kw['crn'] = sys.argv[8] == 'crn'
        run(sys.argv[2], cells, epss, **kw)
    else:
        score(sys.argv[2])
