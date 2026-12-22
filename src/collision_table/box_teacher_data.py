"""Training data for an equilibrium-exact (Delta) box-pair gain network.

The Delta form needs the network on two kinds of pair:
  f pairs  the cell's fitted groups (box-truncated Maxwellians, own mean/T)
  M pairs  the cell Maxwellian on the SAME box edges (bounded by the velocity
           domain like f: then f = M gives an identical pair and the bracket
           sum[f pair - M pair] is exactly zero; open outer M boxes left a
           floor)
and it must be smooth along the path from one to the other, so every sampled
(b, c) gets BOTH its f pair and its M pair, drawn with the same random numbers
(common random numbers: correlated label noise).

Cells
  mc     MC 2-D oblique Ma3 shock snapshots (a45 -> train, a0 -> val)
  synth  random-Mach (1.5-10) random-angle shock mixtures: lam * upstream +
         (1 - lam) * downstream Rankine-Hugoniot Maxwellians (+ an optional
         small intermediate component), on a random tensor box partition of a
         domain covering both (+-4.5 sigma), cuts not tied to the bulk speeds
Each cell is mixed toward its Maxwellian, f_eps = (1 - eps) M_box + eps f,
eps = 1 (40%), U(0.2, 1) (30%), log-uniform(0.01, 0.2) (30%).

Pairs: union pruning as the solver (f or M weight > 1e-12 of the cell total);
K per cell, half uniform over the kept pairs, half by sqrt(weight).

Labels per pair, S = 1 centred frame (box_density.normalize_pair / layouts):
  H   (160, 160) gain landing-point histogram on the layout sub-cells
      (box_density convention, NSUB = 8), normalized to 1
  Hz  (80, 80) vz'^2-weighted histogram (NSUB = 4), normalized to 1
  zf  sampled E[vz'^2] / sampled mass (check against exact EC)
  RM  (Kx, Ky, 5) sampled receiver moments (n, x, y, x^2 + y^2, vz^2) on the cell's own
      boxes (outer open), pair frame, normalized to total mass 1: the Delta score target
  Lb, Lc, EC  exact pair losses (box_fast.pair_loss) of the normalized pair
Meta: source, cell, eps, kind (0 f / 1 M), b, c, w (pair weight), frame.

Output: shards results/box_delta_data/{split}_{cell:05d}.npz (one per cell,
so a run can be resumed and memory stays flat).

    python -m src.collision_table.box_teacher_data gen SPLIT N_CELLS [N_SAMPLES K JOBS SEED0]
        split train: synth + a45;  val: synth + a0 (different seeds)
    python -m src.collision_table.box_teacher_data check SPLIT      summary + f = M identity test
"""
import json
import math
import os
import sys
import time
from pathlib import Path as _P

HERE = _P(__file__).resolve().parent
RES = HERE / 'results'
OUT = RES / 'box_delta_data'

import numpy as np
from scipy.special import ndtr

from . import box_fast as BF
from . import box_density as BD
from .box_density import BoxGroup
from ..physics.maxent_batch import fit_cells_analytic

RUNS = HERE.parents[1] / 'simulation_data_2d' / 'oblique_Ma3_36g'
MC_STATES = ['U6000.npy', 'U7500.npy', 'U9296.npy']
CFG = json.load(open(RUNS / 'a45' / 'config.json'))
OMEGA = float(CFG['GAS']['omega'])
PAIR_THR = 1e-12
NSUB_H, NSUB_Z = 8, 4


# ------------------------------------------------------------ cells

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
    sp = cfg['SIMULATION_PARAMS']
    lam, ok = fit_cells_analytic(Ue[None], np.zeros((1,) + Ue.shape), b, sp['rho_floor'], sp['n_sigma'])
    lam, ok = lam[0], ok[0]
    col = ok & (lam[:, 4] < -1e-12) & (Ue[:, 0] > sp['rho_floor'])
    T = np.where(col, -1.0 / (2.0 * np.where(col, lam[:, 4], -1.0)), 1.0)
    rows = np.column_stack([b[:, 0], b[:, 1], lam[:, 1] * T, b[:, 2], b[:, 3], lam[:, 2] * T, T])
    return rows, np.where(col, Ue[:, 0], 0.0)


def mc_cell(rng, run):
    d = RUNS / run
    b = np.load(d / 'bounds.npy')
    st = [s for s in MC_STATES if (d / s).exists()]
    U = np.load(d / st[rng.integers(len(st))])[:, 0]
    return U[rng.integers(U.shape[0])], b, f'{run}'


def _cuts(rng, lo, hi, smin):
    """3-7 interior cuts in (lo, hi), all gaps >= smin."""
    for _ in range(200):
        n = int(rng.integers(3, 8))
        c = np.sort(rng.uniform(lo, hi, n))
        e = np.concatenate([[lo], c, [hi]])
        if np.all(np.diff(e) >= smin):
            return e
    return np.linspace(lo, hi, 5)


def synth_cell(rng):
    Ma = math.exp(rng.uniform(math.log(1.5), math.log(10.0)))
    T1 = 1.0
    u1 = Ma * math.sqrt(5.0 / 6.0 * T1)             # this code's sound speed (a45: Ma3 u1 2.87 T1 1.099)
    r = 4 * Ma ** 2 / (Ma ** 2 + 3)
    T2 = T1 * (5 * Ma ** 2 - 1) * (Ma ** 2 + 3) / (16 * Ma ** 2)
    u2 = u1 / r
    th = rng.uniform(0.0, math.pi / 2)
    ex, ey = math.cos(th), math.sin(th)
    lam = rng.uniform(0.02, 0.98)
    comps = [(lam, u1 * ex, u1 * ey, T1), ((1 - lam) * r, u2 * ex, u2 * ey, T2)]
    if rng.random() < 0.4:
        t = rng.uniform(0.2, 0.8)
        comps.append((rng.uniform(0.02, 0.15) * (lam + (1 - lam) * r),
                      (t * u1 + (1 - t) * u2) * ex, (t * u1 + (1 - t) * u2) * ey, t * T1 + (1 - t) * T2))
    # domain: cover every component to 4.5 sigma (as the solver's velocity grid)
    ax = [[c[1] - 4.5 * math.sqrt(c[3]), c[1] + 4.5 * math.sqrt(c[3])] for c in comps]
    ay = [[c[2] - 4.5 * math.sqrt(c[3]), c[2] + 4.5 * math.sqrt(c[3])] for c in comps]
    smin = 0.15 * math.sqrt(T1)
    xe = _cuts(rng, min(a[0] for a in ax), max(a[1] for a in ax), smin)
    ye = _cuts(rng, min(a[0] for a in ay), max(a[1] for a in ay), smin)
    b = np.array([[xe[i], xe[i + 1], ye[j], ye[j + 1], -1e3, 1e3]
                  for i in range(len(xe) - 1) for j in range(len(ye) - 1)])
    U = np.zeros((b.shape[0], 5))
    for (n, ux, uy, T) in comps:
        U += maxwell_box_moments(n, ux, uy, T, b)
    return U, b, f'synth Ma{Ma:.2f} th{math.degrees(th):.0f} lam{lam:.2f} nc{len(comps)}'


def m_groups_bounded(N, ux, uy, Tc, b):
    """Cell Maxwellian on the box edges, bounded by the domain exactly like f."""
    s = math.sqrt(Tc)
    rows = np.zeros((b.shape[0], 7)); n = np.zeros(b.shape[0])
    for g in range(b.shape[0]):
        rows[g] = [b[g, 0], b[g, 1], ux, b[g, 2], b[g, 3], uy, Tc]
        n[g] = N * (ndtr((b[g, 1] - ux) / s) - ndtr((b[g, 0] - ux) / s)) \
            * (ndtr((b[g, 3] - uy) / s) - ndtr((b[g, 2] - uy) / s))
    n = np.where(n > 1e-14 * N, n, 0.0)
    return rows, n


def draw_eps(rng):
    u = rng.random()
    if u < 0.4:
        return 1.0
    if u < 0.7:
        return rng.uniform(0.2, 1.0)
    return math.exp(rng.uniform(math.log(0.01), math.log(0.2)))


def pair_select(rng, nf, nM, K):
    G = nf.size
    iu, ju = np.triu_indices(G)
    h = np.where(iu == ju, 0.5, 1.0)
    wf = nf[iu] * nf[ju] * h
    wm = nM[iu] * nM[ju] * h
    keep = (wf > PAIR_THR * wf.sum()) | (wm > PAIR_THR * wm.sum())
    idx = np.nonzero(keep)[0]
    if idx.size <= K:
        sel = idx
    else:
        k1 = K // 2
        a = rng.choice(idx, k1, replace=False)
        rest = np.setdiff1d(idx, a)
        p = np.sqrt(np.maximum(wf[rest] / wf.sum(), wm[rest] / wm.sum()))
        bsel = rng.choice(rest, K - k1, replace=False, p=p / p.sum())
        sel = np.sort(np.concatenate([a, bsel]))
    return iu[sel], ju[sel], wf[sel], wm[sel]


# ------------------------------------------------------------ labels

def pair_labels(rb, rc, N, seed, xe, ye, chunk=500_000):
    """RM (receiver moments on the cell's boxes, physical edges xe, ye), H, Hz, sampled E[vz'^2], exact (Lb, Lc, EC), features, layouts, frame for one pair."""
    gb, gc = BoxGroup(*rb), BoxGroup(*rc)
    nb, nc_, frame = BD.normalize_pair(gb, gc)
    pex, pey = BD.layouts(nb, nc_)
    p = 1.0 - OMEGA
    cxh, cyh = BD.subcell_edges(pex, NSUB_H), BD.subcell_edges(pey, NSUB_H)
    cxz, cyz = BD.subcell_edges(pex, NSUB_Z), BD.subcell_edges(pey, NSUB_Z)
    nxh, nyh, nxz, nyz = len(cxh) - 1, len(cyh) - 1, len(cxz) - 1, len(cyz) - 1
    H = np.zeros(nxh * nyh); Hz = np.zeros(nxz * nyz)
    cx, cy, sS = frame
    xr = (np.asarray(xe, float) - cx) / sS; yr = (np.asarray(ye, float) - cy) / sS
    xr[0], xr[-1], yr[0], yr[-1] = -np.inf, np.inf, -np.inf, np.inf      # outer receivers open
    Kx, Ky = xr.size - 1, yr.size - 1
    RM = np.zeros((Kx * Ky, 5))
    w0 = 0.0; wz = 0.0
    rng = np.random.default_rng(seed)
    done = 0
    while done < N:
        m = min(chunk, N - done)
        v, lb = BD._sample_group(rng, nb, m)
        w, lc = BD._sample_group(rng, nc_, m)
        g = np.linalg.norm(w - v, axis=1)
        W = np.exp(lb + lc) * g ** (2 * p)
        V = 0.5 * (v + w)
        nv = rng.standard_normal((m, 3)); nv /= np.linalg.norm(nv, axis=1)[:, None]
        for sg in (1.0, -1.0):
            P = V + sg * 0.5 * g[:, None] * nv
            ix = np.searchsorted(cxh, P[:, 0], side='right') - 1
            iy = np.searchsorted(cyh, P[:, 1], side='right') - 1
            ok = (ix >= 0) & (ix < nxh) & (iy >= 0) & (iy < nyh)
            H += np.bincount(ix[ok] * nyh + iy[ok], W[ok], nxh * nyh)
            w0 += W[ok].sum()
            Wz = W * P[:, 2] ** 2
            fl = (np.searchsorted(xr, P[:, 0], side='right') - 1) * Ky + np.searchsorted(yr, P[:, 1], side='right') - 1
            # receivers' outer edges are +-inf, so only NaN landing points fall outside: clamp them
            # (their NaN weights still poison RM, and cell_job drops the couple)
            fl = np.clip(fl, 0, Kx * Ky - 1)
            for q, val in enumerate((W, W * P[:, 0], W * P[:, 1], W * (P[:, 0] ** 2 + P[:, 1] ** 2), Wz)):
                RM[:, q] += np.bincount(fl, val, Kx * Ky)
            ix = np.searchsorted(cxz, P[:, 0], side='right') - 1
            iy = np.searchsorted(cyz, P[:, 1], side='right') - 1
            ok = (ix >= 0) & (ix < nxz) & (iy >= 0) & (iy < nyz)
            Hz += np.bincount(ix[ok] * nyz + iy[ok], Wz[ok], nxz * nyz)
            wz += Wz[ok].sum()
        done += m
    rnb = np.array([nb.ax, nb.bx, nb.mx, nb.ay, nb.by, nb.my, nb.T])
    rnc = np.array([nc_.ax, nc_.bx, nc_.mx, nc_.ay, nc_.by, nc_.my, nc_.T])
    glx, glw = np.polynomial.legendre.leggauss(6)
    Lb = np.empty(4); Lc = np.empty(4); EC = np.empty(2)
    BF.pair_loss(rnb, rnc, p, glx, glw, BF.k_table(p), Lb, Lc, EC)
    wall = RM[:, 0].sum()
    return dict(RM=(RM / wall).reshape(Kx, Ky, 5), H=(H / w0).reshape(nxh, nyh).astype(np.float32), Hz=(Hz / wz).reshape(nxz, nyz).astype(np.float32),
                zf=wz / w0, Lb=Lb, Lc=Lc, EC=EC, X=BD.features(nb, nc_), PX=pex, PY=pey,
                frame=np.array(frame), rb=rnb, rc=rnc)


# ------------------------------------------------------------ one cell -> one shard

def cell_job(split, ci, N, K, seed):
    path = OUT / f'{split}_{ci:05d}.npz'
    if path.exists():
        return 0
    rng = np.random.default_rng(seed)
    src = rng.random()
    if src < 0.25:
        U, b, desc = mc_cell(rng, 'a45' if split == 'train' else 'a0')
    else:
        U, b, desc = synth_cell(rng)
    N_, ux, uy, Tc = maxwell(U)
    Mb = maxwell_box_moments(N_, ux, uy, Tc, b)
    eps = draw_eps(rng)
    if os.environ.get('DELTA_EPS'):                     # testing: force eps (0 -> f = M)
        eps = float(os.environ['DELTA_EPS'])
    Ue = (1 - eps) * Mb + eps * U
    rf, nf = f_groups(Ue, b, CFG)
    rm, nM = m_groups_bounded(*maxwell(Ue), b)
    pb, pc, wf, wm = pair_select(rng, nf, nM, K)
    XE = np.unique(np.concatenate([b[:, 0], b[:, 1]])); YE = np.unique(np.concatenate([b[:, 2], b[:, 3]]))
    recs, meta = [], []
    n_nan = 0
    for k in range(pb.size):
        s = int(rng.integers(2 ** 62))                  # shared by the f and the M pair (CRN)
        rk, mk = [], []
        with np.errstate(invalid='ignore', divide='ignore'):
            for kind, rows, wt in ((0, rf, wf[k]), (1, rm, wm[k])):
                if wt > 0:
                    rk.append(pair_labels(rows[pb[k]], rows[pc[k]], N, s, XE, YE))
                    mk.append((kind, pb[k], pc[k], wt))
        # far-tail groups whose truncated-normal normalization underflows (box_density._tn_logZ = -inf)
        # give NaN labels: drop the whole couple so f and M stay matched
        if all(np.isfinite(r['H']).all() and np.isfinite(r['Hz']).all() and np.isfinite(r['RM']).all()
               and np.isfinite(r['zf']) for r in rk):
            recs += rk; meta += mk
        else:
            n_nan += 1
    if not recs:
        np.savez(path, n=0, desc=desc, n_nan=n_nan)
        return 0
    out = {key: np.stack([r[key] for r in recs]) for key in recs[0]}
    meta = np.array(meta)
    np.savez(path, n=len(recs), desc=desc, eps=eps, cell=ci, kind=meta[:, 0].astype(np.int8),
             b=meta[:, 1].astype(np.int16), c=meta[:, 2].astype(np.int16), w=meta[:, 3],
             U=U, bounds=b, N=N, n_nan=n_nan, **out)
    return len(recs)


def gen(split, n_cells, N=2_000_000, K=24, jobs=120, seed0=None):
    from joblib import Parallel, delayed
    OUT.mkdir(parents=True, exist_ok=True)
    seed0 = seed0 if seed0 is not None else (0 if split == 'train' else 900_000)
    t0 = time.perf_counter()
    res = Parallel(n_jobs=jobs, batch_size=1, verbose=5)(
        delayed(cell_job)(split, ci, N, K, seed0 + ci) for ci in range(n_cells))
    print(f'{split}: {n_cells} cells, {sum(res)} new pairs, {time.perf_counter() - t0:.0f} s', flush=True)


def check(split):
    fs = sorted(OUT.glob(f'{split}_*.npz'))
    n = 0; nk = [0, 0]; srcs = {}; nn = 0
    dz = []; ident = []
    for f in fs:
        d = np.load(f)
        nn += int(d['n_nan']) if 'n_nan' in d else 0
        if int(d['n']) == 0:
            continue
        n += int(d['n'])
        k = d['kind']; nk[0] += int((k == 0).sum()); nk[1] += int((k == 1).sum())
        key = str(d['desc']).split()[0]; srcs[key] = srcs.get(key, 0) + 1
        dz.append(np.abs(d['zf'] * (d['Lb'][:, 0] + d['Lc'][:, 0]) / d['EC'][:, 0] - 1))
        # f = M identity at small eps: matched (b, c) f and M rows with equal groups -> equal labels
        for i in np.nonzero(k == 0)[0]:
            j = np.nonzero((k == 1) & (d['b'] == d['b'][i]) & (d['c'] == d['c'][i]))[0]
            if j.size and np.allclose(d['rb'][i], d['rb'][j[0]], atol=1e-9) and np.allclose(d['rc'][i], d['rc'][j[0]], atol=1e-9):
                ident.append(float(np.abs(d['H'][i] - d['H'][j[0]]).max()))
    dz = np.concatenate(dz) if dz else np.zeros(1)
    print(f'{split}: {len(fs)} shards, {n} pairs (f {nk[0]}, M {nk[1]}), sources {srcs}, couples dropped for NaN {nn}')
    print(f'  sampled vs exact E[vz^2]/mass: median {np.median(dz):.2e} p99 {np.percentile(dz, 99):.2e}')
    print(f'  identical f/M pairs: {len(ident)}, max |H_f - H_M| {max(ident) if ident else float("nan"):.1e}')


if __name__ == '__main__':
    if sys.argv[1] == 'gen':
        a = sys.argv[2:]
        kw = {}
        if len(a) > 2: kw['N'] = int(float(a[2]))
        if len(a) > 3: kw['K'] = int(a[3])
        if len(a) > 4: kw['jobs'] = int(a[4])
        if len(a) > 5: kw['seed0'] = int(a[5])
        gen(a[0], int(a[1]), **kw)
    else:
        check(sys.argv[2])
