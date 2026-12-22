"""Equilibrium-exact slab gain network: training data, training, and a plain
reference implementation of the cell rate (delta_rates; the solver's is slab_fast).

    python -m src.collision_table.slab_delta data          # labels from slab_train_v1 (slab_sampler)
    python -m src.collision_table.slab_delta train NAME    # -> results/gain_nn_NAME.npz; needs torch

The cell gain is

    G(f) = L(M) + sum_pairs [ n_b n_c gain(H(z_f; M)) - m_b m_c gain(H(z_M; M)) ]

where M is the cell's untruncated Maxwellian cut to the same slab edges, m_b
its mass in slab b, and H the network's log-density nodes. The bracket is zero
by construction at f = M. Training scores the bracket per receiving bin, so
the slab integration (`slab_gain_nn.pair_gains`) has to be differentiable:
`torch_pair_gains` is that, batched.

Pieces: the breakpoints are the union of the pair's sub-panel edges and the
receiver cuts (cuts clamped into the panel range), sorted; that is a FIXED
number of intervals per pair (NPAN + C), zero-width ones contribute nothing,
so the whole batch is one dense tensor computation.
"""
import os
import sys
import time

import numpy as np
from scipy import special

from . import slab_gain_nn as G
from .slab_gain_nn import GLW, GLX, NPAN, Q, VINV, coords_from_groups, groups_from_coords
from .slab_labels import SlabGroup, pair_loss


def slab_moments(g):
    """Per-particle (vx, |v|^2) of a slab group."""
    mu = g.moments()
    return mu[1], mu[4]


def cell_state(groups, n):
    """(N, u, T_axis) of a slab cell."""
    mom = np.array([[nk, nk * slab_moments(g)[0], nk * slab_moments(g)[1]] for g, nk in zip(groups, n)])
    N, P, E = mom.sum(0)
    u = P / N
    return N, u, (E / N - u * u) / 3.0


def eq_slabs(groups, n):
    """The cell's Maxwellian on the same slab edges."""
    N, u, T = cell_state(groups, n)
    s = np.sqrt(T)
    # outer slabs open to +-40 sigma: the receivers' outermost bins are open
    # (cell_rates), so the zero-rate state is the UNtruncated Maxwellian; a
    # cell's finite outer edges (shock cells reach only ~3 sigma) would make
    # M[f] a non-equilibrium state with real, nonzero rates.
    e = np.array([u - 40 * s] + [g.b for g in groups[:-1]] + [u + 40 * s])
    eg = [SlabGroup(e[k], e[k + 1], u, T) for k in range(len(groups))]
    ne = N * np.diff(special.ndtr((e - u) / s))
    return eg, ne


def torch_pair_gains(ld0, lt, pe, cuts, omega, X0, s, Ltot=None, n_newton=12):
    """Batched, differentiable version of `slab_gain_nn.pair_gains`.

    ld0, lt : (N, NPAN*(Q+1)) node values of log d0 and log t (pair frame)
    pe      : (N, NPAN+1) sub-panel edges (pair frame)
    cuts    : (N, C) sorted receiver cuts in the PAIR frame (R = C + 1 receivers,
              outer ones open)
    omega, X0, s : (N,) VHS exponent, pair-frame shift and scale
    Ltot    : (N, 3) exact total loss of the unit pair (pair frame is not
              needed: the tilt works on the pair-frame moments like the numpy
              code, i.e. Ltot is the pair-frame total). None: no tilt.
    Returns (N, R, 3) physical-frame gains of (1, vx, |v|^2) per receiver.
    """
    import torch
    N, C = cuts.shape
    dt = ld0.dtype
    glx = torch.as_tensor(GLX, dtype=dt)
    glw = torch.as_tensor(GLW, dtype=dt)
    vinv = torch.as_tensor(VINV, dtype=dt)

    # integration intervals: sorted union of panel edges and clamped cuts
    cc = torch.minimum(torch.maximum(cuts, pe[:, :1]), pe[:, -1:])
    br, _ = torch.sort(torch.cat([pe, cc], dim=1), dim=1)            # (N, NPAN+1+C)
    lo, hi = br[:, :-1], br[:, 1:]                                    # (N, K)
    mid = 0.5 * (lo + hi)
    h = 0.5 * (hi - lo)
    # panel index of each interval, receiver index of each interval
    pi = torch.searchsorted(pe.contiguous(), mid.contiguous(), right=True) - 1
    pi = pi.clamp(0, NPAN - 1)
    ri = torch.searchsorted(cuts.contiguous(), mid.contiguous())      # 0..C

    # quadrature points (N, K, G) and weights
    u = mid[..., None] + h[..., None] * glx
    wq = h[..., None] * glw
    a = torch.gather(pe, 1, pi)
    b = torch.gather(pe, 1, pi + 1)
    t = (u - (0.5 * (a + b))[..., None]) / (0.5 * (b - a)).clamp_min(1e-300)[..., None]
    # Chebyshev basis T_0..T_Q at t
    Tk = [torch.ones_like(t), t]
    for _ in range(2, Q + 1):
        Tk.append(2 * t * Tk[-1] - Tk[-2])
    Tb = torch.stack(Tk[:Q + 1], dim=-1)                              # (N, K, G, Q+1)

    def interp(vals):
        coefs = vals.reshape(N, NPAN, Q + 1) @ vinv.T                 # (N, NPAN, Q+1)
        cp = torch.gather(coefs, 1, pi[..., None].expand(-1, -1, Q + 1))   # (N, K, Q+1)
        return torch.einsum('nkgq,nkq->nkg', Tb, cp)

    d0 = torch.exp(interp(ld0))
    tt = torch.exp(interp(lt))

    if Ltot is not None:
        # start from the mass-matching shift; damped Newton on (alpha, beta);
        # exponent clamped so a badly fitted density cannot overflow float32
        m0 = (d0 * wq).sum((1, 2))
        al = torch.log(Ltot[:, 0] / m0.clamp_min(1e-300))
        be = torch.zeros(N, dtype=dt)
        for _ in range(n_newton):
            e = d0 * torch.exp((al[:, None, None] + be[:, None, None] * u).clamp(max=60.0)) * wq
            m0 = e.sum((1, 2)); m1 = (e * u).sum((1, 2)); m2 = (e * u * u).sum((1, 2))
            F0, F1 = m0 - Ltot[:, 0], m1 - Ltot[:, 1]
            det = (m0 * m2 - m1 * m1).clamp_min(1e-30)
            da = ((m2 * F0 - m1 * F1) / det).clamp(-2.0, 2.0)
            db = ((m0 * F1 - m1 * F0) / det).clamp(-1.0, 1.0)
            al = al - da
            be = be - db
        d0 = d0 * torch.exp((al[:, None, None] + be[:, None, None] * u).clamp(max=60.0))
        e = d0 * wq
        ga = (Ltot[:, 2] - (e * u * u).sum((1, 2))) / (e * tt).sum((1, 2))
        tt = tt * ga[:, None, None]

    e = d0 * wq
    mom = torch.stack([e, e * u, e * (u * u + tt)], dim=-1).sum(2)    # (N, K, 3)
    out = torch.zeros(N, C + 1, 3, dtype=dt)
    out = out.scatter_add(1, ri[..., None].expand(-1, -1, 3), mom)

    p = 1.0 - omega
    sc = (s ** (2 * p))[:, None]
    X0_, s_ = X0[:, None], s[:, None]
    m0, m1, m2 = out[..., 0], out[..., 1], out[..., 2]
    return torch.stack([sc * m0,
                        sc * (X0_ * m0 + s_ * m1),
                        sc * (X0_ * X0_ * m0 + 2 * X0_ * s_ * m1 + s_ * s_ * m2)], dim=-1)


# ------------------------------------------------------------------ data

RES = G.RES
C_MAX = 2 * (NPAN + 1) + 16          # both pairs' panel edges + the cell's inner edges


def m_context(u, T, X0, s):
    """The cell Maxwellian (u, T) seen from a pair frame (X0, s)."""
    return np.array([(u - X0) / s / 3.0, np.log(T / (s * s))])


def _nodes_job(z, omega):
    """Exact node values (as exact_nodes), pair-frame panel edges, exact pair-frame total loss."""
    gb, gc = groups_from_coords(z)
    pe = G.panel_edges(G.knots(gb, gc))
    nodes = G.exact_nodes(z[None], np.array([omega]))[0]
    Lb, Lc = pair_loss(gb, gc, omega)
    return nodes, pe, Lb + Lc


def make_data(tag='d1', rel_thr=1e-14, n_jobs=96, cells=None):
    """Delta training data from the slab_train_v1 cells (2000 shock-snapshot
    cells, src 0, and 2000 constructed mixture cells, src 1). Every pair of a
    cell whose f weight OR M weight exceeds rel_thr of the cell total, with:
    the f pair, the M pair (cell Maxwellian on the same edges, outer slabs open
    to +-40 sigma), both weights, both exact node sets, and both exact gains
    integrated into a common set of physical bins."""
    from joblib import Parallel, delayed
    D = G._v1_arrays()
    g0 = D['cell_g0']
    ncell = g0.size - 1 if cells is None else cells
    rec = []
    for ci in range(ncell):
        gs = [SlabGroup(D['grp_a'][g], D['grp_b'][g], D['grp_m'][g], D['grp_T'][g]) for g in range(g0[ci], g0[ci + 1])]
        n = D['grp_n'][g0[ci]:g0[ci + 1]]
        eg, ne = eq_slabs(gs, n)
        _, u, T = cell_state(gs, n)
        S = len(gs)
        pb, pc = np.triu_indices(S)
        half = np.where(pb == pc, 0.5, 1.0)
        wf = n[pb] * n[pc] * half
        wm = ne[pb] * ne[pc] * half
        keep = np.maximum(wf / wf.sum(), wm / wm.sum()) > rel_thr
        inner = np.array([g.b for g in gs[:-1]])
        for k in np.flatnonzero(keep):
            zf, X0f, sf, _ = coords_from_groups(gs[pb[k]], gs[pc[k]])
            zm, X0m, sm, _ = coords_from_groups(eg[pb[k]], eg[pc[k]])
            rec.append(dict(cell=ci, src=int(D['cell_src'][ci]), om=float(D['cell_omega'][ci]), u=u, T=T,
                            zf=zf, X0f=X0f, sf=sf, zm=zm, X0m=X0m, sm=sm, wf=wf[k], wm=wm[k], inner=inner))
    print(f'{len(rec)} pairs from {ncell} cells', flush=True)
    t0 = time.perf_counter()
    jobs = [(r['zf'], r['om']) for r in rec] + [(r['zm'], r['om']) for r in rec]
    res = Parallel(n_jobs=n_jobs, batch_size=32)(delayed(_nodes_job)(z, om) for z, om in jobs)
    print(f'labels in {time.perf_counter() - t0:.0f} s', flush=True)
    P = len(rec)
    out = {k: np.array([r[k] for r in rec]) for k in ('cell', 'src', 'om', 'u', 'T', 'zf', 'X0f', 'sf', 'zm', 'X0m', 'sm', 'wf', 'wm')}
    out['Nf'] = np.array([res[i][0] for i in range(P)]); out['Nm'] = np.array([res[P + i][0] for i in range(P)])
    out['PEf'] = np.array([res[i][1] for i in range(P)]); out['PEm'] = np.array([res[P + i][1] for i in range(P)])
    out['Lf'] = np.array([res[i][2] for i in range(P)]); out['Lm'] = np.array([res[P + i][2] for i in range(P)])
    # common physical bins: both pairs' panel edges + the cell's inner edges, padded by repeating the last cut
    CU = np.empty((P, C_MAX))
    for i, r in enumerate(rec):
        c = np.sort(np.concatenate([out['PEf'][i] * r['sf'] + r['X0f'], out['PEm'][i] * r['sm'] + r['X0m'], r['inner']]))
        CU[i, :c.size] = c; CU[i, c.size:] = c[-1]
    out['CU'] = CU
    # network inputs: pair coordinates and geometry + M context in the pair's own frame
    out['Xf'] = np.concatenate([G.in_norm(out['zf'], out['om']),
                                np.array([m_context(r['u'], r['T'], r['X0f'], r['sf']) for r in rec])], 1)
    out['Xm'] = np.concatenate([G.in_norm(out['zm'], out['om']),
                                np.array([m_context(r['u'], r['T'], r['X0m'], r['sm']) for r in rec])], 1)
    out['oodf'] = ~G.in_domain(out['zf'], out['om'])
    out['oodm'] = ~G.in_domain(out['zm'], out['om'])
    # exact unit-pair bin gains of both terms (exact nodes through the same tilted pipeline)
    out['Gf'], out['Gm'] = exact_bins(out)
    out['SC'] = bin_scales(out, rec, D)
    np.savez_compressed(os.path.join(RES, f'slab_delta_data_{tag}.npz'), **out)
    print(f'saved; OOD f {out["oodf"].mean():.3%}, M {out["oodm"].mean():.3%}', flush=True)


def term_gains(nodes, pe, z_X0_s, cuts_phys, om, Ltot, chunk=20000):
    """Batched tilted pipeline in float64 (no grad): (P, C+1, 3)."""
    import torch
    X0, s = z_X0_s
    T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64)
    out = []
    for k in range(0, len(nodes), chunk):
        sl = slice(k, k + chunk)
        with torch.no_grad():
            o = torch_pair_gains(T(nodes[sl, :G.NN_]), T(nodes[sl, G.NN_:]), T(pe[sl]),
                                 T((cuts_phys[sl] - X0[sl, None]) / s[sl, None]), T(om[sl]), T(X0[sl]), T(s[sl]),
                                 Ltot=T(Ltot[sl]))
        out.append(o.numpy())
    return np.concatenate(out)


def exact_bins(d):
    Gf = term_gains(d['Nf'], d['PEf'], (d['X0f'], d['sf']), d['CU'], d['om'], d['Lf'])
    Gm = term_gains(d['Nm'], d['PEm'], (d['X0m'], d['sm']), d['CU'], d['om'], d['Lm'])
    return Gf, Gm


def bin_scales(d, rec, D):
    """(P, C+1, 3) error scale of each pair's bins: the cell's exact OWN loss
    (under f) of the group the bin lies in. Columns: mass, sqrt(mass*energy)
    for momentum, energy. Pair errors summed over a group are then relative to
    that group's own rate, so a 1e-14-weight pair counts for nothing and a
    light tail group counts in full."""
    from .slab_labels import batch_loss
    g0 = D['cell_g0']
    own = {}
    for ci in np.unique(d['cell']):
        sl = slice(g0[ci], g0[ci + 1])
        a, b, m, T, n = (D[k][sl] for k in ('grp_a', 'grp_b', 'grp_m', 'grp_T', 'grp_n'))
        S = a.size
        pb, pc = np.triu_indices(S)
        Lb, Lc = batch_loss(a, b, m, T, pb, pc, float(D['cell_omega'][ci]))
        w = n[pb] * n[pc] * np.where(pb == pc, 0.5, 1.0)
        L = np.zeros((S, 3))
        np.add.at(L, pb, w[:, None] * Lb); np.add.at(L, pc, w[:, None] * Lc)
        own[ci] = np.stack([L[:, 0], np.sqrt(np.abs(L[:, 0] * L[:, 2])), np.abs(L[:, 2])], 1)
    P, C = d['CU'].shape
    SC = np.empty((P, C + 1, 3))
    for i, r in enumerate(rec):
        cu = d['CU'][i]
        mid = np.concatenate([[cu[0] - 1.0], 0.5 * (cu[1:] + cu[:-1]), [cu[-1] + 1.0]])
        gi = np.searchsorted(r['inner'], mid)
        SC[i] = own[r['cell']][gi]
    return SC


# ------------------------------------------------------------------ training

def _baseline_scalar(L):
    """slab_gain_nn.baseline as a per-pair scalar (it is constant in x)."""
    M = L[:, 0]
    mu = L[:, 1] / M
    v = np.maximum((L[:, 2] / M - mu * mu) / 3.0, 0.05)
    return np.log(M) - 0.5 * np.log(2 * np.pi * v)


def _term_gains_np(net, groups, w, pb, pc, cuts, omega, u, T):
    """sum_pairs w * pair_gains(H(z; M)) into receivers `cuts` (numpy)."""
    R = np.zeros((cuts.size + 1, 3))
    keep = np.flatnonzero(w > 0)
    if keep.size == 0:
        return R
    Z, X0, S = [], [], []
    for k in keep:
        z, x0, s, _ = coords_from_groups(groups[pb[k]], groups[pc[k]])
        Z.append(z); X0.append(x0); S.append(s)
    Z, X0, S = np.array(Z), np.array(X0), np.array(S)
    OM = np.full(len(Z), omega)
    X = np.concatenate([G.in_norm(Z, OM, True, None), np.array([m_context(u, T, x0, s) for x0, s in zip(X0, S)])], 1)
    Y = net(X)
    for j, k in enumerate(keep):
        gb, gc = groups_from_coords(Z[j])
        Lb, Lc = pair_loss(gb, gc, omega)
        L = Lb + Lc
        ld0 = Y[j, :G.NN_] + _baseline_scalar(L[None])[0]
        R += w[k] * G.pair_gains(ld0, Y[j, G.NN_:], Z[j], omega, X0[j], S[j], cuts, tilt=True, Ltot=L)
    return R


def delta_rates(groups, n, omega, net):
    """Per-slab net rates (S, 3) and exact losses (S, 3) of the Delta model:
    gain = L(M) + sum_pairs [n_b n_c gain(H(z_f; M)) - m_b m_c gain(H(z_M; M))].
    Exactly zero at f = M (the two sums are then the same terms)."""
    from .slab_labels import batch_loss
    S = len(groups)
    cuts = np.array([g.b for g in groups[:-1]])
    pb, pc = np.triu_indices(S)
    half = np.where(pb == pc, 0.5, 1.0)
    eg, ne = eq_slabs(groups, n)
    _, u, T = cell_state(groups, n)

    def loss_of(gs, nn_):
        a = np.array([g.a for g in gs]); b = np.array([g.b for g in gs])
        m = np.array([g.m for g in gs]); TT = np.array([g.T for g in gs])
        Lb, Lc = batch_loss(a, b, m, TT, pb, pc, omega)
        w = nn_[pb] * nn_[pc] * half
        L = np.zeros((S, 3))
        np.add.at(L, pb, w[:, None] * Lb); np.add.at(L, pc, w[:, None] * Lc)
        return L

    Lf, LM = loss_of(groups, n), loss_of(eg, ne)
    wf = n[pb] * n[pc] * half
    wm = ne[pb] * ne[pc] * half
    tot_f, tot_m = wf.sum(), wm.sum()
    wf = np.where(wf > 1e-14 * tot_f, wf, 0.0)
    wm = np.where(wm > 1e-14 * tot_m, wm, 0.0)
    gain = LM + _term_gains_np(net, groups, wf, pb, pc, cuts, omega, u, T) \
              - _term_gains_np(net, eg, wm, pb, pc, cuts, omega, u, T)
    return gain - Lf, Lf


def train(data='d1', out='new', width=256, depth=4, epochs=1000, lr=1e-3, batch=512, threads=32, seed=0,
          val_frac=0.05):
    """Node regression on the exact f AND M labels (log units, OneCycle). Defaults: the shipped
    network's recipe. A second stage on the rate error itself never improved it (EXPERIMENTS.md).
    Val split by cell; output standardization (y_mu, y_sd) taken from the shipped network."""
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    f = np.load(os.path.join(RES, f'slab_delta_data_{data}.npz'))
    d = {k: f[k] for k in f.files}
    cells = np.unique(d['cell'])
    vcell = rng.choice(cells, int(val_frac * cells.size), replace=False)
    isv = np.isin(d['cell'], vcell)
    vi, ti = np.flatnonzero(isv), np.flatnonzero(~isv)
    bn = G.GainNet(os.path.join(RES, 'gain_nn_delta_w256_e1000_c2.npz'))
    f32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32)
    T = {k: f32(d[k]) for k in ('Xf', 'Xm', 'PEf', 'PEm', 'om', 'X0f', 'sf', 'X0m', 'sm', 'Lf', 'Lm', 'wf', 'wm')}
    T['cuf'] = f32((d['CU'] - d['X0f'][:, None]) / d['sf'][:, None])
    T['cum'] = f32((d['CU'] - d['X0m'][:, None]) / d['sm'][:, None])
    T['Dt'] = f32(d['wf'][:, None, None] * d['Gf'] - d['wm'][:, None, None] * d['Gm'])
    SC2 = np.load(os.path.join(RES, f'slab_delta_scale_{data}.npz'))['SC2']
    T['SC'] = f32(SC2)
    # M-pair importance c = max over bins of (M term's gain) / (bin's rate scale): a node error of
    # relative size r in this pair puts ~ r*c into the cell's error. M rows are drawn with
    # probability ~ 1 + c^2 (same expected gradient as weighting, lower variance).
    cM = (d['wm'][:, None] * np.abs(d['Gm'][:, :, 0]) / SC2[:, :, 0]).max(1)
    pM = 1.0 + cM[ti] ** 2
    pM /= pM.sum()
    y_mu, y_sd = f32(bn.y_mu), f32(bn.y_sd)
    # targets: standardized node values; nodes below e^-40 of the maximum barely count
    for w in 'fm':
        N, b = d['N' + w], _baseline_scalar(d['L' + w])
        y = N.copy(); y[:, :G.NN_] -= b[:, None]
        rel = N[:, :G.NN_] - N[:, :G.NN_].max(1, keepdims=True)
        T['b' + w], T['Y' + w] = f32(b), f32((y - bn.y_mu) / bn.y_sd)
        T['W' + w] = f32(np.concatenate([np.where(rel > -40.0, 1.0, 0.05), np.where(rel > -40.0, 1.0, 0.0)], 1))

    layers, d_in = [], T['Xf'].shape[1]
    for _ in range(depth):
        layers += [torch.nn.Linear(d_in, width), torch.nn.SiLU()]
        d_in = width
    layers.append(torch.nn.Linear(d_in, 2 * G.NN_))
    net = torch.nn.Sequential(*layers)

    def node_loss(idx, idx_m):
        return sum((T['W' + w][ii] * ((net(T['X' + w][ii]) - T['Y' + w][ii]) * y_sd) ** 2).mean()
                   for w, ii in (('f', idx), ('m', idx_m)))

    def term(ii, w):
        y = net(T['X' + w][ii]) * y_sd + y_mu
        return torch_pair_gains(y[:, :G.NN_] + T['b' + w][ii, None], y[:, G.NN_:], T['PE' + w][ii], T['cu' + w][ii],
                                T['om'][ii], T['X0' + w][ii], T['s' + w][ii], Ltot=T['L' + w][ii])

    def rate_error(ids):
        """Worst-bin error of each pair's w_f G_f - w_M G_M over the bin's rate scale."""
        out = []
        for k in range(0, ids.size, 8192):
            ii = torch.as_tensor(ids[k:k + 8192])
            D = T['wf'][ii, None, None] * term(ii, 'f') - T['wm'][ii, None, None] * term(ii, 'm')
            out.append(((D - T['Dt'][ii]) / T['SC'][ii]).abs().amax((1, 2)).numpy())
        return np.concatenate(out)

    q = lambda x: ' '.join(f'{np.quantile(x, p):.1e}' for p in (.5, .9, .99)) + f' max {x.max():.1e}'
    tsub = torch.as_tensor(rng.choice(ti, min(ti.size, vi.size), replace=False))
    vt = torch.as_tensor(vi)
    t0 = time.perf_counter()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(ti.size / batch)))
    for ep in range(1, epochs + 1):
        p = rng.permutation(ti)
        for k in range(0, p.size, batch):
            idx = torch.as_tensor(p[k:k + batch])
            idx_m = torch.as_tensor(rng.choice(ti, idx.numel(), p=pM))
            opt.zero_grad(); node_loss(idx, idx_m).backward(); opt.step(); sched.step()
        if ep % 10 == 0 or ep == epochs:
            with torch.no_grad():
                print(f'{ep:4d} node loss train {node_loss(tsub, tsub).item():.2e} val {node_loss(vt, vt).item():.2e} | '
                      f'val rate error {q(rate_error(vi))}  {time.perf_counter() - t0:.0f} s', flush=True)
    lin = [l for l in net if isinstance(l, torch.nn.Linear)]
    res = {'n_layers': np.array(len(lin)), 'y_mu': bn.y_mu, 'y_sd': bn.y_sd, 'val_cells': vcell}
    for i, l in enumerate(lin):
        res[f'W{i}'] = l.weight.detach().numpy().astype(float); res[f'b{i}'] = l.bias.detach().numpy().astype(float)
    np.savez(os.path.join(RES, f'gain_nn_{out}.npz'), **res)
    print(f'saved gain_nn_{out}.npz', flush=True)


def rate_scales(data='d1'):
    """(P, C+1, 3) error scale = max(own loss, exact gain) of the bin's group,
    per column (momentum: sqrt(mass * energy)). The exact cell gain per group
    is the sum over the cell's pairs of wf * Gf (every pair is in the data).
    Gain-dominated groups (gaps between beams fill at up to ~4000x their own
    loss) get their real rate size; ordinary groups (gain ~ loss) are unchanged.
    Saved to slab_delta_scale_<data>.npz (float32)."""
    d = np.load(os.path.join(RES, f'slab_delta_data_{data}.npz'))
    cell, CU, wf, Gf, SC = d['cell'], d['CU'], d['wf'], d['Gf'], d['SC']
    D = G._v1_arrays(); g0 = D['cell_g0']
    SC2 = np.empty(SC.shape, np.float32)
    for c in np.unique(cell):
        js = np.flatnonzero(cell == c)
        inner = D['grp_b'][g0[c]:g0[c + 1] - 1]
        S = inner.size + 1
        gain, own = np.zeros((S, 3)), np.zeros((S, 3))
        gis = []
        for i in js:
            cu = CU[i]
            mid = np.concatenate([[cu[0] - 1.0], 0.5 * (cu[1:] + cu[:-1]), [cu[-1] + 1.0]])
            gi = np.searchsorted(inner, mid)
            gis.append(gi)
            np.add.at(gain, gi, wf[i] * Gf[i])
            own[gi] = SC[i]
        m0 = np.maximum(own[:, 0], np.abs(gain[:, 0]))
        m2 = np.maximum(own[:, 2], np.abs(gain[:, 2]))
        sc = np.stack([m0, np.sqrt(m0 * m2), m2], 1)
        for i, gi in zip(js, gis):
            SC2[i] = sc[gi]
    np.savez(os.path.join(RES, f'slab_delta_scale_{data}.npz'), SC2=SC2)
    r = (SC2[..., 0] / SC[..., 0]).ravel()
    print(f'rate/own scale ratio per bin: median {np.median(r):.2f} p99 {np.quantile(r, .99):.1f} max {r.max():.0f}')


if __name__ == '__main__':
    if len(sys.argv) == 2 and sys.argv[1] == 'data':
        make_data()
        rate_scales()
    elif len(sys.argv) == 3 and sys.argv[1] == 'train':
        train(out=sys.argv[2])            # takes hours
    else:
        sys.exit('usage: slab_delta data | train NAME')
