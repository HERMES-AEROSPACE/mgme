"""Equilibrium-referenced (deviational) slab gain surrogate: building blocks.

Option 1 of the equilibrium design: the cell gain is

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
import numpy as np

from .slab_gain_nn import GLW, GLX, NPAN, Q, VINV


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

import os
import time

from . import slab_gain_nn as G
from .slab_labels import SlabGroup, pair_loss
from .slab_pair_tt import coords_from_groups, groups_from_coords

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
    from .slab_eq_sub import cell_state, eq_slabs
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
    # network inputs: s192 features + M context in the pair's own frame
    box = None                      # s192: legacy input box
    out['Xf'] = np.concatenate([G.in_norm(out['zf'], out['om'], True, box),
                                np.array([m_context(r['u'], r['T'], r['X0f'], r['sf']) for r in rec])], 1)
    out['Xm'] = np.concatenate([G.in_norm(out['zm'], out['om'], True, box),
                                np.array([m_context(r['u'], r['T'], r['X0m'], r['sm']) for r in rec])], 1)
    out['oodf'] = ~G.in_domain(out['zf'], out['om'], box=box)
    out['oodm'] = ~G.in_domain(out['zm'], out['om'], box=box)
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


def train(data='d1', out='delta1', base='s192', epochs=60, lr=5e-4, batch=512, threads=32, seed=0,
          val_frac=0.05, eval_every=5):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    f = np.load(os.path.join(RES, f'slab_delta_data_{data}.npz'))
    d = {k: f[k] for k in f.files}
    P = len(d['wf'])
    cells = np.unique(d['cell'])
    vcell = rng.choice(cells, int(val_frac * cells.size), replace=False)
    isv = np.isin(d['cell'], vcell)
    vi, ti = np.flatnonzero(isv), np.flatnonzero(~isv)
    bn = G.GainNet(os.path.join(RES, f'gain_nn_{base}.npz'))
    f32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32)
    T = {k: f32(d[k]) for k in ('Xf', 'Xm', 'PEf', 'PEm', 'om', 'X0f', 'sf', 'X0m', 'sm', 'Lf', 'Lm', 'wf', 'wm', 'SC')}
    T['cuf'] = f32((d['CU'] - d['X0f'][:, None]) / d['sf'][:, None])
    T['cum'] = f32((d['CU'] - d['X0m'][:, None]) / d['sm'][:, None])
    T['bf'] = f32(_baseline_scalar(d['Lf'])); T['bm'] = f32(_baseline_scalar(d['Lm']))
    T['Dt'] = f32(d['wf'][:, None, None] * d['Gf'] - d['wm'][:, None, None] * d['Gm'])
    T['Gf'] = f32(d['Gf'])
    y_mu, y_sd = f32(bn.y_mu), f32(bn.y_sd)

    # network: s192 with two zero-initialised input columns for the M context
    lin = []
    for i, (W, b) in enumerate(zip(bn.Ws, bn.bs)):
        if i == 0:
            W = np.concatenate([W, np.zeros((W.shape[0], 2))], 1)
        l = torch.nn.Linear(W.shape[1], W.shape[0])
        with torch.no_grad():
            l.weight.copy_(f32(W)); l.bias.copy_(f32(b))
        lin.append(l)
    layers = []
    for l in lin[:-1]:
        layers += [l, torch.nn.SiLU()]
    layers.append(lin[-1])
    net = torch.nn.Sequential(*layers)

    def nodes(X, bsc):
        y = net(X) * y_sd + y_mu
        return torch.cat([y[:, :G.NN_] + bsc[:, None], y[:, G.NN_:]], 1)

    def term(idx, which):
        X, pe, cu, X0, s, L, bsc = (T[k + which] if k + which in T else T[k] for k in ('X', 'PE', 'cu', 'X0', 's', 'L', 'b'))
        N = nodes(X[idx], bsc[idx])
        return torch_pair_gains(N[:, :G.NN_], N[:, G.NN_:], pe[idx], cu[idx], T['om'][idx], X0[idx], s[idx], Ltot=L[idx])

    def errs(idx):
        Gf, Gm = term(idx, 'f'), term(idx, 'm')
        Dp = T['wf'][idx, None, None] * Gf - T['wm'][idx, None, None] * Gm
        e_delta = (Dp - T['Dt'][idx]) / T['SC'][idx]
        e_plain = T['wf'][idx, None, None] * (Gf - T['Gf'][idx]) / T['SC'][idx]
        return e_delta, e_plain

    def report(ep, t0):
        net.eval()
        ed, ep_ = [], []
        with torch.no_grad():
            for k in range(0, vi.size, 8192):
                a, b = errs(torch.as_tensor(vi[k:k + 8192]))
                ed.append(a.abs().amax(2).numpy()); ep_.append(b.abs().amax(2).numpy())
        ed, ep_ = np.concatenate(ed), np.concatenate(ep_)
        # per pair: worst bin; then quantiles over pairs
        wd, wp = ed.max(1), ep_.max(1)
        q = lambda x: ' '.join(f'{np.quantile(x, p):.1e}' for p in (.5, .9, .99)) + f' max {x.max():.1e}'
        print(f'ep {ep:3d} val worst-bin err / group own loss (median p90 p99): delta {q(wd)} | '
              f'plain-f {q(wp)}  {time.perf_counter() - t0:.0f} s', flush=True)
        net.train()

    opt = torch.optim.Adam(net.parameters(), lr=lr)
    steps = epochs * int(np.ceil(ti.size / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    t0 = time.perf_counter()
    report(0, t0)
    for ep in range(1, epochs + 1):
        p = rng.permutation(ti)
        for k in range(0, p.size, batch):
            idx = torch.as_tensor(p[k:k + batch])
            e, _ = errs(idx)
            loss = (e ** 2).sum((1, 2)).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step()
        if ep % eval_every == 0 or ep == epochs:
            report(ep, t0)
    res = {'n_layers': np.array(len(lin)), 'y_mu': bn.y_mu, 'y_sd': bn.y_sd, 'features': np.array(True),
           'm_context': np.array(True), 'val_cells': vcell}
    for i, l in enumerate(lin):
        res[f'W{i}'] = l.weight.detach().numpy().astype(float); res[f'b{i}'] = l.bias.detach().numpy().astype(float)
    np.savez(os.path.join(RES, f'gain_nn_{out}.npz'), **res)


# ------------------------------------------------------------------ runtime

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
    from .slab_eq_sub import cell_state, eq_slabs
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


def train2(data='d1', out='delta_w512', width=512, depth=4, pre_epochs=30, pre_lr=1e-3, lr=2e-5, batch=512,
           threads=32, seed=0, val_frac=0.05, eval_every=2, plateau=3, max_halvings=4, max_epochs=400,
           huber=0.1, pre_from=None, n_worst=10, scale='rate', m_sampling=None):
    """From scratch: stage 1 = node regression on the exact f AND M labels
    (log units, OneCycle, pre_epochs); stage 2 = the Delta loss at constant lr,
    halved when the val Delta loss has not improved for `plateau` evals, stop
    after `max_halvings` halvings. Keeps the best (val Delta loss) weights.
    Uses s192's output standardization (y_mu, y_sd) and val split by cell."""
    import copy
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
    bn = G.GainNet(os.path.join(RES, 'gain_nn_s192.npz'))
    f32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32)
    T = {k: f32(d[k]) for k in ('Xf', 'Xm', 'PEf', 'PEm', 'om', 'X0f', 'sf', 'X0m', 'sm', 'Lf', 'Lm', 'wf', 'wm', 'SC')}
    T['cuf'] = f32((d['CU'] - d['X0f'][:, None]) / d['sf'][:, None])
    T['cum'] = f32((d['CU'] - d['X0m'][:, None]) / d['sm'][:, None])
    bf, bm = _baseline_scalar(d['Lf']), _baseline_scalar(d['Lm'])
    T['bf'] = f32(bf); T['bm'] = f32(bm)
    T['Dt'] = f32(d['wf'][:, None, None] * d['Gf'] - d['wm'][:, None, None] * d['Gm'])
    T['Gf'] = f32(d['Gf'])
    T['SCown'] = T['SC']
    SC2 = np.load(os.path.join(RES, f'slab_delta_scale_{data}.npz'))['SC2']
    if scale == 'rate':         # train/select on max(own loss, gain); own-loss numbers still reported
        T['SC'] = f32(SC2)
    # M-pair importance c = max over bins of (M term's gain) / (bin's rate scale): a node error of
    # relative size r in this pair puts ~ r*c into the cell's Delta error. m_sampling='c2' draws the
    # stage-1 M rows with probability ~ 1 + c^2 (same expected gradient as weighting, lower variance).
    cM = (d['wm'][:, None] * np.abs(d['Gm'][:, :, 0]) / SC2[:, :, 0]).max(1)
    pM = None
    if m_sampling == 'c2':
        pM = (1.0 + cM[ti] ** 2); pM = pM / pM.sum()
        print(f'M-row sampling ~ 1 + c^2: max/median prob ratio {pM.max() / np.median(pM):.0f}, '
              f'share of draws with c>1: {pM[cM[ti] > 1].sum():.1%}', flush=True)
    y_mu, y_sd = f32(bn.y_mu), f32(bn.y_sd)
    # stage-1 targets: standardized node values of both terms, weights as slab_gain_nn.targets
    def node_targets(N, b):
        y = N.copy(); y[:, :G.NN_] -= b[:, None]
        rel = N[:, :G.NN_] - N[:, :G.NN_].max(1, keepdims=True)
        w0 = np.where(rel > -40.0, 1.0, 0.05)
        return (y - bn.y_mu) / bn.y_sd, np.concatenate([w0, np.where(rel > -40.0, 1.0, 0.0)], 1)
    Yf, Wf = node_targets(d['Nf'], bf); Ym, Wm = node_targets(d['Nm'], bm)
    T['Yf'], T['Wf_'], T['Ym'], T['Wm_'] = f32(Yf), f32(Wf), f32(Ym), f32(Wm)

    layers, d_in = [], T['Xf'].shape[1]
    for _ in range(depth):
        layers += [torch.nn.Linear(d_in, width), torch.nn.SiLU()]
        d_in = width
    layers.append(torch.nn.Linear(d_in, 2 * G.NN_))
    net = torch.nn.Sequential(*layers)

    def nodes(X, bsc):
        y = net(X) * y_sd + y_mu
        return torch.cat([y[:, :G.NN_] + bsc[:, None], y[:, G.NN_:]], 1)

    def term(idx, w):
        N = nodes(T['X' + w][idx], T['b' + w][idx])
        return torch_pair_gains(N[:, :G.NN_], N[:, G.NN_:], T['PE' + w][idx], T['cu' + w][idx], T['om'][idx],
                                T['X0' + w][idx], T['s' + w][idx], Ltot=T['L' + w][idx])

    def errs(idx):
        Gf, Gm = term(idx, 'f'), term(idx, 'm')
        Dp = T['wf'][idx, None, None] * Gf - T['wm'][idx, None, None] * Gm
        return (Dp - T['Dt'][idx]) / T['SC'][idx], T['wf'][idx, None, None] * (Gf - T['Gf'][idx]) / T['SC'][idx]

    def node_loss(idx, idx_m=None):
        l = 0.0
        for w, ii in (('f', idx), ('m', idx if idx_m is None else idx_m)):
            r = (net(T['X' + w][ii]) - T['Y' + w][ii]) * y_sd
            l = l + (T['W' + w + '_'][ii] * r ** 2).mean()
        return l

    def evaluate(ids):
        net.eval()
        ed, ep_, ls, eo = [], [], [], []
        with torch.no_grad():
            for k in range(0, ids.size, 8192):
                ii = torch.as_tensor(ids[k:k + 8192])
                a, b = errs(ii)
                ls.append(_hub(a, huber).numpy())
                ed.append(a.abs().amax((1, 2)).numpy()); ep_.append(b.abs().amax((1, 2)).numpy())
                eo.append((a * T['SC'][ii] / T['SCown'][ii]).abs().amax((1, 2)).numpy())
        evaluate.own = np.concatenate(eo)
        net.train()
        ls, ed, ep_ = np.concatenate(ls), np.concatenate(ed), np.concatenate(ep_)
        bad = ~np.isfinite(ls)
        if bad.any():           # non-finite pairs count as error 1e3 (visible, not silently dropped)
            print(f'   {bad.sum()} non-finite pairs in eval', flush=True)
            ls[bad] = 1e6; ed[bad] = 1e3; ep_[~np.isfinite(ep_)] = 1e3
        evaluate.last = ls
        return ls.mean(), ed, ep_

    q = lambda x: ' '.join(f'{np.quantile(x, p):.1e}' for p in (.5, .9, .99)) + f' max {x.max():.1e}'
    tsub = rng.choice(ti, min(ti.size, vi.size), replace=False)       # train subset for train-vs-val
    t0 = time.perf_counter()

    # ---- stage 1: node regression (or load a saved pretrained state)
    if pre_from:
        net.load_state_dict(torch.load(os.path.join(RES, f'gain_nn_{pre_from}_pre.pt')))
        pre_epochs = 0
        print(f'loaded pretrained gain_nn_{pre_from}_pre.pt', flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=pre_lr)
    spe = int(np.ceil(ti.size / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=pre_lr, total_steps=max(pre_epochs, 1) * spe)
    for ep in range(1, pre_epochs + 1):
        p = rng.permutation(ti)
        for k in range(0, p.size, batch):
            idx = torch.as_tensor(p[k:k + batch])
            idx_m = None if pM is None else torch.as_tensor(rng.choice(ti, idx.numel(), p=pM))
            opt.zero_grad(); node_loss(idx, idx_m).backward(); opt.step(); sched.step()
        if ep % 10 == 0 or ep == pre_epochs:
            with torch.no_grad():
                net.eval(); vl = node_loss(torch.as_tensor(vi)).item(); tl = node_loss(torch.as_tensor(tsub)).item(); net.train()
            lv, ed, ep_ = evaluate(vi)
            print(f'pre {ep:3d} node loss train {tl:.2e} val {vl:.2e} | val delta worst-bin {q(ed)} | '
                  f'plain-f {q(ep_)}  {time.perf_counter() - t0:.0f} s', flush=True)

    if pre_epochs:
        torch.save(net.state_dict(), os.path.join(RES, f'gain_nn_{out}_pre.pt'))

    # ---- stage 2: Delta loss (Huber per bin), constant lr, halve on plateau
    cell_w = {c: (d['wf'][d['cell'] == c].sum(), d['wm'][d['cell'] == c].sum()) for c in cells}
    prev_worst = set()

    def worst_train(k):
        nonlocal prev_worst
        evaluate(ti)
        ls = evaluate.last
        o = np.argsort(-ls)[:k]
        ids = ti[o]
        same = len(prev_worst & set(ids.tolist()))
        prev_worst = set(ids.tolist())
        print(f'   worst train pairs ({same}/{k} same as last check): pair cell src loss | wf wm (rel cell) | min SC',
              flush=True)
        for j, i in zip(o, ids):
            c = d['cell'][i]
            print(f'     {i:6d} {c:5d} {d["src"][i]} {ls[j]:.2e} | {d["wf"][i] / cell_w[c][0]:.1e} '
                  f'{d["wm"][i] / cell_w[c][1]:.1e} | {d["SC"][i, :, 0].min():.1e}', flush=True)
        return ls.mean()

    opt = torch.optim.Adam(net.parameters(), lr=lr)
    lv0, ed0, ep0 = evaluate(vi)
    best, best_state, since, halvings, cur = lv0, copy.deepcopy(net.state_dict()), 0, 0, lr
    print(f'start of Delta stage: val loss {lv0:.3e} | val delta worst-bin {q(ed0)} | plain-f {q(ep0)} | '
          f'own-scale delta {q(evaluate.own)}', flush=True)
    worst_train(n_worst)
    n_bad = 0
    for ep in range(1, max_epochs + 1):
        p = rng.permutation(ti)
        warm = min(1.0, ep / 2.0)
        for g in opt.param_groups:
            g['lr'] = cur * warm
        for k in range(0, p.size, batch):
            idx = torch.as_tensor(p[k:k + batch])
            e, _ = errs(idx)
            pl = _hub(e, huber)
            ok = torch.isfinite(pl)
            n_bad += int((~ok).sum())
            loss = torch.where(ok, pl, torch.zeros_like(pl)).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if ep % eval_every:
            continue
        lv, ed, ep_ = evaluate(vi)
        lt = worst_train(n_worst)
        mark = ''
        if lv < best:
            best, best_state, since, mark = lv, copy.deepcopy(net.state_dict()), 0, ' *'
        else:
            since += 1
        if n_bad:
            print(f'   {n_bad} non-finite training pairs skipped since last eval', flush=True); n_bad = 0
        print(f'ep {ep:3d} lr {cur:.1e} delta loss train {lt:.3e} val {lv:.3e} | val delta worst-bin {q(ed)} | '
              f'plain-f {q(ep_)} | own-scale delta {q(evaluate.own)}  {time.perf_counter() - t0:.0f} s{mark}', flush=True)
        if since >= plateau:
            halvings += 1; since = 0
            if halvings > max_halvings:
                break
            cur *= 0.5
            net.load_state_dict(best_state)
            print(f'   plateau: lr -> {cur:.1e} (from best)', flush=True)
    net.load_state_dict(best_state)
    lin = [l for l in net if isinstance(l, torch.nn.Linear)]
    res = {'n_layers': np.array(len(lin)), 'y_mu': bn.y_mu, 'y_sd': bn.y_sd, 'features': np.array(True),
           'm_context': np.array(True), 'val_cells': vcell}
    for i, l in enumerate(lin):
        res[f'W{i}'] = l.weight.detach().numpy().astype(float); res[f'b{i}'] = l.bias.detach().numpy().astype(float)
    np.savez(os.path.join(RES, f'gain_nn_{out}.npz'), **res)
    print(f'saved gain_nn_{out}.npz (best val delta loss {best:.3e})', flush=True)


def _hub(e, delta):
    """Per-pair Huber sum over bins and columns (squared below delta, linear above)."""
    import torch
    if delta is None:
        return (e ** 2).sum((1, 2))
    a = e.abs()
    return torch.where(a < delta, e ** 2, 2 * delta * a - delta ** 2).sum((1, 2))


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
