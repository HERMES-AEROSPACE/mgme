"""G-group collision surrogates: monolithic vs pair-decomposed, any IC, vx slabs.

Generalizes tt_bimodal.py (G = 2, split at 0) + pair_fit.py to G vx-slab groups
with arbitrary split positions, for ICs that should NEED more than two groups,
e.g. ``two_temp_beams`` (cold + hot beam, off-centre, so u, P_xx - P_yy and Q_x
are all nonzero and no mirror symmetry ties the groups together).

STAGES (each saves results/mg_<tag>_*.npz; tag defaults to <ic>_G<G>)
    represent   how well G slabs represent f0, G = 1..5: for each G the split
                positions minimizing KL(f0 || closure) on the sample grid,
                and the closure's error in u, P_xx - P_yy, Q_x, <|c|^4>.
                This is the evidence for (or against) needing G >= 3.
    trajectory  --n-traj independent MC relaxations of the G-group closure.
                Their MEAN is the rollout reference, their spread its noise
                (the 2-group study scored against one noisy run).
    sample      draw points in a TUBE around the MC trajectories (default) or
                the full box (--sampling box; mostly unrealizable for G >= 3);
                at each training point fit all groups ONCE, then evaluate
                collide() (monolithic, n_coll) and every pair oracle
                (n_coll / #pairs each: equal cost); plus validation sets
                (random box points and mean-trajectory points, R collide()
                calls each).
    score       fit affine / quadratic LSQ and functional TT (affine warm
                start), monolithic and per pair; score against the validation
                means; roll out from the IC against the mean trajectory.

BOX: per input, [min, max] over every MC trajectory, widened by --margin, with
a floor of --delta * s for inputs that barely move. Unlike the bimodal case the
trajectory is not 1-D, so endpoints do not bound it.

PAIR CONSERVATION for G > 2: each pair surrogate predicts all G groups, then is
projected onto sum_a s_a y_a = 0 per moment (the minimum-norm correction in
scaled units), instead of making one group minus the sum of the others -- that
would load every other group's error onto one, possibly light, group.

USAGE
-----
    python3 -m src.collision_table.mg_surrogate represent --ic two_temp_beams
    OMP_NUM_THREADS=1 python3 -m src.collision_table.mg_surrogate trajectory --G 3
    OMP_NUM_THREADS=1 python3 -m src.collision_table.mg_surrogate sample --G 3
    python3 -m src.collision_table.mg_surrogate score --G 3 --tt
"""
import argparse
import json
import os
import time

import numpy as np
from numba import njit
from scipy.optimize import minimize

from ..amr import fit_maxent_weights
from ..config_0d import MASTER_GRID, VELOCITY_SPACE
from ..amr.group import calc_moment, mu_is_realizable
from ..physics import initial_conditions as IC
from ..physics.collide import collide, seed_collide
from ..physics.maxent import residual_scale
from ..scripts.validate_0d import DOMAIN, KEY_TYPE, build_tree
from .pair_oracle import collide_pair, fit_one
from .tt_bimodal import PolySurrogate, TTSurrogate
from .tt_equilibrium import ALPHA, NAMES, OMEGA, rms

RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')
LO, HI = DOMAIN[:, 0], DOMAIN[:, 1]


def set_domain(half):
    """Widen the velocity box to [-half, half]^3 for this process only.

    DOMAIN is shared by reference with validate_0d (tree root) and LO/HI here
    (collide's clamp and the split-position search), so it is updated IN PLACE.
    MASTER_GRID / VELOCITY_SPACE are updated too; config_0d.py on disk is
    untouched. Call before any stage builds a tree.
    """
    DOMAIN[:] = np.array([[-half, half]] * 3, dtype=float)
    MASTER_GRID['bounds'] = ((-half, half),) * 3
    for ax in 'xyz':
        VELOCITY_SPACE[f'c{ax}_range'] = (-half, half)


def path(args, what):
    """results/mg_<tag>_<what>; represent.json covers every G, so it drops the G."""
    tag = args.tag or (args.ic if what == 'represent.json' else f'{args.ic}_G{args.G}')
    return os.path.join(RESULTS_DIR, f'mg_{tag}_{what}')


def f0_of(args):
    return IC.get_initial_condition(args.ic, **json.loads(args.ic_params))


# --------------------------------------------------------------- partition

def build_partition(f0, splits, spacing, n_fine=121):
    """vx slabs at `splits`, each leaf's mu integrated from f0, refit cold.

    Leaves sorted by vx. Returns None if any slab is empty or unfittable.
    (split_at fills children from the parent's fit, which for a one-group
    parent is a Maxwellian -- so moments must come from f0, see tt_bimodal.)
    """
    root = build_tree(f0, refine=False, spacing=spacing)
    for v in sorted(splits):
        leaf = next(l for l in root.get_leaves() if l.xbounds[0] < v < l.xbounds[1])
        leaf.split_at(v, 0)
    leaves = sorted(root.get_leaves(), key=lambda l: l.xbounds[0])
    for l in leaves:
        axes = [np.linspace(*b, n_fine) for b in (l.xbounds, l.ybounds, l.zbounds)]
        cx, cy, cz = np.meshgrid(*axes, indexing='ij')
        l.mu = calc_moment(f0(cx, cy, cz), cx, cy, cz, *axes)
        if l.mu[0] < 1e-6:
            return None
        r = fit_maxent_weights(l.mu, l.xbounds, l.ybounds, l.zbounds, np.zeros(5))
        if r is None:
            return None
        l.w, l.lam, l.x_s, l.y_s, l.z_s = r
    return leaves


def closure_error(leaves, f0):
    """KL(f0 || closure) and the closure's error in global moments.

    Both are evaluated on the leaves' own sample nodes (the grid the solver
    and collide() use), f0 weighted by the node cell volume.
    """
    F, W, V = [], [], []
    for l in leaves:
        cell = np.prod([(b[1] - b[0]) / len(np.unique(s)) for b, s in
                        ((l.xbounds, l.x_s), (l.ybounds, l.y_s), (l.zbounds, l.z_s))])
        F.append(f0(l.x_s, l.y_s, l.z_s) * cell)
        W.append(l.w)
        V.append(np.stack([l.x_s, l.y_s, l.z_s], 1))
    F, W, V = np.concatenate(F), np.concatenate(W), np.concatenate(V)

    def mom(w):
        n = w.sum()
        u = (w[:, None] * V).sum(0) / n
        c = V - u
        c2 = (c**2).sum(1)
        return {'u_x': u[0],
                'Pxx-Pyy': (w * (c[:, 0]**2 - c[:, 1]**2)).sum(),
                'Q_x': (w * c[:, 0] * c2).sum(),
                'm4': (w * c2**2).sum()}

    mf, mw = mom(F), mom(W)
    m = F > 1e-300
    kl = float(np.sum(F[m] * np.log(F[m] / np.maximum(W[m], 1e-300))) / F.sum())
    return kl, mf, mw


def optimal_splits(f0, G, spacing, init=None, min_gap=0.3):
    """Split positions minimizing KL(f0 || closure) for G slabs (Nelder-Mead).

    min_gap: smallest allowed distance between neighbouring splits. If the
    starting point violates it every evaluation is penalized and the search
    returns the start unchanged (this happened for mott_smith at G >= 4).
    """
    if G == 1:
        return []
    if init is None:
        # start at equal-mass quantiles of the vx marginal
        v = np.linspace(LO[0], HI[0], 2001)
        fx = f0(v, 0 * v, 0 * v)
        cdf = np.cumsum(fx) / fx.sum()
        init = np.interp(np.arange(1, G) / G, cdf, v)

    def obj(s):
        s = np.sort(s)
        if s[0] <= LO[0] + 0.3 or s[-1] >= HI[0] - 0.3 or np.any(np.diff(s) < min_gap):
            return 1e3
        leaves = build_partition(f0, s, spacing)
        return 1e3 if leaves is None else closure_error(leaves, f0)[0]

    res = minimize(obj, np.asarray(init, float), method='Nelder-Mead',
                   options={'xatol': 0.01, 'fatol': 1e-6, 'maxiter': 60 * G})
    return sorted(res.x.tolist())


def stage_represent(args):
    f0 = f0_of(args)
    print(f'{args.ic} {args.ic_params}: closure error on f0, KL-optimal vx slabs')
    head = None
    rows = {}
    for G in range(1, args.G_max + 1):
        t0 = time.perf_counter()
        s = optimal_splits(f0, G, args.spacing, min_gap=args.min_gap)
        leaves = build_partition(f0, s, args.spacing)
        kl, mf, mw = closure_error(leaves, f0)
        if head is None:
            print(f'  {"G":>2s} {"splits":24s} {"KL":>9s}  ' + '  '.join(
                f'{k:>16s}' for k in mf) + '   (closure / f0)')
            head = True
        print(f'  {G:2d} {", ".join(f"{v:.2f}" for v in s):24s} {kl:9.2e}  ' + '  '.join(
            f'{mw[k]: .4f}/{mf[k]: .4f}' for k in mf) + f'   [{time.perf_counter()-t0:.0f} s]', flush=True)
        rows[G] = {'splits': s, 'kl': kl, 'closure': mw, 'f0': mf}
    with open(path(args, 'represent.json'), 'w') as fh:
        json.dump(rows, fh, indent=1)
    print(f'wrote {path(args, "represent.json")}')


def partition_from_args(args):
    """--splits if given, else the KL-optimal splits for --G (cached in represent.json)."""
    f0 = f0_of(args)
    if args.splits is not None:
        s = sorted(args.splits)
    else:
        rp = path(args, 'represent.json')
        cached = json.load(open(rp)) if os.path.exists(rp) else {}
        s = cached[str(args.G)]['splits'] if str(args.G) in cached else optimal_splits(f0, args.G, args.spacing, min_gap=args.min_gap)
    leaves = build_partition(f0, s, args.spacing)
    assert leaves is not None and len(leaves) == args.G, (s, args.G)
    return leaves, s


# --------------------------------------------------------------- MC rates

def fit_all(leaves, mu, lam0):
    fits = [fit_one(mu[a], l.xbounds, l.ybounds, l.zbounds, lam0[a]) for a, l in enumerate(leaves)]
    return None if any(f is None for f in fits) else fits


def bounds_of(leaves):
    return np.array([[*l.xbounds, *l.ybounds, *l.zbounds] for l in leaves])


def mono_rate(fits, bounds, n_coll):
    w = np.concatenate([f[0] for f in fits])
    xs, ys, zs = (np.concatenate([f[i] for f in fits]) for i in (2, 3, 4))
    c = collide(xs, ys, zs, w, len(w), bounds, len(fits), n_coll,
                LO[0], HI[0], LO[1], HI[1], LO[2], HI[2], KEY_TYPE, 1.0, OMEGA, ALPHA)
    return np.array(c).T                                                    # (G, 5)


def realizable(mu, b, n_threshold=1e-6):
    """Necessary conditions for a fit on box b = [xlo, xhi, ylo, yhi, zlo, zhi]:
    positive mass and temperature, and the mean velocity inside the box."""
    if not mu_is_realizable(mu, n_threshold):
        return False
    u = mu[1:4] / mu[0]
    return bool(np.all(u > b[0::2]) and np.all(u < b[1::2]))


def pairs_of(G):
    return [(b, c) for b in range(G) for c in range(b, G)]


def pair_rate(fits, bounds, b, c, n_coll):
    fb, fc = fits[b], fits[c]
    return collide_pair(fb[2], fb[3], fb[4], fb[0], fc[2], fc[3], fc[4], fc[0], b, c,
                        bounds, len(fits), n_coll, LO[0], HI[0], LO[1], HI[1],
                        LO[2], HI[2], 1.0, OMEGA, ALPHA).T                   # (G, 5)


# --------------------------------------------------------------- trajectory

def stage_trajectory(args):
    leaves, splits = partition_from_args(args)
    G = len(leaves)
    bounds = bounds_of(leaves)
    mu0 = np.array([l.mu for l in leaves])
    lam_init = [l.lam.copy() for l in leaves]
    print(f'G={G}, splits {np.round(splits, 3).tolist()}\nmu0 (rows = groups, n px py pz e):\n'
          + np.array2string(mu0, precision=4, suppress_small=True))
    trajs, lams = [], None
    t0 = time.perf_counter()
    for k in range(args.n_traj):
        seed_collide(args.seed + k)
        mu, lam = mu0.copy(), [x.copy() for x in lam_init]
        hist, lh = [mu.copy()], [np.array(lam)]
        for step in range(args.n_t):
            fits = fit_all(leaves, mu, lam)
            if fits is None:
                raise RuntimeError(f'trajectory {k}: fit failed at step {step}')
            mu = mu + args.dt * mono_rate(fits, bounds, args.n_coll)
            lam = [f[1] for f in fits]
            hist.append(mu.copy())
            lh.append(np.array(lam))
        trajs.append(hist)
        if k == 0:
            lams = np.array(lh)
        print(f'  trajectory {k}: {time.perf_counter() - t0:.0f} s', flush=True)
    trajs = np.array(trajs)                                     # (K, n_t+1, G, 5)
    t = args.dt * np.arange(trajs.shape[1])
    mean = trajs.mean(0)
    spread = trajs.std(0, ddof=1) / np.sqrt(len(trajs)) if len(trajs) > 1 else 0 * mean
    tot = trajs.sum(2)
    print(f'conservation drift (max over runs): '
          f'{np.abs(tot - tot[:, :1]).max(axis=(0, 1))[[0, 1, 4]]}')
    print(f'per-group n at t=0 / t_end:  {np.round(mean[0, :, 0], 4)} / {np.round(mean[-1, :, 0], 4)}')
    print(f'per-group px at t=0 / t_end: {np.round(mean[0, :, 1], 4)} / {np.round(mean[-1, :, 1], 4)}')
    late = np.abs(mean[-1] - mean[-11]).max() / np.abs(mean[-1]).max()
    print(f'relative change over the last 10 steps: {late:.1e} (small = relaxed)')
    np.savez(path(args, 'traj.npz'), t=t, trajs=trajs, mean=mean, spread=spread,
             lam=lams, mu0=mu0, splits=np.array(splits), bounds=bounds, dt=args.dt)
    print(f'wrote {path(args, "traj.npz")}')


# --------------------------------------------------------------- box

class Box:
    def __init__(self, args):
        T = np.load(path(args, 'traj.npz'))
        self.T = T
        trajs = T['trajs']
        self.G = trajs.shape[2]
        self.D = 5 * self.G
        self.s = np.array([residual_scale(m) for m in T['mean'][-1]])          # (G, 5)
        lo, hi = trajs.min(axis=(0, 1)), trajs.max(axis=(0, 1))
        self.c = 0.5 * (lo + hi)
        self.h = np.maximum(0.5 * (hi - lo) * (1 + args.margin), args.delta * self.s)
        self.traj_mu = T['trajs'][0]
        self.traj_lam = T['lam']

    def mu(self, x):
        return self.c + self.h * np.asarray(x).reshape(self.G, 5)

    def x(self, mu):
        return ((mu - self.c) / self.h).ravel()

    def warm(self, mu):
        d = np.linalg.norm(((self.traj_mu - mu) / self.h).reshape(len(self.traj_mu), -1), axis=1)
        return list(self.traj_lam[np.argmin(d)])

    def describe(self):
        for a in range(self.G):
            print(f'  group {a}: h/s = ' + ' '.join(f'{NAMES[k]} {self.h[a, k] / self.s[a, k]:.3f}'
                                                     for k in range(5)))


# --------------------------------------------------------------- sample

def stage_sample(args):
    leaves, _ = partition_from_args(args)
    box = Box(args)
    G, D = box.G, box.D
    bounds = bounds_of(leaves)
    P = pairs_of(G)
    n_pair = args.n_coll // len(P)
    box.describe()
    print(f'G={G}: {D} inputs, {len(P)} pairs at n_coll {n_pair} (= {n_pair * len(P)} '
          f'vs monolithic {args.n_coll})')
    seed_collide(args.seed)
    rng = np.random.default_rng(args.seed)

    def draw(n):
        """Training/validation inputs. 'box': uniform in [-1,1]^D -- in 15-D most
        of that volume is unrealizable (a light group with a mean velocity
        outside its own slab), 53/80 smoke-run fits failed. 'tube': a random
        state of a random MC trajectory, each input perturbed by +/- tube * h,
        i.e. the neighbourhood of states a simulation actually visits."""
        if args.sampling == 'box':
            return rng.uniform(-1, 1, (n, D))
        trajs = box.T['trajs']
        k = rng.integers(0, trajs.shape[0], n)
        j = rng.integers(0, trajs.shape[1], n)
        base = np.array([box.x(trajs[a, b]) for a, b in zip(k, j)])
        X = np.clip(base + args.tube * rng.uniform(-1, 1, (n, D)), -1, 1)
        if args.sampling == 'tube_rej':
            # per-GROUP rejection: redraw a group's 5 perturbations until its
            # moments are realizable (n, T > 0, mean inside its own box); after
            # args.rej_tries misses keep the unperturbed trajectory values.
            for i in range(n):
                for g in range(G):
                    sl = slice(5 * g, 5 * g + 5)
                    for _ in range(args.rej_tries):
                        if realizable(box.mu(X[i])[g], bounds[g]):
                            break
                        X[i, sl] = np.clip(base[i, sl] + args.tube * rng.uniform(-1, 1, 5), -1, 1)
                    else:
                        if not realizable(box.mu(X[i])[g], bounds[g]):
                            X[i, sl] = base[i, sl]
        return X

    X = draw(args.n_train)
    Ym = np.full((args.n_train, G, 5), np.nan)
    Yp = np.full((args.n_train, len(P), G, 5), np.nan)
    fails = 0
    t0 = time.perf_counter()
    for i, x in enumerate(X):
        mu = box.mu(x)
        fits = fit_all(leaves, mu, box.warm(mu))
        if fits is None:
            fails += 1
            continue
        Ym[i] = mono_rate(fits, bounds, args.n_coll) / box.s
        for p, (b, c) in enumerate(P):
            Yp[i, p] = pair_rate(fits, bounds, b, c, n_pair) / box.s
        if (i + 1) % 500 == 0:
            print(f'  train {i + 1}/{args.n_train}  {time.perf_counter() - t0:.0f} s', flush=True)
    ok = ~np.isnan(Ym).any(axis=(1, 2))
    print(f'train: {ok.sum()} points, {fails} fit failures dropped')

    def reference(Xv):
        out = []
        for x in Xv:
            mu = box.mu(x)
            fits = fit_all(leaves, mu, box.warm(mu))
            out.append(None if fits is None else
                       [mono_rate(fits, bounds, args.n_coll).ravel() / box.s.ravel()
                        for _ in range(args.R)])
        keep = np.array([o is not None for o in out])
        calls = np.array([o for o in out if o is not None])               # (V, R, D)
        return Xv[keep], calls.mean(1), calls[:, 0]

    Xa, ref_a, one_a = reference(draw(args.n_val))
    sub = np.linspace(0, len(box.T['t']) - 1, args.n_val_traj).astype(int)
    Xb, ref_b, one_b = reference(np.array([box.x(m) for m in box.T['mean'][sub]]))
    print(f'validation: {len(Xa)} box + {len(Xb)} trajectory points x R={args.R}, '
          f'total {time.perf_counter() - t0:.0f} s')
    np.savez(path(args, 'samples.npz'), X=X[ok], Ym=Ym[ok], Yp=Yp[ok], n_pair=n_pair,
             Xa=Xa, ref_a=ref_a, one_a=one_a, Xb=Xb, ref_b=ref_b, one_b=one_b, R=args.R)
    print(f'wrote {path(args, "samples.npz")}')


# --------------------------------------------------------------- surrogates

class TTModel:
    """Functional TT per output, warm-started from the affine LSQ fit."""

    def __init__(self, n, r, nswp, seed):
        self.n, self.r, self.nswp, self.seed = n, r, nswp, seed

    def fit(self, X, Y):
        aff = PolySurrogate(1).fit(X, Y).coef
        self.tt = TTSurrogate(self.n, self.r, self.nswp).fit(X, Y, aff, seed=self.seed)
        return self

    def __call__(self, X):
        return self.tt(np.atleast_2d(X))


class Mono:
    def __init__(self, make):
        self.make = make

    def fit(self, X, Y):
        self.m = self.make().fit(X, Y.reshape(len(Y), -1))
        return self

    def __call__(self, X):
        return self.m(np.atleast_2d(X))


class Pairs:
    """Sum of per-pair surrogates, each projected onto exact conservation."""

    def __init__(self, make, G, s):
        self.make, self.G, self.s = make, G, s
        self.P = pairs_of(G)

    @staticmethod
    def idx(b, c):
        i = list(range(5 * b, 5 * b + 5))
        return np.array(i + (list(range(5 * c, 5 * c + 5)) if c != b else []))

    def fit(self, X, Yp):
        self.ms = [self.make().fit(X[:, self.idx(b, c)], Yp[:, p].reshape(len(X), -1))
                   for p, (b, c) in enumerate(self.P)]
        return self

    def project(self, y):
        """y (N, G, 5) scaled -> min-norm change making sum_a s_a y_a = 0 per moment."""
        viol = (y * self.s).sum(1, keepdims=True)                           # (N, 1, 5)
        return y - self.s * viol / (self.s**2).sum(0)

    def __call__(self, X):
        X = np.atleast_2d(X)
        out = 0
        for m, (b, c) in zip(self.ms, self.P):
            out = out + self.project(m(X[:, self.idx(b, c)]).reshape(len(X), self.G, 5))
        return out.reshape(len(X), -1)


@njit(cache=True)
def _tt_pairs_eval(X, idx, dims, cores, out):
    """All pair x output functional TTs at all points, one compiled pass.

    X (N, D) scaled inputs; idx (P, dmax) which inputs pair p reads; dims (P,)
    how many (5 or 10); cores (P, dmax, O, r, n, r) zero-padded TT cores;
    out (N, P, O). Chebyshev values are computed ONCE per input per point
    (teneva.func_get recomputes them per TT call, ~6-10x redundant here).
    Inputs outside [-1, 1] are clamped to the edge; func_get would return 0.
    """
    N, D = X.shape
    P, dmax, O, r, n, _ = cores.shape
    B = np.empty((D, n))
    v = np.empty(r)
    w = np.empty(r)
    for m in range(N):
        for i in range(D):
            x = min(max(X[m, i], -1.0), 1.0)
            B[i, 0] = 1.0
            if n > 1:
                B[i, 1] = x
            for j in range(2, n):
                B[i, j] = 2.0 * x * B[i, j - 1] - B[i, j - 2]
        for p in range(P):
            for o in range(O):
                v[:] = 0.0
                v[0] = 1.0
                for k in range(dims[p]):
                    i = idx[p, k]
                    w[:] = 0.0
                    for a in range(r):
                        va = v[a]
                        if va == 0.0:
                            continue
                        for j in range(n):
                            c = va * B[i, j]
                            for b in range(r):
                                w[b] += c * cores[p, k, o, a, j, b]
                    v[:] = w
                out[m, p, o] = v[0]


class FusedPairs:
    """Same function as a fitted Pairs-of-TTModel, evaluated by _tt_pairs_eval.

    Each TT's cores (r_k, n, r_k+1) are zero-padded into one (r, n, r) slot:
    the first core fills row 0 only and the chain starts from e_0, the last
    fills column 0 and the result is read from v[0], so padding never mixes
    in. Projection onto conservation is applied afterwards, as in Pairs.
    """

    def __init__(self, pairs):
        self.G, self.s, self.P = pairs.G, pairs.s, pairs.P
        As = [m.tt.As for m in pairs.ms]                   # [pair][output] -> list of cores
        O = len(As[0])
        dmax = max(len(A[0]) for A in As)
        r = max(max(c.shape[0] for c in A[0]) for A in As)
        r = max(r, max(max(c.shape[2] for c in A[0]) for A in As))
        n = As[0][0][0].shape[1]
        self.cores = np.zeros((len(As), dmax, O, r, n, r))
        self.idx = np.zeros((len(As), dmax), dtype=np.int64)
        self.dims = np.zeros(len(As), dtype=np.int64)
        for p, ((b, c), A) in enumerate(zip(self.P, As)):
            ii = Pairs.idx(b, c)
            self.idx[p, :len(ii)] = ii
            self.dims[p] = len(ii)
            for o, cores in enumerate(A):
                for k, C in enumerate(cores):
                    self.cores[p, k, o, :C.shape[0], :, :C.shape[2]] = C

    def __call__(self, X):
        X = np.ascontiguousarray(np.atleast_2d(X), dtype=float)
        out = np.empty((len(X), len(self.P), self.cores.shape[2]))
        _tt_pairs_eval(X, self.idx, self.dims, self.cores, out)
        y = out.reshape(len(X), len(self.P), self.G, 5)
        viol = (y * self.s).sum(2, keepdims=True)                     # per pair, per moment
        y = y - self.s * viol / (self.s**2).sum(0)
        return y.sum(1).reshape(len(X), -1)


def stage_score(args):
    S = np.load(path(args, 'samples.npz'))
    box = Box(args)
    G = box.G
    X, Ym, Yp, R = S['X'], S['Ym'], S['Yp'], int(S['R'])
    makers = {'affine': lambda: PolySurrogate(1), 'quadratic': lambda: PolySurrogate(2)}
    if args.tt:
        for r in args.tt_ranks:
            makers[f'TT r{r}'] = (lambda r=r: TTModel(args.tt_n, r, args.nswp, args.seed))
    models = {}
    for name, make in makers.items():
        t0 = time.perf_counter()
        models[f'mono {name}'] = Mono(make).fit(X, Ym)
        t1 = time.perf_counter()
        models[f'pair {name}'] = Pairs(make, G, box.s).fit(X, Yp)
        print(f'fit {name:10s} mono {t1 - t0:5.1f} s   pairs {time.perf_counter() - t1:5.1f} s')

    # Per-pair signal and noise (quadratic in-sample residual).
    print(f'\nper pair: rms signal / rms quadratic residual, all {5 * G} outputs pooled')
    for p, (b, c) in enumerate(pairs_of(G)):
        xi = Pairs.idx(b, c)
        y = Yp[:, p].reshape(len(X), -1)
        res = y - PolySurrogate(2).fit(X[:, xi], y)(X[:, xi])
        print(f'  ({b},{c}): {rms(y):.2e} / {rms(res):.1e}')
    res = Ym.reshape(len(X), -1) - PolySurrogate(2).fit(X, Ym.reshape(len(X), -1))(X)
    print(f'  monolithic: {rms(Ym):.2e} / {rms(res):.1e}')

    out = {'args': vars(args), 'n_train': len(X)}
    for tag, k in [('box', 'a'), ('trajectory', 'b')]:
        Xv, ref, one = S['X' + k], S['ref_' + k], S['one_' + k]
        noise = rms(one - ref) * np.sqrt(R / (R - 1))
        print(f'\nvalidation on {tag if tag == "trajectory" else args.sampling} points ({len(Xv)} x R={R}): signal {rms(ref):.3e}, '
              f'noise(1 collide call) {noise:.3e}   [err / noise]')
        out[tag] = {'signal': rms(ref), 'noise': noise, 'err_over_noise': {}}
        for name, m in models.items():
            e = rms(m(Xv) - ref)
            out[tag]['err_over_noise'][name] = e / noise
            print(f'  {name:16s} {e / noise:6.2f}')

    out['rollout'] = rollout(models, box, args)
    with open(path(args, 'score.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    print(f'\nwrote {path(args, "score.json")}')


def rollout(models, box, args):
    T = box.T
    dt, t, mean, trajs = float(T['dt']), T['t'], T['mean'], T['trajs']
    K = len(trajs)
    s = box.s

    def err(h):
        return rms((h - mean) / s)

    # Baseline: how far ONE MC run sits from the K-run mean (leave-one-out-ish).
    one_run = err(trajs[0]) * np.sqrt(K / (K - 1)) if K > 1 else np.nan
    print(f'\nrollout vs mean of {K} MC trajectories, rms over all {5 * box.G} '
          f'moments and {len(t)} times, scaled by s')
    print(f'  {"one MC run":16s} err {one_run:.2e}   (reference mean itself carries '
          f'~{one_run / np.sqrt(K):.1e})')
    res = {'one_mc_run': one_run}
    for name, m in models.items():
        mu = T['mu0'].copy()
        hist = [mu.copy()]
        for _ in range(len(t) - 1):
            mu = mu + dt * m(box.x(mu))[0].reshape(box.G, 5) * s
            hist.append(mu.copy())
        hist = np.array(hist)
        if not np.isfinite(hist).all():
            print(f'  {name:16s} diverged')
            res[name] = None
            continue
        cons = np.abs(hist.sum(1) - hist[0].sum(0)).max(axis=0)
        print(f'  {name:16s} err {err(hist):.2e}   drift n,px,e '
              f'{cons[0]:.0e},{cons[1]:.0e},{cons[4]:.0e}')
        res[name] = {'err': err(hist), 'drift': cons.tolist()}
    return res


# --------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=['represent', 'trajectory', 'sample', 'score'])
    ap.add_argument('--ic', default='two_temp_beams')
    ap.add_argument('--ic-params', default='{}', help='JSON dict of IC keyword args')
    ap.add_argument('--G', type=int, default=3)
    ap.add_argument('--G-max', type=int, default=5, help='represent: largest G tried')
    ap.add_argument('--splits', type=float, nargs='*', default=None,
                    help='explicit vx split positions (overrides the KL-optimal ones)')
    ap.add_argument('--tag', default=None)
    ap.add_argument('--domain', type=float, default=None,
                    help='half-width of the velocity box (default: config_0d, +-3)')
    ap.add_argument('--min-gap', type=float, default=0.3,
                    help='smallest distance between neighbouring vx splits in the KL-optimal search')
    ap.add_argument('--spacing', type=float, default=0.1)
    ap.add_argument('--n-coll', type=int, default=200000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--dt', type=float, default=0.1)
    ap.add_argument('--n-t', type=int, default=120)
    ap.add_argument('--n-traj', type=int, default=4)
    ap.add_argument('--margin', type=float, default=0.1)
    ap.add_argument('--delta', type=float, default=0.1)
    ap.add_argument('--sampling', choices=['tube', 'tube_rej', 'box'], default='tube')
    ap.add_argument('--rej-tries', type=int, default=50,
                    help='tube_rej: redraws of a group before falling back to its trajectory value')
    ap.add_argument('--tube', type=float, default=0.15,
                    help="tube half-width as a fraction of each input's box half-width")
    ap.add_argument('--n-train', type=int, default=4000)
    ap.add_argument('--n-val', type=int, default=60)
    ap.add_argument('--n-val-traj', type=int, default=20)
    ap.add_argument('--R', type=int, default=8)
    ap.add_argument('--tt', action='store_true')
    ap.add_argument('--tt-n', type=int, default=4)
    ap.add_argument('--tt-ranks', type=int, nargs='+', default=[2, 4])
    ap.add_argument('--nswp', type=int, default=20)
    args = ap.parse_args(argv)
    if args.domain is not None:
        set_domain(args.domain)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    {'represent': stage_represent, 'trajectory': stage_trajectory,
     'sample': stage_sample, 'score': stage_score}[args.stage](args)


if __name__ == '__main__':
    main()
