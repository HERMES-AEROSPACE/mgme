"""Collision surrogate on a NON-equilibrium box: bimodal-in-x, 2 groups at vx = 0.

Follow-on to tt_equilibrium.py / tt_slices.py. Those perturbed a split
Maxwellian by delta and found (i) the map is affine, TT rank 2 per output, and
(ii) MC noise sets the floor: cross interpolates noise, least squares averages
it. Here the tensor domain is stretched to cover a whole relaxation: from the
bimodal IC (IC.bimodal, beams at vx = +/-1, T_beam = 1/3, m2 = 3/2) down to the
split Maxwellian it relaxes to (n = 1, u = 0, T = 1 -- same n and m2).

WHY TWO GROUPS SUFFICE, AND WHAT THAT IMPLIES FOR THE DOMAIN
------------------------------------------------------------
The IC is mirror-symmetric in vx and Maxwellian in vy, vz, so a single split at
vx = 0 puts one beam in each group. By symmetry and conservation, along the
exact trajectory
    n0 = n1 = 1/2, py = pz = 0, e0 = e1 = m2/2, px1 = -px0,
so the 2-group state moves on a ONE-parameter curve (px0 shrinks from about
-1/2 toward -1/(2 sqrt(pi)) = -0.282). The other 9 directions of the box are
"off-trajectory" perturbations; they matter only if the surrogate is ever used
on states that are not exactly this symmetric (MC noise breaks the symmetry
step by step, so a rollout does leave the curve a little).

DOMAIN (axis-aligned box, same x in [-1, 1]^10 convention as before)
    mu[a, k] = c[a, k] + h[a, k] * x[a, k]
    c = (mu_bim + mu_eq)/2
    h = max( (1 + margin) |mu_bim - mu_eq| / 2 ,  delta * s )
s is residual_scale(mu_eq), as before; outputs are collide() rates / s.
So components that move along the trajectory (px0, px1, and e if the endpoint
e's differ) get the full trajectory span; the rest get a delta-sized
perturbation, exactly like the equilibrium test.

STAGES (run in order; each saves to results/ and the next one loads it)
    trajectory  integrate the 2-group closure from bimodal with the live MC
                kernel (forward Euler, the driver's step) -> mu(t). Gives the
                box endpoints a sanity check and the in-trajectory validation
                set. Reports symmetry drift and the px0 relaxation rate.
    slices      2-D slices of the box with R repeats, SVD vs the noise edge
                (same analysis as tt_slices). Default pairs: (px0, px1) --
                the trajectory plane, where the nonlinearity lives -- and
                (n0, n1), the mass-exchange plane that was rank 2 at eq.
    fit         MC-sample a training set (uniform in the box) and two
                validation sets -- (a) random box points, (b) points on the MC
                trajectory, each the mean of R calls -- save them, then score.
    score       refit + rescore every surrogate from the saved samples, no MC:
                affine LSQ, quadratic LSQ, and (--tt) functional TT fitted by
                teneva.als_func over a rank ladder. All three are continuous
                in x (regression, not cross; no grid lookup).
    rollout     integrate mu(t) with each fitted surrogate in place of
                collide() and compare px0(t) with the MC trajectory.

USAGE
-----
    OMP_NUM_THREADS=1 python3 -m src.collision_table.tt_bimodal trajectory
    OMP_NUM_THREADS=1 python3 -m src.collision_table.tt_bimodal slices
    OMP_NUM_THREADS=1 python3 -m src.collision_table.tt_bimodal fit --tt
    python3 -m src.collision_table.tt_bimodal score --tt --tt-ranks 2 4 8 12
    python3 -m src.collision_table.tt_bimodal rollout --tt
"""
import argparse
import json
import os
import time

import numpy as np

from ..amr import fit_maxent_weights
from ..amr.group import calc_moment
from ..physics import initial_conditions as IC
from ..physics.collide import collide, seed_collide
from ..physics.maxent import residual_scale
from ..scripts.validate_0d import DOMAIN, KEY_TYPE, build_tree
from .tt_equilibrium import ALPHA, NAMES, OMEGA, rms

RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')
TRAJ = os.path.join(RESULTS_DIR, 'tt_bimodal_traj.npz')
SLICES = os.path.join(RESULTS_DIR, 'tt_bimodal_slices.npz')
FIT = os.path.join(RESULTS_DIR, 'tt_bimodal_fit.npz')
LO = DOMAIN[:, 0]
HI = DOMAIN[:, 1]
G = 2
D = G * 5


def label(i):
    return f'{NAMES[i % 5]}{i // 5}'


# --------------------------------------------------------------- partition

def split_leaves(ic, spacing, n_fine=121):
    """IC -> root -> forced split at vx = 0 -> each leaf's mu integrated from f0.

    split_at alone is NOT enough here: it fills the children from the PARENT's
    maxent fit, and a one-group fit of the bimodal is a Maxwellian, so the
    beams would be erased before the split (mu_bim came out == mu_eq). Each
    child's moments are therefore integrated from f0 over its own box, the
    same way initial_refine's _f0_half_kl does, then refit.
    """
    f0 = IC.get_initial_condition(ic)
    root = build_tree(f0, refine=False, spacing=spacing)
    root.split_at(0.0, 0)
    leaves = root.get_leaves()
    for l in leaves:
        v0, v1, v2 = (np.linspace(*b, n_fine) for b in (l.xbounds, l.ybounds, l.zbounds))
        cx, cy, cz = np.meshgrid(v0, v1, v2, indexing='ij')
        l.mu = calc_moment(f0(cx, cy, cz), cx, cy, cz, v0, v1, v2)
        w, lam, x, y, z = fit_maxent_weights(l.mu, l.xbounds, l.ybounds, l.zbounds, np.zeros(5))
        l.w, l.lam, l.x_s, l.y_s, l.z_s = w, lam, x, y, z
    assert len(leaves) == G and leaves[0].xbounds[1] <= 0.0, 'expected [vx<0, vx>0]'
    return leaves


class Kernel:
    """mu (G, 5) -> raw collide() rate (G, 5), refitting each group.

    Warm start is the caller's lam guess; on failure retry cold (zeros), the
    same rule as validate_0d.relax (a stale warm start can strand Newton).
    """

    def __init__(self, leaves, n_coll):
        self.boxes = [(l.xbounds, l.ybounds, l.zbounds) for l in leaves]
        self.bounds = np.array([[*l.xbounds, *l.ybounds, *l.zbounds] for l in leaves])
        self.n_coll = n_coll
        self.G = len(leaves)
        self.calls = 0
        self.fails = 0

    def fit(self, mu, lam0):
        parts = []
        for a, (bx, by, bz) in enumerate(self.boxes):
            r = fit_maxent_weights(mu[a], bx, by, bz, lam0[a])
            if r is None:
                r = fit_maxent_weights(mu[a], bx, by, bz, np.zeros(5))
            if r is None:
                return None
            parts.append(r)
        return parts

    def __call__(self, mu, lam0):
        """Returns (rate (G,5), lams) or (None, None) on a fit failure."""
        self.calls += 1
        parts = self.fit(mu, lam0)
        if parts is None:
            self.fails += 1
            return None, None
        w = np.concatenate([p[0] for p in parts])
        xs = np.concatenate([p[2] for p in parts])
        ys = np.concatenate([p[3] for p in parts])
        zs = np.concatenate([p[4] for p in parts])
        c = np.array(collide(xs, ys, zs, w, len(w), self.bounds, self.G, self.n_coll,
                             LO[0], HI[0], LO[1], HI[1], LO[2], HI[2], KEY_TYPE,
                             1.0, OMEGA, ALPHA))                     # (5, G)
        return c.T, [p[1] for p in parts]


# --------------------------------------------------------------- stage 1

def stage_trajectory(args):
    seed_collide(args.seed)
    bim = split_leaves('bimodal', args.spacing)
    eq = split_leaves('maxwellian', args.spacing)
    mu_bim = np.array([l.mu for l in bim])
    mu_eq = np.array([l.mu for l in eq])
    print('mu_bim\n', mu_bim, '\nmu_eq\n', mu_eq)
    print(f'totals: bim {mu_bim.sum(0)}  eq {mu_eq.sum(0)}  (n and m2 should match)')

    kern = Kernel(bim, args.n_coll)
    mu = mu_bim.copy()
    lam = [l.lam.copy() for l in bim]
    hist, lams = [mu.copy()], [np.array(lam)]
    t0 = time.perf_counter()
    for step in range(args.n_t):
        rate, lam_new = kern(mu, lam)
        if rate is None:
            raise RuntimeError(f'fit failed at step {step}')
        mu = mu + args.dt * rate
        lam = lam_new                     # lam that fitted the PRE-step mu: warm start only
        hist.append(mu.copy())
        lams.append(np.array(lam))
    hist = np.array(hist)                                             # (n_t+1, G, 5)
    t = args.dt * np.arange(len(hist))
    print(f'{args.n_t} steps, {time.perf_counter() - t0:.0f} s')

    # Symmetry and conservation on the curve.
    print(f'max |n0 - n1|      {np.abs(hist[:, 0, 0] - hist[:, 1, 0]).max():.2e}')
    print(f'max |px0 + px1|    {np.abs(hist[:, 0, 1] + hist[:, 1, 1]).max():.2e}')
    print(f'max |e0 - e1|      {np.abs(hist[:, 0, 4] - hist[:, 1, 4]).max():.2e}')
    print(f'max |py|,|pz|      {np.abs(hist[:, :, 2:4]).max():.2e}')
    tot = hist.sum(1)
    print(f'drift n, m2        {np.abs(tot[:, 0] - tot[0, 0]).max():.2e}, '
          f'{np.abs(tot[:, 4] - tot[0, 4]).max():.2e}')
    # px0 relaxation toward its 2-group equilibrium value: fitted rate. No exact
    # value -- the group momentum is not one of the Maxwell-molecule oracles --
    # but it should be O(1/2), and it is the time scale the box has to cover.
    dev = hist[:, 0, 1] - mu_eq[0, 1]
    good = np.abs(dev) > 5 * np.abs(dev[-1]) + 1e-12
    lam_px = -np.polyfit(t[good], np.log(np.abs(dev[good])), 1)[0] if good.sum() > 3 else np.nan
    print(f'px0: {hist[0,0,1]:.4f} -> {hist[-1,0,1]:.4f} (eq {mu_eq[0,1]:.4f}), '
          f'Euler-step rate {lam_px:.3f}')

    os.makedirs(RESULTS_DIR, exist_ok=True)
    np.savez(TRAJ, t=t, mu=hist, lam=np.array(lams), mu_bim=mu_bim, mu_eq=mu_eq,
             dt=args.dt, n_coll=args.n_coll)
    print(f'wrote {TRAJ}')


# --------------------------------------------------------------- the box

class Box:
    """x in [-1,1]^10 <-> mu, outputs rate / s. Built from the trajectory file."""

    def __init__(self, args):
        T = np.load(TRAJ)
        self.mu_bim, self.mu_eq = T['mu_bim'], T['mu_eq']
        self.traj, self.traj_lam = T['mu'], T['lam']
        self.s = np.array([residual_scale(m) for m in self.mu_eq])      # (G, 5)
        self.c = 0.5 * (self.mu_bim + self.mu_eq)
        span = 0.5 * np.abs(self.mu_bim - self.mu_eq) * (1 + args.margin)
        self.h = np.maximum(span, args.delta * self.s)
        self.kern = Kernel(split_leaves('maxwellian', args.spacing), args.n_coll)

    def mu(self, x):
        return self.c + self.h * np.asarray(x).reshape(G, 5)

    def x(self, mu):
        return ((mu - self.c) / self.h).ravel()

    def warm(self, mu):
        """lam of the nearest trajectory point (in box units) as the warm start."""
        d = np.linalg.norm(((self.traj - mu) / self.h).reshape(len(self.traj), -1), axis=1)
        return list(self.traj_lam[np.argmin(d)])

    def __call__(self, x):
        mu = self.mu(x)
        rate, _ = self.kern(mu, self.warm(mu))
        if rate is None:
            return np.full(D, np.nan)
        return (rate / self.s).ravel()

    def describe(self):
        print('box  (c +/- h, in units of s):')
        for i in range(D):
            a, k = divmod(i, 5)
            print(f'  {label(i):4s} c={self.c[a,k]: .4f}  h={self.h[a,k]:.3e}  h/s={self.h[a,k]/self.s[a,k]:.3f}')


# --------------------------------------------------------------- stage 2

def stage_slices(args):
    seed_collide(args.seed)
    box = Box(args)
    box.describe()
    grid = np.linspace(-1.0, 1.0, args.m)
    pairs = [tuple(p) for p in np.array(args.pairs).reshape(-1, 2)]
    # Off-slice inputs sit at the trajectory MIDPOINT (x = 0 is the box centre,
    # which for the moving components is halfway between bimodal and eq).
    data = np.empty((len(pairs), args.m, args.m, args.R, D))
    for p, (i0, i1) in enumerate(pairs):
        t0 = time.perf_counter()
        for i, xi in enumerate(grid):
            for j, xj in enumerate(grid):
                x = np.zeros(D)
                x[i0], x[i1] = xi, xj
                for r in range(args.R):
                    data[p, i, j, r] = box(x)
        print(f'pair ({label(i0)}, {label(i1)}): {time.perf_counter()-t0:.0f} s, '
              f'{box.kern.fails} cumulative fit failures', flush=True)
    np.savez(SLICES, data=data, grid=grid, pairs=np.array(pairs), R=args.R)
    print(f'wrote {SLICES}')

    for p, (i0, i1) in enumerate(pairs):
        for out in args.outputs:
            Dm = data[p, ..., out]
            if np.isnan(Dm).any():
                print(f'  ({label(i0)},{label(i1)}) -> {label(out)}: NaNs (fit failures), skipped')
                continue
            ref = Dm.mean(axis=2)
            sigma = np.sqrt(np.mean(Dm.var(axis=2, ddof=1)))
            edge = 2 * sigma * np.sqrt(args.m)
            s1 = np.linalg.svd(Dm[..., 0], compute_uv=False)
            sr = np.linalg.svd(ref, compute_uv=False)
            print(f'  ({label(i0)},{label(i1)}) -> {label(out)}: rms(ref) {rms(ref):.2e}  '
                  f'sigma {sigma:.2e}  k(one call)={int((s1 > edge).sum())}  '
                  f'k(mean)={int((sr > edge/np.sqrt(args.R)).sum())}  '
                  f'sv(mean)/sv0 {np.round(sr[:5]/sr[0], 4).tolist()}')


# --------------------------------------------------------------- stage 3

def features(X, order):
    cols = [np.ones((len(X), 1)), X]
    if order >= 2:
        iu = np.triu_indices(X.shape[1])
        cols.append((X[:, :, None] * X[:, None, :])[:, iu[0], iu[1]])
    return np.hstack(cols)


class PolySurrogate:
    def __init__(self, order):
        self.order = order

    def fit(self, X, Y):
        self.coef, *_ = np.linalg.lstsq(features(X, self.order), Y, rcond=None)
        return self

    def __call__(self, X):
        return features(np.atleast_2d(X), self.order) @ self.coef


def affine_tt(b, a, n, r, eps, rng):
    """Exact functional TT (Chebyshev coefficients) of b + a.x, padded to rank r.

    The cores carry the running state [1, partial sum] through T0 = 1 and
    T1 = x: first core [1, b + a1 x1], middle [[1, ak xk], [0, 1]], last
    [ad xd; 1]. Entries beyond that (higher degree, extra rank) get eps noise
    so ALS can grow into them. Checked: max error 6e-17 at eps = 0.
    """
    d = len(a)
    cores = []
    for k in range(d):
        rl = 1 if k == 0 else r
        rr = 1 if k == d - 1 else r
        C = eps * rng.normal(size=(rl, n, rr))
        if k == 0:
            C[0, 0, 0] += 1.0
            C[0, 0, 1] += b
            C[0, 1, 1] += a[0]
        elif k < d - 1:
            C[0, 0, 0] += 1.0
            C[0, 1, 1] += a[k]
            C[1, 0, 1] += 1.0
        else:
            C[0, 1, 0] += a[k]
            C[1, 0, 0] += 1.0
        cores.append(C)
    return cores


class TTSurrogate:
    """Functional TT: one TT of Chebyshev coefficients per output (teneva.als_func).

    rate_k(x) = sum_{j1..jd} A_k[j1,..,jd] T_j1(x1) ... T_jd(xd), with A_k held
    in TT format at rank r and degree < n per axis. Fitted by ALS (one linear
    least-squares solve per core, swept) on CONTINUOUS samples, evaluated by
    teneva.func_get at any x -- no grid, no snapping.

    Rank is the knob that matters: affine needs r = 2, but a quadratic with
    full pairwise coupling needs r ~ d/2 + 2 at the middle cut (a synthetic
    10-D check needed r = 8 to reach its noise floor; r = 4 was 40x above it).
    So the required rank measures how COUPLED the collision map is, which
    quadratic LSQ does not tell you -- hence the --tt-ranks ladder.
    """

    def __init__(self, n, rank, nswp):
        self.n, self.rank, self.nswp = n, rank, nswp

    def fit(self, X, Y, affine, seed=0):
        """affine: (D+1, outputs) coefficients [b; a] of the affine LSQ fit.

        ALS from RANDOM cores stalls in local minima: on an exactly-affine 10-D
        target at n = 5, r = 2 it missed in 7 of 9 seeds (err 0.2 vs noise
        1e-3). Starting from the affine fit's exact rank-2 TT instead (see
        affine_tt), padded to rank r with 1e-3 noise, every seed converged to
        the same answer. So the TT starts at the affine surrogate and ALS can
        only move it toward lower training error from there.
        """
        import teneva
        rng = np.random.default_rng(seed)
        self.As = [teneva.als_func(X, Y[:, k],
                                   affine_tt(affine[0, k], affine[1:, k], self.n, self.rank, 1e-3, rng),
                                   a=-1.0, b=1.0, nswp=self.nswp)
                   for k in range(Y.shape[1])]
        return self

    def __call__(self, X):
        import teneva
        X = np.atleast_2d(X)
        return np.stack([teneva.func_get(X, A, -1.0, 1.0) for A in self.As], axis=1)


def make_models(X_trn, Y_trn, args, verbose=True):
    models = {'affine LSQ': PolySurrogate(1).fit(X_trn, Y_trn),
              'quadratic LSQ': PolySurrogate(2).fit(X_trn, Y_trn)}
    if args.tt:
        affine = models['affine LSQ'].coef                 # (D+1, outputs): warm start
        for r in args.tt_ranks:
            t0 = time.perf_counter()
            models[f'TT n{args.tt_n} r{r}'] = TTSurrogate(args.tt_n, r, args.nswp).fit(
                X_trn, Y_trn, affine, seed=args.seed)
            if verbose:
                print(f'TT n{args.tt_n} r{r} fit {time.perf_counter()-t0:.0f} s')
    return models


def sample(box, X, rng=None):
    Y = np.array([box(x) for x in X])
    ok = ~np.isnan(Y).any(axis=1)
    return X[ok], Y[ok], int((~ok).sum())


def reference(box, X, R):
    calls = np.array([[box(x) for _ in range(R)] for x in X])        # (V, R, D)
    ok = ~np.isnan(calls).any(axis=(1, 2))
    calls = calls[ok]
    return X[ok], calls.mean(axis=1), calls[:, 0], ok


def score(name, model, Xv, ref, single, R):
    err = model(Xv) - ref
    noise = rms(single - ref) * np.sqrt(R / (R - 1))
    sig = rms(ref)
    print(f'  {name:16s} err {rms(err):.3e}  err/signal {rms(err)/sig:.3f}  '
          f'err/noise {rms(err)/noise:.2f}')
    return {'err': rms(err), 'per_output_err': np.sqrt(np.mean(err**2, 0)).tolist()}


def stage_fit(args):
    """MC sampling: training set + two validation sets, all saved to FIT.npz,
    then scored. The scoring alone can be redone offline with stage 'score'."""
    seed_collide(args.seed)
    rng = np.random.default_rng(args.seed)
    box = Box(args)
    box.describe()

    # Training: uniform random points in the box (continuous -- every model
    # here is a continuous function of x, so there is no reason for a grid).
    t0 = time.perf_counter()
    X_trn, Y_trn, nf = sample(box, rng.uniform(-1.0, 1.0, size=(args.n_train, D)))
    print(f'train: {len(X_trn)} calls ({nf} fit failures dropped), {time.perf_counter()-t0:.0f} s')

    # Validation A: random box points.  B: points ON the MC trajectory.
    Xa = rng.uniform(-1.0, 1.0, size=(args.n_val, D))
    sub = np.linspace(0, len(box.traj) - 1, args.n_val_traj).astype(int)
    Xb = np.array([box.x(m) for m in box.traj[sub]])
    if np.abs(Xb).max() > 1 + 1e-9:
        print(f'  note: trajectory leaves the box (max |x| = {np.abs(Xb).max():.3f})')
    Xa, ref_a, one_a, _ = reference(box, Xa, args.R)
    Xb, ref_b, one_b, _ = reference(box, Xb, args.R)

    np.savez(FIT, X_trn=X_trn, Y_trn=Y_trn, Xa=Xa, ref_a=ref_a, one_a=one_a,
             Xb=Xb, ref_b=ref_b, one_b=one_b, R=args.R, fit_failures=box.kern.fails)
    print(f'wrote {FIT}')
    stage_score(args)


def stage_score(args):
    """Fit every surrogate on the saved training set and score it. No MC calls."""
    F = np.load(FIT)
    R = int(F['R'])
    models = make_models(F['X_trn'], F['Y_trn'], args)
    out = {'args': vars(args), 'n_train': len(F['X_trn']),
           'fit_failures': int(F['fit_failures'])}
    for tag, k in [('box', 'a'), ('trajectory', 'b')]:
        Xv, ref, one = F['X' + k], F['ref_' + k], F['one_' + k]
        print(f'\nvalidation on {tag} points ({len(Xv)} x R={R}): '
              f'signal {rms(ref):.3e}, noise(1 call) {rms(one-ref)*np.sqrt(R/(R-1)):.3e}')
        out[tag] = {'signal': rms(ref),
                    'per_output_signal': np.sqrt(np.mean(ref**2, 0)).tolist(),
                    'models': {name: score(name, m, Xv, ref, one, R)
                               for name, m in models.items()}}
    path = FIT.replace('.npz', '.json')
    with open(path, 'w') as fh:
        json.dump(out, fh, indent=1)
    print(f'\nwrote {path}')


# --------------------------------------------------------------- stage 4

def stage_rollout(args):
    box = Box(args)
    T = np.load(TRAJ)
    F = np.load(FIT)
    dt, t, mc = float(T['dt']), T['t'], T['mu']
    models = make_models(F['X_trn'], F['Y_trn'], args, verbose=False)
    print(f'px0 at t = {", ".join(f"{v:g}" for v in t[::len(t)//5])}')
    print(f'  {"MC (collide)":16s} ' + ' '.join(f'{v: .4f}' for v in mc[::len(t)//5, 0, 1]))
    for name, m in models.items():
        mu = T['mu_bim'].copy()
        hist = [mu.copy()]
        for _ in range(len(t) - 1):
            rate = m(box.x(mu))[0].reshape(G, 5) * box.s
            mu = mu + dt * rate
            hist.append(mu.copy())
        hist = np.array(hist)
        if not np.isfinite(hist).all():
            print(f'  {name:16s} diverged')
            continue
        err = rms((hist[:, 0, 1] - mc[:, 0, 1]) / box.s[0, 1])
        cons = np.abs(hist.sum(1) - hist[0].sum(0)).max(axis=0)
        print(f'  {name:16s} ' + ' '.join(f'{v: .4f}' for v in hist[::len(t)//5, 0, 1])
              + f'   rms px0 err/s {err:.2e}   max conservation drift n,px,e '
              f'{cons[0]:.1e},{cons[1]:.1e},{cons[4]:.1e}')


# --------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=['trajectory', 'slices', 'fit', 'score', 'rollout'])
    ap.add_argument('--spacing', type=float, default=0.1)
    ap.add_argument('--n-coll', type=int, default=200000)
    ap.add_argument('--seed', type=int, default=0)
    # trajectory
    ap.add_argument('--dt', type=float, default=0.1)
    ap.add_argument('--n-t', type=int, default=100, help='steps; t_end = n_t*dt')
    # box
    ap.add_argument('--margin', type=float, default=0.1,
                    help='fractional overshoot of the trajectory span')
    ap.add_argument('--delta', type=float, default=0.1,
                    help='half-width (units of s) for components that do not move')
    # slices
    ap.add_argument('--m', type=int, default=17)
    ap.add_argument('--R', type=int, default=8)
    ap.add_argument('--pairs', type=int, nargs='+', default=[1, 6, 0, 5],
                    help='flat input indices, consecutive pairs (1,6)=(px0,px1)')
    ap.add_argument('--outputs', type=int, nargs='+', default=[0, 1, 4])
    # fit
    ap.add_argument('--n-train', type=int, default=4000)
    ap.add_argument('--n-val', type=int, default=60)
    ap.add_argument('--n-val-traj', type=int, default=20)
    ap.add_argument('--tt', action='store_true', help='also fit functional TT (fit/score/rollout)')
    ap.add_argument('--tt-n', type=int, default=4,
                    help='Chebyshev basis size per input (degree < n); 3 = quadratic per axis')
    ap.add_argument('--tt-ranks', type=int, nargs='+', default=[2, 4, 6, 8])
    ap.add_argument('--nswp', type=int, default=20)
    args = ap.parse_args(argv)

    {'trajectory': stage_trajectory, 'slices': stage_slices,
     'fit': stage_fit, 'score': stage_score, 'rollout': stage_rollout}[args.stage](args)


if __name__ == '__main__':
    main()
