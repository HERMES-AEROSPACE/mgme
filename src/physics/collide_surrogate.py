"""Compiled evaluation of the shock's pair-polynomial collision surrogate.

Replaces sample grids + collide() in the shock step when
SIMULATION_PARAMS['collision_model'] == 'surrogate'. The model is trained by
src/collision_table/shock_pair.py for ONE fixed partition (stored with it and
checked against the run's) and saved as an .npz; see that module for the pair
decomposition. Per cell:

    C_a = sum_{b <= c, both fit ok} n_b n_c * P_a^{bc}(z_b, z_c),

with z the group variables (ux, log T) mapped to [-1, 1] over the training
range, P^{bc} a total-degree Legendre polynomial (self pairs use only z_b), and
each pair projected so it conserves n, px, e exactly. Inputs outside the
training range are clamped and counted.
"""
import math

import numpy as np
from numba import njit


def save_model(path, model, meta):
    """model: shock_pair.fit_pairs_v2 / fit_pairs_v3 output. Packs every pair into fixed-size
    arrays (self pairs: exponents of the 2 absent variables are 0)."""
    from ..collision_table.shock_pair import exponents
    bounds, deg, lo, hi = model['bounds'], model['deg'], model['lo'], model['hi']
    G = len(bounds)
    pairs = sorted(model['pairs'])
    nf = len(exponents(4, deg))
    P = len(pairs)
    lin = np.zeros((P, nf, G, 3)); gain = np.zeros((P, nf, G, 3))
    kind = np.zeros((P, G), np.int64); logmax = np.zeros((P, G))
    mrange = np.zeros((P, G, 2, 2))
    expo = np.zeros((P, nf, 4), np.int64); nfeat = np.zeros(P, np.int64)
    for p, (b, c) in enumerate(pairs):
        m = model['pairs'][(b, c)]
        E = exponents(2 if b == c else 4, deg)
        expo[p, :len(E), :E.shape[1]] = E
        nfeat[p] = len(E)
        lin[p, :len(E)] = m['lin']; gain[p, :len(E)] = m['gain']
        kind[p] = m['kind']; logmax[p] = m['logmax']; mrange[p] = m['mrange']
    np.savez(path, pairs=np.array(pairs, np.int64), lin=lin, gain=gain, kind=kind,
             logmax=logmax, mrange=mrange, expo=expo, nfeat=nfeat,
             lo=lo, hi=hi, bounds=bounds, deg=deg, version=model.get('version', 2), **meta)


def load_model(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def model_args(M):
    """Positional arguments of surrogate_rates after (U, ok). Models saved
    before v3 carry no 'version' and are v2."""
    return (M['pairs'], M['lin'], M['gain'], M['kind'], M['logmax'], M['mrange'],
            M['expo'], M['nfeat'], M['lo'], M['hi'], int(M['deg']),
            int(M['version']) if 'version' in M else 2)


@njit(cache=True)
def surrogate_rates(U, ok, pairs, lin, gain, kind, logmax, mrange, expo, nfeat, lo, hi, deg,
                    version):
    """U (N, G, 5), ok (N, G) -> rates (N, G, 5) [py, pz rows 0] and the
    number of clamped group-variable evaluations.

    Per pair and receiving group a: kind 0 = linear in the Legendre features
    (always for the parents b, c); kind 2 = structural zero; kind 1 = gain
    into a bystander, n = exp(poly) capped at the training max, and
      version 2: px = n * poly, e = n * poly, the two per-particle means
                 clamped to their training ranges independently;
      version 3: u = poly clamped, k = exp(poly clamped), px = n u,
                 e = n (u^2 + k), so every deposit is a realizable state.
    The pair's conservation defect is then taken off its parents."""
    N, G = U.shape[0], U.shape[1]
    out = np.zeros((N, G, 5))
    L = np.empty((G, 2, deg + 1))
    nf_max = lin.shape[1]
    phi = np.empty(nf_max)
    y = np.empty((G, 3))
    tg = np.empty(3)
    nclamp = 0
    for i in range(N):
        for g in range(G):
            if not ok[i, g]:
                continue
            n = U[i, g, 0]
            ux = U[i, g, 1] / n
            T = max(2.0 / 3.0 * (U[i, g, 4] / n - ux * ux), 1e-12)
            for j in range(2):
                v = ux if j == 0 else math.log(T)
                zz = 2.0 * (v - lo[g, j]) / (hi[g, j] - lo[g, j]) - 1.0
                if zz < -1.0:
                    zz = -1.0; nclamp += 1
                elif zz > 1.0:
                    zz = 1.0; nclamp += 1
                L[g, j, 0] = 1.0
                if deg >= 1:
                    L[g, j, 1] = zz
                for k in range(1, deg):
                    L[g, j, k + 1] = ((2 * k + 1) * zz * L[g, j, k] - k * L[g, j, k - 1]) / (k + 1)
        for p in range(pairs.shape[0]):
            b = pairs[p, 0]
            c = pairs[p, 1]
            if not (ok[i, b] and ok[i, c]):
                continue
            nf = nfeat[p]
            for f in range(nf):
                phi[f] = (L[b, 0, expo[p, f, 0]] * L[b, 1, expo[p, f, 1]]
                          * L[c, 0, expo[p, f, 2]] * L[c, 1, expo[p, f, 3]])
            for a in range(G):
                ka = kind[p, a]
                if ka == 2:
                    y[a, 0] = 0.0; y[a, 1] = 0.0; y[a, 2] = 0.0
                    continue
                src = lin if ka == 0 else gain
                for k in range(3):
                    s = 0.0
                    for f in range(nf):
                        s += phi[f] * src[p, f, a, k]
                    tg[k] = s
                if ka == 0:
                    y[a, 0] = tg[0]; y[a, 1] = tg[1]; y[a, 2] = tg[2]
                elif version == 3:
                    nn = math.exp(min(tg[0], logmax[p, a]))
                    uu = min(max(tg[1], mrange[p, a, 0, 0]), mrange[p, a, 0, 1])
                    kk = math.exp(min(max(tg[2], mrange[p, a, 1, 0]), mrange[p, a, 1, 1]))
                    y[a, 0] = nn
                    y[a, 1] = nn * uu
                    y[a, 2] = nn * (uu * uu + kk)
                else:
                    nn = math.exp(min(tg[0], logmax[p, a]))
                    y[a, 0] = nn
                    y[a, 1] = nn * min(max(tg[1], mrange[p, a, 0, 0]), mrange[p, a, 0, 1])
                    y[a, 2] = nn * min(max(tg[2], mrange[p, a, 1, 0]), mrange[p, a, 1, 1])
            for k in range(3):
                D = 0.0
                for a in range(G):
                    D += y[a, k]
                if b == c:
                    y[b, k] -= D
                else:
                    y[b, k] -= 0.5 * D
                    y[c, k] -= 0.5 * D
            w = U[i, b, 0] * U[i, c, 0]
            for a in range(G):
                out[i, a, 0] += w * y[a, 0]
                out[i, a, 1] += w * y[a, 1]
                out[i, a, 4] += w * y[a, 2]
    return out, nclamp
