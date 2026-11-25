"""Pair-decomposed collision oracle: one (b, c) group pair at a time.

WHY
---
The Boltzmann collision operator is bilinear, Q(f, f), and in MGME f is a sum
of group distributions f_b with disjoint supports, each the maxent fit of its
OWN moments mu_b. So the group rates split exactly into pair terms,

    C_a(mu) = sum_{b <= c} P_a^{bc}(mu_b, mu_c),

each depending on two groups' moments only (10 inputs, 5 for b = c) and
returning the rate deposited into EVERY group a (5G outputs). Each pair term
conserves n, p, e by itself, because every binary collision does. This module
is the MC oracle for one P^{bc}; tt_bimodal.py's Kernel is the monolithic one.

HOW IT MATCHES collide()
------------------------
collide() draws ordered sample pairs (i, j) iid from ALL groups' weights
(total W) and weights each event C = W^2 / (2 n), so its expectation is
(1/2) sum_{i,j} w_i w_j K(i, j). Splitting that double sum by the groups of
i and j:

    self  (b, b): (1/2) sum_{i,j in b} w_i w_j K  -> both partners from b,
                  C = W_b^2 / (2 n)                (i == j dropped, as collide does)
    cross (b, c): the ordered (b,c) and (c,b) terms are equal (K is symmetric
                  in the two particles), so together sum_{i in b, j in c} w_i w_j K
                  -> one partner from b, one from c, C = W_b W_c / n

So  E[collide] = sum_b E[P^{bb}] + sum_{b<c} E[P^{bc}]  exactly; `check`
measures it. The scattering block below is a verbatim copy of collide()'s
(VHS / VSS, same degenerate-g_perp handling, same clamp-only-for-lookup); if
collide() changes, change it here too. Pre-collision groups are known, so only
the post-collision particles need a box lookup.

NOISE: the pair estimator's variance is set by ITS OWN n_coll, so a light pair
(tail groups) can get enough collisions without paying for them everywhere --
the "n_coll set by the lightest group" problem of the monolithic oracle.

USAGE
-----
    OMP_NUM_THREADS=1 python3 -m src.collision_table.pair_oracle      # checks
Needs results/tt_bimodal_traj.npz (python3 -m src.collision_table.tt_bimodal trajectory).
"""
import argparse
import time

import numpy as np
from numba import njit

from ..physics.collide import collide, seed_collide
from .tt_bimodal import G, Kernel, TRAJ, LO, HI, KEY_TYPE, ALPHA, OMEGA, split_leaves, label


@njit
def collide_pair(xb, yb, zb, wb, xc, yc, zc, wc, b, c, bounds_list, n_groups, n_coll,
                 CX_LB, CX_UB, CY_LB, CY_UB, CZ_LB, CZ_UB, sigma_coeff_hat, omega, alpha):
    """Rate contribution of collisions between groups b and c, into every group.

    (xb, yb, zb, wb): group b's samples and maxent weights; same for c. For a
    self pair pass b == c and the same arrays twice. Returns (5, n_groups),
    rows n, px, py, pz, e -- the layout collide() returns.
    """
    out = np.zeros((5, n_groups))
    ci_cx = bounds_list[:, 0]
    cf_cx = bounds_list[:, 1]
    ci_cy = bounds_list[:, 2]
    cf_cy = bounds_list[:, 3]
    ci_cz = bounds_list[:, 4]
    cf_cz = bounds_list[:, 5]

    def clamp_and_find_group(vx, vy, vz):
        vx_c = min(max(vx, CX_LB), CX_UB)
        vy_c = min(max(vy, CY_LB), CY_UB)
        vz_c = min(max(vz, CZ_LB), CZ_UB)
        for g in range(len(ci_cx)):
            if ci_cx[g] <= vx_c <= cf_cx[g] and ci_cy[g] <= vy_c <= cf_cy[g] \
                    and ci_cz[g] <= vz_c <= cf_cz[g]:
                return g
        return 0

    nzb = np.where(wb > 1e-12)[0]
    nzc = np.where(wc > 1e-12)[0]
    if nzb.size == 0 or nzc.size == 0:
        return out
    Wb = wb[nzb].sum()
    Wc = wc[nzc].sum()
    cdf_b = np.cumsum(wb[nzb]) / Wb
    cdf_c = np.cumsum(wc[nzc]) / Wc

    u1 = np.random.uniform(0.0, 1.0, n_coll)
    u2 = np.random.uniform(0.0, 1.0, n_coll)
    i1 = nzb[np.minimum(np.searchsorted(cdf_b, u1), nzb.size - 1)]
    i2 = nzc[np.minimum(np.searchsorted(cdf_c, u2), nzc.size - 1)]
    Rf1 = np.random.uniform(0.0, 1.0, n_coll)
    Rf2 = np.random.uniform(0.0, 1.0, n_coll)

    if b == c:
        keep = i1 != i2                 # collide() drops self-collisions of a sample
        i1 = i1[keep]
        i2 = i2[keep]
        Rf1 = Rf1[keep]
        Rf2 = Rf2[keep]
    n_actual = i1.size
    if n_actual == 0:
        return out
    pref = (0.5 * Wb * Wb if b == c else Wb * Wc) / n_actual * sigma_coeff_hat

    for i in range(n_actual):
        vx1 = xb[i1[i]]
        vy1 = yb[i1[i]]
        vz1 = zb[i1[i]]
        vx2 = xc[i2[i]]
        vy2 = yc[i2[i]]
        vz2 = zc[i2[i]]

        # ---- verbatim from collide(): post-collision velocities ----
        gx = vx2 - vx1
        gy = vy2 - vy1
        gz = vz2 - vz1
        g = np.sqrt(gx**2 + gy**2 + gz**2)
        phi = 2 * np.pi * Rf1[i]
        cos_theta = 2 * Rf2[i]**(1 / alpha) - 1
        sin_theta = np.sqrt(1 - cos_theta**2)
        V_x = 0.5 * (vx1 + vx2)
        V_y = 0.5 * (vy1 + vy2)
        V_z = 0.5 * (vz1 + vz2)
        if alpha == 1.0:
            gxp = 0.5 * g * sin_theta * np.cos(phi)
            gyp = 0.5 * g * sin_theta * np.sin(phi)
            gzp = 0.5 * g * cos_theta
        else:
            g_perp = np.sqrt(gx**2 + gy**2)
            if g_perp < 1e-12:
                sgn = 1.0 if gz >= 0.0 else -1.0
                gxp = 0.5 * g * sin_theta * np.cos(phi)
                gyp = 0.5 * g * sin_theta * np.sin(phi)
                gzp = 0.5 * g * cos_theta * sgn
            else:
                gxp = 0.5 * (gx * cos_theta + (sin_theta * (g * gy * np.cos(phi) - gz * gx * np.sin(phi))) / g_perp)
                gyp = 0.5 * (gy * cos_theta - (sin_theta * (g * gx * np.cos(phi) + gz * gy * np.sin(phi))) / g_perp)
                gzp = 0.5 * (gz * cos_theta + np.sin(phi) * sin_theta * g_perp)
        vx1p = V_x - gxp
        vy1p = V_y - gyp
        vz1p = V_z - gzp
        vx2p = V_x + gxp
        vy2p = V_y + gyp
        vz2p = V_z + gzp
        # ---- end verbatim ----

        g1r = clamp_and_find_group(vx1p, vy1p, vz1p)
        g2r = clamp_and_find_group(vx2p, vy2p, vz2p)
        C = pref * g**(2 - 2 * omega)

        # Loss: pre-collision groups are b and c by construction.
        out[0, b] -= C
        out[1, b] -= C * vx1
        out[2, b] -= C * vy1
        out[3, b] -= C * vz1
        out[4, b] -= C * (vx1**2 + vy1**2 + vz1**2)
        out[0, c] -= C
        out[1, c] -= C * vx2
        out[2, c] -= C * vy2
        out[3, c] -= C * vz2
        out[4, c] -= C * (vx2**2 + vy2**2 + vz2**2)
        # Gain: wherever the post-collision velocities land.
        out[0, g1r] += C
        out[1, g1r] += C * vx1p
        out[2, g1r] += C * vy1p
        out[3, g1r] += C * vz1p
        out[4, g1r] += C * (vx1p**2 + vy1p**2 + vz1p**2)
        out[0, g2r] += C
        out[1, g2r] += C * vx2p
        out[2, g2r] += C * vy2p
        out[3, g2r] += C * vz2p
        out[4, g2r] += C * (vx2p**2 + vy2p**2 + vz2p**2)
    return out


class PairOracle:
    """(b, c, mu_b, mu_c) -> P^{bc}, shape (G, 5): rate into every group.

    Reuses tt_bimodal.Kernel for the per-group maxent fits (warm start, cold
    retry), so a pair evaluation fits only the two groups involved.
    """

    def __init__(self, leaves, n_coll):
        self.kern = Kernel(leaves, n_coll)
        self.n_coll = n_coll
        self.G = len(leaves)
        self.calls = 0
        self.fails = 0

    def fit_group(self, a, mu_a, lam0):
        bx, by, bz = self.kern.boxes[a]
        r = fit_one(mu_a, bx, by, bz, lam0)
        if r is None:
            self.fails += 1
        return r

    def pair(self, b, c, fb, fc, n_coll=None):
        """fb, fc: fit tuples (w, lam, x, y, z) of groups b and c."""
        self.calls += 1
        out = collide_pair(fb[2], fb[3], fb[4], fb[0], fc[2], fc[3], fc[4], fc[0],
                           b, c, self.kern.bounds, self.G,
                           self.n_coll if n_coll is None else n_coll,
                           LO[0], HI[0], LO[1], HI[1], LO[2], HI[2], 1.0, OMEGA, ALPHA)
        return out.T                                                     # (G, 5)

    def __call__(self, b, c, mu_b, mu_c, lam_b, lam_c, n_coll=None):
        fb = self.fit_group(b, mu_b, lam_b)
        fc = fb if b == c else self.fit_group(c, mu_c, lam_c)
        if fb is None or fc is None:
            return None
        return self.pair(b, c, fb, fc, n_coll)

    def pairs(self):
        return [(b, c) for b in range(self.G) for c in range(b, self.G)]


def fit_one(mu, bx, by, bz, lam0):
    from ..amr import fit_maxent_weights
    r = fit_maxent_weights(mu, bx, by, bz, lam0)
    if r is None:
        r = fit_maxent_weights(mu, bx, by, bz, np.zeros(5))
    return r


# --------------------------------------------------------------- checks

def check(args):
    """Four properties the pair oracle must have, on two states of the
    bimodal trajectory (the bimodal start and a mid-relaxation point).

      1. SUM    sum of pair terms == collide(), within MC error (R repeats)
      2. CONSERVATION  each pair term's group-sum of n, px, py, pz, e is 0
      3. DENSITY  P^{bc}(s mu_b, mu_c) == s P^{bc}(mu_b, mu_c) -- bilinearity.
                  Same RNG seed both sides, so it is exact up to fit tolerance.
      4. LOSS STRUCTURE  a pair only removes particles from its own groups:
                  for (0,0), group 1's n-rate is pure gain (>= 0)
    """
    T = np.load(TRAJ)
    leaves = split_leaves('maxwellian', args.spacing)
    po = PairOracle(leaves, args.n_coll)
    states = {'bimodal t=0': 0, f't={T["t"][len(T["t"]) // 4]:g}': len(T['t']) // 4}

    for name, k in states.items():
        mu, lam = T['mu'][k], T['lam'][k]
        fits = [fit_one(mu[a], *po.kern.boxes[a], lam[a]) for a in range(G)]
        print(f'\n=== {name} ===')

        # 1. sum of pairs vs collide(), both averaged over R repeats.
        t0 = time.perf_counter()
        full, summed = [], []
        per_pair = {p: [] for p in po.pairs()}
        w = np.concatenate([f[0] for f in fits])
        xs, ys, zs = (np.concatenate([f[i] for f in fits]) for i in (2, 3, 4))
        for r in range(args.R):
            full.append(np.array(collide(xs, ys, zs, w, len(w), po.kern.bounds, G, args.n_coll,
                                         LO[0], HI[0], LO[1], HI[1], LO[2], HI[2], KEY_TYPE,
                                         1.0, OMEGA, ALPHA)).T)
            s = np.zeros((G, 5))
            for (b, c) in po.pairs():
                P = po.pair(b, c, fits[b], fits[c])
                per_pair[(b, c)].append(P)
                s += P
            summed.append(s)
        full, summed = np.array(full), np.array(summed)                 # (R, G, 5)
        diff = summed.mean(0) - full.mean(0)
        se = np.sqrt(summed.var(0, ddof=1) / args.R + full.var(0, ddof=1) / args.R)
        z = diff / np.where(se > 0, se, np.inf)
        print(f'[1] sum of pairs vs collide()  ({args.R} repeats each, {time.perf_counter()-t0:.0f} s)')
        print('     ' + ' '.join(f'{label(i):>9s}' for i in range(G * 5)))
        print('  collide  ' + ' '.join(f'{v: .2e}' for v in full.mean(0).ravel()))
        print('  sum P    ' + ' '.join(f'{v: .2e}' for v in summed.mean(0).ravel()))
        print('  z-score  ' + ' '.join(f'{v: 9.2f}' for v in z.ravel()))
        print(f'  max |z| = {np.abs(z).max():.2f}   (|z| < ~3 for all 10 = consistent)')

        # 2. per-pair conservation (one call each).
        print('[2] per-pair conservation: max |sum over groups| / max |entry|')
        for p, Ps in per_pair.items():
            P = Ps[0]
            print(f'  pair {p}: {np.abs(P.sum(0)[[0, 1, 2, 3, 4]]).max() / np.abs(P).max():.1e}')

        # 3. density scaling, same seed both sides.
        print('[3] density scaling: P(s*mu_b, mu_c) / P(mu_b, mu_c) for s = 0.5, 2 (expect s)')
        for (b, c) in [(0, 1), (0, 0)]:
            for s_ in (0.5, 2.0):
                seed_collide(123)
                P1 = po(b, c, mu[b], mu[c], lam[b], lam[c])
                mb = mu[b] * s_
                mc = mb if b == c else mu[c]
                seed_collide(123)
                P2 = po(b, c, mb, mc, lam[b], lam[c])
                expect = s_ if b != c else s_ ** 2
                ratio = P2[np.abs(P1) > 1e-3 * np.abs(P1).max()] / P1[np.abs(P1) > 1e-3 * np.abs(P1).max()]
                print(f'  pair ({b},{c}) s={s_:g}: ratio {ratio.min():.6f}..{ratio.max():.6f} '
                      f'(expect {expect:g}{" = s^2, both partners scaled" if b == c else ""})')

        # 4. loss structure.
        P00 = np.mean(per_pair[(0, 0)], axis=0)
        print(f'[4] pair (0,0): group-1 n-rate {P00[1, 0]: .3e} (pure gain, expect >= 0); '
              f'group-0 n-rate {P00[0, 0]: .3e}')
        print('    pair contributions to group 0 n-rate: ' + '  '.join(
            f'{p}: {np.mean(Ps, axis=0)[0, 0]: .3e}' for p, Ps in per_pair.items()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--spacing', type=float, default=0.1)
    ap.add_argument('--n-coll', type=int, default=200000)
    ap.add_argument('--R', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    seed_collide(args.seed)
    check(args)


if __name__ == '__main__':
    main()
