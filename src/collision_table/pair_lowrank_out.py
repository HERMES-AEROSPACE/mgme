"""Pair surrogates with a shared r-dim OUTPUT basis vs one model per output.

Per pair the 5G outputs are written y = c(x) V^T with V the top-r right singular
vectors of that pair's training outputs; only the r coefficients c(x) are fitted
(quadratic LSQ or functional TT). Same conservation projection as Pairs. Scored on
the SAME validation sets as mg_surrogate.stage_score: err / noise (1.0 = one
oracle call's own error, below 1 = denoising).

    OMP_NUM_THREADS=1 python3 -m src.collision_table.pair_lowrank_out --tag mott_smith_G5
"""
import argparse
import time
from types import SimpleNamespace

import numpy as np

from .mg_surrogate import Box, Pairs, TTModel, path, rms
from .tt_bimodal import PolySurrogate


class LowRank:
    def __init__(self, make, r):
        self.make, self.r = make, r

    def fit(self, X, Y):
        self.mean = Y.mean(0)
        _, _, Vt = np.linalg.svd(Y - self.mean, full_matrices=False)
        self.V = Vt[:self.r]
        C = (Y - self.mean) @ self.V.T
        self.m = self.make().fit(X, C)
        return self

    def __call__(self, X):
        return self.m(X) @ self.V + self.mean


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='mott_smith_G5')
    ap.add_argument('--ranks', type=int, nargs='+', default=[2, 4, 6, 8, 12, 25])
    ap.add_argument('--tt-ranks', type=int, nargs='+', default=[4])
    ap.add_argument('--tt-out-ranks', type=int, nargs='+', default=[6, 10])
    ap.add_argument('--nswp', type=int, default=20)
    a = ap.parse_args(argv)
    args = SimpleNamespace(tag=a.tag, ic='', G=0, margin=0.1, delta=0.1)
    S = np.load(path(args, 'samples.npz'))
    box = Box(args)
    G = box.G
    X, Yp = S['X'], S['Yp']
    print(f'{a.tag}: G={G}, {len(X)} training points, {G * (G + 1) // 2} pairs, {5 * G} outputs/pair')
    val = {}
    for tag, k in [('box', 'a'), ('trajectory', 'b')]:
        ref, one = S['ref_' + k], S['one_' + k]
        val[tag] = (S['X' + k], ref, rms(one - ref) * np.sqrt(int(S['R']) / (int(S['R']) - 1)))

    def run(name, make, nmod):
        t0 = time.perf_counter()
        m = Pairs(make, G, box.s).fit(X, Yp)
        dt = time.perf_counter() - t0
        e = {t: rms(m(Xv) - ref) / nz for t, (Xv, ref, nz) in val.items()}
        print(f'  {name:26s} models/pair {nmod:3d}  fit {dt:6.1f} s   err/noise  box {e["box"]:.3f}  traj {e["trajectory"]:.3f}', flush=True)

    print('quadratic coefficients:')
    for r in a.ranks:
        if r == 5 * G:
            run('per-output (full)', lambda: PolySurrogate(2), 5 * G)
        else:
            run(f'shared basis r={r}', (lambda r=r: LowRank(lambda: PolySurrogate(2), r)), r)
    for tr in a.tt_ranks:
        print(f'TT rank {tr} coefficients:')
        for r in a.tt_out_ranks:
            run(f'shared basis r={r}', (lambda r=r, tr=tr: LowRank(lambda: TTModel(4, tr, a.nswp, 0), r)), r)


if __name__ == '__main__':
    main()
