"""DeepONet variant of the slab gain network (experiment, compare to s192).

    python -m src.collision_table.slab_gain_don train --tag don_eq --data g2
    python -m src.collision_table.slab_gain_don score --tag don_eq

Same data, targets, normalization and loss as slab_gain_nn; only the output
head differs. Branch: MLP on the 15 pair inputs -> 2K coefficients (K for
log d0, K for log t) plus 2 biases. Trunk: MLP on per-NODE features -> K basis
values. Node j of pair i: y_ij = sum_k B_ik * T_k(phi_ij) + bias.

Trunk features of a node (8): its PAIR-FRAME position x/10, the one-hot index
of its interval (5), its canonical position within the interval in [-1, 1],
and the interval half-width h/10. x and h vary per pair (they come from the
pair's 4 sorted window edges, columns 7:11 of the input); interval and local
position are fixed per node. Without x and h the trunk would be a constant
(K, 80) matrix, i.e. just a rank-K output layer.
"""
import argparse
import os
import time

import numpy as np

from . import slab_gain_nn as G
from .slab_gain_nn import LEV_R, LT, NI, NN_, NPI, Q, RES, TN

# canonical node layout: interval index and local position in [-1, 1]
_loc = []
_int = []
for i in range(NI):
    pe = np.array([-1.0, -1 + LEV_R, 0.0, 1 - LEV_R, 1.0])
    for p in range(NPI):
        mid, half = 0.5 * (pe[p] + pe[p + 1]), 0.5 * (pe[p + 1] - pe[p])
        for t in TN:
            _loc.append(mid + half * t)
            _int.append(i)
LOC = np.array(_loc)            # (80,)
INT = np.array(_int)            # (80,)
ONEHOT = np.eye(NI)[INT]        # (80, 5)


def node_features(X):
    """(N, 80, 8) trunk features from the network input X (in_norm, features=True)."""
    e = np.sort(X[:, 7:11] * 10.0, axis=1)
    kn = np.concatenate([e[:, :1] - LT, e, e[:, 3:] + LT], 1)         # (N, 6)
    a, b = kn[:, INT], kn[:, INT + 1]                                   # (N, 80)
    h = 0.5 * (b - a)
    x = 0.5 * (a + b) + h * LOC
    N = len(X)
    return np.concatenate([(x / 10.0)[..., None], np.broadcast_to(ONEHOT, (N, NN_, NI)),
                           np.broadcast_to(LOC[:, None], (N, NN_, 1)), (h / 10.0)[..., None]], 2)


def _silu(h):
    return h / (1.0 + np.exp(-h))


def _mlp(h, Ws, bs, last_linear=True):
    for i, (W, b) in enumerate(zip(Ws, bs)):
        h = h @ W.T + b
        if i < len(Ws) - 1 or not last_linear:
            h = _silu(h)
    return h


class DONNet:
    """Numpy forward pass, same call signature as slab_gain_nn.GainNet."""

    def __init__(self, path):
        f = np.load(path)
        nb, nt = int(f['nb']), int(f['nt'])
        self.bW = [f[f'bW{i}'] for i in range(nb)]; self.bb = [f[f'bb{i}'] for i in range(nb)]
        self.tW = [f[f'tW{i}'] for i in range(nt)]; self.tb = [f[f'tb{i}'] for i in range(nt)]
        self.K = int(f['K'])
        self.bias = f['bias']
        self.y_mu, self.y_sd = f['y_mu'], f['y_sd']

    def __call__(self, X):
        B = _mlp(X, self.bW, self.bb)                                   # (N, 2K)
        T = _mlp(node_features(X), self.tW, self.tb, last_linear=False)  # (N, 80, K)
        K = self.K
        y0 = np.einsum('nk,njk->nj', B[:, :K], T) + self.bias[0]
        y1 = np.einsum('nk,njk->nj', B[:, K:], T) + self.bias[1]
        return np.concatenate([y0, y1], 1) * self.y_sd + self.y_mu


def macs(d_in, bw, bd, K, tw, td, d_t=8):
    branch = d_in * bw + (bd - 1) * bw * bw + bw * 2 * K
    trunk = d_t * tw + (td - 1) * tw * tw + tw * K
    return branch + NN_ * (trunk + 2 * K), branch, NN_ * trunk


def train(tag, data='g2', bw=128, bd=3, K=24, tw=24, td=2, epochs=300, lr=2e-3, batch=1024, seed=0, threads=32):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    f = np.load(os.path.join(RES, f'gain_nn_data_{data}.npz'))
    f = {k: f[k] for k in ('X', 'Y', 'W', 'src')}
    X, Y, W, SRC = f['X'], f['Y'], f['W'], f['src']
    good = np.isfinite(Y).all(1) & np.isfinite(X).all(1)
    X, Y, W, SRC = X[good], Y[good], W[good], SRC[good]
    tot, br, tr = macs(X.shape[1], bw, bd, K, tw, td)
    print(f'{tag}: branch {bd}x{bw} -> 2x{K}, trunk {td}x{tw} -> {K}; MACs/pair {tot} (branch {br}, trunk {tr}); '
          f's192 = {15 * 192 + 3 * 192 ** 2 + 192 * 160}', flush=True)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))           # same split as slab_gain_nn.train (same seed, same order)
    nv = len(X) // 20
    vi, ti = perm[:nv], perm[nv:]
    y_mu = (Y[ti] * W[ti]).sum(0) / np.maximum(W[ti].sum(0), 1e-9)
    y_sd = np.sqrt((W[ti] * (Y[ti] - y_mu) ** 2).sum(0) / np.maximum(W[ti].sum(0), 1e-9)) + 1e-3
    Yn = ((Y - y_mu) / y_sd).astype(np.float32)
    PHI = node_features(X).astype(np.float32)                            # (N, 80, 8)

    def mlp(d_in, width, depth, d_out, final_act):
        layers = []
        for _ in range(depth):
            layers += [torch.nn.Linear(d_in, width), torch.nn.SiLU()]
            d_in = width
        layers.append(torch.nn.Linear(d_in, d_out))
        if final_act:
            layers.append(torch.nn.SiLU())
        return torch.nn.Sequential(*layers)

    branch = mlp(X.shape[1], bw, bd, 2 * K, False)
    trunk = mlp(PHI.shape[2], tw, td, K, True)
    bias = torch.nn.Parameter(torch.zeros(2))
    params = list(branch.parameters()) + list(trunk.parameters()) + [bias]

    def net(xb, pb):
        B = branch(xb)
        T = trunk(pb)
        y0 = torch.einsum('nk,njk->nj', B[:, :K], T) + bias[0]
        y1 = torch.einsum('nk,njk->nj', B[:, K:], T) + bias[1]
        return torch.cat([y0, y1], 1)

    opt = torch.optim.Adam(params, lr=lr)
    steps = epochs * int(np.ceil(len(ti) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    Xt, Pt, Yt, Wt = map(torch.from_numpy, (X.astype(np.float32), PHI, Yn, W.astype(np.float32)))
    sd_t = torch.from_numpy(y_sd.astype(np.float32))

    def loss_fn(idx):
        r = (net(Xt[idx], Pt[idx]) - Yt[idx]) * sd_t
        return (Wt[idx] * r ** 2).mean()

    t0 = time.perf_counter()
    for ep in range(epochs):
        p = torch.from_numpy(rng.permutation(ti))
        for k in range(0, len(p), batch):
            opt.zero_grad()
            l = loss_fn(p[k:k + batch])
            l.backward()
            opt.step()
            sched.step()
        if ep % 20 == 0 or ep == epochs - 1:
            with torch.no_grad():
                vt = torch.from_numpy(vi)
                pred = net(Xt[vt], Pt[vt]).numpy()
                vl = loss_fn(vt).item()
            err = np.abs((pred - Yn[vi]) * y_sd) * (W[vi] > 0.5)
            real = SRC[vi] == 0
            er = err[real][W[vi][real] > 0.5]
            print(f'ep {ep:4d}  val rms log-err {np.sqrt(vl):.2e}  max |log err| d0 {err[:, :NN_].max():.2e} '
                  f't {err[:, NN_:].max():.2e}  p99 {np.quantile(err.max(1), .99):.2e} | real pairs: median {np.median(er):.1e} '
                  f'p99 {np.quantile(er, .99):.1e}  {time.perf_counter() - t0:.0f} s', flush=True)
    res = {'nb': np.array(bd + 1), 'nt': np.array(td + 1), 'K': np.array(K), 'bias': bias.detach().numpy().astype(float),
           'y_mu': y_mu, 'y_sd': y_sd, 'macs': np.array(tot)}
    for name, seq in (('b', branch), ('t', trunk)):
        i = 0
        for l in seq:
            if isinstance(l, torch.nn.Linear):
                res[f'{name}W{i}'] = l.weight.detach().numpy().astype(float)
                res[f'{name}b{i}'] = l.bias.detach().numpy().astype(float)
                i += 1
    np.savez(os.path.join(RES, f'gain_nn_{tag}.npz'), **res)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['train', 'score', 'macs'])
    ap.add_argument('--tag', required=True)
    ap.add_argument('--data', default='g2')
    ap.add_argument('--bw', type=int, default=128)
    ap.add_argument('--bd', type=int, default=3)
    ap.add_argument('--K', type=int, default=24)
    ap.add_argument('--tw', type=int, default=24)
    ap.add_argument('--td', type=int, default=2)
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--threads', type=int, default=32)
    ap.add_argument('--omega', type=float, default=0.7)
    a = ap.parse_args(argv)
    if a.cmd == 'macs':
        print(macs(15, a.bw, a.bd, a.K, a.tw, a.td))
    elif a.cmd == 'train':
        train(a.tag, data=a.data, bw=a.bw, bd=a.bd, K=a.K, tw=a.tw, td=a.td, epochs=a.epochs, threads=a.threads)
    else:
        G.GainNet = DONNet          # score() loads the model through this name
        G.score(a.tag, omega=a.omega)


if __name__ == '__main__':
    main()
