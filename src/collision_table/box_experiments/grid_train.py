"""Diagnostic: MLP -> 160x160 log cell probabilities DIRECTLY (no low-rank parametrization),
trained by log-MSE on distilled per-pair fits. Same trunk/augment/schedule as box_lowrank.train."""
import sys, math, numpy as np, torch
from pathlib import Path as _P; HERE = _P(__file__).resolve().parent; RES = str(HERE.parent / "results"); sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE))
from src.collision_table import box_lowrank as LR, box_net as BN
R_ = RES
NC = 160

def make_net(width=1024, depth=4):
    nn = torch.nn; L, d = [], 13
    for _ in range(depth): L += [nn.Linear(d, width), nn.SiLU()]; d = width
    head = nn.Linear(d, NC * NC)
    with torch.no_grad(): head.weight.mul_(0.01); head.bias.zero_()
    return nn.Sequential(*L, head)

def base(pe):                                   # Gaussian base on sub-cell centres + log width
    ce = torch.tensor(np.stack([LR.subcell_edges(p.numpy(), 8) for p in pe]))
    c = 0.5 * (ce[:, 1:] + ce[:, :-1]); w = (ce[:, 1:] - ce[:, :-1]).clamp_min(1e-300)
    return -0.5 * c ** 2 + torch.log(w)

def logq(net, X, PX, PY, xmu, xsd):
    Z = net(((X - xmu) / xsd).float()).double().reshape(-1, NC, NC)
    Z = Z + base(PX)[:, :, None] + base(PY)[:, None, :]
    return torch.log_softmax(Z.reshape(Z.shape[0], -1), 1).reshape(-1, NC, NC)

def lossf(lq, P, floor=10.0):
    lp = torch.log(P.clamp_min(1e-300)); m = (lp > lp.amax((1, 2), keepdim=True) - floor).double()
    return (m * (lq - lp) ** 2).sum((1, 2)) / m.sum((1, 2))

if __name__ == '__main__':
    tag = sys.argv[1]; epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    torch.set_num_threads(48); torch.manual_seed(0); gen = torch.Generator().manual_seed(0)
    d = np.load(f'{R_}/box_lr_train_distill.npz'); v = np.load(f'{R_}/box_lr_val_distill.npz')
    X, H, PX, PY = (torch.tensor(d[k]) for k in ('X', 'H', 'PX', 'PY'))
    Xv, Hv, PXv, PYv = (torch.tensor(v[k]) for k in ('X', 'H', 'PX', 'PY')); Hv = Hv.double()
    n = X.shape[0]; xmu = torch.zeros(13); xsd = torch.ones(13) * 1.5; xsd[12] = 2.0
    net = make_net(); lr, batch = 1e-3, 32
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * math.ceil(n / batch), pct_start=0.05)
    best = (math.inf, None)
    for ep in range(epochs):
        net.train(); idx = torch.randperm(n, generator=gen); tot = 0.0
        for i in range(0, n, batch):
            j = idx[i:i + batch]
            xb, hb, pxb, pyb = BN._augment(X[j], H[j], PX[j], PY[j], gen)
            L = lossf(logq(net, xb, pxb, pyb, xmu, xsd), hb.double()).mean()
            opt.zero_grad(); L.backward(); opt.step(); sched.step(); tot += float(L) * len(j)
        net.eval()
        with torch.no_grad():
            vl = sum(float(lossf(logq(net, Xv[i:i+64], PXv[i:i+64], PYv[i:i+64], xmu, xsd), Hv[i:i+64]).sum()) for i in range(0, Xv.shape[0], 64)) / Xv.shape[0]
        if vl < best[0]: best = (vl, {k: t.clone() for k, t in net.state_dict().items()})
        print(f'epoch {ep:3d}  train {tot / n:.6f}  val {vl:.6f}', flush=True)
    torch.save(dict(state=best[1], xmu=xmu, xsd=xsd, val=best[0]), f'{R_}/grid_{tag}.pt')
