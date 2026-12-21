"""Memorize 10 training pairs (no augmentation), full batch, long schedule; float32 vs float64,
then LBFGS polish. NLL gap vs per-pair free fit (fit_nll) + 20x20 error vs 1e8 refs (pairs 0..7)."""
import sys, math, time, numpy as np, torch, warnings; warnings.filterwarnings('ignore')
from pathlib import Path as _P; HERE = _P(__file__).resolve().parent; RES = str(HERE.parent / "results"); sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE))
from src.collision_table import box_lowrank as LR, box_net as BN, box_mle as M
LR.NSUB = 8; Rk = 8; NPR = int(sys.argv[4]); BS = int(sys.argv[5]); TAG = sys.argv[6]
WIDTH = int(sys.argv[7]) if len(sys.argv) > 7 else 1024; DEPTH = int(sys.argv[8]) if len(sys.argv) > 8 else 4
R_ = RES
dt = torch.float64 if sys.argv[1] == '64' else torch.float32
steps = int(sys.argv[2]); torch.set_num_threads(int(sys.argv[3])); torch.manual_seed(0)
d = np.load(f'{R_}/box_lr_train_1e7.npz', mmap_mode='r'); dd = np.load(f'{R_}/box_lr_train_distill.npz', mmap_mode='r')
X = torch.tensor(np.array(d['X'][:NPR])); H = torch.tensor(np.array(d['H'][:NPR])).double(); P = H / H.sum((1, 2), keepdim=True)
PX, PY = torch.tensor(np.array(d['PX'][:NPR])), torch.tensor(np.array(d['PY'][:NPR]))
fit_nll = torch.tensor(np.array(dd['fit_nll'][:NPR]))
xsd = torch.ones(13) * 1.5; xsd[12] = 2.0
net = LR.make_net(Rk, WIDTH, DEPTH).to(dt)
Ls, ws = LR.subcell_consts(8)
s = torch.tensor(LR.base_widths(Rk), dtype=torch.float64); xn, yn = BN._nodes(PX), BN._nodes(PY)
def params(j=slice(None)):
    Z = net((X[j] / xsd).to(dt)).double(); B = Z.shape[0]
    la = Z[:, :Rk]; tx = Z[:, Rk:Rk + Rk * BN.NN].reshape(B, Rk, BN.NN); ty = Z[:, Rk + Rk * BN.NN:].reshape(B, Rk, BN.NN)
    return la, tx - 0.5 * xn[j][:, None, :] ** 2 / s[None, :, None] ** 2, ty - 0.5 * yn[j][:, None, :] ** 2 / s[None, :, None] ** 2
def nll(j=slice(None)):
    la, tx, ty = params(j)
    lx = LR.log_cell_integrals(tx, PX[j], Ls, ws, 8); ly = LR.log_cell_integrals(ty, PY[j], Ls, ws, 8)
    lx = lx - torch.logsumexp(lx, 2, keepdim=True); ly = ly - torch.logsumexp(ly, 2, keepdim=True)
    return LR.binned_nll(LR.mixture_logq(la - torch.logsumexp(la, 1, keepdim=True), lx, ly), P[j])
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.05)
t = time.time()
for i in range(steps):
    j = torch.randperm(NPR)[:BS] if BS < NPR else slice(None)
    opt.zero_grad(); L = nll(j); L.sum().backward(); opt.step(); sch.step()
    if i % (steps // 20) == 0 or i == steps - 1:
        with torch.no_grad(): g = torch.cat([nll(torch.arange(a, min(a + 100, NPR))) for a in range(0, NPR, 100)]) - fit_nll
        print(f'step {i:6d}  gap median {g.median():.2e} max {g.max():.2e}  ({time.time() - t:.0f}s)', flush=True)
def snap():
    with torch.no_grad():
        la, tx, ty = params()
    return [(torch.softmax(la[k], 0).numpy(), tx[k].numpy(), ty[k].numpy()) for k in range(8)]
s_adam = snap()
np.save(f'{RES}/box_mem_{TAG}.npy', dict(adam=s_adam), allow_pickle=True)
