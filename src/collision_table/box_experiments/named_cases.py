import sys, math, numpy as np
from pathlib import Path as _P; HERE = _P(__file__).resolve().parent; RES = str(HERE.parent / "results"); sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE))
from joblib import Parallel, delayed
from src.collision_table.box_labels import BoxGroup
from src.collision_table import box_mle as M
D = RES + '/box_struct'
cases = {
 'disjoint': (BoxGroup(-3, 0, 0.3, -1, 2, 0.2, 1.0), BoxGroup(1.0, 4.0, 2.2, 0.5, 3.0, 1.5, 0.6)),
 'overlap':  (BoxGroup(-1, 1, 0.0, -1, 1, 0.0, 1.0), BoxGroup(0.0, 2.0, 0.8, -2, 0.5, -0.4, 1.3)),
 'hotcold':  (BoxGroup(-6, 0, -1.0, -4, 4, 0.0, 6.0), BoxGroup(2.0, 4.0, 3.0, -1, 1, 0.0, 0.3)),
 'self':     (BoxGroup(0.0, 1.5, 0.4, -0.5, 1.0, 0.1, 0.8), BoxGroup(0.0, 1.5, 0.4, -0.5, 1.0, 0.1, 0.8)),
}
def hist(gb, gc, xe, ye, N, seed, chunk=1_000_000):
    rng = np.random.default_rng(seed); H = np.zeros((xe.size-1, ye.size-1)); ws = 0.0
    for _ in range(N // chunk):
        v, lb = M._sample_group(rng, gb, chunk); w, lc = M._sample_group(rng, gc, chunk)
        g = np.linalg.norm(w - v, axis=1); W = np.exp(lb + lc) * g ** 0.6; V = 0.5*(v+w)
        nv = rng.standard_normal((chunk, 3)); nv /= np.linalg.norm(nv, axis=1)[:, None]
        for sg in (1, -1):
            P = V + sg*0.5*g[:, None]*nv
            h, _, _ = np.histogram2d(P[:,0], P[:,1], [xe, ye], weights=W); H += h
        ws += 2*W.sum()
    return H, ws
if __name__ == "__main__":
  for name, (gb, gc) in [(k, cases[k]) for k in ("disjoint", "self")]:
      r = np.load(f'{D}/{name}.npz'); xe, ye, Gr = r['xe'], r['ye'], r['G'][0]
      xe2, ye2 = np.clip(xe, -1e3, 1e3), np.clip(ye, -1e3, 1e3)
      out = Parallel(n_jobs=48)(delayed(hist)(gb, gc, xe2, ye2, 2_000_000, s) for s in range(48))
      H = sum(o[0] for o in out); ws = sum(o[1] for o in out)
      tot = r['Lb'][0] + r['Lc'][0]
      Hn = H / ws * tot
      print(name, 'exact total', tot, 'ref grid sum', Gr.sum(), 'MC in-grid frac', H.sum()/ws)
      m = Gr > Gr.max()*math.exp(-6)
      rel = Hn[m]/Gr[m] - 1
      print(f'  bulk cells (e^-6): MC/exact - 1: mean {rel.mean():.2e} med {np.median(rel):.2e} max|.| {np.abs(rel).max():.2e}  ({m.sum()} cells)')
      i, j = np.unravel_index(np.argmax(np.where(m, np.abs(Hn/Gr-1), 0)), Gr.shape)
      print(f'  worst ({0.5*(xe2[i]+xe2[i+1]):.2f},{0.5*(ye2[j]+ye2[j+1]):.2f}) ratio {Hn[i,j]/Gr[i,j]:.4f}')
      # marginals
      mx = Hn.sum(1)/Gr.sum(1)-1; my = Hn.sum(0)/Gr.sum(0)-1
      print('  x-marginal ratio-1 (bulk):', np.round(mx[Gr.sum(1)>Gr.sum()*1e-3], 4))
      print('  y-marginal ratio-1 (bulk):', np.round(my[Gr.sum(0)>Gr.sum()*1e-3], 4))
      print('  xe', np.round(xe2,2)); print('  ye', np.round(ye2,2))
