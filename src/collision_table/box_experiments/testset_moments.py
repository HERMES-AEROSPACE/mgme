import sys, numpy as np, torch
from pathlib import Path as _P; HERE = _P(__file__).resolve().parent; RES = str(HERE.parent / "results"); sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE))
from joblib import Parallel, delayed
from src.collision_table import box_net as BN, box_mle as M
R = RES
src = sys.argv[1] if len(sys.argv) > 1 else 'box_net_testset.npy'
tests = np.load(f'{R}/{src}', allow_pickle=True).item()
for name, d in tests.items():
    gb, gc = BN.pair_from_features(d['f'].astype(float))
    res = Parallel(n_jobs=64)(delayed(M.suff_stats)(gb, gc, 0.7, d['pex'], d['pey'], 1_000_000, 7000 + s, 500_000) for s in range(64))
    T = sum(r[0] for r in res) / sum(r[1] for r in res)
    d['mom'] = BN.moments_TH(torch.tensor(T)[None], torch.tensor(d['pex'])[None], torch.tensor(d['pey'])[None])[0].numpy()
    print(name, d['mom'].round(4), flush=True)
np.save(f'{R}/{src}', tests, allow_pickle=True)
