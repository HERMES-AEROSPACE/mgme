"""Score low-rank nets on the 12 test pairs (20x20 boxes vs exact labels), same metric as box_net_eval."""
import sys, math, numpy as np, warnings; warnings.filterwarnings('ignore')
from pathlib import Path as _P; HERE = _P(__file__).resolve().parent; RES = str(HERE.parent / "results"); sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE))
from src.collision_table import box_lowrank as LR
R_ = RES
tests = np.load(f'{R_}/box_net_testset.npy', allow_pickle=True).item()
tags = sys.argv[1].split(',')
nets = {t: LR.load(f'{R_}/box_lr_{t}.pt') for t in tags}
agg = {}
for name, d in tests.items():
    mass = d['Lb'][0] + d['Lc'][0]; G = d['G'][0]; line = []
    for t, (net, c) in nets.items():
        C = LR.net_density(net, c, d['f'], d['pex'], d['pey'], mass).cell_integrals(d['xe'], d['ye'])
        s = []
        for lev in (6, 10):
            m = G > G.max() * math.exp(-lev)
            e = np.abs(np.log(np.maximum(C[m], 1e-300) / G[m])); agg.setdefault((t, lev), []).append(e)
            s.append(f'{np.median(e):.1e}/{np.quantile(e, .99):.1e}')
        line.append(f'{t} {s[0]} {s[1]} tot {C.sum() / G.sum():.5f}')
    print(f'{name:8s} | ' + ' | '.join(line), flush=True)
for t in tags:
    print(f'POOLED {t}: ' + '  '.join(f'e^-{lev} {np.median(np.concatenate(agg[(t, lev)])):.1e}/{np.quantile(np.concatenate(agg[(t, lev)]), .99):.1e}' for lev in (6, 10)))
