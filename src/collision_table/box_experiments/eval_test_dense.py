import sys, math, numpy as np
from pathlib import Path as _P; HERE = _P(__file__).resolve().parent; RES = str(HERE.parent / "results"); sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE))
from src.collision_table import box_net as BN, box_mle as M
R = RES
tags = sys.argv[1].split(','); src = sys.argv[2] if len(sys.argv) > 2 else 'box_net_testset.npy'
tests = np.load(f'{R}/{src}', allow_pickle=True).item()
nets = {t: BN.load(f'{R}/box_net_{t}.pt') for t in tags}
agg = {}
for name, d in tests.items():
    mass = d['Lb'][0] + d['Lc'][0]; G = d['G'][0]
    area = np.outer(np.diff(d['xe']), np.diff(d['ye'])); dr = G / area
    import torch
    thetas = {'fit1e6': d['fit1e6'], 'fit1e8': d['fit1e8'], 'gauss': BN.base_theta(torch.tensor(d['pex'])[None], torch.tensor(d['pey'])[None], torch.tensor(d['mom'])[None])[0].numpy()}
    for t, (net, xmu, xsd) in nets.items():
        thetas['net:' + t] = BN.net_theta(net, xmu, xsd, d['f'], d['pex'], d['pey'], d['mom'])
    line = []
    for k, Th in thetas.items():
        dm = BN.pair_density(Th, d['pex'], d['pey'], mass).cell_integrals(d['xe'], d['ye']) / area
        s = []
        for lev in (6, 10):
            m = dr > dr.max() * math.exp(-lev)
            e = np.abs(np.log(np.maximum(dm[m], 1e-300) / dr[m]))
            s.append(f'{np.median(e):.1e}/{np.quantile(e, .99):.1e}')
            agg.setdefault((k, lev), []).append(e)
        line.append(f'{k} ' + ' '.join(s))
    print(f'{name:9s} | ' + ' | '.join(line), flush=True)
print('ALL (cells pooled), median/p99 within e^-6 and e^-10:')
for k in thetas:
    print(f'  {k:14s} ' + '  '.join(f'e^-{lev}: {np.median(np.concatenate(agg[(k, lev)])):.1e}/{np.quantile(np.concatenate(agg[(k, lev)]), .99):.1e}' for lev in (6, 10)))
