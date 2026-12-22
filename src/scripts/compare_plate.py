"""Compare flat-plate runs (drivers/boltzmann_2d --plate) on their time averages.

    python -m src.scripts.compare_plate REF_DIR RUN_DIR [RUN_DIR ...]

Per run: drag coefficient of one side (with the spread of its history over the
averaging window), drag relative to free-molecular, and against REF the
largest and rms differences of the surface shear and of the n, ux, uy, T
fields (velocities in units of the freestream speed).
"""
import json
import os
import sys

import numpy as np

from ..drivers.boltzmann_2d import plate_free_molecular, plate_surface


def load(d):
    cfg = json.load(open(os.path.join(d, 'config.json')))
    a = np.load(os.path.join(d, 'average.npz'))
    h = np.load(os.path.join(d, 'history.npz'))
    t = a['U'].sum(axis=2)
    n = t[..., 0]
    ux, uy, uz = (t[..., q] / n for q in (1, 2, 3))
    T = 2.0 * (t[..., 4] / n - ux ** 2 - uy ** 2 - uz ** 2) / 3.0
    uinf = cfg['PLATE']['u']
    cd = h['Cd'][h['t'] >= cfg['SIMULATION_PARAMS']['t_avg']]
    return dict(cfg=cfg, surf=plate_surface(cfg, a['y-'], a['xc']), n_avg=int(a['n']), t=float(h['t'][-1]), cd=cd,
                fields=dict(n=n, ux=ux / uinf, uy=uy / uinf, T=T))


def main(dirs):
    runs = {d: load(d) for d in dirs}
    ref = runs[dirs[0]]
    for d, r in runs.items():
        fm = plate_free_molecular(r['cfg'])['Cd']
        print(f"{d}\n  t {r['t']:.1f}, {r['n_avg']} averaged steps: Cd {r['surf']['Cd']:.4f} "
              f"(history sd {r['cd'].std():.4f}, drift over the window {r['cd'][-1] - r['cd'][0]:+.4f}), Cd / free-molecular {r['surf']['Cd'] / fm:.4f}")
        print('  Cf(x):', np.round(r['surf']['Cf'], 4))
        if r is ref:
            continue
        dcf = r['surf']['Cf'] - ref['surf']['Cf']
        print(f"  vs ref: Cd {100 * (r['surf']['Cd'] / ref['surf']['Cd'] - 1):+.2f}%, Cf max {100 * np.abs(dcf).max() / ref['surf']['Cd']:.2f}% of mean")
        for k, v in r['fields'].items():
            e = v - ref['fields'][k]
            print(f"    {k:2s} max {np.abs(e).max():.2e}  rms {np.sqrt((e ** 2).mean()):.2e}  mean {e.mean():+.2e}")


if __name__ == '__main__':
    main(sys.argv[1:])
