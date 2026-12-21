"""Train the dense 80x80-Theta box net (box_net).
usage: python train_dense.py TAG DATA [kwargs]
  DATA = 1e7 or 1e6; kwargs to box_net.train, e.g. "width=1024,epochs=150,threads=48" (+use_mom=True / sorted_edges=True)"""
import sys
from pathlib import Path as _P; HERE = _P(__file__).resolve().parent; RES = str(HERE.parent / "results"); sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE))
from src.collision_table import box_net as BN
tag, data = sys.argv[1], sys.argv[2]; kw = eval('dict(' + (sys.argv[3] if len(sys.argv) > 3 else '') + ')')
suf = {'1e6': '', '1e7': '_1e7'}[data]
BN.train([f'{RES}/box_net_train{suf}.npz'], f'{RES}/box_net_val{suf}.npz', f'{RES}/box_net_{tag}.pt', log=lambda s: print(s, flush=True), **kw)
