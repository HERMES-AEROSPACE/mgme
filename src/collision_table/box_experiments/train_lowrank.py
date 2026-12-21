"""Train the low-rank (corner) box net.
usage: python train_lowrank.py TAG DATA [kwargs]
  DATA = 1e7 (box_lr_{train,val}_1e7.npz), 1e6 (box_lr_{train,val}.npz) or distill (box_lr_*_distill.npz)
  kwargs go to box_lowrank.train, e.g. "epochs=300,threads=48,R=8"  (best model: r8_long = 1e7, that line)
  distill + "objective='logmse'" trains on squared log error instead of likelihood."""
import sys
from pathlib import Path as _P; HERE = _P(__file__).resolve().parent; RES = str(HERE.parent / "results"); sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE))
from src.collision_table import box_lowrank as LR
tag, data = sys.argv[1], sys.argv[2]; kw = eval('dict(' + (sys.argv[3] if len(sys.argv) > 3 else '') + ')')
suf = {'1e6': '', '1e7': '_1e7', 'distill': '_distill'}[data]
LR.train(f'{RES}/box_lr_train{suf}.npz', f'{RES}/box_lr_val{suf}.npz', f'{RES}/box_lr_{tag}.pt', log=lambda s: print(s, flush=True), **kw)
