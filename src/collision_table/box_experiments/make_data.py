"""Regenerate training/validation data (same pairs every time: train seed0=0, val seed0=900000).
usage: python make_data.py lr|net 1e6|1e7
  lr  -> box_lr_{train,val}[_1e7].npz  (160x160 binned histograms, NSUB=8)   1e7: ~1 h on 128 jobs
  net -> box_net_{train,val}[_1e7].npz (80x80 sufficient statistics)        1e7: ~1.5 h
Distillation targets (per-pair fits of the 1e7 lr data) come from distill_data.py."""
import sys, time
from pathlib import Path as _P; HERE = _P(__file__).resolve().parent; RES = str(HERE.parent / "results"); sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE))
from src.collision_table import box_lowrank as LR, box_net as BN
which, n = sys.argv[1], sys.argv[2]; N = {'1e6': 1_000_000, '1e7': 10_000_000}[n]; suf = '' if n == '1e6' else '_1e7'
mod = LR if which == 'lr' else BN; t0 = time.perf_counter()
mod.make_data(f'{RES}/box_{which}_val{suf}.npz', 1000, N, seed0=900_000, jobs=128, per_job=16)
print('val', time.perf_counter() - t0, flush=True)
mod.make_data(f'{RES}/box_{which}_train{suf}.npz', 20000, N, seed0=0, jobs=128, per_job=40)
print('train', time.perf_counter() - t0, flush=True)
