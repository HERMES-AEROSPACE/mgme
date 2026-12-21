Box-pair (2-D vx,vy) gain surrogate: experiment harness.  PAUSED 2026-12-17.
Resume only once the 2-D solver exists and shows the accuracy matters.

STATUS
  Networks plateau at about 1e-2 log error per box (20x20 test boxes, cells within e^-6 of the peak, median),
  short of the per-pair fit floor of about 3e-3, and short of the slab model's accuracy.
  Ruled out as the cause: label noise (1e6 -> 1e7 samples), output form (dense Theta / low-rank / raw 160x160 grid),
  distillation targets, symmetry augmentation (exact), float32, L-BFGS.
  Cause: training budget.  Memorization reaches the floor after about 6-9k gradient visits per pair
  (10 / 100 / 1000 pairs), so the cost grows in proportion to the pair count.  300 epochs on 20k pairs: 1.2e-2 -> 8.5e-3.

BEST WEIGHTS (src/collision_table/results/)
  box_lr_r8_long.pt   low-rank R=8, 1e7 data, 300 epochs.  test e^-6 8.5e-3/0.21 (median/p99)   <- best
  box_lr_r8_1e7.pt    same, 100 epochs                     1.2e-2/0.20
  box_net_w1024.pt    dense 80x80 Theta, 1e6, 150 epochs   1.2e-2/0.19
  box_net_w1024_mom.pt  dense with an oracle moment-matched Gaussian base  9.8e-3/0.16 (needs moments at run time)
  Load with: box_lowrank.load(path) -> (net, c); density = box_lowrank.net_density(net, c, features, pex, pey, mass)
             box_net.load(path)

DATA (results/, gitignored, regenerate with make_data.py / distill_data.py)
  box_net_testset.npy       12 test pairs (8 random + disjoint/overlap/hotcold/self) with exact 20x20 labels,
                            fit1e6/fit1e8 Theta and moments.  build_testset.py -> testset_refs.py -> testset_moments.py (slow).
  box_lr_{train,val}_1e7.npz      160x160 histograms, 20k / 1k pairs x 1e7 samples        make_data.py lr 1e7
  box_net_{train,val}_1e7.npz     80x80 sufficient statistics, same pairs                 make_data.py net 1e7
  box_lr_{train,val}_distill.npz  per-pair free-fit cell probabilities (the floor)         distill_data.py train|val
  (*_1e6 versions without the suffix; same pairs, seeds train 0 / val 900000)

SCRIPTS (run from anywhere with ~/venvs/surrogate314/bin/python; paths resolve relative to this folder)
  train_lowrank.py TAG DATA [kw]    e.g.  train_lowrank.py r8_long 1e7 "epochs=300,threads=48,R=8"   (~30 s/epoch)
  train_dense.py   TAG DATA [kw]    e.g.  train_dense.py w1024 1e6 "width=1024,epochs=150,threads=48"
  eval_test_lowrank.py TAGS         12 test pairs vs exact labels (tags comma-separated, file box_lr_TAG.pt)
  eval_test_dense.py   TAGS         same for dense nets, also fit1e6/fit1e8/gauss baselines
  eval_trainpairs_lowrank.py TAGS   training pairs: NLL gap to a direct NMF fit + error vs 1e8 refs (pairs 0..7)
  eval_trainpairs_dense.py   TAGS   training/validation pairs vs 1e8 fits
  eval_finegrid.py LRTAGS GRIDTAGS  160x160 sub-cells vs 1e8 refs, train+val pairs 0..7, includes the per-pair-fit floor
  free_fit.py                       single-pair free-parameter fits (no net): shows the form reaches about 3e-3
  distill_data.py train|val [bs] [jobs]   per-pair fits for all pairs -> *_distill.npz  (~30 min on 100 jobs)
  grid_train.py TAG EPOCHS          diagnostic net with a raw 160x160 log-probability output (log-MSE on distill)
  mem_scale.py 32|64 STEPS THREADS NPAIRS BATCH TAG [WIDTH DEPTH]   memorization test -> results/box_mem_TAG.npy (default 1024 4)
  mem_score.py TAGS                 score memorization runs vs 1e8 refs (pairs 0..7)
  aug_check.py                      verifies augmented targets against fresh MC
  named_cases.py                    the 4 named test pairs (used by build_testset.py)

IF RESUMING
  1. First check whether 1e-2 matters: put box_lr_r8_long.pt into the 2-D solver and compare against MC collide.
  2. If more accuracy is needed: brute force means about 20x the 300-epoch run (days on CPU; this machine's GPU
     is a 4 GB A400 and the torch here is CPU-only).  Cheaper ideas: separate networks for regions of pair space
     (temperature ratio, overlap vs disjoint; hotcold/disjoint are the worst pairs in every run), or a GPU.
  3. Not done yet: momentum/energy totals are not constrained in the low-rank model (mass is exact).
