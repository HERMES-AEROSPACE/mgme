# Experiments that are no longer in the code

What was tried for the collision operator (and a few side studies), what came
out, and why it was dropped. Everything here can be read or run again from the
git tag **`pre-cleanup-2026-12-22`**:

```bash
git worktree add ../mgme_old pre-cleanup-2026-12-22     # the whole old tree, next to this one
git show pre-cleanup-2026-12-22:src/collision_table/slab_pair_tt.py
```

Paths below are relative to `src/collision_table/` unless they say otherwise.
Networks and training sets were deleted, except where the tag holds them
(`results/gain_nn_{g2,g2s2,s192,s256,s256d3,s256s2}.npz`,
`results/shock_Ma3_7g_*`); the score tables are in
`results/old_scores_2026-12-22.tar.gz` (local, not in git). Run scripts inside
`simulation_data_*/` from before this date use the old options and need the tag.

What stayed: Monte Carlo `collide()`; the equilibrium-exact slab network
(`slab_fast`, trained by `slab_delta`); the per-pair cubic rates with a low-rank
gain (`box_poly`, `box_poly_lowrank`), taught by the box network (`box_delta`,
trained by `box_teacher`).

"Thickness" is the inverse shock thickness 1/delta relative to DSMC. Its own
scatter is about 0.5% per run.

## Surrogates of the whole collision term

| Tried | Scripts | Result | Why dropped |
|---|---|---|---|
| Moments -> rates regression, tensor trains (TT), 2 groups | `tt_bimodal`, `tt_slices`, `tt_equilibrium` | TT-cross fails on Monte Carlo data (it interpolates the noise); regression works, rank 2 reaches the noise of one `collide()` call | Superseded by pairs |
| Pair decomposition: rate = sum over pairs of a function of the two groups | `pair_oracle`, `pair_fit`, `mg_surrogate`, `animate_relaxation` | Exact. Quadratic fits per pair match or beat pair TTs at G = 3, 4, 5; ~1000x faster than fits + `collide()` at G = 3-4 | The idea lives on in `box_poly`. TT only won once (Mach 9 Mott-Smith, one seed) |
| Structure of the pair gain | `pair_structure`, `pair_basis_mu`, `pair_lowrank_out` | Pairs cannot be cut off by distance. The loss is analytic; the gain is low-rank: physical rank at 3% error 7/10/13 for G = 8/16/32 | Led to `box_poly_lowrank` |
| Per-pair cubic for one fixed shock partition | `shock_pair`, `src/physics/collide_surrogate.py`, `boltzmann_shock` options `collision_model`, `surrogate_model` | Ma3, 7 groups, 1 core: 26 s, against 407 s for DSMC and 4751 s for Monte Carlo. At 12 groups it equals the n_coll -> infinity limit of Monte Carlo within ~0.1% | One training set per Mach and partition, taken from Monte Carlo runs of the same shock |

Lessons: a rate polynomial must be positive for groups that only receive
(a slightly negative gain trapped a light group in an unfittable state; a
log-link fit cured it). Low-noise training states cover too little and the run
blows up. joblib workers re-read the config, so pass the velocity domain
explicitly. Check errors per group, not per cell: cell totals hide tail groups.

## 1-D slab networks (one model for any slab partition)

| Tried | Scripts | Result | Why dropped |
|---|---|---|---|
| Pair TT with cumulative output | `slab_pair_tt`, `slab_tt_equilibrium` | Cell error ~1e-3, but the wrong equilibrium (tau_xx/p ~ 1e-2) and tail slabs became unrealizable | A tail slab's gain is a small difference of large numbers |
| Networks for log density (`g1`, `g2`, `s128`-`s256`, ...) | `slab_gain_nn` (its train/score/relax parts), `slab_shock --fast --model s192` | s192: 187 s for the Ma3 7-group shock, thickness within 0.03 points of exact labels | Not exact at equilibrium: tau_xx/p -2e-2 at 2 groups, -7e-3 at 4 |
| DeepONet | `slab_gain_don` | At equal cost 4-5x worse than s192 (median error 2.5e-3 against 4.8e-4); 8x the cost to match it | The plain network is already a DeepONet with a fixed, well-chosen trunk |
| Subtracting the network's own rate at the Maxwellian afterwards | `slab_eq_sub` | Exact at equilibrium, but 5-10x worse far from it | Equilibrium has to be built into the model, which `slab_delta` does |
| Fine-tuning on the rate error ("Delta loss") | second stage of `slab_delta.train2` | Never improved on plain regression of the node values | Removed from the trainer |
| Widths 192, 384, 512 of the final form | `slab_delta` | 256 wide, 1000 epochs, with important Maxwellian pairs drawn more often, beat 512 wide at 200 epochs | 256 is the one in use |

Settings that became fixed in `slab_shock` / `slab_fast`: single precision,
series for small arguments, 6-point loss quadrature, the loss table
(`slab_mtable`), tail cut 40, quiet threshold 3e-3 (3e-4 is exact but saves
little, 1e-2 is wrong), condensing threshold 3e-3 with width limit 1.2. The erf
initial condition and the other limiters only served the grid study: Rusanov and
upwind fluxes agree on the thickness by 601 cells.

## 2-D box networks

| Tried | Scripts | Result | Why dropped |
|---|---|---|---|
| Exact labels by quadrature | `box_labels` | Right to ~1e-4, but 8-40 core-hours per pair | Too dear for training; losses alone are cheap (`box_fast.pair_loss`) |
| Compressing that quadrature onto a (Vx, Vy, r) grid | `box_labels.pair_labels_fast` | Square-root kinks: error falls only as h^1.6 | Do not retry without edge-aligned grids |
| Density of one pair by maximum likelihood on samples | `box_mle` | Works, no labels needed; rank-8 separable form is as good as the full one | Basis of today's teacher |
| One network for all pairs, dense and low-rank output | `box_net`, `box_lowrank`, `box_experiments/train_*` | Test error stalls at ~1e-2 (best 8.5e-3) against 3e-3 for a fit per pair | See the next two rows |
| Why it stalls: more samples, distillation, memorizing 10-1000 pairs, width scan | `box_experiments/{distill_data,mem_scale,mem_score,grid_train,free_fit,aug_check}` | Not sample noise, not the output form, not width down to 512. A pair needs ~6000-9000 visits whatever the size of the set, so training cost is linear in pairs | |
| That network as the solver's operator | `box_fast.BoxRates`, `boltzmann_2d --collisions box` | n and p close to Monte Carlo; energy weak (vz was not learned); false stress at equilibrium (tau_zz/p -3e-3); tail groups ran away until large momentum shifts were rejected | Replaced by the equilibrium-exact pair of networks |
| Equilibrium-exact network called directly by the solver | `box_delta`, `boltzmann_2d --box-model` | Correct, but 110-130 ms per cell at 16 groups on one core, dearer than Monte Carlo | Now only the teacher of the cubic rates. `box_delta_long512` and `box_delta_long` are longer trainings that were never scored; both are kept |
| Rate linearized about the cell Maxwellian | `box_linear`, `--box-linear` | Fine near equilibrium, with a switch to the full rate elsewhere | The cubic covers both |
| Degrees 2 and 4 of the pair polynomial | `box_poly`, `--box-poly DEGREE` | Worst cell 3-5% / 0.5-2% / 0.3-0.7% for degree 2 / 3 / 4; degree 4 costs twice as much and moves the oblique-shock thickness by 0.4% | Runs use degree 3 |

## Monte Carlo cost and noise

| Study | Scripts | Result |
|---|---|---|
| Noise per step and at steady state | `noise_scaling`, `steady_noise` | Per-step mass noise = nu dt / sqrt(n_coll p_group), confirmed to ~3%; steady noise = 2.25x that. The lightest group sets n_coll |
| `collide()` against group count | `time_collide`, `fast_lookup` | ~500 ns per collision; the group search dominated above ~64 groups. The constant-time lookup is now in `physics/collide.py` |
| Labels against an independent oracle | `check_slab_labels` | Bobylev's omega = 1 solution matched to 1e-8. The Monte Carlo and closed-form checks are in `tests/test_slab_labels.py` |

## Other removed scripts

- `diagnostics/tau_xx/`: traced the shock's downstream density deficit to
  end-point nodes in the sample grid, which gave a false tau_xx. Fixed with
  midpoint nodes and n_sigma = 4 (Ma3 deficit -1.50% -> +0.03%).
- `src/scripts/compare_warmstart.py`: compared warm starts of the old `invert`
  fit in 0-D; `fit_maxent_weights` replaced it.
- `src/scripts/dist_movie.py` (an empty stub) and `plot_test_cases`.
