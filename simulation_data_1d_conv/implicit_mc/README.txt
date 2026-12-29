Implicit Monte Carlo shock, prototype (2026-12-28). Ma 3, fixed 189-group partition of amr_3x3/M3, n_coll 1e5, start = cosine ramp.
Run:   python simulation_data_1d_conv/implicit_mc/implicit_mc.py --out DIR --steps 100 --k0 20 --power .7
Score: python simulation_data_1d_conv/amr_3x3/score.py 3 DIR        Profiles against the explicit run: compare.py
Slope error vs SPARTA: s1 s2 s3 (100 steps) +0.39 +0.39 +0.51, long (240 steps) +0.30; explicit +0.15 (1e5), +0.25 (4e5).
Needed to be stable: (1) loss control variate (mc_cv), (2) updates kept symmetric in vy, vz, (3) Dbar carried along with the shock.
A, B, C: before (2), blow up. A2, B2: before (3), wrong slope. ramp1: before (1). D3, E3, F3: first good runs (F3 starts from the explicit state).
Not done: AMR, other Mach numbers, start without the explicit run's partition.
Offset test (100 steps each, slope error %): n4e5_1..3 (ramp, 4e5) +0.23 +0.29 +0.35; ref_1..3 (explicit state, 1e5) +0.28 +0.17 +0.11.
So no sign of a bias in the scheme; ramp runs at 1e5 (+0.43 mean) keep a remnant of the noisy transient that shrinks with samples or steps.
AMR version: implicit_amr.py --mach M --out DIR (from the vx = 0 cut; defaults: rounds of 10 steps, dt 0.1 -> 4, 1e5 pairs, then 60 steps at 4e5).
amr_M*: older settings (--round 8 --dt0 .5): slope Ma2 +0.30, Ma3 +0.39 +0.38 +0.26, Ma5 -0.11, Ma8 -0.03 (126, 189/189/180, 252, 288 groups); Ma10 blew up at step 5.
f_M*: the defaults, scores with amr_3x3/score.py. split_signal.py: averaged against one-sample split signal.
FINAL SETTING = the defaults (also dt <= 0.4 below 7 slabs, no shock-speed correction then), runs z_M*. f_M*, g*, h*, m10*: steps on the way.
Slope error % (groups): Ma2 +0.20 (126), Ma3 +0.26 (180), Ma5 -0.22 (261), Ma8 +0.08 (288), Ma10 +0.51 +0.38 +0.35 +0.37 (288 288 288 297). 120-160 steps, 4.4-5.4 min on 24 threads.
2026-12-28, later: default --n2 is now 1e5 (was 4e5; the z_M* runs above used 4e5). Sampler is kernel_grouped.py (3x faster, same mean rates; tests test_grouped*.py), compiled code cached.
35 s at Ma 3, 43 s at Ma 8 on 24 threads. Do not lower --n1: at 2.5e4 groups stick at negative density and some runs blow up. See simulation_data_timing/implicit_mc_ncoll_2026_12_28/.
2026-12-28, bug fixed: the blow-ups at --n1 2.5e4 came from loss_frequency: nearly empty groups with nonsense moments (n 3e-10, mean vx -4e5) got nu ~ 3000 and pulled
the BGK Maxwellian of their cell away (one-step kick, then negative groups). Mean and variance are now limited to the group's box. 49 of 49 runs at 2.5e4 fine since.
2026-12-28, stuck negative groups fixed: a group without a fit is not sampled and got no collision loss (and no flux at n < 0), so any negative value was a steady state.
mc_cv now gives it -nu U. Final states: worst density -1e-7 instead of -3e-3 (24 runs, Ma 3 and 8). See simulation_data_timing/implicit_mc_neg_2026_12_28/.
LATER (not built): scale each group's whole update by one factor in [0, 1] so that density stays positive, mean in the box, variance >= 0 (limit the update, not the rates).
Then Ma 10, 2, 5 with the current code; maybe default --n1 2.5e4.
