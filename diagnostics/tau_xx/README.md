# Spurious tau_xx / RH-deficit diagnostics

Scripts used to trace the 1-D shock's downstream Rankine-Hugoniot deficit to a
quadrature bias in `collide()`'s velocity sample grid (2026-07-13/14). Run from
the repo root with `PYTHONPATH=. python3 diagnostics/tau_xx/<script>.py`.
They read archived snapshots out of `simulation_data*/`.

Chain of evidence, in the order the scripts were written:

| script | what it answers |
|---|---|
| `kin.py` | drift velocity `w` per run (reconstructs the driver's `dt`), and the kinematic prediction of the deficit. **Refutes** the kinematic explanation: drift contributes ~+0.1% with the *wrong sign*. |
| `kin3.py` | shock-frame mass/momentum/energy flux balance between the two equilibrium endpoints. Momentum is the only one that is off (−0.2 to −1.0%). |
| `flux.py` | the code's own transported flux (`calc_flux_analytical`) vs the ideal Maxwellian flux at each endpoint. F_code **is** conserved; F_ideal is not. The gap opens only downstream. |
| `aniso2.py` | the downstream residual anisotropy `var_x/(T/2) - 1`, per run. Correlates with the deficit; scales with group count. |
| `predict.py` | solves the 3 conservation laws from each run's own upstream fluxes. With a Maxwellian closure -> RH; with the measured anisotropy -> the measured (deficient) n_down. |
| `fitroundtrip.py` | static: exact Maxwellian in -> analytic group moments -> maxent fit -> flux. `analytic_fit=True` round-trips to 0.000%, so **Newton is exonerated**; box truncation is −0.006%. |
| `rules.py` | replicates the sample-grid quadrature offline and compares rectangle / midpoint / trapezoid / Simpson. Isolates the two biases: the rectangle endpoint error along the split axis, and the `n_sigma=3` clipping of the perpendicular tails. |
| `zerod3.py` | 0-D: exact Maxwellian + collisions only. Measures the spurious anisotropy floor `collide()` relaxes to, for a chosen sample rule / `n_sigma`. This is the fix-validation harness. |
| `compare_fix.py` | before/after on the archived Ma3 runs (`simulation_data/Ma3` vs `simulation_data_ma3_fix`). |

See the `project_shock_tau_xx_quadrature` memory for the conclusions.
