"""Plot shock thickness vs Mach number from mach_sweep_results.csv.

The CSV column `shock_thickness` is `lam_ref / Delta` in the simulation's
native units (geometric MFP lam_ref = 1/(n1*pi*d_ref^2) from CONSTANTS['d']).
The plot y-axis is the reciprocal shock thickness `lam / Delta`, with every
series normalized by ITS OWN upstream viscosity mean free path. That is the
structurally-meaningful quantity: for fixed Mach and viscosity-temperature
exponent omega it is ~independent of the absolute viscosity, so a model and
the experiment overlay when their shock STRUCTURE agrees (any residual gap is
the omega mismatch or model error, not a units artifact).

  - MGME (this code): native lam_ref -> model viscosity mfp lam_vhs, via
    x (lam_vhs/lam_ref) ~= 0.823.  lam_vhs = (16/5)*VIS1/(rho1*sqrt(2*pi*R*T1))
    uses the VHS MODEL viscosity VIS1 = 2.1535e-5 Pa.s — the gas MGME actually
    simulates (VHS kernel: d_ref=3.974e-10, T_ref=273, omega_visc=0.7;
    Chapman-Enskog viscosity verified to match the Panesi DSMC VIS1) — NOT real
    argon's ~2.29e-5.
  - Panesi DSMC datasets (../Panesi/rshock.f): stored as lam_Panesi/Delta with
    lam_Panesi = pi*mu/(rho*sqrt(2*pi*R*T)). Multiply by 16/(5*pi) ~= 1.0186 to
    convert to the (16/5) Chapman-Enskog form. mu (also VIS1) cancels in that
    ratio, so the result is lam_vhs/Delta — already the model-own-viscosity
    convention, consistent with MGME above.
  - Alsmeyer experimental data: already lam/Delta in argon's OWN (real)
    viscosity; factor 1. Comparable to the sims precisely because each series
    uses its own viscosity — the overlay tests shock structure, not absolute mu.

(Previously MGME used real-argon mu ~2.2948e-5, factor 0.877, leaving it ~6%
high relative to the DSMC points; both now use the model VIS1.)

The CSVs and reference files themselves are unaffected — conversion is
applied only when plotting.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..config_1d import CONSTANTS, FREESTREAM_PARAMS

REPO = Path(__file__).resolve().parents[2]
CSV = REPO / "mach_sweep_results.csv"
REF_DIR = REPO / "plots" / "shock_thick"

# MGME native lam_ref -> model-own-viscosity lam_vhs (Convention B). Computed
# inline from the config so the factor tracks d_ref / T1 / P1. VIS1 is the VHS
# MODEL viscosity at T1 (Bird VHS formula; equals the Panesi rshock.f VIS1) —
# recompute it if d_ref or omega change.
VIS1 = 2.1535e-5  # Pa.s — VHS model viscosity at T1=300 K (DSMC VIS1)
_R = CONSTANTS['R']; _m = CONSTANTS['m']; _d = CONSTANTS['d']
_T1 = FREESTREAM_PARAMS['T1']; _P1 = FREESTREAM_PARAMS['P1']
_rho1 = _P1 / (_R * _T1)
_n1 = _rho1 / _m
_lam_ref = 1.0 / (_n1 * np.pi * _d**2)
_lam_vhs = (16.0 / 5.0) * VIS1 / (_rho1 * np.sqrt(2.0 * np.pi * _R * _T1))
LAMREF_TO_ALSMEYER = _lam_vhs / _lam_ref   # ~= 0.823 (was 0.877 for real argon)

# lam_vhs / lam_Panesi for the Panesi DSMC code (../Panesi/rshock.f).
# Panesi stores lam = pi * mu / (rho * sqrt(2*pi*R*T)) instead of the (16/5)
# Chapman-Enskog form; the ratio is 16/(5*pi) ~= 1.0186 and mu cancels, so this
# lands on lam_vhs/Delta — the same model-own-viscosity convention as MGME.
PANESI_TO_ALSMEYER = 16.0 / (5.0 * np.pi)

data = np.genfromtxt(CSV, delimiter=",", names=True,
                     dtype=None, encoding="utf-8")
mach = data["mach"].astype(float)
# CSV is lam_ref/Delta; multiply to get lam_alsmeyer/Delta for plotting
# against Alsmeyer-convention reference data.
inv_thick = data["shock_thickness"].astype(float) * LAMREF_TO_ALSMEYER

# Reference data files; each entry includes a y-scale factor to bring the
# data into Alsmeyer convention (lam_alsmeyer / Delta) for fair overlay.
REF_FILES = [
    ("alsmeyer.txt",     "Alsmeyer (exp.)",       "o", "tab:red",  1.0),
    # ("DSMC_HS.txt",      "DSMC HS",                "s", "tab:blue",   1.0),
    # ("DSMC_VHS1.txt",    r"DSMC VHS $\omega=1.0$", "^", "tab:green",  PANESI_TO_ALSMEYER),
    # ("DSMC_VHS081.txt",  r"DSMC VHS $\omega=0.81$","v", "tab:purple", PANESI_TO_ALSMEYER),
    # ("DSMC_VHS072.txt",  r"DSMC VHS $\omega=0.72$","D", "tab:orange", PANESI_TO_ALSMEYER),
    ("DSMC_VHS070.txt",  r"DSMC VHS $\omega=0.7$","x", "tab:cyan", PANESI_TO_ALSMEYER),
]

plt.rcParams.update({
    'font.family': 'serif',
    'text.usetex': False,
    'mathtext.fontset': 'cm',   # Computer Modern — same font as LaTeX
})

fig, axes = plt.subplots(1, 1, figsize=(7, 6))

for fname, label, marker, color, yscale in REF_FILES:
    path = REF_DIR / fname
    if not path.exists():
        print(f"  missing reference: {path}")
        continue
    ref = np.loadtxt(path)
    order = np.argsort(ref[:, 0])
    axes.plot(ref[order, 0], ref[order, 1] * yscale,
              marker=marker, linestyle="--", color=color,
              markersize=5, linewidth=1, alpha=0.8, label=label)

axes.plot(mach, inv_thick, "o-", color="black",
          markersize=7, linewidth=1.8, label=r"MGME VHS $\omega=0.7$")

axes.set_xlabel("$M_1$", fontsize=20)
axes.set_ylabel(r"$\delta$", fontsize=20)
axes.tick_params(axis="both", labelsize=15)
axes.legend(fontsize=15, loc="best")
axes.grid(True, alpha=0.3)
axes.set_ylim(0.15, 0.38)

fig.tight_layout()

out = REPO / "plots" / "shock_thickness_vs_mach.pdf"
out.parent.mkdir(exist_ok=True)
plt.savefig(out)
print(f"Saved {out}")

