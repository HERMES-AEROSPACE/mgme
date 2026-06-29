"""Overlay the max-slope tangent line on the shock density profile, to
visually sanity-check the shock-thickness metric.

The metric used everywhere (uplot.py, run_mach_sweep.py, shock_progress.py)
is
    s = max |d n_scaled / d x_scaled|
the steepest normalized-density slope, with x scaled by lam_ref/lam_alsmeyer.
That s is the Alsmeyer-style inverse shock thickness; the physical width is
delta = 1/s -- the horizontal distance a line of slope s takes to climb
n_scaled from 0 to 1.

This script:
  - plots n_scaled vs x_scaled for one or more U snapshots (centered on the
    n_scaled = 0.5 crossing so overlays line up),
  - draws the max-slope tangent line at each profile's steepest point and
    marks where it crosses n = 0 and n = 1 (that span IS delta),
  - in a lower panel plots |d n_scaled / d x_scaled| vs x so you can see
    whether the metric's max is a clean single peak (a real shock front)
    or a spurious spike riding on a small density wiggle.

Usage (run as a module from the repo root):
  python3 -m src.scripts.shock_tangent                 # latest U
  python3 -m src.scripts.shock_tangent 1800            # U1800.npy
  python3 -m src.scripts.shock_tangent 1500 2000 2500  # overlay several
  python3 -m src.scripts.shock_tangent --dir simulation_data/conv_nxj201
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from scipy.interpolate import interp1d

from ..config_1d import CONSTANTS, FREESTREAM_PARAMS, PHYS_SPACE

# --- scaling, identical to uplot.py ---------------------------------------
R = CONSTANTS['R']; m = CONSTANTS['m']; d_ref = CONSTANTS['d']
T1 = FREESTREAM_PARAMS['T1']; P1 = FREESTREAM_PARAMS['P1']
rho1 = P1 / (R * T1)
n_ref = rho1 / m
lam_ref = 1.0 / (n_ref * np.pi * d_ref ** 2)
mu_argon_300K = 2.2948e-5
lam_alsmeyer = 16 / 5 * mu_argon_300K / (rho1 * np.sqrt(2 * np.pi * R * T1))
XSCALE = lam_ref / lam_alsmeyer
XJ = PHYS_SPACE['xj_range']


def profile(U_path: Path):
    """-> (x_scaled_centered, n_scaled, grad, i_star, slope, delta, t_idx)."""
    data = np.load(U_path)
    nx = data.shape[0]
    x = np.linspace(XJ[0], XJ[1], nx) * XSCALE
    n = data.sum(axis=1)[:, 0]
    n_scaled = (n - n[0]) / (n[-1] - n[0])
    grad = np.gradient(n_scaled, x)
    i_star = int(np.argmax(np.abs(grad)))
    slope = grad[i_star]
    delta = 1.0 / abs(slope)
    # center on the n_scaled = 0.5 crossing
    x_center = float(interp1d(n_scaled, x)(0.5))
    m_idx = re.match(r"U(\d+)\.npy", U_path.name)
    t_idx = int(m_idx.group(1)) if m_idx else -1
    return x - x_center, n_scaled, grad, i_star, slope, delta, t_idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("t", type=int, nargs="*",
                    help="U snapshot index/indices (default: latest)")
    ap.add_argument("--dir", default="simulation_data",
                    help="directory holding U*.npy")
    args = ap.parse_args()

    run_dir = Path(args.dir)
    if args.t:
        paths = [run_dir / f"U{t}.npy" for t in args.t]
    else:
        cands = sorted(run_dir.glob("U*.npy"),
                       key=lambda p: int(re.findall(r"\d+", p.name)[0]))
        if not cands:
            sys.exit(f"no U*.npy in {run_dir}")
        paths = [cands[-1]]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    cmap = plt.get_cmap("viridis")
    colors = [cmap(v) for v in np.linspace(0.15, 0.85, len(paths))]

    print(f"{'t_idx':>6} {'slope (metric)':>15} {'delta=1/slope':>14} "
          f"{'x*_steep':>10}")
    for path, c in zip(paths, colors):
        if not path.exists():
            print(f"  skip {path} (not found)")
            continue
        xc, ns, grad, i_star, slope, delta, t_idx = profile(path)
        lbl = f"U{t_idx}"

        ax1.plot(xc, ns, color=c, lw=1.6, label=f"{lbl}  (s={slope:.3f})")
        # max-slope tangent line, drawn over its n=0 -> n=1 span
        x_at_star = xc[i_star]
        x0 = x_at_star - ns[i_star] / slope          # line hits n=0
        x1 = x_at_star + (1.0 - ns[i_star]) / slope  # line hits n=1
        ax1.plot([x0, x1], [0.0, 1.0], "--", color=c, lw=1.3)
        ax1.plot([x0, x1], [0.0, 1.0], ".", color=c, ms=9)
        ax1.plot(x_at_star, ns[i_star], "o", color=c, ms=6,
                 markerfacecolor="none")

        ax2.plot(xc, np.abs(grad), color=c, lw=1.4)
        ax2.plot(x_at_star, abs(slope), "o", color=c, ms=7,
                 markerfacecolor="none")

        print(f"{t_idx:>6} {abs(slope):>15.4f} {delta:>14.4f} "
              f"{x_at_star:>10.4f}")

    ax1.axhline(0.0, color="0.8", lw=0.8)
    ax1.axhline(1.0, color="0.8", lw=0.8)
    ax1.set_ylabel(r"$n_{\rm scaled}$", fontsize=15)
    ax1.set_title("density profile + max-slope tangent "
                  r"(span $0\!\to\!1$ = $\delta = 1/s$)", fontsize=13)
    ax1.legend(fontsize=10, frameon=False)
    ax1.set_ylim(-0.08, 1.12)

    ax2.set_ylabel(r"$|d n_{\rm scaled}/d x^*|$", fontsize=14)
    ax2.set_xlabel(r"$x^*$ (Alsmeyer mean-free-paths, centered on $n=0.5$)",
                   fontsize=14)
    ax2.set_title("gradient magnitude -- is the metric max a clean peak "
                  "or a wiggle spike?", fontsize=12)
    ax2.set_xlim(-12, 12)

    for ax in (ax1, ax2):
        ax.tick_params(direction="in", labelsize=12)
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    out = Path("plots") / "shock_tangent.png"
    out.parent.mkdir(exist_ok=True)
    plt.savefig(out, dpi=130)
    plt.savefig(out.with_suffix(".pdf"))
    print(f"\nsaved {out} and {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
