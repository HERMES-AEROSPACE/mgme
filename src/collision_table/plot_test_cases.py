"""Marginal f(vx) = int f dvy dvz of every surrogate test case (analytic).

Panels: the equilibrium rank-2 test problem, two_temp_beams, and the two
Mott-Smith shocks (Mach 5, Mach 9). All four ICs are separable Gaussian
mixtures, so the marginal over (vy, vz) is a sum of 1-D Gaussians; no
quadrature. Vertical lines mark vx slab splits where they are fixed in the
saved runs. two_temp_beams splits are the KL-optimal ones cached in
results/mg_two_temp_beams_represent.json (what the G=3 and G=4 runs used):
G=3 dashed, G=4 dotted.

    python3 -m src.collision_table.plot_test_cases [outdir]
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from ..physics import initial_conditions as IC

VIOLET, ORANGE, INK = '#4a3aa7', '#eb6834', '#222222'
_REP = os.path.join(os.path.dirname(__file__), 'results', 'mg_two_temp_beams_represent.json')
BEAM_SPLITS = {G: json.load(open(_REP))[str(G)]['splits'] for G in (3, 4)}


def g1(v, u, T):
    """1-D Gaussian in this module's exp(-(v-u)^2/T) convention, unit mass."""
    return np.exp(-(v - u)**2 / T) / np.sqrt(np.pi * T)


def marg_maxwellian(v):
    return g1(v, 0.0, 1.0)


def marg_beams(v, u_cold=-0.6, beta_cold=4.0, u_hot=0.9, beta_hot=1.2, frac_cold=0.5):
    return frac_cold * g1(v, u_cold, 1/beta_cold) + (1 - frac_cold) * g1(v, u_hot, 1/beta_hot)


def marg_ms(v, mach=5.0, T1=0.1, alpha=0.5, gamma=5.0/3.0):
    M2 = mach**2
    ratio = (gamma + 1) * M2 / ((gamma - 1) * M2 + 2)
    T2 = T1 * (2*gamma*M2 - (gamma - 1)) * ((gamma - 1)*M2 + 2) / ((gamma + 1)**2 * M2)
    u1 = mach * np.sqrt(gamma * T1 / 2)
    u2 = u1 / ratio
    w = alpha / (alpha + (1 - alpha) * ratio)
    return w * g1(v, u1, T1) + (1 - w) * g1(v, u2, T2)


def check(f3, marg, v):
    """Marginal against brute-force quadrature of the 3-D IC (guards typos)."""
    w = np.linspace(-16, 16, 641)
    cy, cz = np.meshgrid(w, w, indexing='ij')
    num = np.array([np.trapezoid(np.trapezoid(f3(x, cy, cz), w, axis=1), w) for x in v])
    return np.abs(num - marg(v)).max() / marg(v).max()


CASES = [
    ('Equilibrium (rank-2 test)', marg_maxwellian, (-4, 4), [0.0],
     lambda x, y, z: IC.maxwellian(x, y, z), 'G=2, split at $v_x=0$'),
    ('Two-temperature beams', marg_beams, (-3, 3.5), BEAM_SPLITS,
     lambda x, y, z: IC.two_temp_beams(x, y, z), 'G=3, 4 (KL-optimal slabs)'),
    ('Mott-Smith, Mach 5', marg_ms, (-1.5, 3.5), [0.81, 1.15, 1.34, 1.89],
     lambda x, y, z: IC.mott_smith(x, y, z), 'G=5'),
    ('Mott-Smith, Mach 9', lambda v: marg_ms(v, mach=9.0, T1=0.5), (-6, 10),
     [4.88, 5.38, 6.74],
     lambda x, y, z: IC.mott_smith(x, y, z, mach=9.0, T1=0.5), 'G=4'),
]


def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    fig, axs = plt.subplots(1, 4, figsize=(13, 2.7))
    for ax, (title, m, (lo, hi), splits, f3, tag) in zip(axs, CASES):
        v = np.linspace(lo, hi, 800)
        err = check(f3, m, np.linspace(lo, hi, 9))
        print(f'{title}: marginal vs quadrature max rel diff {err:.1e}')
        ax.fill_between(v, m(v), color=VIOLET, alpha=0.18, lw=0)
        ax.plot(v, m(v), color=VIOLET, lw=1.8)
        if isinstance(splits, dict):
            for G, ls in ((3, '--'), (4, ':')):
                for k, sv in enumerate(splits[G]):
                    ax.axvline(sv, color=ORANGE, lw=1.2, ls=ls, label=f'G={G}' if k == 0 else None)
            ax.legend(fontsize=7, frameon=False, loc='upper right')
        else:
            for sv in splits:
                ax.axvline(sv, color=ORANGE, lw=1.0, ls='--')
        ax.set_title(f'{title}\n{tag}', fontsize=9)
        ax.set_xlabel('$v_x$', fontsize=9)
        ax.tick_params(labelsize=8)
        ax.set_ylim(bottom=0)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel(r'$\int f\,dv_y\,dv_z$', fontsize=9)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(outdir, f'test_case_marginals.{ext}'), dpi=200)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'slides/review/figures')
