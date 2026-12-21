"""Schematic of the oblique-shock test (drivers/boltzmann_2d, shock_config(angle=...)).

    python -m src.scripts.plot_oblique_geometry          # -> plots/oblique_geometry.{pdf,png}

(a) Physical space: the computed strip (Ny = 1 row here), the shifted-periodic
    images above and below it, U(x, y + Ly) = U(x + m dx, y), the tilted shock
    and the kinetic reservoirs at the x edges. Cells are drawn coarse (the
    runs use dx = 0.2 lambda_ref); colour is density along the normal.
(b) Velocity space: the 6 x 6 box partition of the Ma3 runs with the
    upstream / downstream Maxwellians of the 45 deg shock (filled) and of the
    0 deg control (dashed), 1 and 2 thermal widths.
"""
import math
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

OUT = 'plots/oblique_geometry'
PHI = math.radians(45.0)
CUTS = [-2.0, 0.0, 1.0, 2.5, 4.0]
VR = (-6.5, 7.0)
# Ma3 argon in c_ref = sqrt(2 k 273 / m) units (shock_config)
U1, U2, T1, T2 = 2.870, 0.957, 300 / 273, 1100.6 / 273
N1, N2 = 1.0, 3.0
INK, MUTED, ACCENT, UP, DOWN = '#1f2328', '#6e7781', '#b3261e', '#2a6fdb', '#c2410c'


def density(s, w=1.2):
    return N1 + (N2 - N1) * 0.5 * (1 + np.tanh(s / w))


def panel_physical(ax):
    nx, dx = 14, 1.0
    m, ny, dy = 1, 1, 1.0                        # tan(phi) = m dx / Ly = 1
    x0 = -nx * dx / 2
    cmap = plt.get_cmap('viridis')
    norm = plt.Normalize(N1, N2)
    rows = range(-2, 3)                          # j = 0 computed, others images
    for j in rows:
        for i in range(nx):
            xc, yc = x0 + (i + 0.5) * dx, (j + 0.5) * dy
            s = xc * math.cos(PHI) + (yc - 0.5 * dy) * math.sin(PHI)
            real = j == 0
            ax.add_patch(Rectangle((x0 + i * dx, j * dy), dx, dy, facecolor=cmap(norm(density(s))),
                                   alpha=1.0 if real else 0.35, edgecolor='white', lw=0.6))
    # outline of the computed strip
    ax.add_patch(Rectangle((x0, 0), nx * dx, ny * dy, fill=False, edgecolor=INK, lw=2.2, zorder=5))
    ax.text(x0 + nx * dx + 0.2, 0.5, 'computed strip\n($N_y = 1$)', va='center', ha='left', fontsize=9, color=INK)
    ax.text(x0 + nx * dx + 0.2, 1.5, 'shifted images\n(ghost rows)', va='center', ha='left', fontsize=9, color=MUTED)
    ax.text(x0 + nx * dx + 0.2, -1.5, 'shifted images', va='center', ha='left', fontsize=9, color=MUTED)

    # shock centre line s = 0 and normal
    t = np.linspace(-3.2, 3.2, 2)
    ax.plot(-t * math.sin(PHI) * 1.0 + 0.0, t * math.cos(PHI) + 0.5, color=ACCENT, lw=2, ls='--', zorder=6)
    ax.text(2.45, -1.95, 'shock\n($s = 0$)', color=ACCENT, fontsize=10, ha='left', va='top')
    a = FancyArrowPatch((0.0, 0.5), (1.6 * math.cos(PHI), 0.5 + 1.6 * math.sin(PHI)), arrowstyle='-|>',
                        mutation_scale=14, color=ACCENT, lw=2, zorder=7)
    ax.add_patch(a)
    ax.text(1.25, 1.85, r'$\hat n=(\cos\varphi,\sin\varphi)$', color=ACCENT, fontsize=10)
    # angle arc
    th = np.linspace(0, PHI, 30)
    ax.plot(0.8 * np.cos(th), 0.5 + 0.8 * np.sin(th), color=ACCENT, lw=1)
    ax.text(0.95, 0.62, r'$\varphi$', color=ACCENT, fontsize=10)

    # shifted-periodic mapping: ghost (i, Ny) <- cell (i + m, 0)
    i = 12
    src = (x0 + (i + m + 0.5) * dx, 0.5)
    dst = (x0 + (i + 0.5) * dx, 1.5)
    for (cx, cy), ls in ((src, '-'), (dst, '--')):
        ax.add_patch(Rectangle((cx - 0.5 * dx, cy - 0.5 * dy), dx, dy, fill=False, edgecolor=INK, lw=1.6,
                               ls=ls, zorder=8))
    ax.add_patch(FancyArrowPatch(src, dst, arrowstyle='-|>', mutation_scale=13, color=INK, lw=1.4,
                                 connectionstyle='arc3,rad=0.45', zorder=9, shrinkA=6, shrinkB=6))
    ax.text(x0 + (i + 0.5) * dx, 3.25, 'ghost $(i, N_y)$ = cell $(i+m, 0)$',
            fontsize=9, color=INK, ha='center', va='bottom')
    ax.plot([dst[0], dst[0]], [2.0, 3.2], color=INK, lw=0.8)
    ax.text(x0, 3.25, r'$U(x,\,y+L_y)=U(x+m\,\Delta x,\,y)$' + '\n' + r'$\tan\varphi = m\,\Delta x/L_y$'
            + r'$\ \ (m = 1,\ L_y = \Delta x)$',
            fontsize=9.5, color=INK, va='bottom', ha='left')

    # reservoirs / kinetic BCs
    for side, xs, lab, col, u in ((-1, x0, 'upstream reservoir\n$n_1,\\ u_1\\hat n,\\ T_1$', UP, U1),
                                  (1, x0 + nx * dx, 'downstream reservoir\n$n_2,\\ u_2\\hat n,\\ T_2$', DOWN, U2)):
        ax.plot([xs, xs], [-2, 3], color=col, lw=3, solid_capstyle='butt', zorder=4)
        ax.text(xs - side * 0.0, -2.35, lab, color=col, fontsize=9, ha='center', va='top')
    for yy in (-1.2, 0.5, 2.2):
        ax.add_patch(FancyArrowPatch((x0 - 2.4, yy - 0.7), (x0 - 2.4 + 1.2 * math.cos(PHI) * 1.4,
                                     yy - 0.7 + 1.2 * math.sin(PHI) * 1.4), arrowstyle='-|>',
                                     mutation_scale=11, color=UP, lw=1.5))
    ax.text(0.5 * (x0 + x0 + nx * dx), -3.45, 'kinetic BC at both $x$ edges: groups entering take the reservoir flux, '
            'groups leaving are zero-gradient', fontsize=8.5, color=MUTED, ha='center', va='top')
    ax.annotate('', xy=(x0 + 4 * dx, -2.2), xytext=(x0 + 5 * dx, -2.2),
                arrowprops=dict(arrowstyle='<->', color=MUTED, lw=1, shrinkA=0, shrinkB=0))
    ax.text(x0 + 4.5 * dx, -2.3, r'$\Delta x$', ha='center', va='top', fontsize=9, color=MUTED)

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = plt.colorbar(sm, ax=ax, fraction=0.02, pad=0.01, shrink=0.6)
    cb.set_label(r'$n/n_1$', fontsize=9)
    ax.set_xlim(x0 - 3.2, x0 + nx * dx + 3.4)
    ax.set_ylim(-4.0, 4.4)
    ax.set_aspect('equal')
    ax.set_xlabel(r'$x$')
    ax.set_ylabel(r'$y$')
    ax.set_xticks([]); ax.set_yticks([])
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    ax.set_title('(a) physical space: shifted-periodic strip', fontsize=11, loc='left')


def panel_velocity(ax):
    e = [VR[0], *CUTS, VR[1]]
    for v in e:
        ax.plot([v, v], VR, color=MUTED, lw=1.6 if v == 0 else 0.8)
        ax.plot(VR, [v, v], color=MUTED, lw=1.6 if v == 0 else 0.8)
    for (u, T, col, lab) in ((U1, T1, UP, 'upstream'), (U2, T2, DOWN, 'downstream')):
        for ang, dashed in ((PHI, False), (0.0, True)):
            c = (u * math.cos(ang), u * math.sin(ang))
            for k in (1, 2):
                ax.add_patch(Circle(c, k * math.sqrt(T / 2), fill=not dashed and k == 1,
                                    facecolor=col, alpha=0.22 if not dashed else 1, edgecolor=col,
                                    ls='--' if dashed else '-', lw=1.2))
            ax.plot(*c, marker='o', ms=5, color=col, mfc=col if not dashed else 'white', zorder=4)
    box = dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.85)
    for (cx, cy), (tx, ty), txt, col in (
            ((U1 * math.cos(PHI), U1 * math.sin(PHI)), (4.2, 4.6), 'upstream, 45°', UP),
            ((U2 * math.cos(PHI), U2 * math.sin(PHI)), (-4.6, 4.6), 'downstream, 45°', DOWN),
            ((U1, 0.0), (4.2, -3.0), 'upstream, 0°', UP),
            ((U2, 0.0), (-4.6, -3.6), 'downstream, 0°', DOWN)):
        ax.annotate(txt, xy=(cx, cy), xytext=(tx, ty), color=col, fontsize=9, ha='center', bbox=box,
                    arrowprops=dict(arrowstyle='-', color=col, lw=0.9, shrinkA=2, shrinkB=3), zorder=6)
    ax.add_patch(FancyArrowPatch((0, 0), (U1 * math.cos(PHI), U1 * math.sin(PHI)), arrowstyle='-|>',
                                 mutation_scale=12, color=ACCENT, lw=1.3, ls='-', zorder=3))
    ax.text(-6.2, 6.6, '6 × 6 = 36 groups, cuts at −2, 0, 1, 2.5, 4 (both axes)', fontsize=9, color=INK,
            va='top', bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none'))
    ax.text(-6.2, -6.2, 'circles: 1 and 2 thermal widths $\\sqrt{T/2}$\nfilled: 45° shock   dashed: 0° control',
            fontsize=8, color=MUTED, va='bottom', bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none'))
    ax.set_xlim(*VR); ax.set_ylim(*VR)
    ax.set_aspect('equal')
    ax.set_xlabel(r'$v_x\ /\ c_\mathrm{ref}$')
    ax.set_ylabel(r'$v_y\ /\ c_\mathrm{ref}$')
    ax.set_title('(b) velocity space: axis-aligned group boxes', fontsize=11, loc='left')


def main():
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 6.0), gridspec_kw=dict(width_ratios=[1.6, 1]))
    panel_physical(a)
    panel_velocity(b)
    fig.suptitle('Oblique Mach 3 shock: the 1-D shock tilted by $\\varphi = 45°$ against the grid and the velocity partition',
                 fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{OUT}.{ext}', dpi=200, bbox_inches='tight')
    print(f'wrote {OUT}.pdf/.png')


if __name__ == '__main__':
    main()
