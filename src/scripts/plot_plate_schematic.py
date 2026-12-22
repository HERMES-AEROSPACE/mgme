"""Schematic of a flat-plate run (drivers/boltzmann_2d --plate), to scale, from its config.json.

    python -m src.scripts.plot_plate_schematic RUN_DIR [OUT_STEM]
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

INK, MUTED, GRID, BLUE, PLATE = '#222222', '#666666', '#dcdcdc', '#2a6fbb', '#b5432a'


def main(run, stem='plots/plate/schematic'):
    c = json.load(open(os.path.join(run, 'config.json')))
    ph, pl, v, w = c['PHYS_SPACE'], c['PLATE'], c['VELOCITY_SPACE'], c['WALLS']['y-']
    L = pl['L']
    x0, x1, H = ph['x0'] / L, (ph['x0'] + ph['Lx']) / L, ph['Ly'] / L
    plt.rcParams.update({'font.size': 9, 'mathtext.fontset': 'cm', 'pdf.fonttype': 42})
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.3), width_ratios=[2.75, 1])

    # ---- physical domain
    for i in range(ph['Nx'] + 1):
        a.plot([x0 + i * c['dx'] / L] * 2, [0, H], color=GRID, lw=0.5, zorder=0)
    for j in range(ph['Ny'] + 1):
        a.plot([x0, x1], [j * c['dy'] / L] * 2, color=GRID, lw=0.5, zorder=0)
    a.plot([x0, x0, x1, x1], [0, H, H, 0], color=BLUE, lw=1.8, ls=(0, (5, 2)))
    for s in ((x0, 0), (1, x1)):
        a.plot(s, [0, 0], color=INK, lw=1.4, ls=(0, (8, 2, 1.5, 2)))
    a.add_patch(Rectangle((0, -0.07), 1, 0.07, fc=PLATE, ec=PLATE, zorder=3))
    box = dict(fc='white', ec='none', pad=2.0)
    for y in (0.45, 0.85, 1.25, 1.65):
        a.annotate('', (x0 + 0.02, y), (x0 - 0.42, y), arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=1.4))
    a.text(x0 - 0.22, H + 0.09, 'freestream', color=BLUE, ha='center')
    a.text(0.5 * (x0 + x1), 1.42, f"$Ma_\\infty={pl['mach']:g}$,  $Kn_L={pl['kn']:g}$\n"
           f"$n_\\infty=1,\\ T_\\infty=1,\\ u_\\infty={pl['u']:.3f}$", ha='center', va='center', bbox=box, fontsize=10.5, linespacing=1.6)
    a.text(0.5 * (x0 + x1), H + 0.09, 'freestream reservoir (left, top and right edges)', color=BLUE, ha='center')
    a.text(0.5, 0.17, f"diffuse plate, $T_w={w['T_w']:g}$", color=PLATE, ha='center', va='center', bbox=box)
    for xm in (0.5 * x0, 0.5 * (1 + x1)):
        a.text(xm, 0.17, 'symmetry line (specular)', color=INK, ha='center', va='center', bbox=box)

    def dim(p, q, text, vertical=False):
        a.annotate('', p, q, arrowprops=dict(arrowstyle='<->', color=MUTED, lw=0.9, shrinkA=0, shrinkB=0))
        m = (0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1]))
        a.text(*((m[0] + 0.06, m[1]) if vertical else (m[0], m[1] - 0.06)), text, color=MUTED,
               ha='left' if vertical else 'center', va='center' if vertical else 'top')
    for p, q, t in ((x0, 0, f'{-x0:g}$L$'), (0, 1, '$L$'), (1, x1, f'{x1 - 1:g}$L$')):
        dim((p, -0.24), (q, -0.24), t)
        for e in (p, q):
            a.plot([e, e], [-0.29, -0.1], color=MUTED, lw=0.6)
    dim((x1 + 0.12, 0), (x1 + 0.12, H), f'{H:g}$L$', True)
    a.annotate('', (x0 + 0.38, 0.34), (x0 + 0.08, 0.34), arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.9))
    a.annotate('', (x0 + 0.08, 0.64), (x0 + 0.08, 0.34), arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.9))
    a.text(x0 + 0.42, 0.34, '$x$', va='center', bbox=dict(box, pad=0.6)); a.text(x0 + 0.08, 0.7, '$y$', ha='center', bbox=dict(box, pad=0.6))
    a.set(xlim=(x0 - 0.5, x1 + 0.42), ylim=(-0.72, H + 0.25), aspect='equal'); a.axis('off')
    a.text(0.5 * (x0 + x1), -0.6, f"{ph['Nx']} × {ph['Ny']} cells, $\\Delta x=\\Delta y=L/{round(L / c['dx'])}$;  "
           f"$L={L:.2f}\\,\\lambda_{{ref}}$", ha='center', color=INK)
    a.set_title('(a) Physical domain (upper half, to scale)', fontsize=10)

    # ---- velocity groups
    ex = [v['cx_range'][0], *c['PARTITION']['vx_cuts'], v['cx_range'][1]]
    ey = [v['cy_range'][0], *c['PARTITION']['vy_cuts'], v['cy_range'][1]]
    b.add_patch(Rectangle((ex[0], 0), ex[-1] - ex[0], ey[-1], fc=PLATE, alpha=0.13, ec='none'))
    for e in ex:
        b.plot([e, e], [ey[0], ey[-1]], color=INK, lw=1.0)
    for e in ey:
        b.plot([ex[0], ex[-1]], [e, e], color=INK, lw=1.0)
    lab = dict(ha='center', color=PLATE)
    b.text(0, ey[-1] + 0.2, 'leave the plate ($v_y>0$)', **lab)
    b.text(0, ey[0] - 0.25, 'arrive at the plate ($v_y<0$)', ha='center', va='top', color=MUTED)
    b.set(aspect='equal', xlim=(ex[0] - 0.1, ex[-1] + 0.1), ylim=(ey[0] - 0.9, ey[-1] + 0.8), xticks=ex, yticks=ey,
          xlabel='$v_x$', ylabel='$v_y$')
    b.tick_params(length=0, labelsize=8)
    for s in b.spines.values():
        s.set_visible(False)
    b.set_title(f'(b) {(len(ex) - 1) * (len(ey) - 1)} velocity groups', fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(stem) or '.', exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{stem}.{ext}', dpi=200, bbox_inches='tight')
    print(os.path.abspath(stem) + '.{pdf,png}')


if __name__ == '__main__':
    main(*sys.argv[1:])
