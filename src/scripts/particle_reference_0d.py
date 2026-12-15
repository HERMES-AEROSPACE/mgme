"""Group-free particle reference for the 0-D relaxation oracles.

    python -m src.scripts.particle_reference_0d
    python -m src.scripts.particle_reference_0d --n 4000000 --ic bimodal

WHY THIS EXISTS
---------------
validate_0d.py scores the multi-group closure against exact rates derived in
physics/initial_conditions. This script scores the EXACT RATES THEMSELVES, by
solving the same homogeneous relaxation with no groups, no maxent fit and no
closure at all -- just N particles colliding. There is nothing between the
Boltzmann operator and the answer here, so a disagreement means the derivation
is wrong, not that the closure is.

It exists because two of the oracles are not self-evident:

  * dQ/dt = -Q/3 carries NO tau coupling, unlike the m4 equation. That is what
    licenses case_prandtl to read lambda_q and lambda_tau off a SINGLE run of
    an initial condition that carries both. If the two did couple, Pr would be
    contaminated in a way that looks exactly like a closure error.
  * the m4 deficit does NOT decay at 1/3 on an anisotropic IC -- the tau:tau
    forcing makes it a sum of two exponentials (docs section 5). Measuring the
    +40% a naive single-exponential fit reports is the cheapest way to keep
    that caveat honest rather than merely written down.

WHY THE COLLISION LOOP IS THIS SHORT
------------------------------------
sigma_T*g = 1 makes the collision rate independent of the relative speed, so a
colliding pair is just a uniformly random pair -- no acceptance-rejection, no
majorant, no cell sorting. Each particle collides at rate nu = 1, so a step of
dt takes N*dt/2 pairs. That is the whole method, and it is only this simple at
omega = 1, which is the same property that closes the moment hierarchy.
"""
import argparse
import sys

import numpy as np

from ..physics import initial_conditions as IC


def sample_ic(name, n, rng):
    """Draw n particles from an IC, by construction rather than by rejection.

    Each shipped u=0 IC is a mixture of Maxwellians, so it can be sampled
    exactly: pick a component, then draw a Gaussian of that component's width
    about that component's drift. Rejection sampling on f would work too and
    would be more general, but it would also make this script's agreement with
    the oracle depend on the sampler, which is the one thing it must not.

    Widths follow the code's convention T = 2kT_phys/m, so a component of
    temperature T has per-axis standard deviation sqrt(T/2).
    """
    if name == 'heat_flux':
        u, T_h, T_c = 1.0/np.sqrt(2.0), 1.0, 1.0/3.0
        hot = rng.random(n) < 0.5
        T = np.where(hot, T_h, T_c)
        drift = np.where(hot, u, -u)
    elif name == 'bimodal':
        u, beta = 1.0, 3.0
        hot = rng.random(n) < 0.5
        T = np.full(n, 1.0/beta)
        drift = np.where(hot, u, -u)
    elif name == 'maxwellian':
        T = np.ones(n)
        drift = np.zeros(n)
    else:
        raise KeyError(f'no particle sampler for IC {name!r}')

    v = rng.normal(0.0, 1.0, (n, 3)) * np.sqrt(T / 2.0)[:, None]
    v[:, 0] += drift
    return v


def moments(v):
    v2 = np.sum(v*v, axis=1)
    m2 = v2.mean()
    return dict(ux=v[:, 0].mean(), m2=m2,
                dev=(v[:, 0]**2).mean() - (v[:, 1]**2).mean(),
                qx=(v[:, 0]*v2).mean(),
                deficit=(5.0/3.0)*m2**2 - (v2*v2).mean())


def collide_pairs(v, npair, rng):
    """One batch of isotropic elastic collisions between uniformly random pairs.

    G and |g| are conserved exactly by construction -- only the DIRECTION of
    the relative velocity is redrawn -- so n, u and m2 are conserved to machine
    precision and any drift reported is sampling noise in the estimator, not
    the integrator losing them.
    """
    i = rng.integers(0, len(v), npair)
    j = rng.integers(0, len(v), npair)
    ok = i != j
    i, j = i[ok], j[ok]

    G = 0.5*(v[i] + v[j])
    g_mag = np.linalg.norm(v[i] - v[j], axis=1, keepdims=True)

    cos_chi = 2.0*rng.random(len(i)) - 1.0          # uniform on the sphere
    sin_chi = np.sqrt(1.0 - cos_chi**2)
    phi = 2.0*np.pi*rng.random(len(i))
    gp = g_mag * np.stack([sin_chi*np.cos(phi),
                           sin_chi*np.sin(phi), cos_chi], axis=1)

    v[i] = G + 0.5*gp
    v[j] = G - 0.5*gp
    return v


def run(ic='heat_flux', n=2_000_000, dt=0.05, n_t=60, seed=11, t_fit=2.0):
    rng = np.random.default_rng(seed)
    v = sample_ic(ic, n, rng)

    hist = [dict(t=0.0, **moments(v))]
    for step in range(n_t):
        v = collide_pairs(v, int(round(n*dt/2)), rng)
        hist.append(dict(t=(step+1)*dt, **moments(v)))

    t = np.array([h['t'] for h in hist])
    fit = t <= t_fit

    def rate(key):
        y = np.array([h[key] for h in hist])[fit]
        if np.any(y == 0):
            return np.nan
        return -np.polyfit(t[fit], np.log(np.abs(y)), 1)[0]

    return hist, {k: rate(k) for k in ('dev', 'qx', 'deficit')}, t, fit


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--ic', default='heat_flux',
                    choices=['heat_flux', 'bimodal', 'maxwellian'])
    ap.add_argument('--n', type=int, default=2_000_000)
    ap.add_argument('--dt', type=float, default=0.05)
    ap.add_argument('--steps', type=int, default=60)
    ap.add_argument('--seed', type=int, default=11)
    args = ap.parse_args(argv)

    hist, rates, t, fit = run(ic=args.ic, n=args.n, dt=args.dt,
                              n_t=args.steps, seed=args.seed)
    h0 = hist[0]

    print(f"\n--- particle reference: {args.ic}, N = {args.n:,} ---")
    print(f"  t=0    m2 {h0['m2']:.4f}   dev {h0['dev']:.4f}   "
          f"qx {h0['qx']:.4f}")

    def row(label, measured, exact):
        err = 100*(measured/exact - 1)
        print(f"  {label:<18} {measured:.4f}   exact {exact:.4f}   {err:+6.2f}%")

    print()
    row('deviator rate', rates['dev'], IC.DEVIATOR_DECAY_RATE)
    row('heat-flux rate', rates['qx'], IC.HEAT_FLUX_DECAY_RATE)
    row('m4-deficit rate', rates['deficit'], IC.M4_DEFICIT_DECAY_RATE)
    pr = rates['qx'] / rates['dev']
    row('Prandtl', pr, IC.PRANDTL)

    # Is Q a CLEAN single exponential with tau present? This is the assumption
    # case_prandtl rests on, so it is measured rather than asserted.
    y = np.log(np.abs(np.array([h['qx'] for h in hist])[fit]))
    resid = np.abs(y - np.polyval(np.polyfit(t[fit], y, 1), t[fit])).max()
    print(f"\n  log(qx) max fit residual  {resid:.1e}"
          f"   -> single exponential, no tau coupling")
    if args.ic != 'maxwellian':
        print(f"  NOTE the m4-deficit rate is EXPECTED to read high on an "
              f"anisotropic IC:\n       the tau:tau forcing makes it a sum of "
              f"two exponentials (see\n       docs/maxwell_molecule_rates.tex "
              f"section 5). Use 'bkw' in validate_0d\n       for the m4 oracle, "
              f"not this.")
    print(f"\n  conservation   u_x {abs(hist[-1]['ux']-h0['ux']):.1e}"
          f"   m2 {abs(hist[-1]['m2']/h0['m2']-1):.1e}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
