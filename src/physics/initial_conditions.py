"""Initial conditions for the 0-D homogeneous relaxation, with their exact solutions.

WHY THIS MODULE EXISTS
----------------------
The 0-D driver used to select f0 by commenting lines in and out, which made a
run's initial condition invisible to anything except a human reading the diff.
It is now a config knob (``config_0d.INITIAL_CONDITION``) resolved through
``get_initial_condition``, so the driver, the pytest suite and
``scripts/validate_0d.py`` all instantiate the SAME f0 from the SAME name.

THE NORMALIZATION THESE EXACT SOLUTIONS ASSUME
----------------------------------------------
The 0-D driver runs ``omega = 1`` and passes ``sigma_coeff_hat = 1.0`` to
``collide``, whose per-pair weight is ``C = 0.5 W^2/n_actual * g^(2-2*omega) *
sigma_coeff_hat``. With ``omega = 1`` the ``g`` dependence drops out entirely,
so the model is Maxwell molecules with

    sigma_T * g = 1      and, at n = 1, a collision frequency nu = 1.

That is the ONE regime where the Boltzmann collision operator closes in the
moments, which is what makes everything below exact rather than approximate.
Change ``omega`` away from 1 and every rate here stops applying.

Velocity units: the code's temperature is ``T = 2*(mu[4]/n - u^2)/3``, i.e. the
thermal speed squared (2kT_phys/m), not kT/m. All three ICs are normalized to
n = 1, u = 0, m2 = <v^2> = 3/2, hence T = 1.

THE EXACT RESULTS (derived from the Maxwell-molecule operator)
--------------------------------------------------------------
Writing P_ij = <v_i v_j>, m2 = P_kk, m4 = <v^4>, and averaging the isotropic
scattering over solid angle:

    dP_ij/dt = (m2/6) delta_ij - P_ij/2
    dm4/dt   = -m4/3 + (5/9) m2^2

Consequences, all used as test oracles:

1. n, u and m2 are collision invariants (the trace of the first equation is
   identically zero).
2. The stress DEVIATOR relaxes at exactly rate 1/2 for ANY initial condition
   with u = 0 -- no isotropy assumption is needed, both equations follow from
   u = 0 and n = 1 alone. This is the ``bimodal`` oracle, and it tests the
   collision kernel and the time normalization independently of how well the
   group closure represents f.
3. The fourth-moment DEFICIT (m4 - (5/3)m2^2) relaxes at exactly rate 1/3.
   This is the ``bkw`` oracle. m4 is NOT one of the five moments the solver
   transports, so it is a genuine prediction of the multi-group closure and its
   error shrinks as the group count rises.
4. A Maxwellian is a fixed point of both. This is the ``maxwellian`` oracle.

See ``scripts/validate_0d.py`` for the measured agreement.
"""
import numpy as np


# Exact Maxwell-molecule relaxation rates in code time units (see module
# docstring). Both are consumed as oracles by tests and validate_0d.py.
DEVIATOR_DECAY_RATE = 0.5           # stress deviator P_ij - (m2/3) delta_ij
M4_DEFICIT_DECAY_RATE = 1.0 / 3.0   # m4 - (5/3) m2^2

# BKW's own K(t) relaxes at half the m4-deficit rate, since the deficit goes
# like (1-K)^2. Kept separate because it is the constant BKW is usually quoted
# with (K = 1 - c*exp(-t/6)) and it is easy to conflate the two.
BKW_K_DECAY_RATE = 1.0 / 6.0

# Earliest K for which the BKW distribution is non-negative everywhere: the
# polynomial factor is (5K - 3 + ...), so K = 3/5 makes f vanish at v = 0 and
# anything smaller drives it negative there. The shipped f0 sits exactly on
# this boundary, which is the conventional choice -- it is the most strongly
# non-Maxwellian admissible member of the family.
BKW_K_MIN = 0.6


# ---------------------------------------------------------------- BKW

def bkw(cx, cy, cz, K=BKW_K_MIN):
    """Bobylev-Krook-Wu exact solution of the homogeneous Boltzmann equation.

    An exact time-dependent solution for Maxwell molecules -- one of the very
    few known -- which is what makes it the reference relaxation benchmark.
    f stays in this one-parameter family for all time, with only K evolving.
    """
    v2 = cx**2 + cy**2 + cz**2
    return (1.0 / (2*K * (np.pi*K)**1.5)) * (5*K - 3 + 2*(1 - K)/K * v2) \
        * np.exp(-v2 / K)


def bkw_K(t, K0=BKW_K_MIN):
    """K(t) = 1 - (1-K0) exp(-t/6): the exact BKW trajectory.

    t is measured in the code's own time units (step index * dt), with t = 0 at
    the state ``bkw(..., K=K0)``. No rescaling is needed because
    sigma_T*g = 1 already puts the driver on BKW time -- confirmed by the
    bimodal deviator test measuring rate 0.49 against the exact 0.5.
    """
    return 1.0 - (1.0 - K0) * np.exp(-BKW_K_DECAY_RATE * t)


def bkw_m4(t, K0=BKW_K_MIN):
    """Exact <v^4>(t) for BKW.

    m4 = (15/4) K(2-K) = (15/4)[1 - (1-K)^2], so with K from bkw_K the deficit
    below the Maxwellian value 15/4 decays as exp(-t/3) -- consistent with the
    general m4 equation in the module docstring, as it must be.
    """
    K = bkw_K(t, K0)
    return 3.75 * (1.0 - (1.0 - K)**2)


def bkw_marginal_x(vx, t=0.0, K0=BKW_K_MIN):
    """Exact marginal f(vx) = int f dvy dvz at time t.

    Used to compare the reconstructed multi-group f against the analytic shape,
    not just against its moments -- a closure can get m4 right on average while
    misplacing the mass.
    """
    K = bkw_K(t, K0)
    return (3*K - 1 + 2*(1 - K)/K * vx**2) * np.exp(-vx**2 / K) \
        / (2*K * np.sqrt(np.pi*K))


# ------------------------------------------------------------ bimodal

def bimodal(cx, cy, cz, u=1.0, beta=3.0):
    """Two counter-streaming Maxwellians at vx = +/- u. Strongly anisotropic.

    No exact f is known, but that does not matter: the stress deviator's
    exp(-t/2) decay is IC-independent, so this is a sharp quantitative test
    anyway -- and a much harder one than BKW, because the initial anisotropy is
    O(1) rather than a perturbation.

    Defaults reproduce the f0 that was previously commented into the driver.
    Note m2 = 3/2 holds for the default (u, beta) pair only.
    """
    return 0.5 * (beta/np.pi)**1.5 \
        * (np.exp(-beta*(cx - u)**2) + np.exp(-beta*(cx + u)**2)) \
        * np.exp(-beta * (cy**2 + cz**2))


# --------------------------------------------------------- equilibrium

def maxwellian(cx, cy, cz, T=1.0):
    """Equilibrium at n = 1, u = 0, T = 1 -- the BKW K->1 limit.

    The trivial case, and worth testing precisely because it is trivial: it
    must be a fixed point of the whole build -> collide -> refit cycle, and any
    spurious anisotropy it develops is pure Monte-Carlo noise with no physical
    signal underneath to hide in.
    """
    return (1.0/(np.pi*T)**1.5) * np.exp(-(cx**2 + cy**2 + cz**2) / T)


def drifting_maxwellian(cx, cy, cz, ux=0.0, T=1.0):
    """Equilibrium displaced to ux. NOT covered by the exact rates above, which
    all assume u = 0; provided for driver experiments, not as an oracle."""
    return (1.0/(np.pi*T)**1.5) \
        * np.exp(-((cx - ux)**2 + cy**2 + cz**2) / T)


INITIAL_CONDITIONS = {
    'bkw': bkw,
    'bimodal': bimodal,
    'maxwellian': maxwellian,
    'drifting_maxwellian': drifting_maxwellian,
}


def get_initial_condition(name, **params):
    """Resolve an IC name to a callable f0(cx, cy, cz).

    `params` are bound as keyword defaults, so config can say e.g.
    ``INITIAL_CONDITION = 'bimodal'`` with ``{'u': 1.5}`` without the driver
    knowing anything about which knobs a given IC has.
    """
    try:
        f = INITIAL_CONDITIONS[name]
    except KeyError:
        raise KeyError(
            f"unknown initial condition {name!r}; "
            f"available: {sorted(INITIAL_CONDITIONS)}") from None
    if not params:
        return f
    return lambda cx, cy, cz: f(cx, cy, cz, **params)
