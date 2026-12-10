"""Initial conditions for the 0-D homogeneous relaxation, with their exact solutions.

WHY THIS MODULE EXISTS
----------------------
The 0-D driver used to select f0 by commenting lines in and out, which made a
run's initial condition invisible to anything except a human reading the diff.
It is now a config knob (``config_0d.INITIAL_CONDITION``) resolved through
``get_initial_condition``, so the driver, the pytest suite and
``scripts/validate_0d.py`` all instantiate the SAME f0 from the SAME name.

THE COLLISION MODEL, AND THE NORMALIZATION THE EXACT SOLUTIONS ASSUME
---------------------------------------------------------------------
The 0-D driver runs ``omega = 1`` and passes ``sigma_coeff_hat = 1.0`` to
``collide``, whose per-pair weight is ``C = 0.5 W^2/n_actual * g^(2-2*omega) *
sigma_coeff_hat``. With ``omega = 1`` the ``g`` dependence drops out entirely:

    sigma_T * g = 1      and, at n = 1, a collision frequency nu = 1,

and ``alpha = 1.0`` makes the scattering isotropic. That combination -- the
Maxwell collision FREQUENCY with a flat angular kernel -- is the PSEUDO-Maxwell
(or "isotropic Maxwell") model. It is NOT the inverse-fifth-power potential,
whose angular kernel is not flat, and the distinction decides what is quotable
from the literature and what is a specialization of it:

  * ``sigma_T * g = const`` on its own is what makes the moment hierarchy
    CLOSE, so that a moment of order N is produced by moments of order <= N
    and nothing else. That is the classical Maxwell-molecule property and it
    holds for either angular kernel. It is the ONE regime where the Boltzmann
    collision operator closes, which is what makes everything below exact
    rather than approximate.
  * the NUMBERS 1/2 and 1/3 depend on the angular kernel too, through the
    angular integral Int_0^pi B(chi) sin^2(chi) dchi (Bobylev's eigenvalue;
    its prefactor depends on how B is normalized). They are what the general
    result gives for flat B at nu = 1 -- not values to be read off a paper on
    inverse-fifth-power molecules.

See ``docs/maxwell_molecule_rates.tex`` for the derivation and for the map onto
the literature. Change ``omega`` away from 1 and every rate here stops applying
because the hierarchy no longer closes; change ``alpha`` and the rates shift
while the closure survives.

Velocity units: the code's temperature is ``T = 2*(mu[4]/n - u^2)/3``, i.e. the
thermal speed squared (2kT_phys/m), not kT/m. All three ICs are normalized to
n = 1, u = 0, m2 = <v^2> = 3/2, hence T = 1.

THE EXACT RESULTS (derived from the pseudo-Maxwell operator)
------------------------------------------------------------
Writing P_ij = <v_i v_j>, m2 = P_kk, m4 = <v^4>, Q_i = <v_i v^2> and
tau_ij = P_ij - (m2/3) delta_ij, and averaging the isotropic scattering over
solid angle:

    dP_ij/dt = (m2/6) delta_ij - P_ij/2
    dQ_i/dt  = -Q_i/3
    dm4/dt   = -m4/3 + (5/9) m2^2 - (1/3) tau:tau

The tau:tau term in the m4 equation is easy to miss because it vanishes for
every isotropic IC, but it is a 50% effect once the pressure tensor is
anisotropic -- see docs/maxwell_molecule_rates.tex section 5. It is why the m4
oracle may be fitted on ``bkw`` but NOT on ``bimodal`` or ``heat_flux``.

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
4. The third moment Q_i = <v_i v^2> -- the heat flux, at u = 0 -- relaxes at
   exactly rate 1/3, for ANY initial condition with u = 0, with no coupling to
   tau_ij. This is the ``heat_flux`` oracle. Together with 2 it fixes the
   Prandtl number of the collision model,

       Pr = c_p mu / k = lambda_q / lambda_tau = (1/3)/(1/2) = 2/3,

   using mu = p/lambda_tau and k = (5/2) p (k_B/m)/lambda_q. That is the
   classical exact Maxwell-molecule value, and it is what the multi-group
   closure has to reproduce as the group count rises -- at low group count the
   per-group re-Maxwellianization over-damps Q and drives Pr toward the BGK
   value of 1. ``validate_0d.py --prandtl`` measures the convergence.
5. A Maxwellian is a fixed point of all three. This is the ``maxwellian``
   oracle.

See ``scripts/validate_0d.py`` for the measured agreement.
"""
import numpy as np


# Exact pseudo-Maxwell relaxation rates in code time units (see module
# docstring: Maxwell collision frequency, isotropic scattering, nu = 1). These
# are consumed as oracles by tests and validate_0d.py.
DEVIATOR_DECAY_RATE = 0.5           # stress deviator P_ij - (m2/3) delta_ij
M4_DEFICIT_DECAY_RATE = 1.0 / 3.0   # m4 - (5/3) m2^2
HEAT_FLUX_DECAY_RATE = 1.0 / 3.0    # Q_i = <v_i v^2>, at u = 0

# Pr = lambda_q / lambda_tau. Both rates carry the same angular factor
# <sin^2 chi>, so the RATIO is the same for every Maxwell-type kernel -- the
# VSS parameter alpha moves the two rates together and cannot move Pr. What
# alpha does move is the Schmidt number, which weights the independent angular
# moment <1 - cos chi>. See docs/maxwell_molecule_rates.tex.
PRANDTL = 2.0 / 3.0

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

    An exact time-dependent solution for Maxwell-type kernels -- one of the
    very few known -- which is what makes it the reference relaxation
    benchmark. Krook & Wu (1977) give it for an arbitrary angular kernel, so
    it covers this code's isotropic case directly.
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


def bkw_m6(t, K0=BKW_K_MIN):
    """Exact <v^6>(t) for BKW.

    From the same isotropic integral that gives bkw_m4, one order higher:
    with I(m) = Int_0^inf v^m exp(-v^2/K) dv = (1/2) K^((m+1)/2) Gamma((m+1)/2),

        <v^6> = (105/8) K^2 (3 - 2K)

    which is 105/8 at K = 1, the Maxwellian value for m2 = 3/2.

    WHY THE RATE STORY DIFFERS FROM m4. Writing K = 1 - eps with
    eps = (1-K0) exp(-t/6), the deficits below their Maxwellian ceilings are

        15/4 - <v^4> = (15/4) eps^2                 <- pure exponential, rate 1/3
        105/8 - <v^6> = (105/8)(3 eps^2 - 2 eps^3)  <- NOT a pure exponential

    The m6 deficit's log-derivative is (1 - eps)/(3 - 2 eps), which is 0.273 at
    the eps = 0.4 that K0 = 3/5 starts from and rises to 1/3 only as eps -> 0.
    So it approaches the asymptotic rate FROM BELOW: a single exponential
    fitted over a run comes out SLOWER than 1/3. Do not fit one and compare it
    against 1/3 the way case_bkw does for m4 -- that reports the eps^3 term as
    a rate error.

    m6 is the harder prediction of the two: it is further from the five
    transported moments, so its error is a more demanding statement about the
    closure than m4's.
    """
    K = bkw_K(t, K0)
    return (105.0 / 8.0) * K**2 * (3.0 - 2.0 * K)


def bkw_moments_box(t=0.0, half_width=3.0, K0=BKW_K_MIN, n_u=20001):
    """Exact (n, m2, m4, m6) of BKW at time t, truncated to the CUBE |v_i| < L.

    WHY THIS EXISTS. bkw_m4 and bkw_m6 are all-space closed forms, but the
    simulation only holds |v_i| < 3 (config_0d MASTER_GRID), so a reconstructed
    moment is missing whatever lives outside the box. That deficit is not
    constant: it grows as the run relaxes and f spreads, from -0.005% (m4) and
    -0.018% (m6) at K = 0.6 to -0.21% and -0.68% at K = 1. Scored against the
    all-space value, a run to t = 3 therefore carries up to -0.05% of spurious
    m4 error and -0.17% of m6 error that belong to the DOMAIN, not the closure
    -- immaterial next to a coarse tree's 9.5%, but a sizeable fraction of what
    a fine tree has left. This function is the reference that removes it.

    HOW. f = C (A + B v^2) exp(-v^2/K) and v^2 = sum_i v_i^2, so every moment
    over a cube factorizes into the 1-D integrals

        J_k = int_{-L}^{L} u^{2k} exp(-u^2/K) du,

    combined by the multinomial expansion of (v_1^2 + v_2^2 + v_3^2)^m. No 3-D
    quadrature is needed, and the result is exact to the 1-D rule's precision.
    """
    K = bkw_K(t, K0)
    u = np.linspace(-half_width, half_width, n_u)
    e = np.exp(-u*u / K)
    J = [np.trapezoid(u**(2*k) * e, u) for k in range(5)]

    # int_box v^{2m} exp(-v^2/K) d^3v, by multinomial expansion of (sum v_i^2)^m
    M = [
        J[0]**3,
        3*J[1]*J[0]**2,
        3*J[2]*J[0]**2 + 6*J[1]**2*J[0],
        3*J[3]*J[0]**2 + 18*J[2]*J[1]*J[0] + 6*J[1]**3,
        3*J[4]*J[0]**2 + 24*J[3]*J[1]*J[0] + 18*J[2]**2*J[0] + 36*J[2]*J[1]**2,
    ]

    C = 1.0 / (2*K * (np.pi*K)**1.5)
    A = 5*K - 3
    B = 2*(1 - K) / K
    moment = lambda m: C * (A * M[m] + B * M[m+1])
    return moment(0), moment(1), moment(2), moment(3)


# Entropy of the equilibrium BKW state, S = (3/2)(1 + ln pi). At K = 1 the BKW
# form IS the Maxwellian pi^-3/2 exp(-v^2) -- n = 1, T = 1 in this code's
# convention -- whose entropy n[ln((pi T)^3/2) + 3/2] is closed-form. Kept as a
# constant because it is the H-theorem ceiling every 0-D relaxation runs to, and
# because it is what bkw_entropy's quadrature is checked against.
BKW_S_EQ = 1.5 * (1.0 + np.log(np.pi))


def bkw_entropy(t=0.0, K0=BKW_K_MIN, n_v=20001, v_max=8.0):
    """Exact S = -int f ln f d^3v for BKW at time t. Rises to BKW_S_EQ.

    WHY THIS IS QUADRATURE AND NOT A FORMULA. Every other BKW oracle here is
    closed-form because the moments of the (a + b v^2) exp(-v^2/K) family are
    Gamma integrals. ln f of that family is not, so there is no equivalent
    expression to write down -- but f is ISOTROPIC, so the 3-D integral is one
    radial quadrature, -4 pi Int v^2 f ln f dv, and 20k points on it is
    converged to far below anything a figure resolves.

    f vanishes at v = 0 when K = 3/5 (that is the BKW hole), where the
    integrand v^2 f ln f -> 0; it is masked rather than evaluated there.

    Integrated over ALL of velocity space, not the code's |v_i| < 3 box. The
    box holds all but ~5e-5 of the mass, worth ~4e-4 nats against S ~ 3, so a
    multi-group entropy measured inside the box is comparable to this to well
    under a part in a thousand -- but it is a truncation difference, not zero.
    """
    K = bkw_K(t, K0)
    v = np.linspace(0.0, v_max * np.sqrt(K), n_v)
    f = bkw(v, 0.0, 0.0, K=K)          # isotropic: f(v,0,0) = f(|v|)
    integrand = np.zeros_like(f)
    ok = f > 0.0
    integrand[ok] = v[ok]**2 * f[ok] * np.log(f[ok])
    return -4.0 * np.pi * np.trapezoid(integrand, v)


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


def bimodal_marginal_x(vx, u=1.0, beta=3.0):
    """Exact marginal f(vx) = int f dvy dvz for ``bimodal``.

    The IC is separable, so integrating out vy,vz only strips the (beta/pi)
    factors off the transverse Gaussian: the SHAPE along vx is the same one
    the slice f(vx,0,0) shows, rescaled. That is not true of ``heat_flux``,
    whose two beams carry different betas -- see heat_flux_marginal_x.
    """
    return 0.5 * np.sqrt(beta/np.pi) \
        * (np.exp(-beta*(vx - u)**2) + np.exp(-beta*(vx + u)**2))


# ----------------------------------------------------------- heat flux

def heat_flux(cx, cy, cz, u=1.0/np.sqrt(2.0), beta_hot=1.0, beta_cold=3.0):
    """Counter-streaming beams at DIFFERENT temperatures: u = 0 but Q != 0.

    A hot beam at +u and an equally weighted cold beam at -u. The momenta
    cancel, so u = 0 and the u = 0 oracles all apply, but the energy does not:
    the hot half carries more of it in +x, which is a heat flux with no bulk
    motion. That is the state the interior of a shock is in, and it is the
    only way to excite Q_i without also giving the gas a drift the exact rates
    would stop covering.

    Carries a stress deviator AND a heat flux at once, by design. The two
    relax at different rates (1/2 and 1/3) and, per the module docstring,
    dQ/dt has NO tau coupling, so a single run yields both -- which is what
    makes Pr = lambda_q/lambda_tau measurable from one trajectory, with the
    tree and the Monte-Carlo noise common to numerator and denominator.

    At the defaults, with T = 1/beta:

        n  = 1,  u = 0,  m2 = u^2 + (3/4)(T_h + T_c) = 3/2
        Q_x = (5/4) u (T_h - T_c) = 0.5893
        P_xx - P_yy = u^2 = 1/2

    Do NOT fit the m4 oracle on this IC: it is strongly anisotropic, and the
    tau:tau forcing makes the m4 deficit a sum of two exponentials whose
    single-exponential fit reads ~40% high. Use ``bkw`` for m4.
    """
    r2_h = (cx - u)**2 + cy**2 + cz**2
    r2_c = (cx + u)**2 + cy**2 + cz**2
    return 0.5 * ((beta_hot/np.pi)**1.5 * np.exp(-beta_hot * r2_h)
                  + (beta_cold/np.pi)**1.5 * np.exp(-beta_cold * r2_c))


def heat_flux_marginal_x(vx, u=1.0/np.sqrt(2.0), beta_hot=1.0, beta_cold=3.0):
    """Exact marginal f(vx) = int f dvy dvz for ``heat_flux``.

    Each beam contributes sqrt(beta/pi) rather than the slice's (beta/pi)^1.5,
    so the cold beam -- the taller and narrower of the two -- loses a factor
    beta_cold/beta_hot = 3 of its prominence relative to the hot one on the way
    from the slice to the marginal. The two views are therefore genuinely
    different statements about this IC, unlike for the separable ``bimodal``.
    """
    return 0.5 * (np.sqrt(beta_hot/np.pi) * np.exp(-beta_hot*(vx - u)**2)
                  + np.sqrt(beta_cold/np.pi) * np.exp(-beta_cold*(vx + u)**2))


# ----------------------------------------------------- two-temperature beams

def two_temp_beams(cx, cy, cz, u_cold=-0.6, beta_cold=4.0, u_hot=0.9,
                   beta_hot=1.2, frac_cold=0.5, beta_perp=3.0):
    """A cold and a hot beam in vx, off-centre; one Maxwellian in vy, vz.

        f = [ frac_cold * G(vx; u_cold, beta_cold)
              + (1 - frac_cold) * G(vx; u_hot, beta_hot) ]
            * (beta_perp/pi) exp(-beta_perp (vy^2 + vz^2)),
        G(v; u, beta) = sqrt(beta/pi) exp(-beta (v - u)^2).

    Non-equilibrium in x only (like ``bimodal``), but with nothing that a
    single split at vx = 0 can exploit: the beams have different temperatures
    (T = 1/beta in this module's exp(-v^2/T) convention: 0.25 and 0.83 at the defaults) and the mixture drifts, so it carries a
    bulk velocity, a normal-stress anisotropy AND a heat flux at once, and
    no mirror symmetry ties the groups together. Built as the collision-
    surrogate test case that should need G >= 3 vx-slabs to represent.

    At the defaults: n = 1, u_x = frac_c u_c + (1-frac_c) u_h = 0.15,
    <vx^2> = 0.856, <vy^2> = <vz^2> = 1/6. NOT covered by the exact rates
    above (u != 0), so the reference is an MC trajectory, not an oracle.
    Separable, so the marginal is just the bracket.
    """
    gx = frac_cold * np.sqrt(beta_cold/np.pi) * np.exp(-beta_cold*(cx - u_cold)**2) \
        + (1.0 - frac_cold) * np.sqrt(beta_hot/np.pi) * np.exp(-beta_hot*(cx - u_hot)**2)
    return gx * (beta_perp/np.pi) * np.exp(-beta_perp*(cy**2 + cz**2))


def mott_smith(cx, cy, cz, mach=5.0, T1=0.1, alpha=0.5, gamma=5.0/3.0):
    """Mott-Smith shock state: upstream + downstream Maxwellians, isotropic each.

        f = w_up M(u1, T1) + (1 - w_up) M(u2, T2),   M(u, T) = Maxwellian at (u, 0, 0)

    The Rankine-Hugoniot jump from upstream Mach ``mach`` (a = sqrt(gamma T / 2)
    in this module's T = 1/beta convention) fixes u2 and T2. ``alpha`` is the
    Mott-Smith mixing fraction in density-weighted form: the PARTICLE weight of
    the upstream beam is w_up = alpha n1 / (alpha n1 + (1 - alpha) n2), with
    n2/n1 the density ratio, so alpha = 0.5 is the shock centre. Total n = 1.

    Unlike ``two_temp_beams`` each beam is isotropic at its own temperature
    (that one shares a single beta_perp), which is what a shock's interior is.
    The shock frame is used: both beams drift in +x. At the defaults (Mach 5,
    T1 = 0.1): u1 = 1.44, u2 = 0.40, T2/T1 = 8.7, n2/n1 = 3.57, w_up = 0.22,
    and the upstream beam is narrow (sigma = sqrt(T1/2) = 0.22).
    NOT covered by the exact rates (u != 0): the reference is an MC trajectory.
    """
    M2 = mach**2
    ratio = (gamma + 1.0) * M2 / ((gamma - 1.0) * M2 + 2.0)
    T2 = T1 * (2.0*gamma*M2 - (gamma - 1.0)) * ((gamma - 1.0)*M2 + 2.0) \
        / ((gamma + 1.0)**2 * M2)
    u1 = mach * np.sqrt(gamma * T1 / 2.0)
    u2 = u1 / ratio
    w_up = alpha / (alpha + (1.0 - alpha) * ratio)

    def mw(u, T):
        return (1.0/(np.pi*T)**1.5) * np.exp(-((cx - u)**2 + cy**2 + cz**2) / T)

    return w_up * mw(u1, T1) + (1.0 - w_up) * mw(u2, T2)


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
    'heat_flux': heat_flux,
    'two_temp_beams': two_temp_beams,
    'mott_smith': mott_smith,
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
