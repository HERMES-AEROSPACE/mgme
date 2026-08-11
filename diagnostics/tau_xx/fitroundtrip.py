"""Static fit round-trip: EXACT Maxwellian -> analytic group moments -> maxent
fit -> calc_flux_analytical.  No collisions, no time stepping.  Any anisotropy
in the reconstructed flux is fit (Newton/quadrature) error or box truncation."""
import numpy as np, math, glob, os, re
from src.shock_helper import generate_regular_samples, calc_flux_analytical

def box_I(beta, w, lo, hi):
    s = np.sqrt(beta)
    I0 = np.sqrt(np.pi/(4*beta))*(math.erf(s*(hi-w)) - math.erf(s*(lo-w)))
    I1 = (np.exp(-beta*(lo-w)**2) - np.exp(-beta*(hi-w)**2))/(2*beta)
    I2 = (-np.sqrt(np.pi)/(2*s)*((np.exp(-beta*(hi-w)**2)*(hi-w))/np.sqrt(np.pi*beta)
                                 -(np.exp(-beta*(lo-w)**2)*(lo-w))/np.sqrt(np.pi*beta))
          + np.sqrt(np.pi)/(4*np.sqrt(beta**3))*(math.erf(s*(hi-w)) - math.erf(s*(lo-w))))
    return I0, I1, I2   # int 1, int (v-w), int (v-w)^2   over [lo,hi]

def exact(n, u, T, B):
    """Per-group exact moments mu[g] and exact total fluxes of a Maxwellian
    (beta = 1/T, variance T/2) truncated to the union of the group boxes."""
    beta = 1.0/T
    ng = len(B); mu = np.zeros((ng,5)); Fx = np.zeros(5)
    for gI in range(ng):
        xl,xh,yl,yh,zl,zh = B[gI]
        I0x,I1x,I2x = box_I(beta, u, xl, xh)
        I0y,I1y,I2y = box_I(beta, 0., yl, yh)
        I0z,I1z,I2z = box_I(beta, 0., zl, zh)
        m0  = I0x*I0y*I0z
        m1x = (I1x + u*I0x)*I0y*I0z
        m2x = (I2x + 2*u*I1x + u**2*I0x)*I0y*I0z          # int vx^2
        m2y = I0x*I2y*I0z
        m2z = I0x*I0y*I2z
        m3x = ((I2x + 2*u*I1x + u**2*I0x)*I0y*I0z*0)      # placeholder
        mu[gI] = [m0, m1x, 0., 0., m2x + m2y + m2z]
        Fx[0] += m1x
        Fx[1] += m2x
        # int vx*v^2 = int (v_x^3) + vx*(vy^2+vz^2)
        I3x = ( (np.exp(-beta*(xl-u)**2)*((xl-u)**2 + 1/beta)
               - np.exp(-beta*(xh-u)**2)*((xh-u)**2 + 1/beta)) / (2*beta) )  # int (v-u)^3
        m3  = (I3x + 3*u*I2x + 3*u**2*I1x + u**3*I0x)*I0y*I0z                # int vx^3
        Fx[4] += m3 + (I1x + u*I0x)*(I2y*I0z + I0y*I2z)
    A = n/ mu[:,0].sum()
    return A*mu, A*Fx

def report(tag, mu, F, label):
    c = mu.sum(axis=0); n=c[0]; u=c[1]/n; T=2/3*(c[4]/n-u**2)
    var_x = F[1]/n - u**2
    print(f'  {label:34s} var_x/(T/2)-1 = {100*(var_x/(T/2)-1):+7.3f}%   '
          f'(n={n:.5f} u={u:.5f} T={T:.5f})')
    return 100*(var_x/(T/2)-1)

# Ma9 downstream RH state, on the ACTUAL group partitions of the two Ma9 runs
n2, u2, T2 = 3.8571, 2.2322, 28.8172
for dd in ['simulation_data/Ma9_7g', 'simulation_data/Ma9_12g']:
    s = max(int(re.search(r'bounds(\d+)',p).group(1)) for p in glob.glob(f'{dd}/bounds*.npy'))
    B = np.load(f'{dd}/bounds{s}.npy'); ng = B.shape[0]; B = B.reshape(ng,-1)
    mu, Fex = exact(n2, u2, T2, B)
    print(f'\n=== {dd}: {ng} groups, box vx=[{B[:,0].min():.1f},{B[:,1].max():.1f}] '
          f'vy=[{B[0,2]:.1f},{B[0,3]:.1f}]')
    a_trunc = report(dd, mu, Fex, 'EXACT truncated Maxwellian')
    for nf in (21, 31, 51):
        for af in (True, False):
            lam = generate_regular_samples(0, mu, ng, B, np.zeros((ng,5)),
                                           n_fine=nf, analytic_fit=af)[2]
            Ffit = calc_flux_analytical(lam, B, ng, mu).sum(axis=0)
            a_fit = report(dd, mu, Ffit,
                           f'fit n_fine={nf} analytic={str(af):5s}')
            print(f'  {"":34s}   -> fit error alone = {a_fit-a_trunc:+.3f}%')
