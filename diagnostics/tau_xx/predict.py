import os
import glob, os, re, numpy as np
from scipy.optimize import brentq
exec(open(os.path.join(os.path.dirname(__file__), 'kin.py')).read().split('runs = [')[0])
from src.shock_helper import generate_regular_samples, calc_flux_analytical
from src.config_1d import SIMULATION_PARAMS

def code_flux(U_i,B,ng):
    lam = generate_regular_samples(0,U_i,ng,B,np.zeros((ng,5)),
            n_fine=SIMULATION_PARAMS['n_fine'], analytic_fit=True)[2]
    return calc_flux_analytical(lam,B,ng,U_i).sum(axis=0)

def solve_down(F1,F2,F3,a,Q,u_hi):
    """Downstream (subsonic) root of the 3 conservation laws with closure
       var_x = a*(T/2).  Substituting n=F1/u and A = u*F2/F1 - u^2 gives the
       quadratic  -F1(1+3/a) u^2 + (2+3/a) F2 u + (Q-F3) = 0."""
    A_ = -F1*(1.0 + 3.0/a); B_ = (2.0 + 3.0/a)*F2; C_ = Q - F3
    disc = B_**2 - 4*A_*C_
    r1 = (-B_ + np.sqrt(disc))/(2*A_); r2 = (-B_ - np.sqrt(disc))/(2*A_)
    return min(r1, r2)

print(f'{"run":24s} {"grp":>3s} {"a=var_x/(T/2)":>13s} | {"n_dn measured":>13s} '
      f'{"pred w/ closure":>15s} {"pred if Maxwellian":>18s} {"RH":>7s}')
for Ma, dd in [(2,'simulation_data/Ma2'),(3,'simulation_data/Ma3'),(4,'simulation_data/Ma4'),
               (6,'simulation_data/Ma6'),(9,'simulation_data/Ma9_7g'),(9,'simulation_data/Ma9_12g')]:
    steps=sorted(int(re.search(r'U(\d+).npy',os.path.basename(p)).group(1))
                 for p in glob.glob(os.path.join(dd,'U*.npy')))
    s=steps[-1]
    U=np.load(os.path.join(dd,f'U{s}.npy')); B=np.load(os.path.join(dd,f'bounds{s}.npy'))
    ng=U.shape[1]; B=B.reshape(ng,-1)
    slope,_=drift_and_bulk(dd); w=slope/dt_of(Ma,vmax(dd))
    n2n1,_,_,_=rh(Ma)
    iu, idn = 3, len(U)-8
    # conserved shock-frame fluxes from the UPSTREAM endpoint (F_code - w*U)
    Fu = code_flux(U[iu],B,ng) - w*U[iu].sum(axis=0)
    F1,F2,F3 = Fu[0],Fu[1],Fu[4]
    # downstream closure params, measured
    Fd = code_flux(U[idn],B,ng)
    c=U[idn].sum(axis=0); n=c[0]; u=c[1]/n; T=2/3*(c[4]/n-u**2)
    var_x = Fd[1]/n - u**2
    a = var_x/(T/2)
    var_p = (1.5*T - var_x)/2
    Q = Fd[4] - w*c[4] - n*(u-w)*((u-w)**2 + 3*var_x + 2*var_p)   # residual heat-flux term
    u1_sf = (U[iu].sum(axis=0)[1]/U[iu].sum(axis=0)[0]) - w
    u_cl  = solve_down(F1,F2,F3,a,Q,0.999*u1_sf)
    u_mx  = solve_down(F1,F2,F3,1.0,0.0,0.999*u1_sf)
    print(f'{dd:24s} {ng:3d} {a:13.4f} | {n:13.4f} {F1/u_cl:15.4f} {F1/u_mx:18.4f} {n2n1:7.4f}')
