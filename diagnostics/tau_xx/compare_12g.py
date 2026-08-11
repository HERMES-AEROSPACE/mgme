import os
"""Ma3 thickness-recovery test: 7g-baseline vs 7g-fixed vs 12g-fixed.
Extends compare_fix.py with the 12-group (max_depth=4) fixed run to check
whether resolving f(vx) rebuilds *real* anisotropy and thickens the shock
toward DSMC (lam/delta -> 0.2796), while the downstream anisotropy floor
stays ~0 (i.e. the anisotropy is physical, not the spurious quadrature floor)."""
import numpy as np, glob, os, re
exec(open(os.path.join(os.path.dirname(__file__), 'kin.py')).read().split('runs = [')[0])
from src.shock_helper import generate_regular_samples, calc_flux_analytical
from src.config_1d import SIMULATION_PARAMS

Ma=3; n2n1,T2nd,u1,u2 = rh(Ma)
x = np.linspace(*PHYS_SPACE['xj_range'], PHYS_SPACE['num_xj'])

def code_flux(U_i,B,ng,nsig):
    lam = generate_regular_samples(0,U_i,ng,B,np.zeros((ng,5)),
            n_sigma=nsig, n_fine=SIMULATION_PARAMS['n_fine'], analytic_fit=True)[2]
    return calc_flux_analytical(lam,B,ng,U_i).sum(axis=0)

print(f'{"":26s} {"ng":>3s} {"aniso var_x/(T/2)-1":>19s} {"n_down":>8s} {"vs RH":>8s} {"u_down":>8s} '
      f'{"T_down":>8s} {"lam/delta":>9s} {"vs DSMC":>8s} {"drift/step":>11s}')
DSMC=0.2796
for dd,nsig,tag in [('simulation_data/Ma3',3.0,'baseline 7g (rect ns=3)'),
                    ('simulation_data_ma3_fix',4.0,'FIXED 7g (midpt ns=4)'),
                    ('simulation_data_ma3_12g_fix',4.0,'FIXED 12g (midpt ns=4)')]:
    if not glob.glob(f'{dd}/U*.npy'):
        print(f'{tag:26s}  (no data yet at {dd})'); continue
    steps=sorted(int(re.search(r'U(\d+).npy',os.path.basename(p)).group(1))
                 for p in glob.glob(f'{dd}/U*.npy'))
    steps=[s for s in steps if s>0]
    s=steps[-1]
    U1=np.load(f'{dd}/U{s}.npy'); B=np.load(f'{dd}/bounds{s}.npy')
    ng=U1.shape[1]; B=B.reshape(ng,-1)
    i=len(U1)-8
    Fc=code_flux(U1[i],B,ng,nsig)
    c=U1[i].sum(axis=0); n_=c[0]; u_=c[1]/n_; T_=2/3*(c[4]/n_-u_**2)
    aniso=100*((Fc[1]/n_-u_**2)/(T_/2)-1)
    # profile from avg of last 10 snapshots
    U=np.mean([np.load(f'{dd}/U{q}.npy') for q in steps[-10:]],axis=0)
    cc=U.sum(axis=1); n=cc[:,0]; u=cc[:,1]/n; T=2/3*(cc[:,4]/n-u**2)
    sl=slice(-35,-5)
    nd=float(np.median(n[sl])); ud=float(np.median(u[sl])); Td=float(np.median(T[sl]))
    n_norm_RH=(n-1.0)/(n2n1-1.0)
    R_=CONSTANTS['R']; T1_=FREESTREAM_PARAMS['T1']; d_=CONSTANTS['d']; m_=CONSTANTS['m']
    rho1_=FREESTREAM_PARAMS['P1']/(R_*T1_); n_ref_=rho1_/m_
    lam_ref_=1.0/(n_ref_*np.pi*d_**2)
    mu_vhs=2.117e-5
    lam_als=16/5*mu_vhs/(rho1_*np.sqrt(2*np.pi*R_*T1_))
    xa=x*(lam_ref_/lam_als)
    inv=float(np.abs(np.gradient(n_norm_RH,xa))[2:-2].max())
    slope,_=drift_and_bulk(dd)
    print(f'{tag:26s} {ng:3d} {aniso:+18.2f}% {nd:8.4f} {100*(nd-n2n1)/n2n1:+7.2f}% {ud:8.4f} '
          f'{Td:8.4f} {inv:9.4f} {100*(inv-DSMC)/DSMC:+7.2f}% {slope:+11.2e} [step {s}]')
print(f'{"analytic RH":26s} {"":3s} {0.0:+18.2f}% {n2n1:8.4f} {0.0:+7.2f}% {u2:8.4f} {T2nd:8.4f}')
print(f'\nDSMC Ma3 reference: lam/delta = {DSMC}   (lam/delta larger = THINNER shock)')
