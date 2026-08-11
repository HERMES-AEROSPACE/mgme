import os
import glob, os, re, numpy as np
exec(open(os.path.join(os.path.dirname(__file__), 'kin.py')).read().split('runs = [')[0])

# Shock-frame fluxes of the 3 conserved densities, evaluated at the two
# (near-Maxwellian) endpoints.  u' = u - w, variance = T/2.
#   F1 = n u'                      (mass)
#   F2 = n (u'^2 + T/2)            (x-momentum;  P = nT/2)
#   F3 = n u' (u'^2 + 5T/2)        (energy, = flux of mu[4] = int v^2 f)
def fluxes(n, u, T, w):
    up = u - w
    return np.array([n*up, n*(up**2 + T/2), n*up*(up**2 + 2.5*T)])

runs = [(2,'simulation_data/Ma2'),(3,'simulation_data/Ma3'),(4,'simulation_data/Ma4'),
        (5,'simulation_data/Ma5'),(6,'simulation_data/Ma6'),(7,'simulation_data/Ma7'),
        (8,'simulation_data/Ma8'),(9,'simulation_data/Ma9_12g'),
        (3,'simulation_data_char_baseline'),(9,'simulation_data_matched'),
        (9,'simulation_data_anchor_pP')]
print('shock-frame flux mismatch  100*(F_down/F_up - 1)   [0 = RH satisfied]')
print(f'{"run":33s} {"mass":>7s} {"momentum":>9s} {"energy":>7s} | '
      f'{"n_dn%":>6s} {"u_dn%":>6s} {"T_dn%":>6s} {"P_dn%":>6s}')
for Ma, dd in runs:
    steps=sorted(int(re.search(r'U(\d+).npy',os.path.basename(p)).group(1))
                 for p in glob.glob(os.path.join(dd,'U*.npy')))
    steps=[s for s in steps if s>0]
    U=np.mean([np.load(os.path.join(dd,f'U{s}.npy')) for s in steps[-10:]],axis=0)
    c=U.sum(axis=1); n=c[:,0]; u=c[:,1]/n; T=2/3*(c[:,4]/n-u**2)
    slope,_=drift_and_bulk(dd); w=slope/dt_of(Ma,vmax(dd))
    n2n1,T2nd,u1,u2=rh(Ma)
    T1nd = FREESTREAM_PARAMS['T1']/T_ref
    Fu=fluxes(float(n[:5].mean()), float(u[:5].mean()), float(T[:5].mean()), w)
    sl=slice(-35,-5)
    nd,ud,Td=(float(np.median(n[sl])),float(np.median(u[sl])),float(np.median(T[sl])))
    Fd=fluxes(nd,ud,Td,w)
    r=100*(Fd/Fu-1)
    print(f'{dd:33s} {r[0]:+7.2f} {r[1]:+9.2f} {r[2]:+7.2f} | '
          f'{100*(nd-n2n1)/n2n1:+6.2f} {100*(ud-u2)/u2:+6.2f} '
          f'{100*(Td-T2nd)/T2nd:+6.2f} {100*(nd*Td/(n2n1*T2nd)-1):+6.2f}')
