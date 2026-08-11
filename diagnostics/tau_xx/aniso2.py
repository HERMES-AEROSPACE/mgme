import os
import glob, os, re, numpy as np
exec(open(os.path.join(os.path.dirname(__file__), 'kin.py')).read().split('runs = [')[0])
from src.shock_helper import generate_regular_samples, calc_flux_analytical
from src.config_1d import SIMULATION_PARAMS

def code_flux(U_i, B, ng):
    lam = generate_regular_samples(0, U_i, ng, B, np.zeros((ng,5)),
            n_fine=SIMULATION_PARAMS['n_fine'], analytic_fit=True)[2]
    return calc_flux_analytical(lam, B, ng, U_i).sum(axis=0)

print('DOWNSTREAM ENDPOINT: residual anisotropy of the transported closure')
print('  var_x = F_code[1]/n - u^2   vs   mean variance = T/2   (equal <=> Maxwellian)')
print(f'\n{"run":24s} {"grp":>3s} {"var_x/(T/2)-1":>13s} {"mom-flux excess":>15s} '
      f'{"n deficit":>10s} {"Tx_saved-based":>14s}')
for Ma, dd in [(2,'simulation_data/Ma2'),(3,'simulation_data/Ma3'),(4,'simulation_data/Ma4'),
               (5,'simulation_data/Ma5'),(6,'simulation_data/Ma6'),(7,'simulation_data/Ma7'),
               (8,'simulation_data/Ma8'),(9,'simulation_data/Ma9_7g'),(9,'simulation_data/Ma9_12g')]:
    steps=sorted(int(re.search(r'U(\d+).npy',os.path.basename(p)).group(1))
                 for p in glob.glob(os.path.join(dd,'U*.npy')))
    s=steps[-1]
    U=np.load(os.path.join(dd,f'U{s}.npy')); B=np.load(os.path.join(dd,f'bounds{s}.npy'))
    Txs=np.load(os.path.join(dd,f'Tx{s}.npy'))
    ng=U.shape[1]; B=B.reshape(ng,-1); i=len(U)-8
    Fc=code_flux(U[i],B,ng)
    c=U[i].sum(axis=0); n=c[0]; u=c[1]/n; T=2/3*(c[4]/n-u**2)
    var_x = Fc[1]/n - u**2
    aniso = 100*(var_x/(T/2)-1)
    momx  = 100*(n*(var_x-T/2))/(n*(u**2+T/2))
    n2n1,_,_,_ = rh(Ma)
    ndef = 100*(float(np.median(U.sum(axis=1)[-35:-5,0]))-n2n1)/n2n1
    at   = 100*(Txs[i]/(T/2)-1)
    print(f'{dd:24s} {ng:3d} {aniso:+12.2f}% {momx:+14.2f}% {ndef:+9.2f}% {at:+13.2f}%')
