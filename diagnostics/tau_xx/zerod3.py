import os
"""0-D fix validation.  Use the exact analytic lam from the fit (grid-independent),
but hand collide() a sample grid built with a chosen rule / n_sigma.  Measure the
spurious anisotropy floor collide relaxes to."""
import numpy as np, glob, re
from numba import types
from scipy import special
exec(open(os.path.join(os.path.dirname(__file__), 'fitroundtrip.py')).read().split('# Ma9 downstream')[0])
from src.physics.collide import collide
from src.config_1d import SIMULATION_PARAMS, FREESTREAM_PARAMS, THRESHOLDS

omega=FREESTREAM_PARAMS['omega']; alpha=SIMULATION_PARAMS['alpha']
key_type=types.UniTuple(types.int64,2); sig=0.5**(0.5-omega)/special.gamma(5/2-omega)
n2,u2,T2 = 3.8571, 2.2322, 28.8172
dt=0.005; NS_STEP=200; WARM=110; NCOLL=10000

def build(mu, B, lam, n_fine, rule, n_sigma):
    ng=len(B); tot=n_fine**3
    W=np.zeros(tot*ng); X=np.zeros(tot*ng); Y=np.zeros(tot*ng); Z=np.zeros(tot*ng)
    nv=np.zeros(ng, dtype=np.int64); off=np.arange(ng+1)*tot
    for g in range(ng):
        n_=mu[g,0]
        if n_ <= THRESHOLDS['cell_rho_floor'] or lam[g,4] >= 0: continue
        ux_=mu[g,1]/n_
        T_g=max(2*(mu[g,4]/n_-ux_**2)/3.0,1e-10); vth=np.sqrt(T_g)
        lo=[max(ux_-n_sigma*vth,B[g,0]), max(-n_sigma*vth,B[g,2]), max(-n_sigma*vth,B[g,4])]
        hi=[min(ux_+n_sigma*vth,B[g,1]), min(n_sigma*vth,B[g,3]), min(n_sigma*vth,B[g,5])]
        ax=[]
        for a in range(3):
            if rule=='midpoint':
                h=(hi[a]-lo[a])/n_fine; ax.append(lo[a]+h*(np.arange(n_fine)+0.5))
            else:
                ax.append(np.linspace(lo[a],hi[a],n_fine))
        GX,GY,GZ=np.meshgrid(ax[0],ax[1],ax[2],indexing='ij')
        x,y,z=GX.ravel(),GY.ravel(),GZ.ravel()
        w=np.exp(lam[g,1]*x+lam[g,2]*y+lam[g,3]*z+lam[g,4]*(x**2+y**2+z**2))
        s=w.sum()
        if not np.isfinite(s) or s<=0: continue
        w*= n_/s
        sl=slice(off[g],off[g+1])
        W[sl]=w; X[sl]=x; Y[sl]=y; Z[sl]=z; nv[g]=int((w>1e-12).sum())
    return W,nv,X,Y,Z,off

def run(dd, n_fine, rule, n_sigma):
    s=max(int(re.search(r'bounds(\d+)',p).group(1)) for p in glob.glob(f'{dd}/bounds*.npy'))
    B=np.load(f'{dd}/bounds{s}.npy'); ng=B.shape[0]; B=B.reshape(ng,-1)
    CXL,CXU=float(B[:,0].min()),float(B[:,1].max())
    CYL,CYU=float(B[0,2]),float(B[0,3]); CZL,CZU=float(B[0,4]),float(B[0,5])
    mu,_=exact(n2,u2,T2,B); lam0=np.zeros((ng,5)); hist=[]
    for t in range(NS_STEP):
        lam=generate_regular_samples(0,mu,ng,B,lam0,n_fine=n_fine,analytic_fit=True)[2]
        lam0=lam
        F=calc_flux_analytical(lam,B,ng,mu).sum(axis=0)
        c=mu.sum(axis=0); n=c[0]; u=c[1]/n; T=2/3*(c[4]/n-u**2)
        if t>=WARM: hist.append(100*((F[1]/n-u**2)/(T/2)-1))
        W,nv,X,Y,Z,off = build(mu,B,lam,n_fine,rule,n_sigma)
        coll=collide(X,Y,Z,W,nv,B,ng,NCOLL,CXL,CXU,CYL,CYU,CZL,CZU,key_type,sig,omega,alpha)
        mu[:,0]+=dt*coll[0]; mu[:,1]+=dt*coll[1]; mu[:,4]+=dt*coll[4]
    h=np.array(hist); return h.mean(), h.std()/np.sqrt(len(h))

print(f'{"partition":10s} {"n_fine":>6s} {"rule":>10s} {"n_sigma":>7s} | {"spurious var_x/(T/2)-1":>23s}')
for dd,nf,rule,nsg in [('simulation_data/Ma9_7g',30,'rectangle',3.0),
                       ('simulation_data/Ma9_7g',30,'midpoint', 4.0),
                       ('simulation_data/Ma9_12g',30,'rectangle',3.0),
                       ('simulation_data/Ma9_12g',30,'midpoint', 4.0)]:
    m,se=run(dd,nf,rule,nsg)
    print(f'{dd.split("/")[-1]:10s} {nf:6d} {rule:>10s} {nsg:7.1f} | {m:+16.3f}% +/- {se:.3f}')
