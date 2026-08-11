import os
"""The sample weights are a RECTANGLE rule (equal weight per node, incl.
endpoints).  Over a group slab the Gaussian does not vanish at the slab edges
-> O(1/n) endpoint error.  Does a proper quadrature rule remove the spurious
anisotropy, at identical node count / cost?"""
import numpy as np, glob, re
exec(open(os.path.join(os.path.dirname(__file__), 'fitroundtrip.py')).read().split('# Ma9 downstream')[0])

n2,u2,T2 = 3.8571, 2.2322, 28.8172
NS = 3.0

def axis_nodes(lo, hi, n, rule):
    if rule == 'midpoint':
        h = (hi-lo)/n
        return lo + h*(np.arange(n)+0.5), np.full(n, 1.0)
    v = np.linspace(lo, hi, n)
    if rule == 'rectangle':        # what the code does now
        q = np.ones(n)
    elif rule == 'trapezoid':
        q = np.ones(n); q[0] = q[-1] = 0.5
    elif rule == 'simpson':
        q = np.ones(n); q[1:-1:2] = 4.0; q[2:-1:2] = 2.0; q[0] = q[-1] = 1.0
    return v, q

def sampled_moments(B, n_fine, rule):
    """Replicates generate_regular_samples: per group, grid over the box
    clipped to the GROUP's own mean +/- n_sigma*sqrt(T_group), weights
    normalized so the group's sample-sum density == its exact moment n_g."""
    beta = 1.0/T2
    mu_ex, _ = exact(n2, u2, T2, B)
    S = np.zeros(4)          # sum w, w*vx, w*vx^2, w*v^2
    for gI in range(len(B)):
        ng_, px_, _, _, e_ = mu_ex[gI]
        ux_ = px_/ng_
        T_g = max(2*(e_/ng_ - ux_**2)/3.0, 1e-10)      # group's own temperature
        vth = np.sqrt(T_g)                              # <- group v_th, as in the code
        lo = [max(ux_-NS*vth, B[gI,0]), max(-NS*vth, B[gI,2]), max(-NS*vth, B[gI,4])]
        hi = [min(ux_+NS*vth, B[gI,1]), min(NS*vth, B[gI,3]), min(NS*vth, B[gI,5])]
        gx,qx = axis_nodes(lo[0],hi[0],n_fine,rule)
        gy,qy = axis_nodes(lo[1],hi[1],n_fine,rule)
        gz,qz = axis_nodes(lo[2],hi[2],n_fine,rule)
        X,Y,Z = np.meshgrid(gx,gy,gz, indexing='ij')
        QX,QY,QZ = np.meshgrid(qx,qy,qz, indexing='ij')
        f = np.exp(-beta*((X-u2)**2 + Y**2 + Z**2))
        w = (QX*QY*QZ*f).ravel()
        w = w * (ng_ / w.sum())                         # <- per-group normalization
        x,y,z = X.ravel(), Y.ravel(), Z.ravel()
        S += [w.sum(), (w*x).sum(), (w*x**2).sum(), (w*(x**2+y**2+z**2)).sum()]
    n,px,vx2,v2 = S
    u = px/n; var_x = vx2/n - u**2; T = 2/3*(v2/n - u**2)
    return 100*(var_x/(T/2) - 1)

for dd in ['simulation_data/Ma9_7g','simulation_data/Ma9_12g']:
    s=max(int(re.search(r'bounds(\d+)',p).group(1)) for p in glob.glob(f'{dd}/bounds*.npy'))
    B=np.load(f'{dd}/bounds{s}.npy'); ng=B.shape[0]; B=B.reshape(ng,-1)
    print(f'\n=== {dd.split("/")[-1]} ({ng} groups)   spurious var_x/(T/2)-1 of the SAMPLE grid')
    print(f'{"n_fine":>6s} | ' + ''.join(f'{r:>12s}' for r in
          ('rectangle','midpoint','trapezoid','simpson')))
    for nf in (15, 21, 31, 51):
        row = ''.join(f'{sampled_moments(B,nf,r):+11.4f}%' for r in
                      ('rectangle','midpoint','trapezoid','simpson'))
        print(f'{nf:6d} | {row}')
