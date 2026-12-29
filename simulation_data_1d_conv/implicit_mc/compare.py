"""Pooled comparison with the explicit run's profile: mean of blocks, per run. Density and moments per group."""
import numpy as np, glob, re
D='simulation_data_1d_conv/'; num=lambda f:int(re.findall(r'U(\d+)\.',f)[-1])
F=sorted(glob.glob(D+'amr_3x3/M3/U[0-9]*.npy'),key=num)[-8:]; E=np.mean([np.load(f) for f in F],0)
x=np.linspace(-15,15,301)[1:-1]
def norm(U):
    r=U[...,0].sum(1); u=U[...,1].sum(1)/r; T=(U[...,4].sum(1)/r-u*u)/1.5; y=(r-r[0])/(r[-1]-r[0]); x0=np.interp(.5,np.maximum.accumulate(y),x)
    f=lambda q:np.interp(np.linspace(-8,8,161),x-x0,q)
    return f(r),f(u),f(T),x0,np.array([f(U[:,g,0]) for g in range(U.shape[1])])
e=norm(E)
for n in ('s1','s2','s3','long'):
    G=[f for f in sorted(glob.glob(D+f'implicit_mc/{n}/U*.npy'),key=num) if num(f)>50]; q=norm(np.mean([np.load(f) for f in G],0))
    print(n,'max dev from explicit, pct of jump: n %.2f u %.2f T %.2f'%tuple(100*abs(q[k]-e[k]).max()/abs(e[k][-1]-e[k][0]) for k in range(3)),'| groups: sum|dn|/n worst x %.2f%%'%(100*(abs(q[4]-e[4]).sum(0)/e[4].sum(0)).max()),'x0 %.3f vs %.3f'%(q[3],e[3]))
