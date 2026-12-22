"""One-core cost per cell of the slab and box Delta operators, by phase.

    OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 taskset -c CORE ~/venvs/mgme314/bin/python \
        src/collision_table/box_experiments/time_operators.py slab|box

Run from the repo root, in mgme314 (surrogate314's numpy has a slow BLAS), on
an idle core. slab: bimodal Ma3 shock states. box: 20 near-plate cells of
simulation_data_2d/plate_Ma0.2_Kn0.1_c10/mc_n100000.
"""
import sys,time,glob,numpy as np
sys.path.insert(0,'.')
from scipy import special
from src.physics.maxent_batch import fit_cells_analytic
from src.drivers.boltzmann_2d import shock_config,partition_bounds,initial_state
om=.7; sig=.5**(.5-om)/special.gamma(2.5-om); which=sys.argv[1]
def rep(tag,op,U,lam,ok,npair,n=3):
    op(U,lam,ok); ts=[];tm=[]
    for _ in range(n):
        for k in op.timers: op.timers[k]=0.
        t=time.perf_counter(); op(U,lam,ok); ts.append(time.perf_counter()-t); tm.append(dict(op.timers))
    i=int(np.argmin(ts)); N=len(U)
    print(f'{tag}: {N} cells, {npair/N:.0f} pair rows/cell | total {1e3*ts[i]/N:.3f} ms/cell |',{k:round(1e3*v/N,3) for k,v in tm[i].items()},f'| per row: total {1e6*ts[i]/npair:.1f} us, net {1e6*tm[i]["net"]/npair:.1f} us',flush=True)
if which=='slab':
    from src.collision_table import slab_gain_nn as SG
    from src.collision_table.slab_fast import FastRates
    for G,cuts in ((7,None),(12,[-2.375,-1.,0.,.75,1.5,2.3125,3.1,3.875,4.65,5.4375,6.2])):
        c=shock_config(3.0,cuts); c['GAS']['omega']=om
        b=partition_bounds(c['PARTITION']['vx_cuts'],[],c['VELOCITY_SPACE']); ph=c['PHYS_SPACE']
        xc=ph['x0']+(np.arange(ph['Nx'])+.5)*ph['Lx']/ph['Nx']; st=c['SIMULATION_PARAMS']['ic_shock']
        # bimodal (Mott-Smith) shock states: a real non-equilibrium mix, not the Maxwellian ramp
        from src.wall_bc import maxwellian_box as mb
        f=1/(1+np.exp(-xc/1.5)); A,B=[np.array([mb(st['n'+s],(st['u'+s],0,0),st['T'+s],q)[0] for q in b]) for s in '12']
        U=(1-f)[:,None,None]*A+f[:,None,None]*B
        lam,ok=fit_cells_analytic(U,np.zeros_like(U),b,1e-5,4.)
        for mt in (False,True):
            net=SG.GainNet(f'{SG.RES}/gain_nn_delta_w256_e1000_c2.npz')
            op=FastRates(net,om,sig,b,1e-5,1e-14,mtable=mt)
            op(U,lam,ok); n=op.stats['pairs']
            rep(f'slab {len(b)}g mtable={mt}',op,U,lam,ok,n,5)
else:
    from src.collision_table.box_delta import BoxDeltaRates
    D='simulation_data_2d/plate_Ma0.2_Kn0.1_c10/mc_n100000/'
    b=np.load(D+'bounds.npy'); U=np.load(D+'U6000.npy')[8:28:2,:2].reshape(-1,16,5)
    lam,ok=fit_cells_analytic(U,np.zeros_like(U),b,1e-5,4.)
    op=BoxDeltaRates('src/collision_table/results/box_delta_pilot.npz',om,sig,b,1e-5,threads=1)
    op(U,lam,ok); rep('box 16g pilot w512',op,U,lam,ok,2*op.stats['couples'],3)
