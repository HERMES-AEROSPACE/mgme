import glob, os, re, numpy as np
from src.config_1d import PHYS_SPACE, SIMULATION_PARAMS, CONSTANTS, FREESTREAM_PARAMS

g   = CONSTANTS['gamma']; R = CONSTANTS['R']; k = CONSTANTS['k']
m   = CONSTANTS['m']; d = CONSTANTS['d']; d_ref = CONSTANTS['d']
T1  = FREESTREAM_PARAMS['T1']; P1 = FREESTREAM_PARAMS['P1']
omega = SIMULATION_PARAMS.get('omega', 0.7)
cfl = SIMULATION_PARAMS['cfl']
T_ref = 273.0
c_ref = np.sqrt(2*k*T_ref/m)
x = np.linspace(*PHYS_SPACE['xj_range'], PHYS_SPACE['num_xj'])
dx = x[1]-x[0]

def rh(Ma):
    n2n1 = (g+1)*Ma**2/((g-1)*Ma**2+2)
    T2T1 = (((g-1)*Ma**2+2)*(2*g*Ma**2-(g-1)))/((g+1)**2*Ma**2)
    u1nd = Ma*np.sqrt(g*R*T1)/c_ref
    return n2n1, T2T1*T1/T_ref, u1nd, u1nd/n2n1     # n2/n1, T2_nd, u1_nd, u2_nd

def dt_of(Ma, vmax):
    n2n1, T2nd, _, _ = rh(Ma)
    T_d = 1.0
    tc_vhs = 1/(2*(d/d_ref)**2 * n2n1 * np.sqrt(2*T_d/np.pi) * (T2nd/T_d)**(1-omega))
    return float(np.round(cfl*min(tc_vhs, dx/vmax), 3))

def drift_and_bulk(dd):
    steps = sorted(int(re.search(r'U(\d+).npy', os.path.basename(p)).group(1))
                   for p in glob.glob(os.path.join(dd,'U*.npy')))
    steps = [s for s in steps if s>0]
    xs=[]
    for s in steps:
        n = np.load(os.path.join(dd,f'U{s}.npy')).sum(axis=1)[:,0]
        nu=n[:5].mean(); nd=float(np.median(n[-35:-5])); mid=.5*(nu+nd)
        j=np.where(np.diff(np.sign(n-mid)))[0]
        xs.append(float(np.interp(mid,[n[j[0]],n[j[0]+1]],[x[j[0]],x[j[0]+1]])))
    st=np.array(steps); xs=np.array(xs); h=len(st)//2
    slope = np.polyfit(st[h:], xs[h:], 1)[0]
    U = np.mean([np.load(os.path.join(dd,f'U{s}.npy')) for s in steps[-10:]], axis=0)
    n = U.sum(axis=1)[:,0]
    return slope, float(np.median(n[-35:-5]))

def vmax(dd):
    bs = sorted(glob.glob(os.path.join(dd,'bounds*.npy')),
                key=lambda p:int(re.search(r'bounds(\d+)',p).group(1)))
    b = np.load(bs[-1])          # (num_groups, 3, 2) presumably
    bx = b[...,0,:] if b.ndim==3 else b
    return float(max(abs(bx.min()), abs(bx.max())))

runs = [(2,'simulation_data/Ma2'),(3,'simulation_data/Ma3'),(4,'simulation_data/Ma4'),
        (5,'simulation_data/Ma5'),(6,'simulation_data/Ma6'),(7,'simulation_data/Ma7'),
        (8,'simulation_data/Ma8'),(9,'simulation_data/Ma9_12g'),(9,'simulation_data/Ma9_7g'),
        (3,'simulation_data_char_baseline'),(3,'simulation_data_ma3_kinetic'),
        (3,'simulation_data_zerograd_baseline'),(9,'simulation_data_matched'),
        (2,'simulation_data_matched_ma2'),(9,'simulation_data_anchor_pP'),
        (9,'simulation_data_kinetic_perGroupA')]

print(f'{"run":34s} {"Ma":>2s} {"dt":>6s} {"w=drift/dt":>11s} {"pred defl%":>10s} {"meas defl%":>10s} {"ratio":>6s}')
for Ma, dd in runs:
    if not os.path.isdir(dd): continue
    try:
        vm = vmax(dd); dtv = dt_of(Ma, vm)
        slope, nb = drift_and_bulk(dd)
    except Exception as e:
        print(f'{dd:34s} ERR {e}'); continue
    n2n1, T2nd, u1, u2 = rh(Ma)
    w = slope/dtv
    pred = 100*(((u1-w)/(u2-w))*(u2/u1) - 1)
    meas = 100*(nb-n2n1)/n2n1
    print(f'{dd:34s} {Ma:2d} {dtv:6.3f} {w:+11.4f} {pred:+10.2f} {meas:+10.2f} '
          f'{(meas/pred if pred else np.nan):6.2f}')

print()
print('DECOMPOSITION  n_dn/n2_RH = (1 - w/u1) * u2_RH/(u_dn - w)')
print(f'{"run":34s} {"w":>8s} {"u_dn":>7s} {"u2_RH":>7s} {"u_dn-w":>7s} '
      f'{"fluxfac%":>8s} {"velfac%":>8s} {"total%":>7s} {"meas%":>7s} {"sf-flux flat%":>13s}')
for Ma, dd in runs:
    if not os.path.isdir(dd): continue
    steps = sorted(int(re.search(r'U(\d+).npy', os.path.basename(p)).group(1))
                   for p in glob.glob(os.path.join(dd,'U*.npy')))
    steps=[s for s in steps if s>0]
    U = np.mean([np.load(os.path.join(dd,f'U{s}.npy')) for s in steps[-10:]], axis=0)
    cell = U.sum(axis=1); n = cell[:,0]; u = cell[:,1]/n
    slope,_ = drift_and_bulk(dd); dtv = dt_of(Ma, vmax(dd)); w = slope/dtv
    n2n1,T2nd,u1,u2 = rh(Ma)
    sl=slice(-35,-5)
    n_dn=float(np.median(n[sl])); u_dn=float(np.median(u[sl]))
    n_up=float(n[:5].mean()); u_up=float(u[:5].mean())
    fluxfac = (u_up - w)/u_up * n_up          # ~ n1(1-w/u1)
    velfac  = u2/(u_dn - w)
    total = 100*(fluxfac*velfac/n2n1 - 1)
    meas  = 100*(n_dn - n2n1)/n2n1
    # shock-frame mass flux flatness across the domain (excl. 5 edge cells)
    F = n*(u - w); Fi = F[5:-5]
    flat = 100*(Fi.max()-Fi.min())/np.median(Fi)
    print(f'{dd:34s} {w:+8.4f} {u_dn:7.4f} {u2:7.4f} {u_dn-w:7.4f} '
          f'{100*(fluxfac/n_up-1):+8.2f} {100*(velfac-1):+8.2f} {total:+7.2f} {meas:+7.2f} {flat:13.2f}')
