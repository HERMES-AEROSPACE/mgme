import glob
import os
import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from ..physics.moments import invert
from ..config_1d import PHYS_SPACE, CONSTANTS, FREESTREAM_PARAMS
from scipy.interpolate import interp1d

# Discover the saved U*.npy frames (every 50 steps) and sort by step index.
_U_FILES = glob.glob('simulation_data/U*.npy')
_STEP_RE = re.compile(r'U(\d+)\.npy$')
_STEPS = sorted(
    int(_STEP_RE.search(os.path.basename(p)).group(1))
    for p in _U_FILES
    if _STEP_RE.search(os.path.basename(p))
)
if not _STEPS:
    raise FileNotFoundError('No simulation_data/U*.npy frames found.')
DT_PER_STEP = 0.3  # per-timestep nondimensional time; adjust if dt changed.


dsmc = np.loadtxt('plots/dsmc.txt')
dsmcT = np.loadtxt('plots/dsmcT.txt')
alsmeyer_205 = np.loadtxt('plots/alsmeyer_205.txt')
alsmeyer_9 = np.loadtxt('plots/alsmeyer_9.txt')
plt.rc('font', family='serif')
fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111)

# ax.plot(1 - dsmc[:, 0], dsmc[:, 1], '--', color='black')
# ax.plot(1 - dsmcT[:, 0], dsmcT[:, 1], '--', color='red')
line1, = ax.plot([], [], color='black', label='Density')
line2, = ax.plot([], [], color='red', label='Temperature')
line3, = ax.plot([], [], '--', color='black', label='Velocity')
lines = [line1, line2]

ax.set_xlabel('Scaled Location', fontsize=18)
ax.set_ylabel('Normalized Property', fontsize=18)
ax.legend(loc='upper left', fontsize=14)

R = CONSTANTS['R']
m = CONSTANTS['m']
T1 = FREESTREAM_PARAMS['T1']
P1 = FREESTREAM_PARAMS['P1']
d_ref = CONSTANTS['d']
gamma = CONSTANTS['gamma']
rho1    = P1 / (R * T1)
n_ref = P1/(R * T1) * 1/m
sigma_ref = np.pi * d_ref**2
lam_ref = 1/(n_ref * sigma_ref)

mu_argon_300K = 2.2948e-5   # Pa.s
lam_alsmeyer  = 16/5 * mu_argon_300K / (rho1 * np.sqrt(2 * np.pi * R * T1))
_XJ_RANGE = PHYS_SPACE['xj_range']
_X_SCALE_FACTOR = lam_ref / lam_alsmeyer

def _xgrid_for(num_xj):
    return np.linspace(_XJ_RANGE[0], _XJ_RANGE[1], num_xj) * _X_SCALE_FACTOR

ax.set_xlim(-20.0, 20.0)
ax.set_ylim(-0.05, 1.65)
ax.tick_params(axis='both', labelsize=14)
plt.locator_params(axis='both', nbins=10)
ax.minorticks_on()
ax.grid()
title = ax.set_title('', fontsize=18)
n2_true = 3.857142857142857
T2_true = 28.774928774928767
anim_running = True

def init():
    title.set_text('')
    for line in lines:
        line.set_data([], [])
        
    return lines, title

def update(i):
    step = _STEPS[i]
    data = np.load('simulation_data/U{}.npy'.format(step))
    x_scale = _xgrid_for(data.shape[0])
    n = np.sum(data, axis=1)[:, 0]
    u = np.sum(data, axis=1)[:, 1]
    e = np.sum(data, axis=1)[:, 4]
    temperature = 2/3 * ((e / n) - (u / n)**2)
    vel = u / n
    n_scale = (n - n[0]) / (n2_true - n[0])
    vel_scale = (vel - vel[-1]) / (vel[0] - vel[-1])
    temperature_scale = (temperature - temperature[0]) / (T2_true - temperature[0])
    shock_thick = (np.max(n_scale) - np.min(n_scale)) / np.max(np.abs(np.gradient(n_scale, x_scale)))
    thick = 1.098/shock_thick

    interp    = interp1d(n_scale, x_scale)
    x_center  = interp(0.5)

    line1.set_data(x_scale - x_center, n_scale)
    line2.set_data(x_scale - x_center, temperature_scale)
    line3.set_data(alsmeyer_9[:, 0], alsmeyer_9[:, 1])

    grad = np.max(np.abs(np.gradient(n_scale, x_scale)))

    # p = 52
    # negx_n = np.sum(data[p, 0:4], axis=0)[0]
    # posx_n = np.sum(data[p, 4:], axis=0)[0]
    # negx_u = np.sum(data[p, 0:4], axis=0)[1]
    # posx_u = np.sum(data[p, 4:], axis=0)[1]
    # negx_e = np.sum(data[p, 0:4], axis=0)[4]
    # posx_e = np.sum(data[p, 4:], axis=0)[4]
    # cx_vec, cy_vec, cz_vec = np.linspace(-5, 5.5, 106), np.linspace(-5, 5.5, 106), np.linspace(-5, 5.5, 106)
    # cx, cy, cz = np.meshgrid(cx_vec, cy_vec, cz_vec, indexing='ij')

    # point = (x[p] - x.min()) / (x.max() - x.min())

    # A, b, wx, _, _ = invert([negx_n, negx_u, 0.0, 0.0, negx_e], [1.0, 0.0, 0.0, 0.0], {'ci_cx': -5, 'cf_cx': 1.2, 'ci_cy': -5, 'cf_cy': 5.5, 'ci_cz': -5, 'cf_cz': 5.5})
    # negx_f = np.trapezoid(np.trapezoid(A * np.exp(-b * ((cx - wx)**2 + cy**2 + cz**2)), cz_vec, axis=2), cy_vec, axis=1)

    # A, b, wx, _, _ = invert([posx_n, posx_u, 0.0, 0.0, posx_e], [1.0, 0.0, 0.0, 0.0], {'ci_cx': 1.2, 'cf_cx': 5.5, 'ci_cy': -5, 'cf_cy': 5.5, 'ci_cz': -5, 'cf_cz': 5.5})
    # posx_f = np.trapezoid(np.trapezoid(A * np.exp(-b * ((cx - wx)**2 + cy**2 + cz**2)), cz_vec, axis=2), cy_vec, axis=1)

    # line1.set_data(cx_vec[0:63], negx_f[0:63])
    # line2.set_data(cx_vec[62:], posx_f[62:])
    # if i > 115169
    #     title.set_text(f't = {t:.2f}')
    # else:
    t = step * DT_PER_STEP
    # title.set_text(f't = {t:.3f}, rst = {grad:.4f}')

    return lines, title

def on_key(event):
    global anim_running
    if event.key == ' ':  # Space bar
        if anim_running:
            anim.pause()
            anim_running = False
        else:
            anim.resume()
            anim_running = True

anim = FuncAnimation(fig, update, init_func=init, frames=40, blit=False, interval=200)
anim.save('plots/evo.gif')
fig.canvas.mpl_connect('key_press_event', on_key)
plt.show()