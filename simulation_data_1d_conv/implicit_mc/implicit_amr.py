"""PROTOTYPE: implicit_mc.py with AMR in vx, from the vx = 0 cut only. No explicit run is used. From the repo root:

    python simulation_data_1d_conv/implicit_mc/implicit_amr.py --mach 3 --out DIR

Rounds: each has --round steps at n_coll --n1, dt growing again from --dt0; Dbar and the split signal restart. At its end every
slab whose signal is above the threshold is halved. Signal = shock_boxes' (rates of the two vx halves, norm x explicit dt / cell
total, largest cell), but of the averaged rates; the threshold is 0.93 x that of shock_boxes, because the norm of one noisy
sample reads ~7% higher (split_signal.py). shock_boxes' second condition (accumulated KL) is left out: it counts steps.
A round without a split ends the refinement; then --final steps at --n2, checked once more half way through.
"""
import argparse, json, os, sys, time
sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from implicit_mc import *
from src.amr.shock_amr import halve_boxes
from src.drivers.shock_boxes import transverse_edges


class AmrShock(Shock):
    def __init__(self, mach, NX=301):
        lo, hi, w = C.VELOCITY_BOXES[int(mach)]
        self.NX, self.floor = NX, 1e-7
        self.omega = C.FREESTREAM_PARAMS['omega']; self.sigma = .5**(.5 - self.omega) / math.gamma(2.5 - self.omega)
        self.x = np.linspace(*C.PHYS_SPACE['xj_range'], NX); self.dx = self.x[1] - self.x[0]
        self.dt_exp = .5 * self.dx / max(-lo, hi)
        (_, u1, T1), (n2, _, T2) = shock_states(mach)
        r = .5 * (1 - np.cos(np.pi * np.clip((self.x + 10) / 20, 0, 1)))
        self.ic = 1 + r*(n2-1), u1*(1 + r*(1/n2-1)), T1 + r*(T2-T1)
        self.e = transverse_edges(C.SHOCK_BOXES['transverse_cuts'], w, mach)
        self.thr = .93 * C.SHOCK_BOXES['rate_split_threshold'] * self.dx / C.SHOCK_BOXES['dx_ref']
        self.min_width = (hi - lo) / 2**8
        self.partition(np.array([lo, 0., hi]), start=True)

    def partition(self, ex, start=False):
        """Groups on the slabs ex. U0: the start in all cells, or after a split only the two end states (all ghosts() needs)."""
        e = self.e; self.edges = [ex, e, e]; n = len(e) - 1
        self.B = np.array([[ex[i], ex[i+1], e[j], e[j+1], e[k], e[k+1]] for i in range(len(ex)-1) for j in range(n) for k in range(n)])
        self.G, self.pos = len(self.B), self.B[:, 0] >= 0
        ic = self.ic if start else [q[[0, -1]] for q in self.ic]
        self.U0 = ic_analytic(*ic, len(ic[0]), self.B)

    def signal(self, half, U):
        return (np.linalg.norm(half * self.dt_exp, axis=3).sum(2) / np.linalg.norm(U.sum(1), axis=1)[:, None]).max(0)

    def split(self, todo, U, lam, ok):
        """Halve the slabs in todo (moments cut with the groups' fits)."""
        ex, nt = self.edges[0], (len(self.e) - 1)**2
        V, L, new = [], [], [ex[0]]
        for i in range(len(ex) - 1):
            sl = range(nt*i, nt*(i+1))
            if i in todo:
                h = [halve_boxes(U[:, j], lam[:, j], ok[:, j], ex[i], ex[i+1]) for j in sl]
                V += [np.stack([a for a, _ in h], 1), np.stack([b for _, b in h], 1)]; L += [lam[:, sl]] * 2
                new.append(.5 * (ex[i] + ex[i+1]))
            else:
                V.append(U[:, sl]); L.append(lam[:, sl])
            new.append(ex[i+1])
        self.partition(np.array(new))
        return np.concatenate(V, 1), np.concatenate(L, 1)


def main():
    p = argparse.ArgumentParser(); a = p.add_argument
    a('--mach', type=float, default=3.); a('--out', required=True); a('--n1', type=float, default=1e5); a('--n2', type=float, default=1e5)
    a('--round', type=int, default=10); a('--final', type=int, default=60); a('--dt0', type=float, default=.1); a('--dt-max', type=float, default=4.)
    a('--dt-coarse', type=float, default=.4, help='largest dt while there are fewer than 7 slabs')
    a('--power', type=float, default=.7); a('--threads', type=int, default=24); a('--max-steps', type=int, default=300)
    a = p.parse_args(); numba.set_num_threads(min(a.threads, numba.config.NUMBA_NUM_THREADS))
    S = AmrShock(a.mach); os.makedirs(a.out, exist_ok=True)
    json.dump(dict(vars(a), dx=S.dx), open(a.out + '/config.json', 'w'))
    U = S.U0[1:-1].copy(); lam = np.zeros_like(U); speed = 0.; k = 0; pairs = 0.; final = False; t0 = time.time(); rnd = 0; clock = np.zeros(2)
    while k < a.max_steps:
        # one round on a fixed partition
        rnd += 1; dtm = a.dt_max if len(S.edges[0]) > 7 else min(a.dt_coarse, a.dt_max)   # 2 slabs at dt 4 blow up at Ma 10
        st = StripStep(S.B, S.dx, 1., S.pos, S.B[:, 2] >= 0, shift=0, threads=a.threads); st.speed = speed
        D = np.zeros_like(U); half = 0.; dt = a.dt0; n = a.n2 if final else a.n1; steps = a.final if final else a.round
        acc = np.zeros_like(U); na = 0; todo = []
        for m in range(1, steps + 1):
            k += 1; pairs += n
            T, lam, ok = S.transport(U, lam); nu = loss_frequency(U, S.sigma, S.omega, S.B); c = time.time()
            mc = S.mc_cv(U, lam, ok, nu, int(n)); clock[0] += time.time() - c
            bgk, _ = bgk_rates(U, nu, S.B)
            # full weight while dt grows (the state is changing), averaging after that
            m0 = next(j for j in range(1, 99) if a.dt0 * 2**(j-1) >= dtm); theta = 1. if m <= m0 else (m - m0 + 1.)**-a.power
            D += theta * (mc - bgk - D); half = half + theta * (S.half - half); K = bgk + D
            R = T + K + st.frame(U[:, None])[:, 0]
            dU, _, sweeps = st(U[:, None], lam, ok, R[:, None], dt, K[:, None], nu[:, None])
            dU = mirror_average(dU[:, 0], [len(e) - 1 for e in S.edges])[:, None]
            moved, dn = st.drift(U[:, None], dU)
            if dt >= a.dt_max: st.speed += moved / dt          # not while the shock is still forming
            g = np.clip(moved, -S.dx, S.dx)
            D -= g * np.gradient(D, S.dx, axis=0); half = half - g * np.gradient(half, S.dx, axis=0)
            U = U + dU[:, 0]; dt = min(2 * dt, dtm)
            if not np.isfinite(U).all(): raise FloatingPointError(f'non-finite state at step {k}')
            acc += U; na += 1; blk = 10
            if final and m % blk == 0:
                np.save(f'{a.out}/U{k}.npy', acc / na); np.save(f'{a.out}/bounds{k}.npy', S.B)
                print('   block slope %.4f x0 %+.3f' % S.slope(acc / na), f'{time.time()-t0:.0f}s', flush=True); acc[:] = 0; na = 0
            if m == steps or (final and m == steps // 2):
                T, lam, ok = S.transport(U, lam); sig = S.signal(half, U); w = np.diff(S.edges[0])
                todo = [i for i in range(len(sig)) if sig[i] > S.thr and w[i] / 2 >= S.min_width]
                lost = (np.where(ok, 0, U[..., 0]).sum(1) / U[..., 0].sum(1)).max()
                print(f'round {rnd}{" final" if final else ""} step {k} n {n:.0e} slabs {len(sig)} slope %.4f x0 %+.3f' % S.slope(U),
                      f'speed {st.speed:+.1e} change {np.abs(dn).sum()/U[...,0].sum():.1e} neg {(U[...,0]<0).sum()} lost {lost:.1e} max signal/thr {sig.max()/S.thr:.2f} '
                      f'-> split {len(todo)} {time.time()-t0:.0f}s', flush=True)
                if todo: break
        speed = st.speed
        if todo:
            U, lam = S.split(todo, U, lam, ok); final = False
        elif final: break
        else: final = True
    ok_end = final and not todo
    np.savez(a.out + '/last.npz', U=U, ex=S.edges[0])
    print(f'{"DONE" if ok_end else "NOT FINISHED"}: {len(S.edges[0])-1} slabs {S.G} groups, {k} collision calls, {pairs:.1e} pairs per cell, MC {clock[0]:.0f} s of {time.time()-t0:.0f} s')
    print('vx edges', S.edges[0].round(4).tolist())


if __name__ == '__main__':
    main()
