"""half_rates_s with the partners drawn group by group (one small alias table in use at a time) and vectorizable pair loops.

Partner lists 1 and 2 are both in group order; group g gets floor(c_g n + u) - floor(c_(g-1) n + u) entries (c = cumulative mass
fraction, u one random number per list), so its expected count is exact. Pair k takes entry (a k + b) mod n of list 2, a = golden-ratio
stride coprime with n, b random: every entry of list 1 meets a uniformly random one of list 2, so the mean rates are those of
independent partners, without a shuffle. Wide boxes (the first rounds, and vy, vz always) need more bins (bins.py in
simulation_data_timing/implicit_mc_ncoll_2026_12_28). Returns R, S as kernel.half_rates_s.
"""
import math
import numpy as np
from numba import njit, prange
from src.physics.box_mc import LAM4_MAX

NB, NB_WIDE = 32, 128       # bins per axis: NB up to 3 thermal widths (of the group's fit), else NB_WIDE
CH = 256                    # pairs per vectorized chunk
NT = 2048                   # table of q^(2 - 2 omega)
NL = 2048                   # lookup cells over vx, at least
GOLD = np.uint64(0x9E3779B97F4A7C15); M1 = np.uint64(0xBF58476D1CE4E5B9); M2 = np.uint64(0x94D049BB133111EB)
S30, S27, S31, S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)
TO1 = 2.0**-53
# reciprocals for the sin, cos series: a division by a constant is not turned into a multiplication by the compiler
C6, C20, C42, C72, C110, C156, C210 = 1/6, 1/20, 1/42, 1/72, 1/110, 1/156, 1/210
C2, C12, C30, C56, C90, C132, C182, C240 = 1/2, 1/12, 1/30, 1/56, 1/90, 1/132, 1/182, 1/240


@njit(error_model='numpy', cache=True)
def uniforms(seed, out, n):
    """n uniforms on [0, 1): splitmix64 of a counter. Returns the advanced seed."""
    for k in range(n):
        z = seed + np.uint64(k + 1) * GOLD
        z = (z ^ (z >> S30)) * M1
        z = (z ^ (z >> S27)) * M2
        out[k] = np.float64((z ^ (z >> S31)) >> S11) * TO1
    return seed + np.uint64(n) * GOLD


@njit(error_model='numpy', cache=True)
def table(l1, l4, x0, h, K, P, J, e, small, big):
    """box_mc.alias_table with K bins and caller's scratch arrays."""
    m = -1e300
    for k in range(K):
        x = x0 + (k + .5) * h; e[k] = (l1 + l4 * x) * x; m = max(m, e[k])
    s = 0.
    for k in range(K): e[k] = math.exp(e[k] - m); s += e[k]
    ns = nb = 0
    for k in range(K):
        e[k] *= K / s; P[k] = 1.; J[k] = k
        if e[k] < 1: small[ns] = k; ns += 1
        else: big[nb] = k; nb += 1
    while ns and nb:
        ns -= 1; j = small[ns]; k = big[nb-1]
        P[j] = e[j]; J[j] = k; e[k] -= 1 - e[j]
        if e[k] < 1: nb -= 1; small[ns] = k; ns += 1


@njit(error_model='numpy', cache=True)
def lines(P, J, K, x0, h, I, L):
    """Velocity as a line I + z L of the leftover z in [0, 1): entry 2c for column c's own bin (z < P), 2c + 1 for its alias."""
    for c in range(K):
        if 1 - P[c] < 1e-9: P[c] = 1.                                    # alias part too small to matter: its slope would be huge
        if P[c] < 1e-290: P[c] = 0.                                      # h / P would overflow; never drawn
        q = P[c]; s = h / (1 - q) if q < 1 else 0.
        I[2*c] = x0 + c * h; L[2*c] = h / q if q > 0 else 0.
        I[2*c+1] = x0 + J[c] * h - q * s; L[2*c+1] = s


@njit(error_model='numpy', cache=True)
def draw(P, I, L, K, u, n, out, k0, a):
    """n velocities into out[k0:k0+n, a]."""
    for k in range(n):
        z = u[k] * K; c = np.uint32(z); z -= c
        s = 2 * np.int64(c) + np.int64(z >= P[c])                        # no jump, no division
        out[k0 + k, a] = I[s] + z * L[s]


@njit(parallel=True, error_model='numpy', cache=True)
def half_rates_s(U, lam, ok, boxes, ex, ey, ez, n_coll, sigma, omega):
    N, G = U.shape[:2]
    nx, ny, nz = len(ex) - 1, len(ey) - 1, len(ez) - 1
    nt = ny * nz; n = n_coll
    R, S = np.zeros((N, 2 * G, 5)), np.zeros((N, 2 * G, 5))
    half = np.empty(2 * nx + 1)
    for i in range(nx): half[2*i] = ex[i]; half[2*i+1] = .5 * (ex[i] + ex[i+1])
    half[2*nx] = ex[nx]
    # half slab at the left end of each lookup cell. Cells at most half as wide as the narrowest half slab: no cell holds two edges
    nl = max(NL, int(2 * (ex[nx] - ex[0]) / np.diff(half).min()) + 1)
    look = np.empty(nl + 1, np.int64); hl = (ex[nx] - ex[0]) / nl; top = float(nl)
    dn, up = half[:-1].copy(), half[1:].copy(); dn[0] = -np.inf; up[-1] = np.inf
    ex0, ex1, ey0, ey1, ez0, ez1 = ex[0], ex[nx], ey[0], ey[ny], ez[0], ez[nz]
    for c in range(nl + 1): look[c] = min(max(np.searchsorted(half, ex[0] + c * hl, side='right') - 1, 0), 2 * nx - 1)
    qm = math.sqrt((ex[nx] - ex[0])**2 + (ey[ny] - ey[0])**2 + (ez[nz] - ez[0])**2); hq = NT / (qm * 1.0001)
    pw = np.empty(NT + 2)
    for k in range(NT + 2): pw[k] = (k / hq)**(2 - 2 * omega)
    a = int(n * 0.6180339887498949) | 1                                  # stride of the pairing
    while math.gcd(a, n) != 1: a += 1
    seeds = np.empty(N, np.uint64)
    for i in range(N): seeds[i] = np.uint64(np.random.randint(0, 2**62))
    for i in prange(N):
        seed = seeds[i]
        P, J, e = np.empty(256), np.empty(256, np.int64), np.empty(256)
        I, L = np.empty(512), np.empty(512)
        sm, bg = np.empty(256, np.int64), np.empty(256, np.int64)
        v = np.empty((2, n, 4), np.float32)                              # vx, vy, vz, half group
        ub = np.empty(2 * n + 8); w4 = np.empty(4)
        W = 0.
        for g in range(G):
            if ok[i, g]: W += U[i, g, 0]
        seed = uniforms(seed, w4, 4)
        cum = 0.; at = [0, 0]
        for g in range(G):
            if not ok[i, g]: continue
            cum += U[i, g, 0]
            cnt0 = min(int(cum / W * n + w4[0]), n) - at[0]; cnt1 = min(int(cum / W * n + w4[1]), n) - at[1]
            if cnt0 + cnt1 <= 0: continue
            l4 = lam[i, g, 4]; s = g // nt; mid = half[2*s+1]; t = g % nt
            for b in range(3):
                x0, x1, l1 = boxes[g, 2*b], boxes[g, 2*b+1], lam[i, g, 1+b]
                if l4 < LAM4_MAX:                                        # keep where f > 1e-14 of its peak in the box
                    m = -.5 * l1 / l4; q = min(max(m, x0), x1); h = math.sqrt((q - m)**2 - 32. / l4)
                    x0 = max(x0, m - h); x1 = min(x1, m + h)
                K = NB if (x1 - x0)**2 * 2 * abs(l4) < 9. else NB_WIDE
                h = (x1 - x0) / K
                table(l1, l4, x0, h, K, P, J, e, sm, bg); lines(P, J, K, x0, h, I, L)
                seed = uniforms(seed, ub, cnt0 + cnt1)
                draw(P, I, L, K, ub, cnt0, v[0], at[0], b)
                draw(P, I, L, K, ub[cnt0:], cnt1, v[1], at[1], b)
            for p, c in ((0, cnt0), (1, cnt1)):
                for k in range(at[p], at[p] + c): v[p, k, 3] = (2 * s + (v[p, k, 0] >= mid)) * nt + t
                at[p] += c
        n1 = min(at[0], at[1])                                           # = n but for round-off in the last count
        if n1 < n:                                                       # fill with copies of the last entry
            for p in range(2):
                for k in range(at[p], n): v[p, k] = v[p, at[p] - 1]
        r, sm5 = np.zeros((2 * G, 5)), np.zeros((2 * G, 5))
        pre = .5 * W * W / n * sigma; wt = .5 * W / n
        A, B = np.empty((4, CH)), np.empty((4, CH))
        X, Y = np.empty((5, CH)), np.empty((5, CH))      # by component: the lookup loops vectorize
        u1, u2 = np.empty(CH), np.empty(CH)
        C = np.empty(CH); gx, gy = np.empty(CH, np.int64), np.empty(CH, np.int64)
        Q, CT, ST, CP, SP = np.empty(CH), np.empty(CH), np.empty(CH), np.empty(CH), np.empty(CH)
        j = min(int(w4[2] * n), n - 1)
        for k0 in range(0, n, CH):
            m = min(CH, n - k0)
            for k in range(m):
                for b in range(4): A[b, k] = v[0, k0 + k, b]; B[b, k] = v[1, j, b]
                j += a
                if j >= n: j -= n
            seed = uniforms(seed, u1, m); seed = uniforms(seed, u2, m)
            # five short loops, not one: the compiler vectorizes them better (about 10% of the kernel's time)
            for k in range(m):
                d0 = A[0, k] - B[0, k]; d1 = A[1, k] - B[1, k]; d2 = A[2, k] - B[2, k]
                Q[k] = math.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
            for k in range(m):
                CT[k] = 2 * u1[k] - 1; ST[k] = math.sqrt(1 - CT[k] * CT[k])
            for k in range(m):
                x = math.pi * (u2[k] - .5); y = x * x                    # half angle in [-pi/2, pi/2): Taylor series, error < 1e-9
                sn = x*(1 - y*C6*(1 - y*C20*(1 - y*C42*(1 - y*C72*(1 - y*C110*(1 - y*C156*(1 - y*C210)))))))
                cs = 1 - y*C2*(1 - y*C12*(1 - y*C30*(1 - y*C56*(1 - y*C90*(1 - y*C132*(1 - y*C182*(1 - y*C240)))))))
                CP[k] = cs*cs - sn*sn; SP[k] = 2 * sn * cs
            for k in range(m):
                q5 = .5 * Q[k]; e0 = q5 * CT[k]; e1 = q5 * ST[k] * CP[k]; e2 = q5 * ST[k] * SP[k]
                h0 = .5 * (A[0, k] + B[0, k]); h1 = .5 * (A[1, k] + B[1, k]); h2 = .5 * (A[2, k] + B[2, k])
                X[1, k] = h0 + e0; X[2, k] = h1 + e1; X[3, k] = h2 + e2
                Y[1, k] = h0 - e0; Y[2, k] = h1 - e1; Y[3, k] = h2 - e2
            for k in range(m):
                z = Q[k] * hq; c = np.uint32(z); z -= c
                C[k] = pre * (pw[c] + z * (pw[c+1] - pw[c]))
            # half groups of the outgoing velocities, without jumps; a pair with one outside the domain gets rate 0 and any valid group
            for V, go in ((X, gx), (Y, gy)):
                for k in range(m):
                    x, y, z = V[1, k], V[2, k], V[3, k]
                    C[k] *= np.float64((x >= ex0) & (x <= ex1) & (y >= ey0) & (y <= ey1) & (z >= ez0) & (z <= ez1))
                for k in range(m):
                    x = V[1, k]; c = look[np.int64(min(max((x - ex0) / hl, 0.), top))]
                    go[k] = (c + np.int64(x >= up[c]) - np.int64(x < dn[c])) * nt
                for b in range(1, ny):
                    e1 = ey[b]
                    for k in range(m): go[k] += nz * np.int64(V[2, k] >= e1)
                for b in range(1, nz):
                    e1 = ez[b]
                    for k in range(m): go[k] += np.int64(V[3, k] >= e1)
            for k in range(m):
                ga, gb = int(A[3, k]), int(B[3, k]); c = C[k]
                for V, g in ((A, ga), (B, gb)):
                    x, y, z = V[0, k], V[1, k], V[2, k]; s2 = x*x + y*y + z*z
                    r[g, 0] -= c; r[g, 1] -= c * x; r[g, 2] -= c * y; r[g, 3] -= c * z; r[g, 4] -= c * s2
                    sm5[g, 0] += wt; sm5[g, 1] += wt * x; sm5[g, 2] += wt * y; sm5[g, 3] += wt * z; sm5[g, 4] += wt * s2
            for k in range(m):
                c = C[k]
                for V, g in ((X, gx[k]), (Y, gy[k])):
                    x, y, z = V[1, k], V[2, k], V[3, k]
                    r[g, 0] += c; r[g, 1] += c * x; r[g, 2] += c * y; r[g, 3] += c * z; r[g, 4] += c * (x*x + y*y + z*z)
        R[i] = r; S[i] = sm5
    return R, S
