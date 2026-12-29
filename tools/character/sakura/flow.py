"""裙子、长发、飘带、发饰坠子的飘动：每段动作离线算好，写进骨头里。
每个点被弹簧拉向「跟着身子走」的位置，有惯性、风阻和重力；裙子碰腿会被顶开，头发不穿进后背和裙子。"""
import numpy as np

import rig
from kit import unit
from rig import HAZ, HLY, IX, NAMES, NS, POS, RIB, SKY, U, minrot

SUB = 5
C2U = 1 / U
GR = np.array([0, -981. * C2U, 0])
tr = lambda m: np.swapaxes(m, -1, -2)
SKN = np.array([[IX[f'skirt_{j:02d}_{i}'] for i in (1, 2, 3)] for j in range(NS)])
HAN = np.array([[IX[f'hair_{j}_{i}'] for i in (1, 2, 3, 4, 5)] for j in range(7)])
S0 = np.stack([[rig.skirt_pt(j * 360 / NS, y) for y in SKY] for j in range(NS)])                # (列, 4, 3)
H0 = np.stack([[rig.hair_pt(a if a <= 180 else a - 360, y) for y in HLY] for a in HAZ])          # (列, 6, 3)
R0 = np.array(list(RIB) + [(-192., 262, 132)])
D0 = np.array([(-85., 908, 12), (-85., 862, 12)])
SW_, SZ, SC_ = np.array([15., 11., 9.]), .42, np.array([.8, 1.2, 1.5])                          # 裙子：弹簧（弧度/秒）、阻尼、风阻
HW_, HZ, HC_ = np.array([15., 11.5, 9.6, 8.2, 7.2]), .40, np.array([.45, .7, .95, 1.15, 1.3])
LIM = (np.array([26., 58, 84])[None] + np.array([10., 26, 46])[None] * np.clip(np.cos(np.arange(NS) * 2 * np.pi / NS), 0, 1)[:, None])[..., None]
LEG = (('thigh', 'calf', 36., 27.), ('calf', 'foot', 27., 15.))
BACK = (('neck_01', 'head', 24., 24.), ('spine_05', 'neck_01', 42., 26.), ('spine_04', 'spine_05', 44., 42.), ('spine_02', 'spine_04', 40., 44.))


def lerp_frames(A, f):
    i = min(int(f), len(A) - 2) if len(A) > 1 else 0
    k = f - i
    return A[i] * (1 - k) + A[min(i + 1, len(A) - 1)] * k


def push(X, a, b, ra, rb, w=1.):
    """把点推出锥形胶囊（a→b，半径 ra→rb）。"""
    d = b - a
    t = np.clip(((X - a) @ d) / (d @ d), 0, 1)[..., None]
    v = X - (a + t * d)
    L = np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6
    r = ra + (rb - ra) * t
    return X + v / L * np.maximum(r - L, 0) * w


class Chains:
    """一组平行的链子。X[:,0] 由身子带着走。"""

    def __init__(s, rest, w, z, c):
        s.L = np.linalg.norm(np.diff(rest, axis=1), axis=2)
        s.w, s.z, s.c = w[None, :, None], z, c[None, :, None]
        s.X = s.V = None

    def step(s, G, Gv, acc, h):
        """G：目标位置，Gv：目标速度，acc：额外加速度。"""
        if s.X is None:
            s.X, s.V = G.copy(), Gv.copy()
        x, v = s.X[:, 1:], s.V[:, 1:]
        a = -(s.w ** 2) * (x - G[:, 1:]) - 2 * s.z * s.w * (v - Gv[:, 1:]) + acc
        v = v + a * h
        s.old = s.X.copy()
        s.old[:, 0] = G[:, 0] - Gv[:, 0] * h
        s.X[:, 1:], s.X[:, 0] = x + v * h, G[:, 0]

    def length(s, k=1.):
        """链子长度不变：从上往下摆正。"""
        for i in range(s.L.shape[1]):
            d = s.X[:, i + 1] - s.X[:, i]
            n = np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
            s.X[:, i + 1] = s.X[:, i] + d * (1 - k + k * s.L[:, i:i + 1] / n)

    def done(s, h, vmax=5200.):
        v = (s.X - s.old) / h
        n = np.linalg.norm(v, axis=2, keepdims=True)
        s.V = v * np.minimum(1, vmax / (n + 1e-6))


def breeze(t, T, k):
    """微风：几个慢波叠起来，周期正好等于动作长度，循环时接得上。"""
    n1, n2, n3 = max(1, round(T / 5.)), max(1, round(T / 2.3)), max(1, round(T / 1.4))
    w = 2 * np.pi * t / T
    return .55 * np.sin(n1 * w + k) + .30 * np.sin(n2 * w + 1.7 * k + 1) + .15 * np.sin(n3 * w + 2.3 * k + 2)


def simulate(c, fps=30, passes=3, wind=1., sit=None, seat=None, air=None, drag=1., grav=1., fall=.35, ring_k=1.):
    """c：moves.Clip。算完写回 c.G、c.T。sit：裙子本来该在的位置（坐着时用）；seat：(坐板高, 后边沿 z)；
    air：迎面来的风或水流；drag、grav：阻力和重力的倍数（水里用）；ring_k：裙圈撑开的力气；fall：上下运动按几成算，跳起来头发裙子不会竖起来。"""
    F = c.F
    n = F - 1 if c.cyc else F
    T = n / fps
    warm = [(0, None)] * int(1.2 * fps) if not c.cyc else []
    order = [(f, p) for p in range(passes) for f in range(n)] if c.cyc else [(0, -1 - i) for i in range(len(warm))][::-1] + [(f, 0) for f in range(F)]
    span = c.rp[-1] - c.rp[0] if c.cyc else np.zeros(3)
    v0 = (c.rp[min(1, F - 1)] - c.rp[0])                                                 # 每帧位移
    pel, hd, chest = IX['pelvis'], IX['head'], IX['spine_05']
    need = sorted({pel, hd, chest, IX['skirt_14_2'], *[IX[f'{b}_{s}'] for b in ('thigh', 'calf', 'foot', 'upperarm', 'lowerarm', 'hand') for s in 'lr'], *[IX[b] for q in BACK for b in q[:2]]})
    off = [span * p if c.cyc else v0 * p if p < 0 else np.zeros(3) for f, p in order]
    PT = np.stack([c.T[f][need] + o for (f, p), o in zip(order, off)])
    lift = np.stack([(1 - fall) * c.rp[f, 1] * np.array([0, 1., 0]) for f, p in order])
    PT = PT - lift[:, None]
    PG = np.stack([c.G[f][need] for f, p in order])
    ix = {b: i for i, b in enumerate(need)}
    at = lambda b, k: (PG_[k][ix[b]], PT_[k][ix[b]])
    N = len(order)
    sk, ha = Chains(S0, SW_, SZ, SC_), Chains(H0, HW_, HZ, HC_)
    rb, dg = Chains(R0[None], np.array([9., 7., 6.]), .35, np.array([1.5, 2., 2.4])), Chains(D0[None], np.array([12.5]), .13, np.array([.4]))
    ring = np.linalg.norm(S0 - np.roll(S0, -1, 0), axis=2)
    hring = np.linalg.norm(H0[1:] - H0[:-1], axis=2)
    down = np.linspace(0, 1, 6) ** .7
    th = np.arange(NS) * 2 * np.pi / NS
    prev = None
    out = {k: np.zeros((F,) + v.shape) for k, v in (('s', S0), ('h', H0), ('r', R0[None]), ('d', D0[None]))}
    h = 1 / fps / SUB
    P_ = POS
    for i, (f, p) in enumerate(order):
        for q in range(SUB):
            k = (q + 1) / SUB
            a = max(i - 1, 0)
            t_, g_ = PT[a] * (1 - k) + PT[i] * k, PG[a] * (1 - k) + PG[i] * k
            g_ = g_ / np.linalg.norm(g_, axis=1, keepdims=True)
            G = lambda b: g_[ix[b]]
            Q = lambda b, X: (X - P_[b]) @ G(b).T + t_[ix[b]]
            J = lambda n: t_[ix[IX[n]]]
            gs = Q(pel, S0) if sit is None else sit[order[a][0]] * (1 - k) + sit[f] * k
            a_, b_ = Q(hd, H0), Q(chest, H0)
            gh = a_ + ((b_ - b_[:, :1]) - (a_ - a_[:, :1])) * down[None, :, None]            # 发梢跟着肩背，不跟着头转
            sg = IX['skirt_14_2']
            if sk.X is not None:                                                         # 飘带挂在裙子上
                j0, j1 = sk.X[14, 1], sk.X[14, 2]
                M = minrot(gs[14, 2] - gs[14, 1], j1 - j0) @ G(pel)
                gr = ((R0 - S0[14, 1]) @ M.T + j0)[None]
            else:
                gr = Q(pel, R0)[None]
            pin = Q(hd, D0[:1])
            gd = np.stack([pin[0], pin[0] - (0, 46., 0)])[None]
            goal = (gs, gh, gr, gd)
            gv = [(x - y) / h if prev is not None else np.zeros_like(x) for x, y in zip(goal, prev or goal)]
            prev = goal
            tm = ((f if p != -1 else 0) + k - 1) / fps
            wd = lambda ph, amp: np.stack([breeze(tm, T, ph), .15 * breeze(tm, T, ph + 2), .8 * breeze(tm, T, ph + 4)], -1) * amp * wind
            tilt = lambda b: (GR - G(b) @ GR) * grav
            rel = lambda ch, g0: (ch.V[:, 1:] if ch.V is not None else g0[:, 1:]) - (0 if air is None else air)
            sk.step(gs, gv[0], -sk.c * drag * rel(sk, gv[0]) + tilt(pel) * (.35 if sit is None else 0) + wd(th[:, None] * .6, 420.) * np.array([.2, .6, 1.])[None, :, None], h)
            ha.step(gh, gv[1], -ha.c * drag * rel(ha, gv[1]) + (tilt(hd) * .4 + tilt(chest) * .6) * .7 + wd(np.arange(7)[:, None] * .5 + np.arange(5)[None] * -.5, 520.) * np.array([.2, .4, .6, .8, 1.])[None, :, None], h)
            rb.step(gr, gv[2], -rb.c * drag * rel(rb, gv[2]) + tilt(pel) * .6 + wd(1. - np.arange(3)[None] * .8, 1000.), h)
            dg.step(gd, gv[3], -dg.c * drag * rel(dg, gv[3]) + wd(np.zeros((1, 1)), 300.), h)
            legs = [(J(f'{x}_{s}'), J(f'{y}_{s}'), r0, r1) for s in 'lr' for x, y, r0, r1 in LEG]
            arms = [(J(f'{x}_{s}'), J(f'{y}_{s}'), r0, r1) for s in 'lr' for x, y, r0, r1 in (('upperarm', 'lowerarm', 34., 26.), ('lowerarm', 'hand', 32., 24.))]
            back = [(J(x), J(y), r0, r1) for x, y, r0, r1 in BACK]
            for _ in range(3):
                X = sk.X
                sk.length(1.)
                for lv, st in ((1, .35), (2, .45), (3, .5)):                                     # 裙圈
                    d = np.roll(X[:, lv], -1, 0) - X[:, lv]
                    L = np.linalg.norm(d, axis=1, keepdims=True)
                    e = d * (1 - ring[:, lv:lv + 1] / L) * st * .5 * ring_k
                    X[:, lv] += e - np.roll(e, 1, 0)
                for a0, b0, r0, r1 in legs:
                    m = 13.
                    X[:, 1:] = push(X[:, 1:], a0, b0, r0 + m, r1 + m)
                    for u0, u1 in ((X[:, 2], X[:, 3]),):                                         # 两节中间
                        c0 = (u0 + u1) / 2
                        e = push(c0, a0, b0, r0 + m, r1 + m) - c0
                        X[:, 3] += e; X[:, 2] += e
                    c0 = (X[:, 1:] + np.roll(X[:, 1:], -1, 0)) / 2                               # 两列中间
                    e = push(c0, a0, b0, r0 + m, r1 + m) - c0
                    X[:, 1:] += e; X[:, 1:] += np.roll(e, 1, 0)
                Y = ha.X
                ha.length(1.)
                e = np.diff(Y[:, 1:], axis=0)
                L = np.linalg.norm(e, axis=2, keepdims=True)
                e = e * (1 - hring[:, 1:, None] / L) * .22
                Y[:-1, 1:] += e; Y[1:, 1:] -= e
                for a0, b0, r0, r1 in back:
                    Y[:, 1:] = push(Y[:, 1:], a0, b0, r0 + 6, r1 + 6)
                for a0, b0, r0, r1 in arms:
                    Y[:, 1:] = push(Y[:, 1:], a0, b0, r0, r1, .2)
                Y[:, 1:] = outside(Y[:, 1:], X, G(pel), t_[ix[pel]], 7.)
                if seat is not None:                                                             # 坐板：头发、裙子搭在上面，过了后边沿才往下垂
                    for Z, g0 in ((X, 5.), (Y, 16.), (rb.X, 12.)):
                        e = seat[0] + g0 - Z[:, 1:, 1]
                        Z[:, 1:, 1] += np.where((e > 0) & (Z[:, 1:, 2] > seat[1]), e, 0)
                rb.length(1.); dg.length(1.)
                for a0, b0, r0, r1 in legs:
                    rb.X[:, 1:] = push(rb.X[:, 1:], a0, b0, r0 + 8, r1 + 8)
                rb.X[:, 1:] = outside(rb.X[:, 1:], X, G(pel), t_[ix[pel]], 7.)
            e = sk.X[:, 1:] - gs[:, 1:]                                                      # 裙子离开本来位置有个限度：前面让腿，后面不掀起来
            L = np.linalg.norm(e, axis=2, keepdims=True) + 1e-6
            sk.X[:, 1:] = gs[:, 1:] + e * np.minimum(1, LIM / L)
            for ch in (sk, ha, rb, dg):
                ch.length(1.)
                ch.done(h)
        if p == (passes - 1 if c.cyc else 0):
            for key, ch in (('s', sk), ('h', ha), ('r', rb), ('d', dg)):
                out[key][f] = ch.X - off[i] + lift[i]
    if c.cyc:
        for key in out:
            out[key][-1] = out[key][0] + span
    write(c, out)
    return out


def outside(Y, X, G, T, gap):
    """头发、飘带不许穿进裙子：按角度查这个方向上裙面有多远。"""
    q = (Y - T) @ G + POS[IX['pelvis']]
    s = (X - T) @ G + POS[IX['pelvis']]
    a = np.arctan2(q[..., 0], q[..., 2] - 3)
    j = (np.degrees(a) % 360) / (360 / NS)
    j0 = np.floor(j).astype(int) % NS
    f = (j - np.floor(j))[..., None]
    prof = s[j0] * (1 - f[..., None]) + s[(j0 + 1) % NS] * f[..., None]                         # (…, 4, 3)
    y = prof[..., 1]
    r = np.hypot(prof[..., 0], prof[..., 2] - 3)
    yy = q[..., 1]
    R = np.zeros_like(yy)
    ins = np.zeros(yy.shape, bool)
    for i in range(3):
        k = (y[..., i] - yy) / np.maximum(y[..., i] - y[..., i + 1], 1e-3)
        ok = (k >= 0) & (k <= 1)
        R = np.where(ok, r[..., i] * (1 - k) + r[..., i + 1] * k, R)
        ins |= ok
    rq = np.hypot(q[..., 0], q[..., 2] - 3)
    e = np.where(ins, np.clip(R + gap - rq, 0, 30), 0)
    d = np.stack([q[..., 0] / (rq + 1e-6), 0 * rq, (q[..., 2] - 3) / (rq + 1e-6)], -1)
    return Y + (d * e[..., None]) @ G.T


def write(c, out):
    """点的位置 → 骨头的朝向。"""
    def chain(idx, rest, X, parent):
        G = c.G[:, IX[parent]] if isinstance(parent, str) else c.G[:, parent]
        for i, b in enumerate(idx):
            d0 = np.einsum('fij,j->fi', G, rest[i + 1] - rest[i])
            G = minrot(d0, X[:, i + 1] - X[:, i]) @ G
            c.G[:, b], c.T[:, b] = G, X[:, i]
    for j in range(NS):
        chain(SKN[j], S0[j], out['s'][:, j], 'pelvis')
    for j in range(7):
        chain(HAN[j], H0[j], out['h'][:, j], 'head')
    chain([IX[f'ribbon_{i}'] for i in (1, 2, 3)], R0, out['r'][:, 0], 'skirt_14_2')
    chain([IX['dangle']], D0, out['d'][:, 0], 'head')
