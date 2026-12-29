"""文渊路南边那一片：两个连着的荷塘（草坡岸、满塘荷叶）、文渊桥、邀月亭、「龢」石、文渊亭长廊、校史馆四周的灰砖广场、「和園」门墙。

照抖音航拍（7260… 11 秒、7193… 17.4 秒）和同学拍的近照做，坐标是反算出来的，见 docs/校园资料.md。
用法：python tools/gen/lotus.py → SM_Ponds.glb、SM_PondWater.glb、SM_YardVines.glb、instances_Ponds.json、lamps_Ponds.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "gen")]
import ageing as ag  # noqa: E402
import campus_layout as c  # noqa: E402
import letters as lt  # noqa: E402
import natural as nt  # noqa: E402
import sculpt as sp  # noqa: E402
from meshkit import Frame, Mesh  # noqa: E402

rng, INST, LAMPS = np.random.default_rng(1105), {}, []
WL = c.WATER_LEVEL_M
EDGE = np.array(c.LOTUS_EDGE, float)                     # 水边线
BX, BW = (381.6, 404.0), (36.5, 42.3)                    # 文渊桥：南北两头、东西两边
PLAZA = np.array([(376, 42.9), (375, 50), (374.5, 58), (376, 64), (381.5, 69), (382.6, 78.0), (396, 78.0), (404, 79), (407, 82.7), (412, 87), (412, 131.8), (358, 131.8), (358, 84), (362.6, 81), (362.6, 42.9)], float)
WAYS = [np.array([(403.4, 36.3), (426.3, 36.3), (426.3, 42.5), (403.4, 42.5)], float), np.array([(341.5, 37.0), (382.2, 36.6), (382.2, 42.4), (376, 42.9), (341.5, 42.9)], float)]
ZP = .115                                                # 广场砖面


def put(kind, x, y, z=0.0, yaw=None, s=1.0):
    INST.setdefault(kind, []).append((x, y, z, rng.uniform(0, 360) if yaw is None else yaw, s))


def sd(P, x, y):
    """点到多边形边线多远，里面为正。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d, ins = np.full(x.shape, 1e9), np.zeros(x.shape, bool)
    for (ax, ay), (bx, by) in zip(P, np.roll(P, -1, 0)):
        vx, vy = bx - ax, by - ay
        t = np.clip(((x - ax) * vx + (y - ay) * vy) / (vx * vx + vy * vy + 1e-12), 0, 1)
        d = np.minimum(d, np.hypot(x - ax - t * vx, y - ay - t * vy))
        if ay != by:
            ins ^= ((ay > y) != (by > y)) & (x < (bx - ax) * (y - ay) / (by - ay) + ax)
    return np.where(ins, d, -d)


def way(P, x, y):
    """点离一条折线多远。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = np.full(x.shape, 1e9)
    for (ax, ay), (bx, by) in zip(P, P[1:]):
        vx, vy = bx - ax, by - ay
        t = np.clip(((x - ax) * vx + (y - ay) * vy) / (vx * vx + vy * vy + 1e-12), 0, 1)
        d = np.minimum(d, np.hypot(x - ax - t * vx, y - ay - t * vy))
    return d


def hump(x, y):
    return np.maximum(.055 + .05 * nt.noise(x, y, 7, 91) + .05 * nt.noise(x, y, 19, 92) + .015 * nt.noise(x, y, 2.4, 93), .012)


def bank(x, y, d, L=None):
    """岸和塘底：d 是离水边线多远（水里为正）。草坡缓缓下到水里，坡上坑坑洼洼。"""
    L = hump(x, y) if L is None else L
    W = 2.0 + .6 * nt.noise(x, y, 6, 94)
    t = np.clip(-d / W, 0, 1)
    land = WL + (L - WL) * t * (1.3 - .3 * t) + .07 * nt.noise(x, y, 1.4, 95) * np.sin(math.pi * t)
    return np.where(d > 0, WL - 1.35 * (1 - np.exp(-np.maximum(d, 0) / 1.3)), land)


# ---------------------------------------------------------------- 地形
PATHS = [(np.array([(414.8, -9.9), (411.3, -8.6), (407.6, -7.2), (404.4, -7.1), (402.0, -6.8)]), .60), (np.array([(402.0, 79.0), (401.8, 74.2), (396.6, 73.3), (391.9, 73.2)]), .62), (np.array([(386.6, 71.4), (385.0, 70.1), (383.0, 67.9), (381.0, 67.4)]), .58)]
FORE = np.array([(394.9, 78.05), (393.0, 75.9), (391.9, 72.5), (387.1, 71.0), (385.3, 73.6), (385.0, 78.05)], float)      # 门墙西边的石板地


def hard(x, y):
    """离铺了石头的地方多远（里面为负）。"""
    d = np.minimum.reduce([-sd(PLAZA, x, y), *[-sd(p, x, y) for p in WAYS], -sd(FORE, x, y)])
    for p, w in PATHS:
        d = np.minimum(d, way(p, x, y) - w)
    return d


def ground(x, y, d=None):
    """这一带草地的高度。"""
    d = sd(EDGE, x, y) if d is None else d
    z = bank(x, y, d)
    k = nt.fade(hard(x, y), .0, 1.6) * nt.fade(426.1 - np.asarray(x), .1, 1.2)
    return np.where(d < -.8, z * k + (1 - k) * np.minimum(z, .02), z)


def terrain(m, x0=356.0, x1=426.2, y0=-58.6, y1=79.0, s=.5):
    gx, gy = np.meshgrid(np.arange(x0, x1 + .01, s), np.arange(y0, y1 + .01, s), indexing="ij")
    d, h = sd(EDGE, gx, gy), hard(gx, gy)
    z = ground(gx, gy, d)
    z = np.where((h < 0) & (d < -.5), np.minimum(z, .02) - .13 * nt.fade(-h, .02, .35), z)
    rim = np.minimum.reduce([gx - x0, gy - y0])
    z = np.where(rim < .3, np.minimum(z, -.014), z)
    N = np.dstack([-np.gradient(z, axis=0) / s, -np.gradient(z, axis=1) / s, np.ones_like(z)])
    N /= np.linalg.norm(N, axis=2)[..., None]
    P, U = np.dstack([gx, gy, z]), np.dstack([gy, -gx])
    q = lambda a: np.stack([a[:-1, :-1], a[1:, :-1], a[1:, 1:], a[:-1, 1:]], 2)  # noqa: E731
    dc, hc = q(d).mean(2), q(h).max(2)
    e = .22 * nt.noise(gx[:-1, :-1], gy[:-1, :-1], 1.6, 96)
    shade = nt.noise(gx[:-1, :-1], gy[:-1, :-1], 4.5, 97) + .5 * nt.noise(gx[:-1, :-1], gy[:-1, :-1], 1.7, 98)
    keep = hc > -.75
    kind = np.where(dc > -.05 + e, 2, np.where((dc > -.55 + e) | (shade > .92) & (dc < -1.2), 1, 0))
    T = lambda a, k: q(a)[k][:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3, a.shape[-1])  # noqa: E731
    for i, mat in enumerate(("Ground", "SoilDry", "Silt")):
        k = keep & (kind == i)
        m.tris(mat, T(P, k), T(N, k), T(U, k))
    w = Mesh()
    k = q(d).max(2) > -.3
    F = np.dstack([gx, gy, np.full_like(gx, WL)])
    w.tris("PondWater", T(F, k), np.broadcast_to([0, 0, 1.], T(F, k).shape).copy(), T(U, k))
    return w


# 开阔水面：桥西沿一条水道到邀月亭四周，再往西南一小块；桥东一角
OPEN = [np.array(p, float) for p in ([(406.2, 30.5), (401.8, 34.4), (400, 46), (385, 46), (386.8, 32.5), (392.5, 24.5), (391.0, 15.2), (391.8, 5.7), (388.9, .3), (389.6, -6.4), (384.0, -12.7), (388.4, -13.6), (394.7, -13.6), (397.3, -13), (400.2, -12.0), (401.2, -.5), (396.8, 5.2), (397.1, 12.5), (404.3, 25.7)],
                                    [(380.1, -10.9), (375.2, -7.3), (368.9, -8.6), (372.2, -14.8), (377.0, -17.6)], [(401.6, 59.0), (392.9, 62.0), (388.0, 53.0), (386, 45), (399.7, 45)])]


def lotuses():
    s = 1.04
    for x in np.arange(EDGE[:, 0].min(), EDGE[:, 0].max(), s):
        for y in np.arange(EDGE[:, 1].min(), EDGE[:, 1].max(), s):
            a, b = x + rng.uniform(-.45, .45), y + rng.uniform(-.45, .45)
            d = float(sd(EDGE, a, b))
            if d < .35:
                continue
            o = max(float(sd(p, a, b)) for p in OPEN) + .9 * float(nt.noise(a, b, 3.0, 140)) + .5 * float(nt.noise(a, b, 1.3, 141))
            thin = a > 397 and b < 31                    # 北岸这一湾稀，多是贴着水的浮叶（航拍 11 秒）
            g = float(nt.noise(a, b, 5.5, 142) + .5 * nt.noise(a, b, 2.2, 143))
            if o > .3 or (g < -.30 if thin else g < -.92) or o > -1.2 and rng.random() < .45:
                continue
            float_ = thin and rng.random() < .55 or o > -1.6 and rng.random() < .6
            z = [rng.uniform(.95, 1.3)] * 2 + [rng.uniform(.18, .42) if float_ else rng.uniform(.80, 1.25)]
            put("LotusC" if float_ else str(rng.choice(["LotusA", "LotusB", "LotusC"], p=[.34, .44, .22])), a, b, WL, None, z)


def turf():
    """草：岸坡上长得高、连着水草；树荫底下稀；割过的地方矮。"""
    A = (426 - 356) * (79 + 58.6)
    n = int(A * 1.15)
    x, y = rng.uniform(356, 426, n), rng.uniform(-58.6, 79, n)
    d, h = sd(EDGE, x, y), hard(x, y)
    lush = .5 + .42 * nt.noise(x, y, 5.5, 31) + .25 * nt.noise(x, y, 1.7, 32)
    k = (d < .1) & (h > .08) & (rng.random(n) < .38 + .5 * lush + .35 * (d > -2.2))
    k &= ~((x > BX[0]) & (x < BX[1]) & (y > BW[0] - .1) & (y < BW[1] + .1))
    z = ground(x, y, d)
    for i in np.nonzero(k)[0]:
        wet = d[i] > -1.7
        t = (.62 + .7 * lush[i] + rng.normal(0, .13)) * (1.55 if wet and rng.random() < .5 else 1.0)
        put("GrassC" if lush[i] < .3 or rng.random() < .15 else "GrassA" if rng.random() < .5 else "GrassB", x[i], y[i], z[i] - .01, None, [rng.uniform(.9, 1.4), rng.uniform(.9, 1.4), float(np.clip(t, .4, 2.3))])
        if rng.random() < (.16 if wet else .10):
            put("WeedA" if rng.random() < .6 else "WeedB", x[i] + .25, y[i], z[i] - .01, None, rng.uniform(.6, 1.7 if wet else 1.2))
    P = np.vstack([EDGE, EDGE[:1]])
    for a, b in zip(P, P[1:]):                           # 水边：一丛丛高草，零星扁平大石、毛石
        L = math.dist(a, b)
        o = np.array([(b - a)[1], -(b - a)[0]]) / (L + 1e-9)
        o = o if sd(EDGE, *((a + b) / 2 + o * .3)) < 0 else -o
        for s in np.arange(0, L, .55):
            q = a + (b - a) * s / L
            if BW[0] - .6 < q[1] < BW[1] + .6 and BX[0] - 1 < q[0] < BX[1] + 1:
                continue
            u = rng.random()
            if u < .42 + .3 * nt.noise(*q, 7, 99):
                e = q + o * rng.uniform(-.35, .35)
                put(str(rng.choice(["GrassC", "WaterWeed", "GrassB"], p=[.5, .25, .25])), *e, max(float(ground(*e)), WL - .1) - .03, None, [rng.uniform(.9, 1.4)] * 2 + [rng.uniform(1.4, 2.6)])
            if rng.random() < .13:
                e = q + o * rng.uniform(-.15, .8)
                big = rng.random() < .35
                put("RockA" if rng.random() < .5 else "RockB", *e, float(ground(*e)) - .10, None, [rng.uniform(1.2, 1.9), rng.uniform(.9, 1.3), rng.uniform(.30, .5)] if big else [rng.uniform(.4, .9)] * 2 + [rng.uniform(.35, .7)])
    for _ in range(420):                                 # 柳树底下的落叶
        a, b = rng.uniform(357, 425), rng.uniform(-57, 78)
        if sd(EDGE, a, b) < -1 and hard(a, b) > .2:
            put("LitterA" if rng.random() < .5 else "LitterB", a, b, float(ground(a, b)) + .015, None, rng.uniform(.5, 1.0))


# ---------------------------------------------------------------- 石头小路、铺地
def clip(P, tri):
    """凸多边形 P 被三角形 tri（逆时针）裁一刀。"""
    for i in range(3):
        a, b = tri[i], tri[(i + 1) % 3]
        n = np.array([-(b - a)[1], (b - a)[0]])
        h = (P - a) @ n
        out = []
        for j in range(len(P)):
            k = (j + 1) % len(P)
            if h[j] >= 0:
                out.append(P[j])
            if (h[j] >= 0) != (h[k] >= 0):
                out.append(P[j] + (P[k] - P[j]) * h[j] / (h[j] - h[k]))
        if len(out) < 3:
            return None
        P = np.array(out)
    return P


def ears(P):
    """多边形切成三角形。"""
    P = [np.array(p, float) for p in P]
    if sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(P, P[1:] + P[:1])) < 0:
        P = P[::-1]
    out = []
    cr = lambda a, b, d: (b[0] - a[0]) * (d[1] - a[1]) - (b[1] - a[1]) * (d[0] - a[0])  # noqa: E731
    while len(P) > 3:
        for i in range(len(P)):
            a, b, d = P[i - 1], P[i], P[(i + 1) % len(P)]
            if cr(a, b, d) > 1e-9 and not any(cr(a, b, q) > 1e-6 and cr(b, d, q) > 1e-6 and cr(d, a, q) > -1e-6 for q in P if q is not a and q is not b and q is not d):
                out.append(np.array([a, b, d]))
                P.pop(i)
                break
        else:
            break
    return out + [np.array(P)]


def pave(m, poly, z, mats, pr, lx=.6, ly=.9, skip=None, band=0, wob=.0018, gap=.0035, base=True, turn=False):
    """一块块石板铺地，边上按轮廓裁齐：颜色深浅、高低、翘角各不同。lx 沿 x，ly 沿 y，隔行错半块。turn 时沿 x 错缝。"""
    T = ears(poly)
    lo, hi = np.min(poly, 0), np.max(poly, 0)
    if turn:
        lx, ly = ly, lx
    for i, x in enumerate(np.arange(lo[0], hi[0], lx) if not turn else np.arange(lo[1], hi[1], ly)):
        off = (.5 if i % 2 else 0) * (ly if not turn else lx)
        for y in (np.arange(lo[1] - off, hi[1], ly) if not turn else np.arange(lo[0] - off, hi[0], lx)):
            a, b = (x, y) if not turn else (y, x)
            if skip and skip(a + lx / 2, b + ly / 2):
                continue
            Q = np.array([(a + gap, b + gap), (a + lx - gap, b + gap), (a + lx - gap, b + ly - gap), (a + gap, b + ly - gap)])
            mat = band and i % band == 0 and "SlabDark" or str(rng.choice(mats, p=pr))
            dz, tl = rng.normal(0, wob) + (rng.uniform(.004, .009) if rng.random() < .015 else 0), rng.normal(0, wob, 2)
            for t in T:
                if t[:, 0].max() <= a or t[:, 0].min() >= a + lx or t[:, 1].max() <= b or t[:, 1].min() >= b + ly:
                    continue
                p = clip(Q, t)
                if p is None:
                    continue
                v = np.column_stack([p, (z(p[:, 0], p[:, 1]) if callable(z) else z) + dz + (p - Q[0]) @ tl])
                k = np.array([[0, j, j + 1] for j in range(1, len(v) - 1)])
                m.tris(mat, v[k], np.broadcast_to([0, 0, 1.], (len(k), 3, 3)).copy(), v[k][..., [1, 0]] * [1, -1] + rng.uniform(0, 3, 2))
    if base:
        for t in T:
            zz = (z(t[:, 0], t[:, 1]) if callable(z) else np.full(3, z)) - .022
            v = np.column_stack([t, zz])[None]
            m.tris("Mortar", v, np.broadcast_to([0, 0, 1.], v.shape).copy(), v[..., [1, 0]] * [1, -1])


PAVE, PP = ["HistPaveA", "HistPaveB", "HistPaveC", "HistPaveD"], [.40, .28, .20, .12]
HB = (379.3, 395.2, 90.8, 131.2)                         # 校史馆的墙
BEDS = [(390.0, 398.6, 86.6, 90.6), (395.3, 398.6, 90.6, 105.6), (395.3, 398.6, 116.4, 131.2), (377.6, 385.2, 86.6, 90.6)]    # 西头和北面贴墙的花坛


def plaza(m):
    inb = lambda x, y: HB[0] < x < HB[1] and HB[2] < y < HB[3] or any(a + .4 < x < b - .4 and p + .5 < y < q - .5 for a, b, p, q in BEDS)  # noqa: E731
    pave(m, PLAZA, ZP, PAVE, PP, .6, .9, inb)
    for w in WAYS:
        pave(m, w, .10, ["BridgePaveA", "BridgePaveB", "BridgePaveC"], [.45, .33, .22], .3, .6)
    E = np.vstack([PLAZA, PLAZA[:1]])
    for a, b in zip(E, E[1:]):
        if a[0] == b[0] == 362.6 or a[1] == b[1] == 42.9 or a[1] > 78 and a[0] < 397 and b[0] <= 396 and a[0] > 382:
            continue
        L, t = math.dist(a, b), (b - a) / math.dist(a, b)
        o = np.array([t[1], -t[0]])
        o = o if sd(PLAZA, *((a + b) / 2 + o * .3)) < 0 else -o
        nt.curb_line(m, rng, [a + t * v for v in np.linspace(0, L, max(2, int(L / 2)))], o, .15, -.1, .125)
    for x0, x1, zz in ((403.4, 426.2, .10), (341.5, 382.2, .10)):       # 桥两头的路边
        for y, o in ((36.3 if x0 > 400 else 36.9, -1), (42.5 if x0 > 400 else 42.9, 1)):
            if x0 < 400 and o > 0:
                x1 = 362.4
            nt.curb_line(m, rng, [(v, y) for v in np.linspace(x0, x1, 9)], (0, o), .12, -1.35 if x0 > 400 else -.3, .115)
    m.quad("BridgeSide", (376.0, 36.7, -1.4), (382.4, 36.55, -1.4), (382.4, 36.55, .09), (376.0, 36.7, .09), (0, -1, 0)), m.quad("BridgeSide", (376.0, 42.85, -1.4), (382.4, 42.4, -1.4), (382.4, 42.4, .09), (376.0, 42.85, .09), (0, 1, 0))
    ok = lambda x, y: sd(PLAZA, x, y) > .3 and not inb(x, y)  # noqa: E731
    for _ in range(90):
        x, y = rng.uniform(358, 412), rng.uniform(43, 131)
        if not ok(x, y):
            continue
        u = rng.random()
        if u < .35:
            ag.crack(m, rng, x, y, rng.uniform(0, 6.3), rng.uniform(.6, 2.6), ZP + .013, ok, .4, .003)
        elif u < .8 and sd(PLAZA, x, y) > 1.2:
            ag.stain(m, rng, "Silt" if rng.random() < .5 else "OldConcreteD", x, y, rng.uniform(.2, .9), ZP + .0095, rng.uniform(.4, .9), rng.uniform(0, 3))
        else:
            put("LitterA" if rng.random() < .5 else "LitterB", x, y, ZP + .008, None, rng.uniform(.4, .9))
    for _ in range(260):                                 # 砖缝里的草，边上多
        x, y = rng.uniform(358, 412), rng.uniform(43, 131)
        e = float(sd(PLAZA, x, y))
        if ok(x, y) and rng.random() < (.9 if e < 1.5 else .16):
            put("WeedA" if rng.random() < .5 else "GrassC", round((x - 358) / .6) * .6 + 358, y, ZP - .01, None, rng.uniform(.15, .42))
    # 门墙西边：石板地、小路、圆树池、白石头
    pave(m, FORE, .10, ["StoneGrey1", "StoneGrey2", "BridgePaveB"], [.35, .3, .35], .5, .8, wob=.003)
    for p, w in PATHS[1:]:
        for a, b in zip(p, p[1:]):
            L = math.dist(a, b)
            G = Frame(m, a, b - a, (-(b - a)[1], (b - a)[0]))
            s = 0
            while s < L - .1:
                e = min(L, s + rng.uniform(.55, .95))
                for v0, v1 in ((-w, rng.uniform(-.1, .1)), (None, w)):
                    v0 = v1_ + .015 if v0 is None else v0
                    zz = .088 + rng.normal(0, .004)
                    G.box(str(rng.choice(["StoneGrey1", "StoneGrey2", "HistPaveB", "BridgePaveC"])), s + .008, e - .008, v0, v1, -.02, zz, "u", .008)
                    v1_ = v1
                s = e
    for x, y in ((394.1, 76.1), (384.3, 75.4)):
        q = np.linspace(0, 2 * math.pi, 41)
        nt.curb_line(m, rng, [(x + 1.16 * math.cos(v), y + 1.16 * math.sin(v)) for v in q], [(math.cos(v), math.sin(v)) for v in q], .13, -.05, .23)
        m.cyl("SoilDry", x, y, 1.17, .05, .16, n=32, cap=True)
        put("FeatherB", x, y, .10, None, .74)
        for _ in range(9):
            r, a = rng.uniform(.3, 1.0), rng.uniform(0, 6.28)
            put("GrassC" if rng.random() < .6 else "WeedA", x + r * math.cos(a), y + r * math.sin(a), .15, None, rng.uniform(.3, .6))
    for i, (dx, dy, s) in enumerate(((0, 0, (1.25, .75, .95)), (.75, -.55, (.6, .45, .42)), (-.8, .25, (.55, .5, .34)), (.35, .75, (.42, .4, .26)))):
        sp.add(m, "TaihuWhite", *sp.taihu(s, 31 + i, .045 if i == 0 else .035, 4 if i == 0 else 1), at=(388.4 + dx, 74.0 + dy, .06), yaw=i * 1.3)


# ---------------------------------------------------------------- 文渊桥
XC, HL = (BX[0] + BX[1]) / 2, (BX[1] - BX[0]) / 2
deck = lambda x: .10 + 1.50 * (.5 + .5 * np.cos(math.pi * np.clip((np.asarray(x, float) - XC) / HL, -1, 1)))  # noqa: E731
ARCH = ((XC, 1.62, .66), (XC - 4.35, 1.08, .06), (XC + 4.35, 1.08, .06))      # 圆心 x、半跨、拱顶高


def under(x):
    """桥洞的拱底高度；不在洞里返回很低。"""
    z = np.full(np.shape(x), -9.0)
    for a, r, t in ARCH:
        u = np.clip(1 - ((np.asarray(x, float) - a) / r) ** 2, 0, None)
        z = np.where(u > 0, np.maximum(z, WL - .10 + (t - WL + .10) * np.sqrt(u)), z)
    return z


def bridge(m):
    (x0, x1), (y0, y1) = BX, BW
    # 侧墙：一皮一皮的条石，深灰底缝；拱圈单独一圈楔形石
    for y, sg in ((y0, -1), (y1, 1)):
        F = Frame(m, (0, y), (1, 0), (0, sg))
        X = np.linspace(x0, x1, 230)
        for a, b in zip(X, X[1:]):
            z0, z1 = max(float(under((a + b) / 2)), -2.6), float(deck((a + b) / 2))
            F.face("Mortar", a, b, z0, z1 - .05, -.012)
        ln = np.array([-2.6, -1.45, -1.02, -.62, -.24, .12, .46, .80, 1.12, 1.42])
        for j, (c0, c1) in enumerate(zip(ln, ln[1:])):
            s = x0 - (.4 if j % 2 else 0)
            while s < x1:
                e = s + rng.uniform(.62, 1.05)
                mat = str(rng.choice(["BridgeBlockA", "BridgeBlockB", "BridgeBlockC"], p=[.45, .35, .2]))
                o = rng.uniform(.0, .012)
                q = np.linspace(max(s, x0) + .006, min(e, x1) - .006, 7)
                off = rng.uniform(0, 4, 2)
                for a, b in zip(q, q[1:]):
                    lo = np.maximum([float(under(a)), float(under(b))], c0 + .006)
                    hi = np.minimum(deck(np.array([a, b])) - .06, c1 - .006)
                    if (hi - lo).max() < .01 or b <= a:
                        continue
                    hi = np.maximum(hi, lo)
                    v = [F.pt(a, o, lo[0]), F.pt(b, o, lo[1]), F.pt(b, o, hi[1]), F.pt(a, o, hi[0])]
                    m.quad(mat, *v, F.vec(0, 1, 0), [(a + off[0], -lo[0] + off[1]), (b + off[0], -lo[1] + off[1]), (b + off[0], -hi[1] + off[1]), (a + off[0], -hi[0] + off[1])])
                s = e
        for a, r, t in ARCH:                             # 拱圈
            n = 13 if r > 1.3 else 9
            H = t - WL + .10
            pt = lambda v, k: (a + (r + k) * math.cos(v), WL - .10 + (H + k) * math.sin(v))  # noqa: E731
            for i in range(n):
                v0, v1 = math.pi * i / n + .006, math.pi * (i + 1) / n - .006
                Q = [pt(v0, 0), pt(v1, 0), pt(v1, .27), pt(v0, .27)]
                o = .035 + rng.uniform(0, .008)
                mat = "BridgeBlockB" if i % 2 else "RailStone"
                m.quad(mat, *[F.pt(u, o, z) for u, z in Q], F.vec(0, 1, 0))
                for p, q in ((2, 3), (0, 1), (1, 2), (3, 0)):
                    (u, z), (u2, z2) = Q[p], Q[q]
                    cu, cz = (sum(k[0] for k in Q) / 4, sum(k[1] for k in Q) / 4)
                    m.quad(mat, F.pt(u, 0, z), F.pt(u2, 0, z2), F.pt(u2, o, z2), F.pt(u, o, z), F.vec((u + u2) / 2 - cu, 0, (z + z2) / 2 - cz))
    for a, r, t in ARCH:                                 # 洞里
        v = np.linspace(0, math.pi, 21)
        H = t - WL + .10
        g = np.array([[(a + r * math.cos(k), y, WL - .10 + H * math.sin(k)) for k in v] for y in np.linspace(y0, y1, 6)])
        nr = np.array([[(-math.cos(k), 0, -math.sin(k)) for k in v]] * 6)
        m.grid("BridgeBlockC", g, nr, np.dstack([np.tile(v * r, (6, 1)), g[..., 1]]))
        for sg in (-1, 1):
            m.quad("BridgeBlockC", (a + sg * r, y0, -2.6), (a + sg * r, y1, -2.6), (a + sg * r, y1, WL - .1), (a + sg * r, y0, WL - .1), (-sg, 0, 0))
    # 桥面砖、两边地袱和栏杆
    pave(m, np.array([(x0, y0 + .36), (x1, y0 + .36), (x1, y1 - .36), (x0, y1 - .36)]), lambda a, b: deck(a), ["BridgePaveA", "BridgePaveB", "BridgePaveC"], [.42, .36, .22], .3, .6, wob=.0022)
    n = 14
    P = np.linspace(x0 + .75, x1 - .75, n + 1)
    for y, sg in ((y0 + .17, -1), (y1 - .17, 1)):
        F = Frame(m, (0, y), (1, 0), (0, sg))
        X = np.linspace(x0, x1, 45)
        for a, b in zip(X, X[1:]):                       # 地袱：顺着桥面弯
            za, zb = float(deck(a)), float(deck(b))
            for o, nv in ((-.19, -1), (.21, 1)):
                m.quad("RailStone", F.pt(a, o, za - .10), F.pt(b, o, zb - .10), F.pt(b, o, zb + .075), F.pt(a, o, za + .075), F.vec(0, nv, 0))
            m.quad("RailStone", F.pt(a, -.19, za + .075), F.pt(b, -.19, zb + .075), F.pt(b, .21, zb + .075), F.pt(a, .21, za + .075), (0, 0, 1))
        for i, s in enumerate(P):
            z = float(deck(s)) + .06
            F.box("RailStone", s - .105, s + .105, -.105, .105, z, z + .98, "u", .014)
            F.box("RailStone", s - .085, s + .085, -.085, .085, z + .98, z + 1.02, "u", .004)
            p = F.pt(s, 0, 0)                            # 圆顶方柱头
            t = np.linspace(0, math.pi / 2, 6)
            for t0, t1 in zip(t, t[1:]):
                q = lambda k: [(p[0] + a * .112 * math.cos(k) ** .45, p[1] + b * .112 * math.cos(k) ** .45, z + 1.02 + .09 + .11 * math.sin(k)) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]  # noqa: E731
                A, B = q(t0), q(min(t1, 1.565))
                for j in range(4):
                    k = (j + 1) % 4
                    m.quad("RailStone", A[j], A[k], B[k], B[j], ((A[j][0] + A[k][0]) / 2 - p[0], (A[j][1] + A[k][1]) / 2 - p[1], .11 * math.tan(min(t0 + .1, 1.4))))
            F.box("RailStone", s - .112, s + .112, -.112, .112, z + 1.02, z + 1.11, "", .008)
            if i < n:
                panel(F, s + .105, P[i + 1] - .105, float(deck(s + .1)) + .075, float(deck(P[i + 1] - .1)) + .075)
        for s, d in ((P[0], -1), (P[-1], 1)):            # 抱鼓石
            drum(F, s + d * .105, d, float(deck(s)) + .06)
    # 桥头白石「文渊桥」（北头东侧）
    named_stone(m)


def panel(F, s0, s1, z0, z1, h=.80):
    """一块栏板：上面一道扶手，中间两个椭圆镂空，下面实心带一道凹线。两头高低不同，顺着桥面斜。"""
    m = F.m
    zz = lambda s: z0 + (z1 - z0) * (s - s0) / (s1 - s0)  # noqa: E731
    t = .055
    cut = [(s0 + (s1 - s0) * k, .47) for k in (.27, .73)]
    rx, rz = (s1 - s0) * .185, .155
    a = np.linspace(0, 2 * math.pi, 33)
    mid = (s0 + s1) / 2
    for i, (cs, cz) in enumerate(cut):
        l, r = (s0, mid) if i == 0 else (mid, s1)
        lo, hi = .30, .645
        inn = np.array([(cs + rx * math.cos(v) * (1 + .10 * math.cos(3 * v)), cz + rz * math.sin(v) * (1 + .08 * math.cos(3 * v))) for v in a])
        out = []
        for v in a:                                      # 射线和方框的交点
            dx, dz = math.cos(v), math.sin(v)
            k = min([((r if dx > 0 else l) - cs) / dx if abs(dx) > 1e-6 else 9, ((hi if dz > 0 else lo) - cz) / dz if abs(dz) > 1e-6 else 9])
            out.append((cs + dx * k, cz + dz * k))
        for o, nv in ((t, 1), (-t, -1)):
            g = np.array([[F.pt(p, o, zz(p) + q) for p, q in ring] for ring in (inn, out)])
            m.grid("RailStone", g, np.broadcast_to(F.vec(0, nv, 0), g.shape).copy(), np.array([[(p, -q) for p, q in ring] for ring in (inn, out)]))
        g = np.array([[F.pt(p, o, zz(p) + q) for p, q in inn] for o in (-t, t)])
        m.grid("RailStone", g, np.array([[F.vec(-math.cos(v), 0, -math.sin(v)) for v in a]] * 2), np.array([[(v * .15, o) for v in a] for o in (-t, t)]))
    skew(F, "RailStone", s0, s1, -t, t, 0, .30, zz), skew(F, "RailStone", s0, s1, -.072, .072, .645, .775, zz), skew(F, "RailStone", s0, s1, -.066, .066, .245, .295, zz)


def skew(F, mat, s0, s1, o0, o1, h0, h1, zz):
    p = lambda s, o, h: F.pt(s, o, zz(s) + h)  # noqa: E731
    for o, nv in ((o0, -1), (o1, 1)):
        F.m.quad(mat, p(s0, o, h0), p(s1, o, h0), p(s1, o, h1), p(s0, o, h1), F.vec(0, nv, 0))
    F.m.quad(mat, p(s0, o0, h1), p(s1, o0, h1), p(s1, o1, h1), p(s0, o1, h1), (0, 0, 1)), F.m.quad(mat, p(s0, o0, h0), p(s1, o0, h0), p(s1, o1, h0), p(s0, o1, h0), (0, 0, -1))


def drum(F, s, d, z):
    """抱鼓石：靠柱子一头高，往外卷成一个圆鼓。"""
    C = [(0, .74), (.12, .70), (.24, .58), (.36, .50), (.46, .50)] + [(.60 + .15 * math.cos(v), .33 + .17 * math.sin(v)) for v in np.linspace(2.0, -1.0, 9)] + [(.80, .10), (.86, .0)]
    m, t = F.m, .085
    for (a, h), (b, k) in zip(C, C[1:]):
        if a == b and h == k:
            continue
        for o, nv in ((t, 1), (-t, -1)):
            m.quad("RailStone", F.pt(s + d * a, o, z), F.pt(s + d * b, o, z), F.pt(s + d * b, o, z + k), F.pt(s + d * a, o, z + h), F.vec(0, nv, 0))
        m.quad("RailStone", F.pt(s + d * a, -t, z + h), F.pt(s + d * b, -t, z + k), F.pt(s + d * b, t, z + k), F.pt(s + d * a, t, z + h), F.vec(d * (h - k), 0, abs(b - a) + 1e-3))
    for o in (t, -t):
        c0 = np.array(F.pt(s + d * .60, o, z + .33))
        w = np.linspace(0, 4.6 * math.pi, 46)
        m.tube("RailStone", [F.pt(s + d * (.60 + (.125 - .0085 * v) * math.cos(v)), o, z + .33 + (.125 - .0085 * v) * math.sin(v)) for v in w], .010, 5)


def named_stone(m):
    """桥头那块白石头：下宽上窄，顶上一个尖，正面磨平刻红字。"""
    def f(p):
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        d = sp.join(sp.ell(p, np.array([0, 0, .42]), np.array([.62, .33, .58])), sp.ell(p, np.array([-.04, .02, .98]), np.array([.42, .27, .52])), .16)
        d = sp.join(d, sp.ell(p, np.array([.03, .03, 1.52]), np.array([.17, .17, .36])), .12)
        d = sp.join(d, sp.ell(p, np.array([.42, .02, .78]), np.array([.17, .16, .15])), .08)
        d = sp.cut(d, sp.cap(p, (-.08, -.5, -.02), (-.08, .5, -.02), .13), .05)
        d = d + .022 * sp.wob(p * [1, 1, .6], .24, 7) + .010 * sp.wob(p, .09, 8)
        return np.maximum(np.maximum(d * .75, -z - .10), -y - .245)
    T, N = sp.surface(f, (-.85, -.5, -.12), (.85, .5, 2.0), .032)
    x, y = 405.6, 44.4                                   # 正面朝北（朝文渊路来的人）
    F = Frame(m, (x, y), (0, -1), (1, 0))
    sp.add(m, "TaihuWhite", T, N, at=(x, y, .02), yaw=math.pi / 2)
    for ch, z in zip("文渊桥", (1.20, .92, .64)):
        lt.put(F, "SignRed", ch, .0, z, .25, o=.243, thick=.010, font="SIMLI.TTF")
    for i, ch in enumerate("Wenyuan Bridge"):
        lt.put(F, "GateBlack", ch, -.31 + i * .048, .43, .085, o=.243, thick=.006, font="times.ttf")


# ---------------------------------------------------------------- 亭子
def hexagon(m, px, py, z0, R=1.65, ov=1.25, hc=2.9, rise=1.95, off=0.0, gaps=(), base="Marble", ground_=None, ridge="RoofTileGrey"):
    """六角亭：红柱、美人靠、灰筒瓦尖顶高翘角、宝顶。z0 台面高，R 柱圈半径，gaps 是不装美人靠的那几面。"""
    ze, zt = z0 + hc, z0 + hc + rise
    A = [math.pi / 3 * i + off for i in range(7)]
    hexa = lambda r, z: [(px + r * math.cos(a), py + r * math.sin(a), z) for a in A]  # noqa: E731
    for r, a, b in ((R + .62, z0 - .75 if ground_ is None else ground_, z0 - .14), (R + .50, z0 - .14, z0)):
        p = hexa(r, 0)
        for i in range(6):
            q0, q1 = p[i], p[i + 1]
            m.quad(base, (*q0[:2], a), (*q1[:2], a), (*q1[:2], b), (*q0[:2], b), ((q0[0] + q1[0]) / 2 - px, (q0[1] + q1[1]) / 2 - py, 0))
        m.poly(base if b < z0 else "HistPaveB", [k[:2] for k in p[:6]], b)
    P = hexa(R, 0)
    for i in range(6):
        x, y, _ = P[i]
        m.cyl("RailStone", x, y, .17, z0, z0 + .13, r1=.14, n=18, cap=True), m.cyl("RedLacquer", x, y, .10, z0 + .12, ze + .05, n=18)
        x2, y2, _ = P[i + 1]
        L, o = math.dist((x, y), (x2, y2)), ((x + x2) / 2 - px, (y + y2) / 2 - py)
        F = Frame(m, (x, y), (x2 - x, y2 - y), o)
        F.box("RedLacquer", 0, L, -.055, .055, ze - .20, ze + .02), F.box("RedLacquer", .1, L - .1, -.02, .02, ze - .30, ze - .26), F.box("RedLacquer", .1, L - .1, -.02, .02, ze - .62, ze - .585)
        for k, s in enumerate(np.arange(.14, L - .1, .165)):        # 倒挂楣子
            F.box("RedLacquer", s - .011, s + .011, -.012, .012, ze - (.62 if k % 2 else .46), ze - .28)
            if k % 2:
                F.box("RedLacquer", s, min(s + .165, L - .1), -.012, .012, ze - .47, ze - .448)
        for s, e in ((.1, .42), (L - .1, L - .42)):                 # 雀替
            for u, v in ((.0, .30), (.3, .14), (.62, .05)):
                F.box("RedLacquer", s + (e - s) * u, s + (e - s) * (u + .36), -.014, .014, ze - .62 - v, ze - .60)
        if i in gaps:
            continue
        F.box("RedLacquer", .10, L - .10, -.17, .17, z0 + .40, z0 + .46)
        for s in np.arange(.2, L - .1, .27):
            F.box("RedLacquer", s - .03, s + .03, -.03, .03, z0, z0 + .40, "tu", 0)
        for s in np.arange(.18, L - .1, .125):
            m.tube("RedLacquer", [F.pt(s, .13 + .30 * math.sin(w * 1.9) * w, z0 + .46 + .46 * w) for w in np.linspace(0, 1, 5)], .013, 5)
        F.box("RedLacquer", .06, L - .06, .37, .43, z0 + .90, z0 + .955)
    ov = R + ov

    def roof(i, u, t):
        k = abs(u) ** 3.2 * (1 - t) ** 2.0
        r = ov * (1 - t) * (1 + .10 * k) + .08 * t
        p0, p1 = np.array([math.cos(A[i]), math.sin(A[i])]) * r, np.array([math.cos(A[i + 1]), math.sin(A[i + 1])]) * r
        q = p0 + (p1 - p0) * (u + 1) / 2
        return np.array([px + q[0], py + q[1], ze - .10 + (zt - ze) * t ** 1.55 + .72 * k + .30 * t])
    U, T = np.linspace(-1, 1, 17), np.linspace(0, 1, 13)
    for i in range(6):
        g = np.array([[roof(i, u, t) for u in U] for t in T])
        nr = np.cross(np.gradient(g, axis=1), np.gradient(g, axis=0))
        nr *= np.where(nr[..., 2:] < 0, -1, 1)
        nr /= np.linalg.norm(nr, axis=2)[..., None] + 1e-9
        nr[-1] = nr[-2]
        uv = np.dstack([np.tile(U * 1.5, (13, 1)), np.tile(-T[:, None] * 3, (1, 17))])
        m.grid("RoofTileGrey", g + [0, 0, .11], nr, uv), m.grid("RedLacquer", g, -nr, uv)
        for a, b in zip(g[0], g[0][1:]):
            n_ = (a[0] - px, a[1] - py, 0)
            m.quad("RedLacquer", a - [0, 0, .05], b - [0, 0, .05], b + [0, 0, .07], a + [0, 0, .07], n_), m.quad("RoofTileGrey", a + [0, 0, .07], b + [0, 0, .07], b + [0, 0, .12], a + [0, 0, .12], n_)
        for w in np.linspace(-.94, .94, 15):             # 筒瓦、瓦当
            q = [roof(i, w / max(1 - t, 1e-3), t) + [0, 0, .125] for t in np.linspace(0, 1 - abs(w), 9) if abs(w) / max(1 - t, 1e-3) <= 1.001]
            if len(q) > 2:
                m.tube("RoofTileGrey", [q[0] + (q[0] - q[1]) * .12] + q, .040, 7)
        q = [roof(i, -1, t) + [0, 0, .14] for t in np.linspace(0, 1, 14)]
        d = q[0] - q[1]
        m.tube(ridge, [q[0] + d * 1.5 + [0, 0, .34], q[0] + d * .7 + [0, 0, .10]] + q, [.022, .05] + [.088] * 14, 8)
    for (r0, a), (r1, b) in zip(*(lambda k: (k, k[1:]))([(.24, 0), (.28, .12), (.12, .22), (.20, .40), (.22, .52), (.10, .68), (.045, .82), (.001, 1.0)])):
        m.cyl("RoofTileGrey", px, py, r0, zt + .26 + a, zt + .26 + b, r1=max(r1, 1e-3), n=20)


def moon_pavilion(m):
    """邀月亭和通到半岛的窄石板桥。"""
    x, y = 395.3, -5.8
    z0 = WL + .37
    a = math.atan2(-.9, 6.7)                             # 桥从半岛尖上来的方向
    hexagon(m, x, y, z0, off=math.radians(30) + a - math.radians(0), gaps=(5,))
    p, q = np.array([402.6, -6.85]), np.array([397.45, -6.05])
    L = math.dist(p, q)
    G = Frame(m, p, q - p, (-(q - p)[1], (q - p)[0]))
    n = 7
    for i in range(n):
        s0, s1 = L * i / n, L * (i + 1) / n
        z = z0 - .02 + (.02 - z0 + .02) * max(0, 1 - s0 / 1.6)
        G.box(str(rng.choice(["StoneGrey1", "BridgePaveA", "HistPaveB"])), s0 + .012, s1 - .012, -.62 + rng.normal(0, .015), .62 + rng.normal(0, .015), z - .13, z + rng.normal(0, .004), "", .012)
        if i in (2, 5):
            G.box("BridgeBlockC", s0 - .16, s0 + .16, -.55, .55, -2.4, z - .13, "ut", .02)


def crane_words(m):
    """「龢」石：一组竖纹大石，靠东一面有块刷白的底，红篆字；草从缝里长出来，旁边一块立石、一块卧石、石桌石凳。"""
    x, y = 419.2, 14.0

    # 一片片立着的石头挨在一起：(沿石头方向, 前后, 半宽, 半厚, 高, 往右歪多少)
    SL = [(-2.30, .10, .34, .42, .95, .16), (-1.80, -.04, .54, .64, 1.52, .18), (-1.25, -.06, .60, .72, 1.76, .15), (-1.27, -.30, .60, .42, 1.50, .10), (-.72, .12, .50, .62, 2.02, .08), (-.20, .16, .46, .60, 2.12, .04), (.28, .14, .42, .58, 2.08, .02), (.62, .02, .40, .60, 1.78, .06),
          (.42, -.50, .30, .30, .92, .20), (1.02, -.10, .34, .58, 1.52, .10), (1.42, -.02, .32, .52, 1.40, .12), (1.80, -.16, .30, .50, 1.05, .14), (2.22, -.02, .36, .46, .98, .22), (.05, -.58, .24, .26, .46, .1)]

    def f(p):
        d, p = None, p * np.array([-1., 1, 1])               # 转 90 度以后左右是反的
        g = np.stack([p[..., 0] + .030 * sp.wob(p * [1, 1, .35], .42, 3), p[..., 1] + .035 * sp.wob(p * [1, 1, .35], .38, 4), p[..., 2]], -1)
        for k, (cx, cy, rx, ry, h, t) in enumerate(SL):
            z = g[..., 2]
            w = np.clip(1.06 - .34 * (np.maximum(z, 0) / h) ** 2.2, .3, 1.1)
            u, v = (g[..., 0] - cx - t * (z - .3)) / (rx * w), (g[..., 1] - cy - .05 * z) / (ry * w)
            e = ((np.abs(u) ** 2.6 + np.abs(v) ** 2.6) ** (1 / 2.6) - 1) * rx * .8
            top = z - h * (1 - .10 * u * (1 if k % 2 else -1) - .07 * u * u)
            e = np.maximum(e, top) + .05 * np.exp(-((e - top) / .10) ** 2)
            d = e if d is None else sp.join(d, e, .035)
        d = d + .022 * sp.wob(g * [1, 1, .14], .20, 5) + .010 * sp.wob(g * [1, 1, .2], .10, 6) + .035 * sp.wob(p, .62, 9)
        flat = -p[..., 1] - .47 - 1.0 * np.maximum(np.maximum(np.abs(p[..., 0] + 1.20) - .46, np.abs(p[..., 2] - .74) - .50), 0)
        return np.maximum(np.maximum(d * .75, flat), -p[..., 2] - .12)
    T, N = sp.surface(f, (-3.1, -1.25, -.14), (3.0, 1.15, 2.45), .042)
    z = float(ground(x, y))
    F = Frame(m, (x, y), (0, -1), (1, 0))
    sp.add(m, "HeStone", T, N, at=(x, y, z - .04), yaw=math.pi / 2 - .0)
    F.face("HeSeal", -1.62, -.78, z + .28, z + 1.16, .478, [(0, 1), (1, 1), (1, 0), (0, 0)])
    for s, o, h in ((.18, .62, .55), (.95, .72, .25), (1.35, .70, .2), (-.75, .75, .05), (2.05, .5, .1), (-2.5, .3, .05)):
        p = F.pt(s, o, 0)
        put("GrassC", p[0], p[1], z + h, None, [.8, .8, rng.uniform(1.2, 1.9)])
    for s, o, sz, sd_ in ((-3.6, .1, (.7, .6, 1.35), 61), (-3.5, 1.0, (1.1, .7, .5), 62), (3.0, .3, (.9, .7, .75), 63)):
        p = F.pt(s, o, 0)
        sp.add(m, "HeStone" if sd_ != 62 else "TaihuWhite", *sp.taihu(sz, sd_, .045, 0), at=(p[0], p[1], z - .05), yaw=sd_)
    stone_table(m, 415.9, 17.6), stone_table(m, 421.5, 46.8)


def stone_table(m, x, y):
    z = float(ground(x, y)) - .02
    m.cyl("StoneGrey1", x, y, .17, z, z + .62, r1=.20, n=20), m.cyl("StoneGrey1", x, y, .46, z + .62, z + .71, n=30, cap=True)
    for i in range(4):
        a = .5 + i * math.pi / 2 + rng.normal(0, .1)
        u, v = x + .86 * math.cos(a), y + .86 * math.sin(a)
        for r0, r1, a0, a1 in ((.13, .175, 0, .14), (.175, .175, .14, .28), (.175, .14, .28, .42)):
            m.cyl("StoneGrey2", u, v, r0, z + a0, z + a1, r1=r1, n=18, cap=a1 > .4)


# ---------------------------------------------------------------- 文渊亭长廊
def gold_roof(m, x0, x1, y0, y1, ze, ov=.72, rise=.62, flat=.0):
    """橙黄琉璃筒瓦的四坡小顶：檐口一圈圆瓦当、滴水，四条戗脊，梁和望板刷黄漆。"""
    X0, X1, Y0, Y1 = x0 - ov, x1 + ov, y0 - ov, y1 + ov
    w = min(X1 - X0, Y1 - Y0) / 2 * (1 - flat)
    B = [np.array(p, float) for p in ((X0, Y0, ze), (X1, Y0, ze), (X1, Y1, ze), (X0, Y1, ze))]
    T = [np.array(p, float) for p in ((X0 + w, Y0 + w, ze + rise), (X1 - w, Y0 + w, ze + rise), (X1 - w, Y1 - w, ze + rise), (X0 + w, Y1 - w, ze + rise))]
    cen = np.array([(X0 + X1) / 2, (Y0 + Y1) / 2, ze])
    for i in range(4):
        a, b, u, v = B[i], B[(i + 1) % 4], T[(i + 1) % 4], T[i]
        e = (b - a) / np.linalg.norm(b - a)
        o = np.array([e[1], -e[0], 0]) * (1 if np.array([e[1], -e[0], 0]) @ ((a + b) / 2 - cen) > 0 else -1)
        nr = np.array([o[0] * rise, o[1] * rise, w])
        m.quad("TileGoldD", a + [0, 0, .06], b + [0, 0, .06], u + [0, 0, .06], v + [0, 0, .06], nr), m.quad("PavYellow", a - o * .06, b - o * .06, u, v, -nr)
        m.quad("PavYellow", a - [0, 0, .06], b - [0, 0, .06], b + [0, 0, .04], a + [0, 0, .04], o), m.quad("PavYellow", a - [0, 0, .06], b - [0, 0, .06], b - o * .14 - [0, 0, .06], a - o * .14 - [0, 0, .06], (0, 0, -1))
        L = np.linalg.norm(b - a)
        n = max(3, round(L / .235))
        up = (v - a) - ((v - a) @ e) * e
        for j in range(n):
            s = (j + .5) * L / n
            k = min(1, s / w, (L - s) / w)
            p = a + e * s + o * (.10 + rng.normal(0, .008)) + [0, 0, .065 + rng.normal(0, .004)]
            q = p + up * k * .97
            mat = "TileGold" if rng.random() < .75 else "TileGoldD"
            m.tube(mat, [p, (p + q) / 2, q], .066, 9)
            t = np.linspace(0, 2 * math.pi, 15)          # 瓦当：圆饼，中间凸一圈
            for r0, r1, d in ((.074, .074, .0), (.052, .040, .012), (.022, .0, .02)):
                R = np.array([[p + e * r * math.cos(x) + np.array([0, 0, r * math.sin(x)]) + o * (.004 + d) for x in t] for r in (max(r0, 1e-3), max(r1 if r1 != r0 else 1e-3, 1e-3))])
                m.grid("TileGold" if d else "TileGoldD", R, np.broadcast_to(o, R.shape).copy(), np.zeros(R.shape[:2] + (2,)))
            if j < n - 1:                                # 滴水：两垄之间一片往下弯的尖瓦
                c_ = a + e * (s + L / n / 2) + o * .07
                tr = np.array([[c_ - e * .075 + [0, 0, .06], c_ + e * .075 + [0, 0, .06], c_ + [0, 0, -.055]]])
                m.tris("TileGold", tr, np.broadcast_to(o, tr.shape).copy(), tr[..., :2])
    for i in range(4):
        m.tube("TileGold", [B[i] + (B[i] - T[i]) * .05 + [0, 0, .16], (B[i] + T[i]) / 2 + [0, 0, .12], T[i] + [0, 0, .13]], .085, 9)
        m.tube("TileGold", [T[i] + [0, 0, .13], T[(i + 1) % 4] + [0, 0, .13]], .09, 9)
    m.quad("TileGoldD", *[t + [0, 0, .08] for t in T], (0, 0, 1)) if flat else None


def post_beam(m, X, Y, z0, zt, r=.14):
    for x in X:
        for y in Y:
            K = Frame(m, (x, y), (1, 0), (0, 1))
            K.box("PavYellow", -r, r, -r, r, z0, zt, "u", .012)
            if rng.random() < .8:                        # 漆掉了的地方、柱脚返潮
                for _ in range(3):
                    ag.damp(Frame(m, (x, y - r), (1, 0), (0, -1)), rng, "PavYellowD", rng.uniform(-.08, .08), z0 + rng.uniform(.1, .5), rng.uniform(.05, .11), .003)


def pergola(m, v):
    """文渊亭：东头一座黄瓦方亭，挂匾挂联；后面爬满藤的花架往西接过去。"""
    X, z0, ze = (358.9, 362.1), .42, 3.42                # 亭子四柱
    Y = (76.9, 80.0)
    F = Frame(m, (360.5, 0), (-1, 0), (0, 1))            # 朝东的一面：s 从北往南（看的人右手边是北，写字另用）
    m_, W = m, Frame(m, (360.5, Y[1]), (1, 0), (0, 1))   # 看字的人朝西看，右手边是北（x 大）
    K = Frame(m, (0, 0), (1, 0), (0, 1))
    K.box("GraniteDark", X[0] - .36, X[1] + .36, 57.0, Y[1] + .42, -.1, z0 - .05, "u", .012), K.box("GraniteDark", X[0] - .30, X[1] + .30, Y[1] + .42, Y[1] + .80, -.1, .24, "u", .012)
    pave(m, np.array([(X[0] - .37, 57.0), (X[1] + .37, 57.0), (X[1] + .37, Y[1] + .43), (X[0] - .37, Y[1] + .43)]), z0, ["StepBeige", "TileBeige"], [.5, .5], .5, .5, base=True, wob=.0012)
    K.box("StepBeige", X[0] - .32, X[1] + .32, Y[1] + .41, Y[1] + .82, .24, .275, "u", .008)
    post_beam(m, X, Y, z0, ze + .06, .15)
    for y in Y:                                          # 两道枋，上面一道出头
        K.box("PavYellow", X[0] - .42, X[1] + .42, y - .075, y + .075, 2.88, 3.02, "", .01), K.box("PavYellow", X[0] - .14, X[1] + .14, y - .07, y + .07, ze - .14, ze + .02, "", .01)
        for x in (X[0] + .62, X[1] - .62):
            K.box("PavYellow", x - .06, x + .06, y - .05, y + .05, 3.02, ze - .14, "tu", 0)
    for x in X:
        K.box("PavYellow", x - .075, x + .075, Y[0] - .42, Y[1] + .42, 2.74, 2.88, "", .01), K.box("PavYellow", x - .07, x + .07, Y[0] - .1, Y[1] + .1, ze - .14, ze + .02, "", .01)
        sg = 1 if x < 360 else -1
        for y, sy in ((Y[0], 1), (Y[1], -1)):            # 斜撑
            m.tube("PavYellow", [(x, y + sy * .10, 2.35), (x, y + sy * .60, 2.80)], .05, 6), m.tube("PavYellow", [(x + sg * .10, y, 2.35), (x + sg * .60, y, 2.92)], .05, 6)
    gold_roof(m, X[0], X[1], Y[0], Y[1], ze, flat=.35)
    W.box("GateBlack", -.98, .98, .078, .12, 3.03, 3.37, "b", .008)
    for ch, s in zip("亭渊文", (-.52, 0, .52)):          # 从右往左读
        lt.put(W, "GoldPale", ch, s, 3.20, .27, o=.118, thick=.008, font="STXINGKA.TTF")
    for x, t in ((X[0], "缕缕书香散心香"), (X[1], "天天荷韵流逸韵")):
        s = x - 360.5
        W.box("GateBlack", s - .135, s + .135, .15, .175, .72, 2.70, "b", .006)
        for i, ch in enumerate(t):
            lt.put(W, "GoldPale", ch, s, 2.52 - i * .272, .225, o=.173, thick=.007, font="STXINGKA.TTF")
    # 花架
    ys = np.arange(Y[0] - 3.1, 57.2, -3.1)
    P = (359.35, 361.65)
    post_beam(m, P, ys, z0, 3.0, .115)
    for x in P:
        K.box("PavYellow", x - .07, x + .07, 57.4, Y[0], 2.86, 3.02, "", .01)
    for y in np.arange(57.7, Y[0] - .2, .52):
        K.box("PavYellow", P[0] - .55, P[1] + .55, y - .04, y + .04, 3.02, 3.14, "", .008)
    B, D, O = [], [], []
    n = 15000                                            # 藤：架顶一层厚的，两边垂下来，亭子檐上也爬了一大片
    y = rng.uniform(56.8, 78.6, n)
    x = rng.normal(360.5, .95, n).clip(358.2, 363.0)
    z = 3.16 + .30 * (.5 + .5 * nt.noise(x, y, 1.6, 171)) * np.sqrt(np.clip(1 - ((x - 360.5) / 2.6) ** 2, .02, 1)) + rng.uniform(-.12, .16, n)
    z = np.where(y > 75.9, z + .28 + .25 * np.minimum((y - 75.9) / 1.2, 1), z)
    B.append(np.column_stack([x, y, z]))
    for _ in range(170):                                 # 垂下来的藤条
        a, q = rng.uniform(57, 76.5), rng.choice([-1, 1], p=[.62, .38])
        L, k = rng.uniform(.4, 2.1) * (1 if q < 0 else .55), 44
        t = rng.random(k)
        B.append(np.column_stack([360.5 + q * (1.75 + .12 * np.sin(t * 5 + a)) + rng.normal(0, .10, k), a + rng.normal(0, .16, k), 3.18 - L * t]))
        v.tube("Twig", [(360.5 + q * 1.7, a, 3.2), (360.5 + q * 1.78, a + .05, 3.18 - L * .5), (360.5 + q * 1.74, a, 3.18 - L)], .007, 4)
    B = np.concatenate(B)
    k = len(B)
    from plants import leaves
    leaves(v, "LeafVine", rng, B, rng.normal(0, .7, (k, 3)) + [0, 0, -.25], np.tile([0, 0, 1.], (k, 1)) + rng.normal(0, .4, (k, 3)), .135, .075, .2, .2, .5)
    for a in ys:                                         # 顺着柱子爬上去的老藤
        s = P[0] if rng.random() < .7 else P[1]
        w = np.linspace(0, 1, 18)
        m.tube("Bark", np.column_stack([s + .15 * np.cos(w * 9 + a), a + .15 * np.sin(w * 9 + a), z0 - .3 + 3.0 * w]), .032 * (1 - .5 * w), 6)
    # 北边那座小亭和一段没长藤的架子
    cx, cy, h = 370.0, 53.5, 1.45
    post_beam(m, (cx - h, cx + h), (cy - h, cy + h), ZP, 3.05, .13)
    for s in (-h, h):
        K.box("PavYellow", cx - h - .3, cx + h + .3, cy + s - .07, cy + s + .07, 2.70, 2.84, "", .01), K.box("PavYellow", cx + s - .07, cx + s + .07, cy - h - .3, cy + h + .3, 2.84, 2.98, "", .01)
    gold_roof(m, cx - h, cx + h, cy - h, cy + h, 3.05)
    post_beam(m, (368.9, 371.1), (47.9, 50.0 - 5.0), ZP, 2.75, .11), post_beam(m, (366.0,), (52.4, 54.6), ZP, 2.75, .11)
    for x in (368.9, 371.1):
        K.box("PavYellow", x - .06, x + .06, 44.6, cy - h, 2.75, 2.88, "", .01)
    for y in np.arange(44.8, cy - h - .2, .55):
        K.box("PavYellow", 368.4, 371.6, y - .035, y + .035, 2.88, 2.98, "", .006)
    for y in (52.4, 54.6):
        K.box("PavYellow", 365.6, cx - h, y - .06, y + .06, 2.75, 2.88, "", .01)
    for x in np.arange(365.8, cx - h - .1, .55):
        K.box("PavYellow", x - .035, x + .035, 51.9, 55.1, 2.88, 2.98, "", .006)
    for a, b, d in ((359.75, 72.0, 1), (361.25, 66.5, 1), (359.75, 62.0, 1)):
        bench(m, a, b, d, z0)


def bench(m, x, y, along, z=.0):
    """深红长木条椅。"""
    G = Frame(m, (x, y), (0, 1) if along else (1, 0), (1, 0) if along else (0, 1))
    for s in (-.72, 0, .72):
        G.box("GateBlack", s - .025, s + .025, -.20, .20, z, z + .40, "u", .004), G.box("GateBlack", s - .02, s + .02, -.25, -.20, z + .1, z + .84, "u", .004)
    for j in range(4):
        G.box("BenchRed", -.95, .95, -.20 + j * .108, -.112 + j * .108, z + .40, z + .435, "", .006)
    for j in range(3):
        G.box("BenchRed", -.95, .95, -.215, -.185, z + .52 + j * .115, z + .60 + j * .115, "", .006)


# ---------------------------------------------------------------- 「和園」门墙
def tiled_cap(m, x0, x1, y, z, w=.52, h=.40):
    """墙帽：两坡黑筒瓦，中间一条脊，两头翘起来。"""
    F = Frame(m, (0, y), (1, 0), (0, 1))
    lift = lambda s: .09 * max(0, 1 - min(s - x0, x1 - s) / .6) ** 2  # noqa: E731
    X = np.linspace(x0, x1, max(6, int((x1 - x0) / .2) + 1))
    for a, b in zip(X, X[1:]):
        la, lb = lift(a), lift(b)
        for sg in (-1, 1):
            m.quad("TileBlack", F.pt(a, sg * w, z + la), F.pt(b, sg * w, z + lb), F.pt(b, sg * .06, z + h + lb), F.pt(a, sg * .06, z + h + la), F.vec(0, sg * h, w))
            m.quad("YuanWhite", F.pt(a, sg * w, z + la - .05), F.pt(b, sg * w, z + lb - .05), F.pt(b, 0, z - .02), F.pt(a, 0, z - .02), (0, 0, -1))
            m.quad("TileBlack", F.pt(a, sg * w, z + la - .05), F.pt(b, sg * w, z + lb - .05), F.pt(b, sg * w, z + lb), F.pt(a, sg * w, z + la), F.vec(0, sg, 0))
    for s in np.arange(x0 + .09, x1 - .04, .185):
        l_ = lift(s)
        for sg in (-1, 1):
            p, q = np.array(F.pt(s, sg * (w + .035), z + l_ + .03)), np.array(F.pt(s, sg * .07, z + h + l_ + .03))
            m.tube("TileBlack" if rng.random() < .8 else "RoofTileGrey", [p, (p + q) / 2, q], .055, 8), m.cyl("TileBlack", *p[:2], .001, 0, .001, n=3)
            c_ = p + np.array(F.vec(0, sg * .003, 0))
            t = np.linspace(0, 2 * math.pi, 11)
            k = np.array([[c_, c_ + [.058 * math.cos(u), 0, .058 * math.sin(u)], c_ + [.058 * math.cos(v), 0, .058 * math.sin(v)]] for u, v in zip(t, t[1:])])
            m.tris("TileBlack", k, np.broadcast_to(F.vec(0, sg, 0), k.shape).astype(float).copy(), k[..., [0, 2]])
    zz = lambda s: z + h + lift(s)  # noqa: E731
    m.tube("TileBlack", [F.pt(s, 0, zz(s) + .02) for s in X], .10, 8), m.tube("RoofTileGrey", [F.pt(s, 0, zz(s) + .12) for s in np.linspace(x0 - .06, x1 + .06, len(X))], .055, 8)
    for s, d in ((x0, -1), (x1, 1)):
        m.tube("TileBlack", [F.pt(s, 0, zz(s) + .06), F.pt(s + d * .10, 0, zz(s) + .09), F.pt(s + d * .16, 0, zz(s) + .17)], [.09, .06, .025], 8)


def he_yuan(m):
    y, t = 78.2, .19
    x0, xa, xb, x1 = 383.3, 386.35, 391.45, 394.5
    H = [(384.4, 385.9, -.1, 2.2), (387.5, 390.3, -.1, 3.25), (391.75, 392.95, -.1, 2.2)]
    for sg in (-1, 1):
        F = Frame(m, (0, y), (1, 0), (0, sg))
        for a, b, z in ((x0, xa, 2.92), (xa, xb, 4.35), (xb, x1, 2.92)):
            h = [q for q in H if a <= q[0] < b]
            F.wall("YuanWhite", a, b, -.1, z, h, t, t, "YuanWhite")
            E = [a] + [v for q in h for v in q[:2]] + [b]
            for u, v in zip(E[::2], E[1::2]):            # 灰墙根
                F.box("YuanGrey", u - .012 * (u != a), v + .012 * (v != b), .02, t + .03, -.1, .46, "u", .008)
            ag.weather(Frame(m, (0, y + sg * t), (1, 0), (0, sg)), rng, a + .05, b - .05, .48, z - .02, h, .0, "YuanStain", None, None, .8, cracks=True)
    for a, b, z in ((x0, x0, 2.92), (x1, x1, 2.92), (xa, xa, 4.35), (xb, xb, 4.35)):
        d = -1 if a in (x0, xa) else 1
        lo = -.1 if a in (x0, x1) else 2.9
        m.quad("YuanWhite", (a, y - t, lo), (a, y + t, lo), (a, y + t, z), (a, y - t, z), (d, 0, 0))
    tiled_cap(m, xa - .42, xb + .42, y, 4.35, .55, .42), tiled_cap(m, x0 - .30, xa + .02, y, 2.92, .48, .36), tiled_cap(m, xb - .02, x1 + .30, y, 2.92, .48, .36)
    W = Frame(m, (0, y - t), (-1, 0), (0, -1))           # 朝西的正面：看的人右手边是南
    W.box("GateBlack", -389.36, -388.44, 0, .03, 3.62, 4.04, "b", .008)
    for ch, s in zip("和園", (-389.12, -388.68)):
        lt.put(W, "PaintWhite", ch, s, 3.83, .30, o=.028, thick=.008, font="SIMLI.TTF")
    for i, s in enumerate((-390.88, -386.92)):           # 两条黑木联，上面的小字照片里看不清
        W.box("GateBlack", s - .155, s + .155, 0, .035, 1.35, 3.15, "b", .01)
        W.face("HeCouplet", s - .13, s + .13, 1.42, 3.08, .048, [(i / 2, 1), (i / 2 + .5, 1), (i / 2 + .5, 0), (i / 2, 0)])


# ---------------------------------------------------------------- 灯、花坛、树
def lights(m):
    x, y = 405.7, 78.7                                   # 白色高杆泛光灯
    m.cyl("OldConcrete", x, y, .32, -.05, .16, n=20, cap=True), m.tube("PaintWhite", [(x, y, .1), (x, y, 4.2), (x, y, 7.9)], [.085, .070, .055], 16), m.tube("PoleBlue", [(x, y, 7.25), (x, y, 8.0)], .066, 12)
    G = Frame(m, (x, y), (1, 0), (0, 1))
    G.box("PoleBlue", -.52, .52, -.04, .04, 7.95, 8.03, "", .01)
    for s in (-.36, .36):
        G.box("PaintWhite", s - .27, s + .27, -.32, .02, 7.98, 8.20, "", .02), G.box("Lamp", s - .24, s + .24, -.30, -.02, 7.965, 7.981, "t", 0)
        LAMPS.append((x + s, y - .5, 7.8, 17, .7))
    x, y = 396.9, 78.9                                   # 中式庭院灯：灰杆，六角灯笼
    m.cyl("PoleGrey", x, y, .16, 0, .30, r1=.09, n=16, cap=True), m.tube("PoleGrey", [(x, y, .3), (x, y, 2.75)], .045, 12), m.cyl("PoleGrey", x, y, .05, 2.72, 2.86, r1=.17, n=6, cap=True), m.cyl("Lamp", x, y, .14, 2.86, 3.22, r1=.17, n=6)
    for a in np.arange(6) * math.pi / 3:
        m.tube("PoleGrey", [(x + .145 * math.cos(a), y + .145 * math.sin(a), 2.86), (x + .175 * math.cos(a), y + .175 * math.sin(a), 3.22)], .010, 5)
    m.cyl("PoleGrey", x, y, .25, 3.20, 3.42, r1=.05, n=6, cap=True), m.cyl("PoleGrey", x, y, .03, 3.42, 3.56, r1=.01, n=8)
    LAMPS.append((x, y, 2.9, 9, .5))
    x, y = 399.4, 79.2                                   # 白色花枝灯：一圈小球泡
    m.cyl("PaintWhite", x, y, .13, 0, .22, r1=.07, n=16, cap=True), m.tube("PaintWhite", [(x, y, .2), (x, y, 2.45)], .035, 10)
    for i in range(5):
        a = i * 2 * math.pi / 5
        r = .26 if i else 0
        p = (x + r * math.cos(a), y + r * math.sin(a), 2.42 if i else 2.62)
        m.tube("PaintWhite", [(x, y, 2.15), (x + r * .8 * math.cos(a), y + r * .8 * math.sin(a), 2.2), p], .014, 6), ball(m, "Lamp", (p[0], p[1], p[2] + .07), .075)
    LAMPS.append((x, y, 2.4, 8, .45))


def ball(m, mat, p, r):
    T, U = np.meshgrid(np.linspace(0, math.pi, 8), np.linspace(0, 2 * math.pi, 15), indexing="ij")
    S = np.dstack([np.sin(T) * np.cos(U), np.sin(T) * np.sin(U), np.cos(T)])
    m.grid(mat, S * r + np.array(p), S, np.dstack([U, T]) * r)


def beds(m):
    """贴墙的花坛：浅灰花岗石边，里面修平的灌木和球。"""
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    for x0, x1, y0, y1 in BEDS:
        h = ZP + .52
        for a, b, p, q in ((x0, x1, y0, y0 + .18), (x0, x1, y1 - .18, y1), (x0, x0 + .18, y0 + .18, y1 - .18), (x1 - .18, x1, y0 + .18, y1 - .18)):
            F.box("BedStone", a, b, p, q, 0, h - .07, "u", .006), F.box("BedStone", a - .03, b + .03, p - .03, q + .03, h - .07, h, "", .012)
        m.quad("SoilDry", (x0 + .1, y0 + .1, h - .10), (x1 - .1, y0 + .1, h - .10), (x1 - .1, y1 - .1, h - .10), (x0 + .1, y1 - .1, h - .10), (0, 0, 1))
        lx, ly = x1 - x0, y1 - y0
        for a in np.arange(x0 + .65, x1 - .4, .78):
            for b in np.arange(y0 + .65, y1 - .4, .78):
                put("ClipH" if rng.random() < .5 else "ClipI", a + rng.normal(0, .05), b + rng.normal(0, .05), h - .16, 90 * rng.integers(4) + rng.normal(0, 4), [.95, 1.25, rng.uniform(.58, .74)])
        for _ in range(max(2, int(lx * ly / 7))):
            put(str(rng.choice(["ClipA", "ClipB", "BallC"])), rng.uniform(x0 + .8, x1 - .8), rng.uniform(y0 + .8, y1 - .8), h - .1, None, rng.uniform(.85, 1.15))


def pool(m, x, y, lx, ly, h, mat="BedStone", soil="SoilDry"):
    F = Frame(m, (x, y), (1, 0), (0, 1))
    a, b, w = lx / 2, ly / 2, .17
    for p, q, r, s in ((-a, a, -b, -b + w), (-a, a, b - w, b), (-a, -a + w, -b + w, b - w), (a - w, a, -b + w, b - w)):
        F.box(mat, p, q, r, s, 0, h, "u", .014)
    m.quad(soil, (x - a + .1, y - b + .1, h - .05), (x + a - .1, y - b + .1, h - .05), (x + a - .1, y + b - .1, h - .05), (x - a + .1, y + b - .1, h - .05), (0, 0, 1))
    for _ in range(int(lx * ly * 3)):
        put("GrassC" if rng.random() < .5 else "WeedA", x + rng.uniform(-a + .25, a - .25), y + rng.uniform(-b + .25, b - .25), h - .06, None, rng.uniform(.3, .65))


def props(m):
    for x, y, d in ((421.8, 22.6, 0), (360.6, 21.5, 0), (360.6, 23.6, 0), (364.6, 32.9, 0)):
        bench(m, x, y, 1 - d, float(ground(x, y)) - .01)
    for x, y, s in ((416.8, 31.0, (1.9, 1.3, .32)), (412.5, 34.2, (1.6, 1.1, .30)), (379.8, 34.2, (1.7, 1.2, .36)), (369.5, 29.4, (2.0, 1.2, .34)), (358.8, 9.2, (1.5, 1.2, .35)), (375.8, 46.0, (1.4, 1.0, .3))):      # 大块平顶石
        T, N = sp.taihu((s[0], s[1], s[2] * 1.6), int(x * 7), .06, 0)
        z = float(ground(x, y))
        T = T.copy()
        T[..., 2] = np.minimum(T[..., 2], s[2] + .01 * np.sin(T[..., 0] * 5))
        N = np.where(T[..., 2:] >= s[2] - .012, [0, 0, 1.], N)
        sp.add(m, "StoneGrey1", T, N, at=(x, y, z - .02), yaw=x)
    x, y = 366.2, 38.2 + 6.3                             # 雕花石缸、长石槽
    for (r0, a), (r1, b) in zip(*(lambda k: (k, k[1:]))([(.30, 0), (.36, .10), (.50, .34), (.54, .56), (.50, .66), (.53, .70)])):
        m.cyl("RailStone", x, y, r0, ZP + a, ZP + b, r1=r1, n=28)
    m.cyl("RailStone", x, y, .43, ZP + .70, ZP + .5, n=28, inward=True), m.cyl("Soil", x, y, .44, ZP + .55, ZP + .56, n=28, cap=True)
    put("LotusC", x, y, ZP + .55, None, .34)
    # 东塘北角的白色小拱桥（南北走向，跨在塘的尖角上）
    a, b, yy = 402.6, 414.9, 77.2
    n, zz = 18, lambda s: .06 + .78 * math.sin(math.pi * (s - a) / (b - a)) ** 1.2 if a < s < b else .06  # noqa: E731
    G = Frame(m, (0, yy), (1, 0), (0, 1))
    S = np.linspace(a, b, n + 1)
    for p, q in zip(S, S[1:]):
        za, zb = zz(p), zz(q)
        g = lambda o, k, z: G.pt(k, o, z)  # noqa: E731
        m.quad("RailStone", g(-.9, p, za), g(-.9, q, zb), g(.9, q, zb), g(.9, p, za), (za - zb, 0, q - p))
        u = lambda s: max(zz(s) - .34 - 2.6 * max(0, abs(s - (a + b) / 2) / ((b - a) / 2) - .42) ** 1.0, -1.7)  # noqa: E731
        for o in (-.9, .9):
            m.quad("RailStone", g(o, p, u(p)), g(o, q, u(q)), g(o, q, zb), g(o, p, za), (0, o, 0))
        m.quad("BridgeBlockC", g(-.9, p, u(p)), g(-.9, q, u(q)), g(.9, q, u(q)), g(.9, p, u(p)), (0, 0, -1))
    for o in (-.82, .82):
        Q = np.linspace(a + .4, b - .4, 8)
        for i, s in enumerate(Q):
            z = zz(s) - .02
            G.box("Marble", s - .085, s + .085, o - .085, o + .085, z, z + .86, "u", .012), ball(m, "Marble", G.pt(s, o, z + .92), .095)
            if i < 7:
                e = Q[i + 1]
                za, zb = zz(s), zz(e)
                for h0, h1, t in ((.58, .70, .06), (.03, .28, .045)):
                    skew(Frame(m, G.pt(0, o, 0)[:2], (1, 0), (0, 1)), "Marble", s + .08, e - .08, -t, t, h0, h1, lambda k, s=s, e=e, za=za, zb=zb: za + (zb - za) * (k - s) / (e - s))
                for k in np.linspace(s, e, 6)[1:-1]:
                    p = G.pt(k, o, 0)
                    zk = za + (zb - za) * (k - s) / (e - s)
                    m.cyl("Marble", p[0], p[1], .034, zk + .28, zk + .43, r1=.050, n=10), m.cyl("Marble", p[0], p[1], .050, zk + .43, zk + .58, r1=.034, n=10)


def fence(m):
    """广场南边围着荒草地的矮栏杆。"""
    F = Frame(m, (357.6, 0), (0, 1), (-1, 0))
    P = np.arange(84.5, 131.6, 1.85)
    for i, s in enumerate(P):
        F.box("OldConcrete", s - .06, s + .06, -.06, .06, -.1, .62, "u", .012)
        if i < len(P) - 1 and rng.random() < .94:
            for z in (.24, .48):
                F.box("OldConcrete", s, P[i + 1], -.03, .03, z - .03, z + .03 + rng.normal(0, .004), "", .008)


WILLOW = [(422, -11), (420.3, -24), (418.8, -41), (420.6, -2), (412.2, -3.6), (406.6, -4.6), (404.2, -9.2), (409.0, -10.9), (422.0, 7.0), (422.3, 24), (421.5, 45.6), (415.6, 30.4), (411.2, 33.4), (404.4, 34.0), (407.6, 54.6), (415.6, 54.0), (418.2, 65.0),
          (381.6, 34.6), (379.6, 45.8), (372.6, 34.6), (376.2, 58.6), (359.6, 4.5), (358.6, -13.5), (358.2, -21), (358.4, -31), (359.8, 14.0), (363.6, 29.4), (364.8, -47.2), (376.0, -51.4), (389.6, -51.6), (402.6, -52.6), (412.0, -47.2)]


def trees(m):
    for x, y in WILLOW:
        z = float(ground(x, y)) - .12
        put("WillowA" if rng.random() < .5 else "WillowB", x, y, z, None, rng.uniform(.82, 1.08))
    row = [(x, -56.6 + rng.normal(0, .25)) for x in np.arange(360.5, 423, 3.1)]      # 怀仁中路东侧一排水杉
    row += [(x, 133.6 + rng.normal(0, .2)) for x in np.arange(353, 426, 2.9)] + [(x, 136.4 + rng.normal(0, .3)) for x in np.arange(354.5, 426, 3.3)]    # 东围墙里两排
    row += [(415.4 + rng.normal(0, .3), y) for y in np.arange(90, 131, 3.4)]                                                                     # 北广场北边
    for x, y in row:
        if rng.random() < .94:
            put("MetaA" if rng.random() < .5 else "MetaB", x, y, -.02, None, rng.uniform(.86, 1.14))
    for x, y, s in ((401.4, 87.8, 1.0), (400.9, 96.4, 1.02), (401.2, 104.6, .92), (401.0, 118.2, .98), (401.3, 126.4, .92)):                       # 北广场一溜大松树
        pool(m, x, y, 1.7, 1.7, ZP + .20), put("PineE" if rng.random() < .5 else "PineF", x, y, ZP + .08, None, s)
    for y in (93.8, 97.6, 101.4, 105.0, 117.0, 120.6, 124.4, 128.2):                                                                              # 馆前一排桂花，方树池
        x = 376.3
        pool(m, x, y, 1.25, 1.25, ZP + .12), put("RoundA" if rng.random() < .6 else "Osmanthus", x, y, ZP + .02, None, rng.uniform(.62, .74) if rng.random() < 2 else 1)
    for x, y in ((368, 97), (368, 125)):                                                                                                        # 银杏池：毛面石边，三根钢管撑着
        pool(m, x, y, 2.6, 3.3, ZP + .34, "StoneGrey1"), put("GinkoA", x, y, ZP + .2, None, .82)
        for a in (.4, 2.5, 4.6):
            m.tube("Alu", [(x + 1.15 * math.cos(a), y + 1.15 * math.sin(a), ZP + .28), (x + .12 * math.cos(a), y + .12 * math.sin(a), 2.75)], .026, 8)
    for x, y in ((384.2, 69.6), (386.8, 70.2), (394.8, 71.2), (405.0, 75.0), (398.4, 71.6), (408.0, 78.8), (372.6, 40.0 + 6.2), (423.4, 33.4), (423.6, 45.0), (374.0, 47.4)):    # 球形灌木
        put(str(rng.choice(["ClipA", "ClipB", "ClipC", "BallC"])), x, y, float(ground(x, y)), None, rng.uniform(1.0, 1.35))
    for x, y in ((403.8, 73.2), (399.6, 76.0), (409.6, 82.6), (418.8, 74.0), (360.0, 26.0), (371.6, 37.2 - 2.2), (424.0, -17.5), (424.2, -33.0), (416.4, 49.2)):                    # 两层圆盘的石楠
        put("DiscA" if rng.random() < .5 else "DiscB", x, y, float(ground(x, y)) - .03, None, rng.uniform(.9, 1.15))
    for x, y in ((411.6, 80.4), (420.4, 69.6), (423.6, 80.6), (364.2, 46.5), (357.6, 64.0), (357.4, 74.0), (357.8, 83.0), (424.0, 17.0), (423.2, 1.6), (424.2, 57.4), (359.0, 50.4)):   # 黑松
        put("PineE" if rng.random() < .5 else "PineF", x, y, -.02, None, rng.uniform(1.0, 1.35))
    for x, y in ((358.6, 38.6 - 7.6), (424.1, 28.6), (424.3, 51.6), (370.4, -52.8), (396.0, -54.0), (384.0, -53.6)):                                                              # 紫叶李、红枫
        put("TreeR", x, y, 0, None, rng.uniform(.85, 1.1))
    for x, y in ((390.6, 71.0), (404.4, 72.0)):
        put("CherryB", x, y, float(ground(x, y)) - .03, None, .62)
    for x, y in ((356.6, 56.6), (356.8, 69.0), (353.0, 78.0), (347.8, 47.4), (347.6, 33.2), (354.6, 34.0), (354.2, -8.0), (353.6, 9.0), (353.8, 24.0), (353.4, -26.0), (353.8, -42.0)):                 # 宿舍和塘之间
        put("RoundB" if rng.random() < .6 else "FeatherA", x, y, 0, None, rng.uniform(.85, 1.1))
    for y0, y1 in ((-52.0, 34.8), (44.4, 78.0)):                                                                                                 # 文渊路边一溜矮绿篱
        nt.hedge(m, put, rng, 424.9, y0, 424.9, y1, .02, .62, .52, red=True)


KINDS = {p.stem[3:] for p in (ROOT / "generated" / "meshes").glob("SM_*.glb")}


if __name__ == "__main__":
    out = ROOT / "generated" / "meshes"
    m, v = Mesh(), Mesh()
    w = terrain(m)
    lotuses(), turf(), plaza(m), bridge(m), moon_pavilion(m), crane_words(m), pergola(m, v), he_yuan(m), lights(m), beds(m), props(m), fence(m), trees(m)
    p, wd = PATHS[0]                                     # 半岛上的乱石小路
    S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]

    def at(s, t):
        i = min(max(int(np.searchsorted(S, s)) - 1, 0), len(p) - 2)
        d = (p[i + 1] - p[i]) / np.linalg.norm(p[i + 1] - p[i])
        q = p[i] + d * (s - S[i]) + np.array([-d[1], d[0]]) * t
        return float(q[0]), float(q[1])
    nt.crazy(m, rng, at, 0, S[-1] - .1, -wd, wd, .085, .30, .14)
    for name, k in (("Ponds", m), ("PondWater", w), ("YardVines", v)):
        k.save(out / f"SM_{name}.glb"), print(name, k.count(), sorted(k.d))
    nt.dump(ROOT / "generated" / "instances_Ponds.json", INST, 811, None)
    a, (ox, oy) = math.radians(3), c.to_world([(500, 1524)])[0]
    (ROOT / "generated" / "lamps_Ponds.json").write_text(json.dumps([[float(ox + (x * math.cos(a) - y * math.sin(a)) * 100), float(oy + (x * math.sin(a) + y * math.cos(a)) * 100), z * 100, r * 100, k] for x, y, z, r, k in LAMPS]))
    print({k: len(q) for k, q in INST.items()})
