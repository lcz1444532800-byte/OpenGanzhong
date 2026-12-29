"""高三楼北边的荷塘：毛石岸、伸进水里的半岛和太湖石假山、圆石平台、一串踏石、东南角的六角亭、浮床、满塘荷叶；西南角系着一条小木船。

照抖音的航拍（正俯视）和高三楼北楼上往北拍的那张做，水边线照卫星图。小船是用户要的（2026-12-24），学校里没有。
用法：python tools/gen/northpond.py → SM_PondN.glb、SM_PondNWater.glb、SM_RowBoat.glb、SM_Oar.glb、instances_PondN.json、boat.json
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
import lotus as lo  # noqa: E402
import natural as nt  # noqa: E402
import sculpt as sp  # noqa: E402
from lotus import put, rng, sd, way  # noqa: E402
from meshkit import Frame, Mesh  # noqa: E402

WL, INST = c.WATER_LEVEL_M, lo.INST
EDGE = np.array(c.NORTH_EDGE, float)
X0, X1, Y0, Y1 = 562.4, 642.0, -122.0, 15.2
DISC, DR, ZD = (597.2, -53.7), 3.4, WL + .46             # 圆石平台：中心、半径、面高
QUAY = [(571.45, -108.6), (571.45, -44.6), (572.4, -38.6), (573.6, -33.6)]      # 南岸石板路中线
WALK = [(619.2, -118.0), (618.6, -80.0), (618.9, -40.0), (618.4, 0.0), (618.6, 15.0)]     # 北岸树底下的水泥小路
CHAIN = [(593.3, -53.2), (590.6, -52.8), (588.2, -51.8), (586.5, -49.6), (585.6, -46.8), (585.2, -44.0), (583.8, -41.2), (582.2, -38.6), (580.4, -35.8), (579.0, -33.4)]
PAV, ZP = (577.3, -30.0), .42                            # 亭子
LANE = [(577.6, -104.0), (577.2, -92.0), (578.6, -80.0), (577.4, -68.0), (582.0, -59.5), (590.0, -61.5), (598.0, -70.0), (601.5, -84.0), (596.0, -97.0), (586.0, -103.0), (577.6, -104.0)]     # 荷叶里划得过去的水道
DOCK = (573.4, -104.6)
TRACKS = [[(607.0, -53.7), (609.4, -51.0), (613.8, -51.8), (617.9, -56.0)], [(609.4, -51.0), (612.6, -46.4), (617.6, -43.0)]]      # 半岛上踩出来的土路


def hard(x, y):
    return np.minimum.reduce([way(QUAY, x, y) - .85, way(WALK, x, y) - .95, np.maximum(np.abs(np.asarray(x) - 571.3) - 2.35, np.abs(np.asarray(y) + 62.3) - 3.8), np.hypot(np.asarray(x) - PAV[0], np.asarray(y) - PAV[1]) - 2.3])


def bank(x, y, d):
    L = lo.hump(x, y) + .30 * nt.fade(np.asarray(x), 607, 611) * np.exp(-((np.asarray(y) + 54) / 8.5) ** 2)       # 半岛堆高一点
    W = .75 + .3 * nt.noise(x, y, 4, 94) + .6 * nt.fade(-np.asarray(y), 108, 114)
    t = np.clip(-d / W, 0, 1)
    return np.where(d > 0, WL - 1.35 * (1 - np.exp(-np.maximum(d, 0) / .8)), WL + (L - WL) * t * (1.2 - .2 * t) + .05 * nt.noise(x, y, 1.2, 95) * np.sin(math.pi * t))


def ground(x, y, d=None):
    d = sd(EDGE, x, y) if d is None else d
    z = bank(x, y, d)
    k = nt.fade(hard(x, y), 0, 1.3) * nt.fade(Y1 - np.asarray(y), .1, 1.2)
    return np.where(d < -.6, z * k + (1 - k) * np.minimum(z, .02), z)


def terrain(m, s=.35):
    gx, gy = np.meshgrid(np.arange(X0, X1 + .01, s), np.arange(Y0, Y1 + .01, s), indexing="ij")
    d, h = sd(EDGE, gx, gy), hard(gx, gy)
    z = ground(gx, gy, d)
    z = np.where((h < 0) & (d < 0), np.minimum(z, .02) - .12 * nt.fade(-h, .02, .35), z)
    rim = np.minimum.reduce([X1 - gx, gy - Y0])
    z = np.where(rim < .3, np.minimum(z, -.014), z)
    N = np.dstack([-np.gradient(z, axis=0) / s, -np.gradient(z, axis=1) / s, np.ones_like(z)])
    N /= np.linalg.norm(N, axis=2)[..., None]
    P, U = np.dstack([gx, gy, z]), np.dstack([gy, -gx])
    q = lambda a: np.stack([a[:-1, :-1], a[1:, :-1], a[1:, 1:], a[:-1, 1:]], 2)  # noqa: E731
    a, b = gx[:-1, :-1], gy[:-1, :-1]
    dc = q(d).mean(2)
    n1 = nt.noise(a, b, 4.0, 97) + .55 * nt.noise(a, b, 1.5, 98)
    grove = (a > 620.4) & (b > -64)                      # 苗圃底下是光秃秃的褐土
    soil = (dc > -.4 + .2 * n1) | (dc < -1) & (np.where(grove, n1 > -.35, n1 > .85))
    worn = np.minimum.reduce([way(t, a, b) for t in TRACKS]) - .42 - .16 * n1 - .10 * nt.noise(a, b, .7, 99)      # 土路边上草长得参差
    soil = soil | (dc < 0) & (worn < 0)
    kind = np.where(dc > 0, 2, np.where(soil, 1, 0))
    T = lambda a, k: q(a)[k][:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3, a.shape[-1])  # noqa: E731
    for i, mat in enumerate(("Ground", "SoilDry", "Silt")):
        m.tris(mat, T(P, kind == i), T(N, kind == i), T(U, kind == i))
    w = Mesh()
    k = q(d).max(2) > -.3
    F = np.dstack([gx, gy, np.full_like(gx, WL)])
    w.tris("PondWater", T(F, k), np.broadcast_to([0, 0, 1.], T(F, k).shape).copy(), T(U, k))
    return w


FLAT = []


def boulder(m, x, y, z, s, mat=None, flat=False, yaw=None):
    """一块毛石。先做十来种形状，再转着、放大缩小着用。"""
    if not FLAT:
        for i in range(18):
            FLAT.append(sp.rubble(300 + i * 7))
    T, N = FLAT[int(rng.integers(18))]
    S = np.array(s if isinstance(s, (tuple, list)) else (s, s * rng.uniform(.8, 1.3), s * rng.uniform(.75, 1.35)), float)
    T, N = T * S, N / S
    if flat:
        h = .40 * S[2]
        top = T[..., 2] > h
        T = np.where(np.arange(3) == 2, np.where(top[..., None], h + .012 * np.sin(T[..., :1] * 7) + .1 * (T - h), T), T)
        N = np.where(top[..., None], N * [.15, .15, 1] + [0, 0, .8], N)
    N = N / (np.linalg.norm(N, axis=-1, keepdims=True) + 1e-9)
    sp.add(m, mat or str(rng.choice(["StoneGrey1", "StoneGrey2", "RockWarm", "RockWarm", "HeStone"], p=[.24, .18, .25, .23, .10])), T, N, at=(x, y, z), yaw=rng.uniform(0, 6.28) if yaw is None else yaw)


def shore(m):
    """岸边一块挨一块的毛石，大小、颜色、高低都乱；石缝里长草。"""
    P = np.vstack([EDGE, EDGE[:1]])
    for a, b in zip(P, P[1:]):
        L = math.dist(a, b)
        o = np.array([(b - a)[1], -(b - a)[0]]) / (L + 1e-9)
        o = o if sd(EDGE, *((a + b) / 2 + o * .3)) < 0 else -o
        s = 0
        while s < L:
            q = a + (b - a) * s / L
            step = rng.uniform(.42, .95)
            s += step
            x, y = q
            if x < 574.2 and y > -109 and y < -38 or math.dist(q, PAV) < 1.6:       # 南岸是石板路，直上直下
                continue
            if y > -12 and x > 602:                      # 东岸一截直的条石岸
                continue
            west = y < -108
            if rng.random() < (.45 if west else .93):
                e = q + o * rng.uniform(-.15, .35)
                boulder(m, *e, WL - .22 + rng.uniform(-.05, .28), step * rng.uniform(1.15, 1.6))
            if rng.random() < .42 and not west:          # 上面、里侧再压一块小的
                e = q + o * rng.uniform(.35, .9)
                boulder(m, *e, float(ground(*e)) - .12, rng.uniform(.3, .65))
            if rng.random() < .55:
                e = q + o * rng.uniform(.1, .9)
                put(str(rng.choice(["GrassC", "GrassB", "WeedA"], p=[.45, .3, .25])), *e, float(ground(*e)) - .03, None, [rng.uniform(.8, 1.3)] * 2 + [rng.uniform(.8, 1.9)])
    G = Frame(m, (0, 0), (1, 0), (0, 1))
    for i in range(7):                                   # 东岸直石岸
        s = 602.6 + i * 1.3
        for j in range(2):
            G.box(("StoneGrey1", "StoneGrey2", "BridgeBlockA")[int(rng.integers(3))], s + .01 + .3 * j, s + 1.29 + .3 * j, -9.55 + .1 * j + rng.normal(0, .02), -8.9 + .1 * j, WL - .5 + .62 * j, WL + .10 + .62 * j + rng.normal(0, .015), "", .035)


def quay(m):
    """南岸贴着水的石板路和中间那块方平台：石板缺角、高低不平，缝里长草，边上一道水渍。"""
    p = np.array(QUAY, float)
    for a, b in zip(p, p[1:]):
        L = math.dist(a, b)
        G = Frame(m, a, b - a, (-(b - a)[1], (b - a)[0]))
        n = max(1, round(L / .62))
        for i in range(n):
            s0, s1 = L * i / n, L * (i + 1) / n
            mid = G.pt((s0 + s1) / 2, 0, 0)
            if -66.1 < mid[1] < -58.5:
                continue
            v = rng.uniform(-.35, .35)
            for u0, u1 in ((-.80, v), (v, .80)):
                if rng.random() < .015:
                    continue
                G.box(str(rng.choice(["HistPaveA", "HistPaveB", "HistPaveD", "BridgePaveB", "StoneGrey2"], p=[.26, .28, .2, .16, .1])), s0 + .006, s1 - .006, u0 + .006 + rng.normal(0, .008), u1 - .006 + rng.normal(0, .008), -.06, .075 + rng.normal(0, .006) - (.02 if rng.random() < .05 else 0), "u", .012)
            if rng.random() < .35:
                q = G.pt(s0, rng.uniform(-.8, .8), 0)
                put("WeedA" if rng.random() < .5 else "GrassC", q[0], q[1], .05, None, rng.uniform(.18, .5))
        for sg in (-1, 1):
            G.box("OldConcreteD", 0, L, sg * .78 - .04, sg * .78 + .04, -1.5, .02, "b", 0)
        m.quad("Mortar", G.pt(0, -.8, .015), G.pt(L, -.8, .015), G.pt(L, .8, .015), G.pt(0, .8, .015), (0, 0, 1))
        for s in np.arange(.3, L, .9):                   # 靠水那面的毛石墙
            side_ = -1 if G.o[0] < 0 else 1
            q = G.pt(s, side_ * .80, 0)
            boulder(m, q[0], q[1], -1.12 + rng.uniform(-.1, .1), (rng.uniform(.9, 1.2), .34, rng.uniform(.75, 1.1)), None, False, math.atan2(G.a[1], G.a[0]))
    lo.pave(m, np.array([(568.95, -66.1), (573.65, -66.1), (573.65, -58.5), (568.95, -58.5)]), .10, ["HistPaveA", "HistPaveB", "HistPaveD"], [.4, .35, .25], .6, .6, wob=.004)
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    for a, b, p_, q in ((568.9, 573.75, -66.2, -66.0), (568.9, 573.75, -58.6, -58.4), (568.9, 569.1, -66.0, -58.6), (573.55, 573.75, -66.0, -58.6)):
        F.box("BedStone", a, b, p_, q, -1.6, .125, "b", .016)
    ok = lambda x, y: hard(x, y) < -.1 and x < 574  # noqa: E731
    for _ in range(26):
        s = rng.uniform(-107, -40)
        ag.stain(m, rng, "Silt" if rng.random() < .6 else "OldConcreteD", 571.4 + rng.uniform(-.4, .4), s, rng.uniform(.15, .45), .096, rng.uniform(.4, .9), rng.uniform(0, 3))
        ag.crack(m, rng, 571.4 + rng.uniform(-.5, .5), s + .7, rng.uniform(0, 6.3), rng.uniform(.4, 1.2), .099, ok, .4, .003)


def dock(m):
    """西南角下到水边的几级旧石阶，一根拴船的木桩。"""
    G = Frame(m, (572.2, DOCK[1]), (1, 0), (0, 1))
    for i in range(5):
        for j in range(2):
            G.box(("StoneGrey2", "BridgePaveB", "StoneGrey1")[int(rng.integers(3))], i * .34, i * .34 + .40, -.85 + .86 * j + rng.normal(0, .01), -.01 + .86 * j, WL - .6, .06 - (i + 1) * .195 + rng.normal(0, .008), "u", .022)
    for x, y, h in ((574.9, DOCK[1] + 1.55, .35), (574.8, DOCK[1] - 1.75, .22)):
        t = np.linspace(0, 1, 6)
        m.tube("BoardWoodB", np.column_stack([x + .05 * t, y + .03 * np.sin(t * 4), WL - .9 + (h - WL + .9) * t]), [.085, .083, .080, .078, .080, .074], 12)
        m.cyl("BoardWood", x + .05, y + .03 * math.sin(4), .001, h, h + .004, r1=.074, n=12)
    a = np.linspace(0, 6 * math.pi, 40)                  # 绳子绕三圈
    m.tube("Rope", np.column_stack([574.94 + .092 * np.cos(a), DOCK[1] + 1.55 + .092 * np.sin(a), .10 + .0065 * a]), .014, 6)


def platform(m):
    (x, y), r = DISC, DR
    m.cyl("BridgeBlockC", x, y, r - .35, WL - 1.4, ZD - .16, n=48), m.cyl("BedStone", x, y, r, ZD - .17, ZD, n=64)
    m.poly("BridgeBlockC", [(x + r * math.cos(t), y + r * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 65)[:-1]], ZD - .17, False)
    circ = np.array([(x + (r - .02) * math.cos(t), y + (r - .02) * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 29)[:-1]])
    lo.pave(m, circ, ZD + .004, ["HistPaveA", "HistPaveC", "HistPaveB", "HistPaveD"], [.38, .3, .2, .12], .62, .93, lambda a, b: max(abs(a - x), abs(b - y)) < .62, wob=.004)
    F = Frame(m, (x, y), (1, 0), (0, 1))                 # 中间一块方的花石
    F.box("StoneGrey2", -.95, .95, -.95, .95, ZD - .02, ZD + .010, "b", .006), F.box("HistPaveC", -.78, .78, -.78, .78, ZD, ZD + .016, "b", .006)
    for t in np.linspace(0, 2 * math.pi, 25)[:-1]:       # 花纹：一圈莲瓣
        m.tube("StoneGrey2", [(x + q * math.cos(t + w), y + q * math.sin(t + w), ZD + .016) for q, w in ((.30, 0), (.50, .10), (.66, 0), (.50, -.10), (.30, 0))], .008, 4)
    G = Frame(m, (0, y), (1, 0), (0, 1))                 # 通半岛的石板桥
    n = 8
    a, b = x + r - .12, 606.9
    for i in range(n):
        s0, s1 = a + (b - a) * i / n, a + (b - a) * (i + 1) / n
        z = ZD + .02 + .10 * i / n
        for u0, u1 in ((-.80, rng.uniform(-.1, .1)), (None, .80)):
            u0 = last + .012 if u0 is None else u0
            G.box(str(rng.choice(["HistPaveA", "HistPaveB", "BridgePaveA", "BridgePaveB"])), s0 + .008, s1 - .008, u0, u1, z - .15, z + rng.normal(0, .005), "", .014)
            last = u1
        if i in (2, 5):
            G.box("BridgeBlockC", s0 - .18, s0 + .18, -.7, .7, WL - 1.4, z - .15, "ut", .02)
    for _ in range(7):
        ag.stain(m, rng, "Silt" if rng.random() < .5 else "OldConcreteD", x + rng.uniform(-2, 2), y + rng.uniform(-2, 2), rng.uniform(.2, .6), ZD + .018, rng.uniform(.4, .9), rng.uniform(0, 3))


def chain(m):
    """踏石：一块块半米到一米多的扁石头，挨着排成一条弯线，两边还散着小的。"""
    p = np.array(CHAIN, float)
    S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    s = 0
    while s < S[-1]:
        x, y = np.interp(s, S, p[:, 0]), np.interp(s, S, p[:, 1])
        w = rng.uniform(.85, 1.35)
        boulder(m, x + rng.normal(0, .12), y + rng.normal(0, .12), WL - .12, (w, w * rng.uniform(.8, 1.0), rng.uniform(1.05, 1.35)), None, True)
        if rng.random() < .5:
            a = rng.uniform(0, 6.28)
            boulder(m, x + .75 * math.cos(a), y + .75 * math.sin(a), WL - .2, rng.uniform(.35, .7))
        s += w * .80


def rockery(m):
    """半岛上的太湖石假山，毛石砌的小溪沟，土路。"""
    for i, (x, y, s) in enumerate(((613.0, -60.0, (2.6, 1.9, 2.4)), (612.0, -58.9, (1.9, 1.5, 1.7)), (614.0, -59.1, (1.8, 1.5, 1.9)), (612.5, -61.1, (1.7, 1.3, 1.3)), (611.5, -60.2, (1.5, 1.2, 1.1)), (613.2, -57.9, (1.5, 1.3, 1.0)), (614.4, -60.6, (1.3, 1.1, .9)), (611.4, -57.9, (1.2, 1.0, .7)))):
        sp.add(m, "TaihuWhite", *sp.taihu(s, 71 + i, .05 if i else .058, 7 if i < 3 else 3), at=(x, y, float(ground(x, y)) - .08), yaw=i * 1.1)
    for t in np.linspace(0, 1, 34):                      # 溪沟两边的石头
        x, y = 611.6 + .9 * math.sin(t * 5) - 1.2 * t, -57.0 + 9.0 * t
        for sg in (-1, 1):
            e = (x + sg * rng.uniform(.38, .62), y + rng.normal(0, .15))
            boulder(m, *e, float(ground(*e)) - .10, rng.uniform(.5, .95), "TaihuWhite" if rng.random() < .55 else None)
        for _ in range(3):
            e = (x + rng.uniform(-.35, .35), y + rng.uniform(-.2, .2))
            boulder(m, *e, float(ground(*e)) - .05, rng.uniform(.10, .24))


def ring_raft(m, x, y, lx, ly, yaw, cut=None, reeds=1.0):
    """生态浮床：一个个蓝绿色塑料圈连成片，里面长着高草；有的圈掉了、歪了。"""
    a, r = math.radians(yaw), .125
    ca, sa = math.cos(a), math.sin(a)
    t = np.linspace(0, 2 * math.pi, 9)
    for u in np.arange(-lx / 2, lx / 2, .27):
        for v in np.arange(-ly / 2, ly / 2, .27):
            if cut and not cut(u / lx * 2, v / ly * 2):
                continue
            px, py = x + u * ca - v * sa, y + u * sa + v * ca
            if rng.random() < .93:
                z = WL + .03 + rng.normal(0, .008)
                m.tube("RaftCyan" if rng.random() < .8 else "RaftGreen", np.column_stack([px + r * np.cos(t), py + r * np.sin(t), z + rng.normal(0, .06) * r * np.cos(t)]), .022, 5)
            if rng.random() < .20 * reeds * (1 + nt.noise(px, py, 1.6, 77)):
                put("GrassC" if rng.random() < .8 else "GrassB", px, py, WL, None, [rng.uniform(.8, 1.2)] * 2 + [rng.uniform(2.2, 3.6)])


def rafts(m):
    ring_raft(m, 578.4, -48.6, 5.2, 7.6, 12, lambda u, v: abs(u) + .55 * abs(v) < 1.15, .45)
    ring_raft(m, 579.4, -39.6, 2.6, 6.2, -14, None, 2.2)
    ring_raft(m, 592.8, -46.0, 3.4, 5.6, 8, lambda u, v: abs(u) + .4 * abs(v) < 1.12, 2.6)
    ring_raft(m, 608.6, -39.6, 2.6, 3.8, -20, lambda u, v: u + v < .9, .8)


def lotuses():
    s = 1.02
    for x in np.arange(572, 614, s):
        for y in np.arange(-115, -48, s):
            a, b = x + rng.uniform(-.45, .45), y + rng.uniform(-.45, .45)
            d = float(sd(EDGE, a, b))
            e = -54.5 - .28 * max(0, a - 590) + 7.0 * max(0, (586 - a)) / 12 + 1.6 * float(nt.noise(a, b, 4, 150))       # 东边界：从平台斜着到南岸
            if d < .4 or b > e or math.dist((a, b), DISC) < DR + .9 or b > -56 and 575 < a < 583:
                continue
            w = float(way(LANE, a, b)) - 1.75 - .45 * float(nt.noise(a, b, 2.6, 151))
            if w < 0 or math.dist((a, b), (578.2, -104.2)) < 4.2 or float(nt.noise(a, b, 5, 152)) < -.93:
                continue
            low = w < .9 and rng.random() < .6
            put("LotusC" if low else str(rng.choice(["LotusA", "LotusB", "LotusC"], p=[.34, .44, .22])), a, b, WL, None, [rng.uniform(.95, 1.35)] * 2 + [rng.uniform(.18, .4) if low else rng.uniform(.85, 1.35)])


def turf():
    n = int((X1 - X0) * (Y1 - Y0) * .95)
    x, y = rng.uniform(X0, X1, n), rng.uniform(Y0, Y1, n)
    d, h = sd(EDGE, x, y), np.minimum(hard(x, y), np.minimum.reduce([way(t, x, y) for t in TRACKS]) - .5)
    lush = .5 + .42 * nt.noise(x, y, 5.5, 31) + .25 * nt.noise(x, y, 1.7, 32)
    bare = (x > 620.4) & (y > -64)
    k = (d < -.2) & (h > .05) & (rng.random(n) < np.where(bare, .16, .40 + .5 * lush))
    z = ground(x, y, d)
    for i in np.nonzero(k)[0]:
        put("GrassC" if lush[i] < .3 or rng.random() < .2 else "GrassA" if rng.random() < .5 else "GrassB", x[i], y[i], z[i] - .01, None, [rng.uniform(.9, 1.4), rng.uniform(.9, 1.4), float(np.clip((.6 + .75 * lush[i] + rng.normal(0, .15)) * (1.5 if d[i] > -1.4 and rng.random() < .4 else 1), .4, 2.2))])
        if rng.random() < .13:
            put("WeedA" if rng.random() < .6 else "WeedB", x[i] + .25, y[i], z[i] - .01, None, rng.uniform(.6, 1.5))
    for _ in range(520):
        a, b = rng.uniform(X0 + 1, X1 - 1), rng.uniform(Y0 + 1, Y1 - 1)
        if sd(EDGE, a, b) < -.6:
            hz = .085 if hard(a, b) < 0 else float(ground(a, b)) + .015
            put(str(rng.choice(["LitterA", "LitterB", "FallA", "FallB"], p=[.35, .35, .15, .15])), a, b, hz, None, rng.uniform(.5, 1.1))


def walk(m):
    """北岸树底下的水泥小路：一格格切缝，断了的、沉下去的、补过的。"""
    p = np.array(WALK, float)
    for a, b in zip(p, p[1:]):
        L = math.dist(a, b)
        G = Frame(m, a, b - a, (-(b - a)[1], (b - a)[0]))
        n = round(L / 2.0)
        for i in range(n):
            s0, s1 = L * i / n, L * (i + 1) / n
            G.box(("OldConcreteD" if rng.random() < .10 else "OldConcrete"), s0 + .01, s1 - .01, -.90 + rng.normal(0, .02), .90 + rng.normal(0, .02), -.15, .055 + rng.normal(0, .010), "u", .012)
            if rng.random() < .5:
                q = G.pt((s0 + s1) / 2, rng.uniform(-.5, .5), 0)
                ag.crack(m, rng, q[0], q[1], rng.uniform(0, 6.3), rng.uniform(.6, 1.7), .082, lambda x, y: way(WALK, x, y) < .85, .5, .005)
            for _ in range(2):
                q = G.pt(s0, rng.uniform(-.9, .9), 0)
                put("WeedA" if rng.random() < .5 else "GrassC", q[0], q[1], .03, None, rng.uniform(.25, .7))
    for y in (-92, -70, -28, -8):                        # 岸边的旧石条凳
        x = 615.9 + rng.uniform(-.3, .3)
        G = Frame(m, (x, y), (0, 1), (1, 0))
        z = float(ground(x, y))
        G.box("StoneWhite", -.75, .75, -.20, .20, z + .36, z + .46, "", .018), G.box("StoneGrey1", -.55, -.35, -.16, .16, z - .1, z + .36, "ut", .01), G.box("StoneGrey1", .35, .55, -.16, .16, z - .1, z + .36, "ut", .01)


def trees():
    for y in np.arange(-116, -63, 5.6):
        x = 615.2 + rng.normal(0, .5)
        put("WillowA" if rng.random() < .5 else "WillowB", x, y + rng.normal(0, .6), float(ground(x, y)) - .1, None, rng.uniform(1.0, 1.25))
    for x in np.arange(576, 612, 6.2):
        put("WillowA" if rng.random() < .5 else "WillowB", x + rng.normal(0, .5), -118.4 + rng.normal(0, .4), -.1, None, rng.uniform(.9, 1.15))
    for y in np.arange(-41, 12, 4.7):
        x = 616.4 + rng.normal(0, .5)
        put(str(rng.choice(["FeatherA", "RoundB", "PineE", "PineF", "TreeR"], p=[.30, .26, .20, .14, .10])), x, y + rng.normal(0, .5), float(ground(x, y)) - .08, None, rng.uniform(.8, 1.1))
    for y in np.arange(-114, 12, 2.9):                   # 树底下一溜球形灌木
        x = 617.3 + rng.normal(0, .25)
        if rng.random() < .8 and not -60 < y < -44:
            put(str(rng.choice(["ClipA", "ClipB", "ClipC", "BallC", "BallG"])), x - .6, y, float(ground(x - .6, y)) - .02, None, rng.uniform(.8, 1.3))
    for x in np.arange(622.4, 640, 3.5):                 # 苗圃：成行的球形桂花，缺几棵、大小不齐
        for y in np.arange(-61, 11, 3.5):
            if rng.random() < .88:
                put(str(rng.choice(["RoundA", "RoundB", "Osmanthus"], p=[.5, .25, .25])), x + rng.normal(0, .25), y + rng.normal(0, .25), -.05, None, rng.uniform(.58, .92))
    for x in np.arange(623, 640, 5.8):
        for y in np.arange(-117, -66, 6.2):
            if rng.random() < .8:
                put(str(rng.choice(["RoundB", "FeatherA", "TreeP", "MetaB"], p=[.35, .35, .15, .15])), x + rng.normal(0, 1), y + rng.normal(0, 1), -.05, None, rng.uniform(.8, 1.15))
    for x, y in ((608.6, -47.4), (610.0, -52.8), (607.8, -51.6), (609.0, -56.4), (615.2, -47.6), (616.0, -53.0), (614.8, -63.2)):
        put(str(rng.choice(["ClipA", "ClipC", "DiscA", "BallC"])), x, y, float(ground(x, y)) - .03, None, rng.uniform(.8, 1.15))
    for x, y, k in ((615.4, -56.6, "RoundB"), (611.2, -63.8, "FeatherB"), (613.4, -49.2, "PineE"), (606.0, 1.8, "PineF"), (598.2, 2.6, "RoundB"), (590.0, 1.4, "FeatherA"), (583.0, 3.4, "RoundA"), (575.0, -3.4, "PineE"), (571.0, 2.4, "RoundB"), (579.2, 9.4, "RoundA"), (587.0, 10.2, "RoundB"), (595.0, 9.6, "RoundA"), (603.0, 10.0, "RoundB"), (611.0, 9.0, "FeatherA"), (569.6, 9.8, "RoundA")):
        put(k, x, y, float(ground(x, y)) - .06, None, rng.uniform(.85, 1.1))
    for a, b in ((-112, -88), (-84, -68), (-56, -46), (-26, -14)):       # 楼后墙根一溜乱长的灌木
        for y in np.arange(a, b, .85):
            if rng.random() < .82:
                put(str(rng.choice(["HedgeC", "HedgeF", "BallG", "HedgeD"])), 566.4 + rng.normal(0, .45), y, -.02, None, [rng.uniform(.9, 1.4), rng.uniform(.9, 1.4), rng.uniform(.8, 1.7)])


def pavilion(m):
    x, y = PAV
    lo.hexagon(m, x, y, ZP, R=1.75, ov=1.35, hc=2.75, rise=2.35, off=math.radians(30), gaps=(3,), base="StoneGrey2", ground_=-1.4, ridge="HistTrimL")
    for i in range(26):                                  # 亭子坐在毛石堆上
        a = rng.uniform(0, 6.28)
        r = rng.uniform(2.25, 3.4)
        e = (x + r * math.cos(a), y + r * math.sin(a))
        if math.cos(a) < -.72:                           # 南边留台阶
            continue
        boulder(m, *e, max(float(ground(*e)), WL) - .15, rng.uniform(.6, 1.35))
    G = Frame(m, (x, y), (0, 1), (-1, 0))
    for i in range(3):
        G.box(("StoneGrey1", "HistPaveB", "StoneGrey2")[i], -.85 + rng.normal(0, .03), .85 + rng.normal(0, .03), 1.7, 2.35 + .33 * (2 - i), -.2 if i == 0 else ZP * i / 3 - .03, ZP * (i + 1) / 3 - .01, "u", .022)


# ---------------------------------------------------------------- 小木船
def boat():
    """三米六的小木船：一条条船板拼的壳，刷过清漆又晒白、磕破、长青苔；三块坐板，船底积点水。x 朝船头，原点在水线中心。"""
    m = Mesh()
    r2 = np.random.default_rng(7)
    L = 1.82
    half = lambda t: .60 * np.maximum(1 - np.abs(t) ** 2.7, 0) ** .72 + .055 * (np.abs(t) < 1)  # noqa: E731
    keel = lambda t: -.20 + .30 * np.abs(t) ** 3.2       # 船底高  # noqa: E731
    gun = lambda t: .30 + .20 * np.abs(t) ** 2.2 + .05 * np.maximum(t, 0) ** 2      # 船帮高  # noqa: E731

    def skin(t, v, off=0.0):
        """v：0 在船底中线，1 在船帮。"""
        w, k, g = half(t) - off, keel(t) + off, gun(t)
        a = v * math.pi / 2
        y = w * (math.sin(a) ** .62)
        z = k + (g - k) * (1 - math.cos(a) ** 1.0) ** .92
        return y, z
    T = np.linspace(-1, 1, 33)
    n = 6
    for sg in (-1, 1):
        for j in range(n):                               # 每边六条板，一条压一条
            v0, v1 = j / n, (j + 1) / n
            mat = ("BoatWoodA", "BoatWoodB", "BoatWoodC")[int(r2.integers(3))]
            for off, nv in ((0.0, 1), (.028, -1)):
                g = np.zeros((4, len(T), 3))
                for b, v in enumerate(np.linspace(v0, v1, 4)):
                    lap = (.014 * (1 - b / 3) if off == 0 else 0)
                    for a, t in enumerate(T):
                        y, z = skin(t, v, off)
                        g[b, a] = (L * t, sg * (y + lap), z - (.006 if b == 0 and off == 0 else 0))
                g[..., 1:] += .004 * np.sin(g[..., :1] * 9 + j)
                nr = np.cross(np.gradient(g, axis=1), np.gradient(g, axis=0))
                nr /= np.linalg.norm(nr, axis=2)[..., None] + 1e-9
                c0 = g - np.array([0, 0, .5])
                nr *= np.where((nr * (c0 * [.2, 1, 1])).sum(2) < 0, -1, 1)[..., None] * nv
                uv = np.dstack([g[..., 0] + j * .7, np.broadcast_to(np.linspace(0, .16, 4)[:, None], g.shape[:2])])
                m.grid(mat if off == 0 else ("BoatWoodB", "BoatWoodC")[j % 2], g, nr, uv[..., ::-1])
        rail = np.array([(L * t, sg * (half(t) - .012), gun(t) + .012) for t in T])       # 船帮压条
        m.tube("BoatWoodC", rail, .026, 7)
    for t, w in ((-.99, .055), (.99, .055)):             # 船头船尾的立柱
        m.tube("BoatWoodB", [(L * t * .97, 0, keel(t) - .06), (L * t, 0, (keel(t) + gun(t)) / 2), (L * t * 1.03, 0, gun(t) + .10)], [w * .7, w * .8, w * .7], 8)
    for t in np.linspace(-.8, .8, 9):                    # 肋骨
        m.tube("BoatWoodC", [(L * t, s * skin(t, abs(v), .034)[0], skin(t, abs(v), .034)[1]) for v, s in [(q, -1) for q in np.linspace(1, 0, 6)] + [(q, 1) for q in np.linspace(0, 1, 6)[1:]]], .016, 5)
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    for t, w, k in ((-.62, .30, 2), (.02, .26, 2), (.62, .30, 2)):       # 坐板
        h = float(half(t)) - .04
        for j in range(k):
            a = L * t - w / 2 + j * w / k
            F.box(("BoatWoodA", "BoatWoodC")[j % 2], a + .004, a + w / k - .004, -h, h, .172 + r2.normal(0, .003), .200 + r2.normal(0, .003), "", .006)
    for y in (-.21, -.07, .07, .21):                     # 船底的踏板
        F.box("BoatWoodB", -.92 + abs(y) * .5, .92 - abs(y) * .5, y - .062, y + .062, -.135, -.115, "b", .005)
    for sg in (-1, 1):                                   # 桨架
        x = -.18
        y = sg * float(half(x / L))
        m.tube("Rust", [(x, y, .28), (x, y + sg * .02, .39)], .012, 6)
        a = np.linspace(-.5, math.pi + .5, 9)
        m.tube("Rust", [(x + .045 * math.cos(q), y + sg * .02, .43 - .045 * math.sin(q)) for q in a], .010, 5)
    q = np.array([(L * t, s * .20 * math.sqrt(max(1 - (t / .58) ** 2, 0))) for s in (-1, 1) for t in np.linspace(-.57, .57, 11)[::s]])        # 积水
    m.poly("PondWater", [tuple(v) for v in q[::-1]], -.128)
    for _ in range(26):                                  # 水线上一片片青苔，边上毛毛糙糙
        t0, sg, v0 = r2.uniform(-.86, .86), r2.choice([-1, 1]), r2.uniform(.44, .60)
        k = 14
        a = np.linspace(0, 2 * math.pi, k, endpoint=False)
        ru, rv = r2.uniform(.05, .17), r2.uniform(.018, .045)
        w = 1 + .25 * np.sin(a * 3 + r2.uniform(0, 6)) + r2.normal(0, .16, k)

        def P(u, v):
            y, z = skin(float(np.clip(t0 + u / L, -.99, .99)), float(np.clip(v0 + v, 0, 1)))
            return (L * t0 + u, sg * (y + .017), z)
        o = [P(ru * w[i] * math.cos(a[i]), rv * w[i] * math.sin(a[i])) for i in range(k)]
        c0 = P(0, 0)
        t = np.array([[c0, o[i], o[(i + 1) % k]] for i in range(k)])
        m.tris("Moss", t, np.broadcast_to(np.array([0, sg * .96, -.28]), t.shape).copy(), t[..., [0, 2]])
    a = np.linspace(0, 5 * math.pi, 50)                  # 船头一盘旧绳
    m.tube("Rope", np.column_stack([1.38 + (.10 + .006 * a) * np.cos(a), (.10 + .006 * a) * np.sin(a), .165 + .004 * a]), .012, 6)
    return m


def oar():
    """木桨：原点在桨架那里，y 朝外。"""
    m = Mesh()
    m.tube("BoatWoodA", [(0, -.72, 0), (0, -.60, 0), (0, -.55, 0), (0, .5, 0), (0, 1.32, 0)], [.015, .015, .021, .021, .017], 9)
    v = np.linspace(0, 1, 8)
    w = .075 * np.sin(np.clip(v * 2.6 + .35, 0, math.pi)) ** .7 + .012
    for sg in (-1, 1):
        g = np.array([[(s * w[i], 1.29 + .61 * v[i], sg * .009 * (1 - s * s) + sg * .003) for i in range(8)] for s in np.linspace(-1, 1, 5)])
        m.grid("BoatWoodC", g, np.broadcast_to([0, 0, sg], g.shape).astype(float).copy(), g[..., [1, 0]])
    m.tube("Rust", [(0, -.02, 0), (0, .05, 0)], .025, 9)
    return m


if __name__ == "__main__":
    out = ROOT / "generated" / "meshes"
    m = Mesh()
    w = terrain(m)
    shore(m), quay(m), dock(m), platform(m), chain(m), rockery(m), rafts(m), walk(m), pavilion(m), lotuses(), turf(), trees()
    for name, k in (("PondN", m), ("PondNWater", w), ("RowBoat", boat()), ("Oar", oar())):
        k.save(out / f"SM_{name}.glb"), print(name, k.count(), sorted(k.d))
    nt.dump(ROOT / "generated" / "instances_PondN.json", INST, 813, None)
    a, (ox, oy) = math.radians(3), c.to_world([(500, 1524)])[0]
    W = lambda x, y: (float(ox + (x * math.cos(a) - y * math.sin(a)) * 100), float(oy + (x * math.sin(a) + y * math.cos(a)) * 100))  # noqa: E731
    # 船能去的范围（世界坐标，厘米）和停船的地方，给 tools/boat.py 用
    (ROOT / "generated" / "boat.json").write_text(json.dumps({"at": [*W(576.6, DOCK[1]), WL * 100], "yaw": 3 + 84.0, "edge": [W(*p) for p in EDGE], "water": WL * 100, "disc": [*W(*DISC), DR * 100], "chain": [W(*p) for p in CHAIN], "dock": [*W(572.0, DOCK[1]), 20.0]}))
    print({k: len(q) for k, q in INST.items()})
