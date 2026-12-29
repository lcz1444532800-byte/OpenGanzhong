"""北门、怀仁北路、门外的徐福路。

照抖音图文 （编号略） 的北门正面照、怀仁北路照，和航拍里反算出来的相机量的（docs/校园资料.md「路和北门」）。
石板一块约 0.5×0.82 米，别的尺寸都由它推；登记在 reference/measurements.csv。坐标：x 朝北、y 朝东，米。
用法：python tools/gen/north_gate.py → SM_NorthGate.glb、instances_NorthGate.json、lamps_NorthGate.json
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
from meshkit import Frame, Mesh  # noqa: E402

rng, INST, LAMPS = np.random.default_rng(1927), {}, []
XB, WALL = 668.6, 669.5                              # 横梁朝校外的那一面、北围墙
X0, HW = 435.8, 5.7                                  # 路从文渊路北边开始；半宽
LANE, LANE2 = 3.25, 3.92                             # 车道边线、停车位线离路中间多远
RD = .064
CROSS = (554.4, 558.8)                               # 去北操场的花砖路
KEEP = [(434, 672, 4, 50.4), (643, 672, -130, 150)]                         # 这一带的树都在这里摆，别处不要再随机补
yc = lambda x: 22.1 - (x - 435.8) / 240.7 * 2.6      # 路中间在哪  # noqa: E731
STONE, STONED = ("GateStone", "GateStoneB", "GateStoneC", "GateStoneD"), "GateStoneX"


def put(kind, x, y, z=0.0, yaw=None, s=1.0):
    INST.setdefault(kind, []).append((x, y, z, rng.uniform(0, 360) if yaw is None else yaw, s))


def flat(m, mat, x0, x1, y0, y1, z):
    m.quad(mat, (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), (0, 0, 1))


SIGN = {"慢": (0, 0, 512, 900), "标2": (520, 0, 1032, 900), "红1": (1040, 0, 1540, 420), "红2": (1040, 430, 1640, 900), "16": (1650, 430, 1950, 640), "烟": (1650, 650, 1810, 910),
        "宣": (0, 910, 1400, 1560), "栏1": (1410, 920, 1720, 1420), "栏2": (1730, 920, 2040, 1420), "桶": (0, 1570, 900, 2048), "纸": (910, 1570, 1130, 1900)}


def pic(F, key, s0, s1, z0, z1, o):
    a, b, q, d = (v / 2048 for v in SIGN[key])
    F.face("NorthSigns", s0, s1, z0, z1, o, [(a + 1e-3, d - 1e-3), (q - 1e-3, d - 1e-3), (q - 1e-3, b + 1e-3), (a + 1e-3, b + 1e-3)])


def clad(G, s0, s1, z0, z1, o, w=.5, h=.82, holes=(), top=True):
    """干挂石板：一块块颜色深浅不同、装得不完全平，缝是黑的，顶上往下淌灰水。"""
    S = np.r_[np.arange(s0, s1 - .12, w), s1]
    Z = np.r_[np.arange(z1, z0 + .12, -h), z0][::-1]
    G.face("Dark", s0, s1, z0, z1, o - .016) if not holes else G.wall("Dark", s0, s1, z0, z1, holes, .12, o - .016)
    for a, b in zip(S, S[1:]):
        for p, q in zip(Z, Z[1:]):
            cut = [(a, b, p, q)]
            for u0, u1, v0, v1 in holes:
                nx = []
                for i, j, k, l_ in cut:
                    if u1 <= i or u0 >= j or v1 <= k or v0 >= l_:
                        nx.append((i, j, k, l_))
                        continue
                    nx += [t for t in ((i, min(j, u0), k, l_), (max(i, u1), j, k, l_), (max(i, u0), min(j, u1), k, v0), (max(i, u0), min(j, u1), v1, l_)) if t[1] - t[0] > .01 and t[3] - t[2] > .01]
                cut = nx
            mat, d, t = str(rng.choice(STONE, p=[.42, .27, .2, .11])), rng.normal(0, .0022), rng.normal(0, .006, 2)
            u, v = rng.uniform(0, 3, 2)
            for i, j, k, l_ in cut:
                e = rng.uniform(.006, .010)
                P = [G.pt(i + e, o + d, k + e), G.pt(j - e, o + d, k + e), G.pt(j - e, o + d, l_ - e), G.pt(i + e, o + d, l_ - e)]
                G.m.quad(mat, *P, G.vec(t[0], 1, t[1]), [(i + u, v - k), (j + u, v - k), (j + u, v - l_), (i + u, v - l_)])
                for x0, x1, y0, y1 in ((i + e, j - e, l_ - e, l_ - e), (i + e, i + e, k + e, l_ - e), (j - e, j - e, k + e, l_ - e)):    # 板边露出的一点厚度
                    G.m.quad(mat, G.pt(x0, o + d, y0), G.pt(x1, o + d, y1), G.pt(x1, o - .014, y1), G.pt(x0, o - .014, y0), G.vec(0, 0, 1) if y0 == y1 else G.vec(-1 if x0 == i + e else 1, 0, 0))
    if top:
        ag.weather(G, rng, s0 + .05, s1 - .05, z0 + .02, z1 - .01, [(a - .05, b + .05, p - .05, q + .05) for a, b, p, q in holes], o + .001, STONED, None, None, .55, foot=z0 < .1, cracks=False)


# ---------------------------------------------------------------- 铁艺门
def spiral(m, G, s, o, z, r, d, turns=1.35, a0=0.0, mat="IronBrown", th=.0065):
    """一根卷草。d：往哪边卷。"""
    t = np.linspace(0, 1, 15)
    a = a0 + d * turns * 2 * math.pi * t
    k = r * (1 - .78 * t)
    m.tube(mat, [G.pt(s + q * math.cos(b), o, z + q * math.sin(b)) for q, b in zip(k, a)], th, 4)


def crescent(m, G, s, o, z, r, up=1):
    """月牙形的花饰。"""
    a = np.linspace(-.35, math.pi + .35, 15)
    w = .010 + .030 * np.sin(np.linspace(0, math.pi, 15))
    m.tube("IronBrown", [G.pt(s + r * math.cos(b), o, z + up * r * math.sin(b)) for b in a], w, 6)
    for k in (-1, 1):
        spiral(m, G, s + k * (r + .10), o, z, .075, k, 1.2, math.pi / 2 * up)


def disc(m, G, s, z, r, o0, o1, mat="IronBrown"):
    a = np.linspace(0, 2 * math.pi, 41)
    for o, sg in ((o0, -1), (o1, 1)):
        P = np.array([[G.pt(s, o, z), G.pt(s + r * math.cos(p), o, z + r * math.sin(p)), G.pt(s + r * math.cos(q), o, z + r * math.sin(q))] for p, q in zip(a, a[1:])])
        m.tris(mat, P, np.full(P.shape, G.vec(0, sg, 0)), P[..., 1:])
    E = np.array([[G.pt(s + r * math.cos(p), o, z + r * math.sin(p)) for p in a] for o in (o0, o1)])
    m.grid(mat, E, np.array([[G.vec(math.cos(p), 0, math.sin(p)) for p in a]] * 2), np.zeros((2, 41, 2)))


def leaf(m, G, s0, s1, top, o=0.0, sag=0.0):
    """一扇门：上面两道弯梁夹着月牙，下面两道平梁夹着月牙，竖杆顶上卷草，梁上一排矛头。top(s) 是顶梁的高度。"""
    B = "IronBrown"
    zz = lambda s: top(s) - sag * (s - s0) / (s1 - s0)  # noqa: E731
    for a, b in ((s0, s0 + .055), (s1 - .055, s1)):
        G.box(B, a, b, o - .03, o + .03, .06, zz((a + b) / 2) + .02, "", .006)
    q = np.linspace(s0 + .05, s1 - .05, 13)
    for off in (0, .30):
        m.tube(B, [G.pt(s, o, zz(s) - off) for s in q], .0235, 7)
    for z in (.13, .44):
        G.box(B, s0 + .05, s1 - .05, o - .02, o + .02, z - .02 - sag * .5, z + .02 - sag * .5, "lr", .005)
    n = max(3, round((s1 - s0 - .11) / .122))
    X = np.linspace(s0 + .055, s1 - .055, n + 1)
    for i, s in enumerate(X[1:-1]):
        t = zz(s)
        G.box("Rust" if rng.random() < .05 else B, s - .0085, s + .0085, o - .0085, o + .0085, .44, t - .30, "ut", 0)
        for z, d in ((t - .44, 1), (.57, -1)):       # 靠上梁、靠下梁各一排小卷
            spiral(m, G, s + .032, o, z, .040, d, 1.1, math.pi, th=.005), spiral(m, G, s - .032, o, z, .040, -d, 1.1, 0, th=.005)
        p = G.pt(s, o, 0)
        if rng.random() < .96:                       # 矛头：偶尔掉了一个
            m.cyl(B, p[0], p[1], .008, t, t + .07, n=5), m.cyl(B, p[0], p[1], .017, t + .07, t + .10, r1=.013, n=6), m.cyl(B, p[0], p[1], .015, t + .10, t + .175, r1=.001, n=6)
    c_ = (s0 + s1) / 2
    crescent(m, G, c_, o, zz(c_) - .155, .085), crescent(m, G, c_, o, .30, .085, -1)
    for k in (-1, 1):
        for r, e in ((.10, .36), (.07, .58)):
            if e < (s1 - s0) / 2 - .1:
                spiral(m, G, c_ + k * e, o, zz(c_ + k * e) - .15, r, k, 1.3, .6 * k), spiral(m, G, c_ + k * e, o, .285, r, -k, 1.3, -.6 * k)


def post(m, G, s, o):
    """门柱：四根角铁夹着卷草，顶上一块黑铁板。"""
    w, h = .19, 2.52
    for a in (-1, 1):
        for b in (-1, 1):
            G.box("IronBrown", s + a * w - .022, s + a * w + .022, o + b * w - .022, o + b * w + .022, 0, h, "u", .005)
    G.box("IronBrown", s - w - .03, s + w + .03, o - w - .03, o + w + .03, 0, .16, "u", .01), G.box("GateBlack", s - .27, s + .27, o - .27, o + .27, h, h + .07, "", .012), G.box("GateBlack", s - .22, s + .22, o - .22, o + .22, h + .07, h + .11, "u", .01)
    for z in (1.25,):
        G.box("IronBrown", s - w, s + w, o - w, o + w, z - .02, z + .02, "", 0)
    for F2, k in ((Frame(m, G.pt(s, o + w, 0)[:2], G.a, G.o), 1), (Frame(m, G.pt(s, o - w, 0)[:2], G.a, G.o), 1), (Frame(m, G.pt(s - w, o, 0)[:2], G.o, G.a), 1), (Frame(m, G.pt(s + w, o, 0)[:2], G.o, G.a), 1)):
        for i, z in enumerate(np.arange(.32, h - .1, .235)):
            for d in (-1, 1):
                spiral(m, F2, d * .075, 0, z, .085, d * (1 if i % 2 else -1), 1.3, math.pi / 2 * (1 if i % 2 else -1), "IronGold", .008)


def gate(m):
    G = Frame(m, (XB, yc(XB)), (0, -1), (1, 0))      # 站在校外看：s 往右（西）、o 朝校外
    # ---- 横梁
    a, b, z0, z1, D = -11.6, 6.6, 4.35, 6.0, .95
    S = Frame(m, (XB - D, yc(XB)), (0, 1), (-1, 0))
    clad(G, a, b, z0, z1, 0), clad(S, -b, -a, z0, z1, 0)
    G.box("Dark", a + .02, b - .02, -D + .02, -.02, z0 + .02, z1 - .02, "fb", 0), G.box("GateStoneX", a, b, -D, 0, z0, z0 + .02, "tfblr", 0)
    G.box("GateStoneD", a - .01, b + .01, -D - .01, .01, z1, z1 + .03, "u", .008)
    for s, d in ((a, -1), (b, 1)):
        E = Frame(m, G.pt(s, 0, 0)[:2], (-1, 0) if d > 0 else (1, 0), G.vec(d, 0, 0)[:2])
        clad(E, *((0, D) if d > 0 else (-D, 0)), z0, z1, 0, .475)
    # 铜字：站在校外看从左到右；右下角小落款和一方印
    lt.line(G, "GateGold", "江蘇省贛榆高級中學", -3.62, 3.42, 5.16, .80, o=.012, thick=.075, font="FZSTK.TTF+7", side="IronGold")
    for i in range(3):
        for _ in range(3):
            spiral(m, G, 3.66 + i * .15 + rng.uniform(-.03, .03), .02, 4.60 + rng.uniform(-.05, .05), rng.uniform(.04, .075), rng.choice((-1, 1)), rng.uniform(.5, 1.1), rng.uniform(0, 6), "IronGold", .013)
    G.box("RustRed", 4.13, 4.47, .0, .012, 4.52, 4.68, "b", .003)
    # ---- 左边的石柱
    for F2, u0, u1 in ((G, a, -10.2), (S, 10.2, -a)):
        clad(F2, u0, u1, 0, z0, 0)
    clad(Frame(m, G.pt(-10.2, 0, 0)[:2], (-1, 0), (0, -1)), 0, D, 0, z0, 0, .475), clad(Frame(m, G.pt(a, 0, 0)[:2], (1, 0), (0, 1)), -D, 0, 0, z0, 0, .475)
    tower(m, G)
    house_east(m, G), house_west(m, G)
    # ---- 铁门：中间四扇关着，两边各一截
    o = -.30
    top = lambda s: 2.46 + .70 * math.cos(math.pi / 2 * min(abs(s) / 3.54, 1)) ** 2  # noqa: E731
    H = Frame(m, G.pt(-.04, o, 0)[:2], G.a, G.o)
    for i, (p, q) in enumerate(((-3.50, -1.765), (-1.755, -.012), (.012, 1.755), (1.765, 3.50))):
        leaf(m, H, p, q, top, sag=(.012, 0, .008, .02)[i])
    disc(m, H, 0, 1.52, .37, -.032, .032), disc(m, H, 0, 1.52, .30, -.045, .045, "GateBlack")
    H.box("Steel", -.05, .05, .045, .075, 1.44, 1.56, "b", .006)             # 挂着的锁
    for s in (-3.74, 3.74):
        post(m, H, s, 0)
    flat_ = lambda s: 2.40  # noqa: E731
    leaf(m, H, -5.08, -3.98, flat_), disc(m, H, -4.95, 1.52, .30, -.02, .02)
    leaf(m, H, 3.98, 4.46, flat_)
    leaf(m, Frame(m, G.pt(0, .45, 0)[:2], G.a, G.o), -7.22, -6.03, flat_)       # 门卫室旁边进人的小门
    G.box("OldConcrete", -7.4, -6.0, -.2, 1.1, -.05, .11, "u", .015)
    for s in (-1.8, 1.8):                                                      # 地上的滑轨印子和门闩孔
        G.box("Rust", s - .03, s + .03, o - .03, o + .03, .05, .075, "u", 0)
    aframe(m, *G.pt(-2.62, 1.35, 0)[:2], 8, "慢"), aframe(m, *G.pt(2.05, -1.1, 0)[:2], -6, "标2")
    wires(m)


def tower(m, G):
    """黑框玻璃塔：正面一条蓝玻璃夹在黑框里，侧面灰铝板，中间一个直落到地的竖长黑洞，里头的芯子再往上高出一截。"""
    s0, s1, of, om, ob = -6.0, -5.15, 1.0, 0.0, -2.9
    T0, T1, TV = 9.6, 11.7, 8.4
    for a, b in ((s0, s0 + .165), (s1 - .165, s1)):                            # 正面两条黑框
        G.box("TowerBlack", a, b, of - .10, of, 0, T0, "u", .008)
    gz = np.arange(.18, T1 - .2, .89)
    for f, o in ((G, of),):
        for z in gz:
            t = min(z + .85, T1 - .04)
            ag.pane(m, rng, f.pt(s0 + .19, o - .07, 0), f.pt(s1 - .19, o - .07, 0), z + .02, t, f.vec(0, 1, 0), ("GlassTower", "GlassTower", "GlassDarkB"), .012)
            f.box("Alu", s0 + .165, s1 - .165, o - .085, o - .035, z - .025, z + .025, "b", .005)
            if rng.random() < .8:
                f.box("Dark", s0 + .19, s1 - .19, o - .069, o - .064, z + .72, z + .735, "b", 0)
        for s in (s0 + .165, s1 - .215):
            f.box("Alu", s, s + .05, o - .085, o - .03, .1, T1, "b", .006)
    G.box("Dark", s0 + .05, s1 - .05, ob + .1, of - .11, .0, T0 - .05, "u", 0)     # 里面是黑的
    for s, d in ((s1, 1), (s0, -1)):                                          # 两个侧面
        E = Frame(m, G.pt(s, 0, 0)[:2], (-1, 0) if d > 0 else (1, 0), G.vec(d, 0, 0)[:2])
        k = -1 if d > 0 else 1                                                # E 的走向和 o 相反还是相同
        L = lambda p, q: tuple(sorted((k * p, k * q)))                        # noqa: B023, E731
        for p, q, z0, z1 in ((om, of - .1, 0, T0), (ob, -2.0, 0, T0 - .22), (-2.0, om, TV, T0)):
            u0, u1 = L(p, q)
            zs = np.r_[np.arange(z0, z1 - .3, 1.18), z1]
            E.box("Dark", u0 + .01, u1 - .01, -.05, -.012, z0, z1, "b", 0)
            for a, b in zip(zs, zs[1:]):
                n = max(1, round((u1 - u0) / 1.0))
                for i in range(n):
                    a0, a1 = u0 + (u1 - u0) * i / n, u0 + (u1 - u0) * (i + 1) / n
                    t = rng.normal(0, .007, 2)
                    m.quad(str(rng.choice(["TowerAlu", "TowerAluB"], p=[.7, .3])), E.pt(a0 + .006, 0, a + .006), E.pt(a1 - .006, 0, a + .006), E.pt(a1 - .006, 0, b - .006), E.pt(a0 + .006, 0, b - .006), E.vec(t[0], 1, t[1]))
            ag.weather(E, rng, u0 + .03, u1 - .03, z0 + .02, z1 - .02, (), .002, "TowerDirt", None, None, 1.3, foot=z0 < .1, cracks=False)
        u0, u1 = L(-2.0, om)
        E.box("TowerBlack", u0, u1, -.30, -.28, 0, TV, "b", 0)                      # 洞里
        for u in (u0, u1):
            E.box("TowerBlack", u - .01, u + .01, -.30, .0, 0, TV, "b", 0)
        E.box("TowerBlack", u0, u1, -.30, 0, TV - .01, TV + .01, "b", 0)
    B = Frame(m, G.pt(0, ob, 0)[:2], (0, 1), (-1, 0))                           # 背面：黑铝板
    for z in np.arange(0, T0 - .3, 1.18):
        B.box("TowerBlack", -s1 + .005, -s0 - .005, -.04, 0, z + .006, min(z + 1.18, T0 - .22) - .006, "b", .005)
    # 上面高出来的芯子
    C = (s0 + .15, s1 - .15, -2.45, of - .03)
    for s, d in ((C[1], 1), (C[0], -1)):
        E = Frame(m, G.pt(s, 0, 0)[:2], (-1, 0) if d > 0 else (1, 0), G.vec(d, 0, 0)[:2])
        k = -1 if d > 0 else 1
        u0, u1 = sorted((k * C[2], k * (C[3] - .05)))
        for i in range(4):
            for z0, z1 in ((T0 - .02, 10.62), (10.63, T1)):
                a, b, t = u0 + (u1 - u0) * i / 4, u0 + (u1 - u0) * (i + 1) / 4, rng.normal(0, .008, 2)
                m.quad(str(rng.choice(["TowerAlu", "TowerAluB"])), E.pt(a + .006, 0, z0), E.pt(b - .006, 0, z0), E.pt(b - .006, 0, z1 - .008), E.pt(a + .006, 0, z1 - .008), E.vec(t[0], 1, t[1]))
        E.box("Dark", u0, u1, -.04, -.01, T0 - .05, T1, "b", 0)
        ag.weather(E, rng, u0 + .03, u1 - .03, T0, T1 - .02, (), .002, "TowerDirt", None, None, 1.4, foot=False, cracks=False)
    G.box("TowerAluB", C[0], C[1], C[2], C[3], T1, T1 + .03, "u", .008), G.box("TowerAluB", s0, s1, ob, of, T0 - .01, T0 + .012, "u", 0)
    G.box("TowerBlack", C[0], C[1], C[2] - .02, C[2], T0, T1, "f", 0)
    G.box("GraniteDark", s0 - .06, s1 + .06, ob - .06, of + .06, -.1, .13, "u", .02)


def glazed(G, s0, s1, z0, z1, cols, rows, o=0.0, frame="MullDark", bar="RailWhite", room=1.6):
    """门卫室的大玻璃：深框、白分格，里头看得见窗台上的杂物和一片暗。"""
    m = G.m
    G.box(frame, s0, s1, o - .10, o + .01, z0, z0 + .06, "b", .006), G.box(frame, s0, s1, o - .10, o + .01, z1 - .07, z1, "b", .006)
    for s in (s0, s1 - .07):
        G.box(frame, s, s + .07, o - .10, o + .01, z0, z1, "b", .006)
    S, Z = np.linspace(s0 + .07, s1 - .07, cols + 1), [z0 + .06, *rows, z1 - .07]
    for s in S[1:-1]:
        G.box(bar, s - .022, s + .022, o - .06, o - .005, z0 + .06, z1 - .07, "b", .005)
    for z in rows:
        G.box(bar, s0 + .07, s1 - .07, o - .06, o - .003, z - .022, z + .022, "b", .005)
    for a, b in zip(S, S[1:]):
        for p, q in zip(Z, Z[1:]):
            ag.pane(m, rng, G.pt(a, o - .035, 0), G.pt(b, o - .035, 0), p, q, G.vec(0, 1, 0), tilt=.010)


def roof(m, G, s0, s1, o0, o1, z):
    """平顶：矮女儿墙里积灰发黑、落满树叶，外沿一圈细钢管。"""
    G.box("RoofBlackL", s0 + .22, s1 - .22, o0 + .22, o1 - .22, z - .30, z - .22, "u", 0)
    e = .012
    for a, b, p, q in ((s0 - e, s1 + e, o0 - e, o0 + .24), (s0 - e, s1 + e, o1 - .24, o1 + e), (s0 - e, s0 + .24, o0 + .24, o1 - .24), (s1 - .24, s1 + e, o0 + .24, o1 - .24)):
        G.box("GateStoneD", a, b, p, q, z, z + .028, "", .006)
    for a, b, p, q in ((s0 + .04, s1 - .04, o0 + .04, o0 + .22), (s0 + .04, s1 - .04, o1 - .22, o1 - .04), (s0 + .04, s0 + .22, o0 + .22, o1 - .22), (s1 - .22, s1 - .04, o0 + .22, o1 - .22)):
        G.box("GateStoneD", a, b, p, q, z - .30, z - .004, "u", 0)
    P = [G.pt(a, b, z + .10) for a, b in ((s0 + .1, o0 + .1), (s1 - .1, o0 + .1), (s1 - .1, o1 - .1), (s0 + .1, o1 - .1), (s0 + .1, o0 + .1))]
    for a, b in zip(P, P[1:]):
        m.tube("Alu", [a, b], .018, 6)
        for t in np.arange(.05, 1, .24):
            q = np.array(a) * (1 - t) + np.array(b) * t
            m.cyl("Alu", q[0], q[1], .010, z, z + .10, n=5)
    for _ in range(26):
        x, y, _z = G.pt(rng.uniform(s0 + .4, s1 - .4), rng.uniform(o0 + .4, o1 - .4), 0)
        put(str(rng.choice(["LitterA", "LitterB"])), x, y, z - .215, None, rng.uniform(.5, 1.0))
    for _ in range(5):
        x, y, _z = G.pt(rng.uniform(s0 + .8, s1 - .8), rng.uniform(o0 + .8, o1 - .8), 0)
        ag.stain(m, rng, str(rng.choice(["RoofBlack", "Silt"])), x, y, rng.uniform(.3, .55), z - .214 + rng.uniform(0, .004), .7)


def camera(m, G, s, o, z, d=1):
    """墙角的白色枪式摄像头。"""
    m.tube("RailWhite", [G.pt(s, o, z), G.pt(s + d * .10, o + .12, z + .02), G.pt(s + d * .14, o + .20, z + .06)], .016, 6)
    p, q = np.array(G.pt(s + d * .10, o + .12, z + .10)), np.array(G.pt(s + d * .26, o + .36, z + .04))
    m.tube("RailWhite", [p, q], .045, 10), m.tube("Dark", [q, q + (q - p) * .04], .037, 10)


def house_east(m, G):
    """左边（东）门卫室：平顶，朝外整面玻璃。"""
    s0, s1, o0, o1, h = -11.4, -7.3, -2.6, 1.2, 3.45
    F = Frame(m, G.pt(0, o1, 0)[:2], G.a, G.o)
    H = [(s0 + .25, s1 - .42, .12, 2.92)]
    clad(F, s0, s1, 0, h, 0, .5, .56, H), glazed(F, *H[0], 4, (.95, 2.02), -.05)
    W = Frame(m, G.pt(s1, 0, 0)[:2], (-1, 0), (0, -1))                         # 朝路的一面，窗加门
    H2 = [(-.72, .92, .85, 2.75), (1.18, 2.12, .10, 2.55)]
    clad(W, -o1, -o0, 0, h, 0, .5, .56, H2), glazed(W, *H2[0], 2, (1.9,), -.05)
    W.box("MullDark", H2[1][0], H2[1][1], -.12, -.05, .1, 2.55, "b", .008), ag.pane(m, rng, W.pt(1.28, -.040, 0), W.pt(2.02, -.040, 0), .95, 2.45, W.vec(0, 1, 0)), W.box("Steel", 1.30, 1.34, -.05, .0, 1.0, 1.3, "b", .005)
    E, B = Frame(m, G.pt(s0, 0, 0)[:2], (1, 0), (0, 1)), Frame(m, G.pt(0, o0, 0)[:2], (0, 1), (-1, 0))
    clad(E, o0, o1, 0, h, 0, .5, .56)
    HB = [(-s1 + .8, -s0 - .8, 1.0, 2.6)]
    clad(B, -s1, -s0, 0, h, 0, .5, .56, HB), glazed(B, *HB[0], 3, (), -.05)
    roof(m, G, s0, s1, o0, o1, h), camera(m, F, s1 - .1, 0, 3.12)
    G.box("RoomDark", s0 + .2, s1 - .2, o0 + .2, o1 - .2, .02, 2.95, "u", 0)
    pic(F, "纸", s1 - 1.35, s1 - .80, 1.05, 1.92, -.030)
    x, y, _ = G.pt((s0 + s1) / 2, -.6, 0)
    LAMPS.append((x, y, 2.6, 7, .5))
    F.box("OldConcrete", s0 - .1, s1 + .1, .0, .55, -.1, .10, "b", .015)
    # 门外的宣传栏：深灰方管架子，画面晒得发白；底下一片剪过的矮绿篱
    K = Frame(m, G.pt(-11.3, 3.9, 0)[:2], (0, -1), (1, 0))
    for s in (-.02, 4.05):
        K.box("PoleGrey", s - .05, s + .05, -.05, .05, 0, 2.65, "u", .008)
    for z in (.62, 2.55):
        K.box("PoleGrey", -.02, 4.05, -.035, .035, z, z + .07, "", .006)
    K.box("Alu", .12, 3.93, -.03, .03, .78, 2.46, "", .008), pic(K, "宣", .17, 3.88, .83, 2.41, .038), pic(Frame(m, K.pt(4.05, 0, 0)[:2], (0, 1), (-1, 0)), "宣", .17, 3.88, .83, 2.41, .038)
    for a in np.arange(-.6, 4.4, .92):
        p = K.pt(a + .46, .75, 0)
        put("ClipH" if rng.random() < .5 else "ClipI", p[0], p[1], .02, 90 + rng.normal(0, 2), [.97, rng.uniform(.95, 1.15), rng.uniform(.72, .9)])
        p = K.pt(a + .46, -.85, 0)
        put("ClipH" if rng.random() < .5 else "ClipI", p[0], p[1], .02, 90 + rng.normal(0, 2), [.97, rng.uniform(.95, 1.15), rng.uniform(.72, .9)])


def house_west(m, G):
    """右边（西）门卫室：石板墙，朝路一扇大窗，墙上两块红牌，朝街「16」门牌。"""
    s0, s1, o0, o1, h = 4.5, 9.8, -2.1, 1.75, 4.34
    F = Frame(m, G.pt(0, o1, 0)[:2], G.a, G.o)
    H = [(6.1, 9.5, .30, 3.45)]
    clad(F, s0, s1, 0, h, 0, .5, .82, H), glazed(F, *H[0], 4, (1.15, 2.6), -.06)
    E = Frame(m, G.pt(s0, 0, 0)[:2], (1, 0), (0, 1))
    HE = [(-1.55, 1.18, .55, 2.80)]
    clad(E, o0, o1, 0, h, 0, .5, .82, HE), glazed(E, *HE[0], 1, (1.72,), -.06)
    W, B = Frame(m, G.pt(s1, 0, 0)[:2], (-1, 0), (0, -1)), Frame(m, G.pt(0, o0, 0)[:2], (0, 1), (-1, 0))
    HB = [(-9.2, -8.2, .1, 2.5), (-7.6, -5.2, 1.0, 2.7)]
    clad(W, -o1, -o0, 0, h, 0), clad(B, -s1, -s0, 0, h, 0, .5, .82, HB), glazed(B, *HB[1], 3, (), -.06)
    B.box("DoorGrey", *HB[0][:2], -.12, -.05, .1, 2.5, "b", .008), B.box("Steel", -8.36, -8.31, -.05, 0, 1.0, 1.25, "b", .005)
    G.box("RoomDark", s0 + .2, s1 - .2, o0 + .2, o1 - .2, .02, 3.4, "u", 0)
    roof(m, G, s0, s1, o0, o1, h), camera(m, F, s0 + .42, 0, 4.02)
    for key, a, b, z0, z1, t in (("红1", -1.72, -.52, 2.98, 3.98, .012), ("红2", -.40, 1.12, 2.86, 4.05, -.010)):
        E.box("SignRed", a, b, .0, .035, z0, z1, "b", .006)
        pic(E, key, a + .02, b - .02, z0 + .02, z1 - .02, .042)
    F.box("Alu", 4.62, 5.10, 0, .012, 2.36, 2.70, "b", .003), pic(F, "16", 4.63, 5.09, 2.37, 2.69, .0135)
    pic(F, "烟", 4.76, 4.96, 1.72, 2.05, .008)
    F.box("OldConcrete", s0 - .1, s1 + .1, .0, .45, -.1, .10, "b", .015)
    x, y, _ = G.pt((s0 + s1) / 2, -.2, 0)
    LAMPS.append((x, y, 2.8, 7, .5))
    for a in (4.9, 5.6, 6.5, 7.3, 8.3, 9.2):
        p = G.pt(a, o1 + .95 + rng.normal(0, .1), 0)
        put(str(rng.choice(["BallA", "BallB"])), p[0], p[1], .02, None, rng.uniform(.38, .62))


def aframe(m, x, y, yaw, key):
    """A 字形的立牌：细钢管架子，底下两只脚。"""
    a = math.radians(yaw)
    G = Frame(m, (x, y), (-math.sin(a), -math.cos(a)), (math.cos(a), -math.sin(a)))
    w, h, k = .33, 1.18, .23
    z = .07
    P = lambda s, t, d: G.pt(s, d * k * (1 - t), z + h * t)  # noqa: E731
    for d in (1, -1):
        for s in (-w, w):
            m.tube("Alu", [P(s, 0, d), P(s, 1.02, d)], .013, 6)
        for t in (.12, 1.0):
            m.tube("Alu", [P(-w, t, d), P(w, t, d)], .012, 6)
        n = G.vec(0, d, k / h)
        u0, v0, u1, v1 = (v / 2048 for v in SIGN[key])
        q = [P(-w * d, .13, d), P(w * d, .13, d), P(w * d, .99, d), P(-w * d, .99, d)]
        off = np.array(n) * .010
        m.quad("NorthSigns", *[tuple(np.array(p) + off) for p in q], n, [(u0 + 1e-3, v1 - 1e-3), (u1 - 1e-3, v1 - 1e-3), (u1 - 1e-3, v0 + 1e-3), (u0 + 1e-3, v0 + 1e-3)])
        m.quad("Paper", *[tuple(np.array(p) + off * .2) for p in q], [-v for v in n])


def wires(m):
    """头顶横过去的电线：高低好几层，都有一点垂。电线杆在门两边画面以外。"""
    x0 = XB + 8.5
    for y in (-26.0, 27.5 + 33, 27.5 + 78):
        m.cyl("OldConcrete", x0, y, .17, -.5, 11.8, r1=.10, n=14, cap=True)
        F = Frame(m, (x0, y), (1, 0), (0, 1))
        for z in (11.2, 9.6):
            F.box("Rust", -.85, .85, -.04, .04, z, z + .08, "", .008)
            for s in (-.75, -.35, .35, .75):
                p = F.pt(s, 0, 0)
                m.cyl("PlanterCream", p[0], p[1], .045, z + .08, z + .24, r1=.03, n=8, cap=True)
        m.tube("Dark", [(x0 + .2, y, 8.4), (x0 + .32, y, 8.0), (x0 + .2, y, 7.6), (x0 + .14, y, 8.0), (x0 + .2, y, 8.4)], .03, 6)
    Y = [-150, -105, -66, -26.0, 60.5, 105.5, 150]
    for s, z, r in ((-.75, 11.42, .010), (-.35, 11.42, .010), (.35, 11.42, .010), (.75, 11.42, .010), (-.75, 9.82, .012), (.75, 9.82, .012), (.12, 8.2, .020), (.16, 7.75, .017)):
        for a, b in zip(Y, Y[1:]):
            t = np.linspace(0, 1, 15)
            g = .010 * (b - a) * rng.uniform(.8, 1.35)
            m.tube("Tar", np.column_stack([np.full(15, x0 + s), a + (b - a) * t, z - 4 * g * t * (1 - t)]), r, 5)


# ---------------------------------------------------------------- 路
DENT = ag.Dents()


def rq(m, mat, x0, x1, t0, t1, z):
    """路上的一条：t 是离路中间多远。"""
    m.quad(mat, (x0, yc(x0) + t0, z), (x1, yc(x1) + t0, z), (x1, yc(x1) + t1, z), (x0, yc(x0) + t1, z), (0, 0, 1))


def line(m, t, w, x0, x1, z, mat=None):
    """一条旧白线：隔一截磨花了，边上有豁口。"""
    x = x0
    while x < x1 - .05:
        e = min(x + rng.uniform(1.6, 5.5), x1)
        if rng.random() < .955:
            rq(m, mat or ("LineWhite" if rng.random() < .62 else "LineWorn"), x, e - (rng.uniform(.02, .12) if rng.random() < .3 else 0), t - w / 2 + rng.normal(0, .003), t + w / 2 + rng.normal(0, .003), z)
        x = e


def road(m):
    F, x1 = Frame(m, (0, 0), (1, 0), (0, 1)), XB + .4
    X = np.arange(X0, x1 + .01, (x1 - X0) / 120)
    for a, b in zip(X, X[1:]):                           # 路面：分开的小块，压坑的时候才有得弯
        for p, q in zip(np.linspace(-HW, HW, 6), np.linspace(-HW, HW, 6)[1:]):
            rq(m, "Asphalt", a, b, p, q, RD)
    for sg in (-1, 1):                                   # 和文渊路接口的圆角
        t = np.linspace(0, math.pi / 2, 9)
        R = 4.2
        P = [(X0 + R - R * math.sin(a), yc(X0) + sg * (HW + R - R * math.cos(a))) for a in t]
        for p, q in zip(P, P[1:]):
            v = np.array([[(X0, yc(X0) + sg * HW, RD), (*p, RD), (*q, RD)]])
            m.tris("Asphalt", v, np.full((1, 3, 3), [0, 0, 1.]), v[..., [1, 0]] * [1, -1])
    ln = RD + .0165
    gap = lambda x: CROSS[0] - 2.2 < x < CROSS[1] + 1.8  # noqa: E731
    for t in (-LANE, LANE):
        for a, b in ((X0 + 4.4, CROSS[0] - 2.6), (CROSS[1] + 2.2, 661)):
            line(m, t, .13, a, b, ln)
    for t in (-LANE2, LANE2):
        for a, b in ((X0 + 7.4, CROSS[0] - 3.0), (CROSS[1] + 2.6, 650)):
            line(m, t, .10, a, b, ln)
            for x in np.arange(a, b + .1, 6.1):          # 停车位一格一条横线，画得不太正
                if rng.random() < .94:
                    s, e = rng.normal(0, .06), math.copysign(rng.uniform(5.25, 5.62), t)
                    m.quad("LineWhite" if rng.random() < .5 else "LineWorn", (x + s, yc(x) + t, ln + .0004), (x + s + .10, yc(x) + t, ln + .0004), (x - s + .10, yc(x) + e, ln + .0004), (x - s, yc(x) + e, ln + .0004), (0, 0, 1))
    for x in np.arange(X0 + 4.6, 662, 5.65):             # 中间黄虚线
        if not gap(x) and rng.random() < .97:
            rq(m, "LineYellow", x, x + rng.uniform(1.85, 2.1), -.078, .078, ln)
    for a, b in ((-3.4, -.85), (1.75, 3.9)):             # 路口的停止线
        rq(m, "LineWorn", X0 + 1.1, X0 + 1.32, a, b, ln)
    a, b, w = CROSS[0] - 1.4, CROSS[1] - .2, 2.45          # 花砖路口的黄网格
    for p, q, r, s in ((a, b, -w, -w + .13), (a, b, w - .13, w), (a, a + .13, -w + .14, w - .14), (b - .13, b, -w + .14, w - .14)):
        rq(m, "LineYellow", p, q, r, s, ln)
    for k in np.arange(-w - (b - a), w, .85):
        for d in (1, -1):
            t0, t1 = max(-w + .16, k), min(w - .16, k + (b - a) - .3)
            if t1 - t0 > .3:
                xa, xb = a + .15 + (t0 - k), a + .15 + (t1 - k)
                ya, yb = (t0, t1) if d > 0 else (-t0, -t1)
                m.quad("LineYellow", (xa, yc(xa) + ya - .055, ln + .0006 * (d > 0)), (xb, yc(xb) + yb - .055, ln + .0006 * (d > 0)), (xb, yc(xb) + yb + .055, ln + .0006 * (d > 0)), (xa, yc(xa) + ya + .055, ln + .0006 * (d > 0)), (0, 0, 1))
    # 旧：补丁、坑、裂缝、井盖、油印、路边积的泥
    ok = lambda x, y: X0 + .3 < x < x1 - .3 and abs(y - yc(x)) < HW - .25  # noqa: E731
    P = lambda x, t: (x, yc(x) + t)  # noqa: E731
    for _ in range(95):
        k = rng.random() < .58
        ag.stain(m, rng, "AsphaltDark" if k else "AsphaltDust", *P(rng.uniform(X0 + 3, x1 - 3), rng.uniform(-3.6, 3.6)), rng.uniform(.4, 1.5), RD + (.0036 if k else .0072), rng.uniform(.3, .85), rng.normal(0, .2))
    for x in np.arange(X0 + 6, x1, 7.5):                 # 轮子老走的地方发黑
        for t in (-2.3, -.9, .9, 2.3):
            if rng.random() < .4:
                ag.stain(m, rng, "AsphaltDark", *P(x + rng.normal(0, 2), t + rng.normal(0, .1)), rng.uniform(.8, 1.9), RD + .0036, .16, rng.normal(0, .01), crumbs=False)
    for x, t, lx, ly in ((447, 2.4, 3.1, 1.5), (468.5, -4.4, 5.6, 1.1), (489, 1.1, 1.8, 2.2), (512.4, -1.7, 2.4, 1.6), (531, 4.5, 4.2, 1.3), (548, -.4, 1.2, 9.6), (577, 2.9, 2.6, 2.0), (596, -3.3, 3.8, 1.4), (617.5, .7, 1.7, 1.9), (634, -4.6, 6.2, 1.0), (649, 2.2, 2.2, 1.7), (661, -1.5, 1.4, 3.6)):
        ag.patch(m, rng, *P(x, t), lx, ly, RD + .0108, rng.normal(0, .03))
    for x, t, r in ((443.6, -4.7, .42), (458.3, 1.6, .27), (476.0, 4.7, .5), (501.7, -2.1, .33), (519, 4.4, .38), (541.8, -4.9, .52), (565.5, 1.9, .30), (588.2, -1.2, .26), (606, 4.8, .55), (628.4, 1.4, .36), (643.6, -4.8, .46), (657.7, 2.9, .33)):
        DENT.hole(m, rng, *P(x, t), r, RD, ok)
    for x in np.arange(X0 + 5, x1 - 3, 11.5):
        DENT.sink(rng, *P(x + rng.normal(0, 3), rng.uniform(-4.4, 4.4)), rng.uniform(1.8, 3.3), rng.uniform(.012, .024))
    for x in np.arange(X0 + 7, x1, 9.5):
        ag.crack(m, rng, *P(x + rng.normal(0, 1.5), -HW + .4), math.pi / 2 + rng.normal(0, .13), rng.uniform(5, 11), RD + .0140, ok, .85)
    for _ in range(120):
        ag.crack(m, rng, *P(rng.uniform(X0 + 1, x1 - 1), rng.uniform(-HW + .4, HW - .4)), rng.uniform(0, 6.3), rng.uniform(.8, 4.2), RD + .0140, ok, .6)
    for x, t in ((455, -1.6), (484, 1.9), (517, -1.4), (546, 1.7), (583, -1.7), (612, 1.8), (640, -1.5)):
        ag.manhole(m, rng, F, *P(x, t), RD + .0170, rng.random() < .35)
    DENT.press(m)


def beds(m):
    """路两边没有路缘石：沥青的边毛糙糙，挨着就是一条露土的树带，落叶、草皮、踩秃的地方混在一起。"""
    for sg in (-1, 1):
        n, k = 480, 7
        X = np.linspace(X0 + 4.4, XB - 3.0, n)
        cut = (X > CROSS[0] - .4) & (X < CROSS[1] + .4)
        In = HW - .42 + .16 * nt.noise(X, 0 * X + sg * 30, 1.1, 41) + .10 * nt.noise(X, 0 * X + sg, 4.5, 42)
        Out = 9.1 + .45 * nt.noise(X, 0 * X + sg * 9, 3.2, 43)
        g, uv = np.zeros((k, n, 3)), np.zeros((k, n, 2))
        for i, u in enumerate((0, .05, .16, .35, .58, .8, 1.0)):
            t = In + (Out - In) * u
            y = yc(X) + sg * t
            z = np.interp(u, (0, .05, .16, .35, .8, 1.0), (RD + .008, RD + .021, .060, .072, .052, -.012)) + (.022 * nt.noise(X, y, 1.7, 44) + .016 * nt.noise(X, y, .55, 45)) * (0 < u < 1) * (.4 if u < .1 else 1)
            g[i] = np.column_stack([X, y, z])
            uv[i] = np.column_stack([y, -X])
        N = np.cross(np.gradient(g, axis=1), np.gradient(g, axis=0))
        N /= np.linalg.norm(N, axis=2)[..., None] + 1e-9
        N *= np.where(N[..., 2:] < 0, -1, 1)
        for i0 in range(0, n - 1):
            if cut[i0] or cut[i0 + 1]:
                continue
            m.grid("BedSoil" if nt.noise(X[i0], np.array(sg * 7.), 9, 46) < .35 else "BedSoilB", g[:, i0:i0 + 2], N[:, i0:i0 + 2], uv[:, i0:i0 + 2])
        for _ in range(int(232 * 13)):                  # 落叶顺着路边积得最厚，草一丛一丛
            x, t = rng.uniform(X0 + 5, XB - 4), HW - .35 + rng.gamma(1.7, .75)
            if t > 9 or CROSS[0] - .6 < x < CROSS[1] + .6:
                continue
            y = yc(x) + sg * t
            z = .062 if t > 6 else RD + .012
            q = rng.random()
            put("LitterA" if q < .36 else "LitterB" if q < .66 else "GrassC" if q < .84 else "GrassA" if q < .87 else "WeedA" if q < .95 else "WeedB", x, y, z, None, rng.uniform(.5, 1.15) * (.75 if q > .62 and t < 6.3 else 1))


def footpath(m):
    """树带东边草地里踩出来的一条细长土路（航拍里很显眼），和去操场的花砖路。"""
    for a, b in ((447.0, CROSS[0] - .3), (CROSS[1] + .3, 621.0)):
        n = int((b - a) / .4)
        X = np.linspace(a, b, n)
        C, W = 30.4 + .22 * nt.noise(X, 0 * X, 14, 51) + .06 * nt.noise(X, 0 * X, 2.1, 52), .52 + .13 * nt.noise(X, 0 * X + 5, 2.6, 53) + .06 * nt.noise(X, 0 * X + 5, .7, 54)
        g = np.zeros((6, n, 3))
        for i, (u, z) in enumerate(((-1.35, -.012), (-1, .040), (-.4, .022), (.4, .020), (1, .042), (1.35, -.012))):
            y = C + u * W
            g[i] = np.column_stack([X, y, z + .010 * nt.noise(X, y, .8, 55) * (abs(u) <= 1)])
        N = np.cross(np.gradient(g, axis=1), np.gradient(g, axis=0))
        N *= np.where(N[..., 2:] < 0, -1, 1) / (np.linalg.norm(N, axis=2)[..., None] + 1e-9)
        m.grid("DirtPale", g, N, g[..., [1, 0]])
        for x in np.arange(a, b, .34):
            for sg in (-1, 1):
                if rng.random() < .75:
                    i = min(int((x - a) / .4), n - 1)
                    put(str(rng.choice(["GrassC", "GrassA", "WeedA"], p=[.5, .35, .15])), x, C[i] + sg * (W[i] * rng.uniform(.9, 1.5)), .02, None, rng.uniform(.5, 1.0))
    # 花砖：红、黄、白大方砖拼的，很多块裂了、陷了、换过
    y0, y1, w = yc(556) + HW - .05, 50.6, .5
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    F.box("Tar", CROSS[0] + .02, CROSS[1] - .02, y0, y1, -.1, .040, "u", 0)
    nx, ny = round((CROSS[1] - CROSS[0] - .3) / w), int((y1 - y0) / w)
    wx = (CROSS[1] - CROSS[0] - .3) / nx              # 横着正好铺满，不露底
    for i in range(nx):
        for j in range(ny):
            a, b = CROSS[0] + .15 + i * wx, y0 + j * w
            k = (i // 2 + j // 2) % 3
            mat = ("CrossRed", "CrossYellow", "CrossWhite")[k if rng.random() < .96 else int(rng.integers(3))]
            z = .062 + .006 * float(nt.noise(a, b, 2.4, 57)) + rng.normal(0, .0018)
            if float(nt.noise(a, b, 2.1, 58)) + .5 * float(nt.noise(a, b, .7, 59)) + .35 * (abs(a - 556.6) > 1.5) > rng.uniform(.0, .75):      # 边上、背阴的一片片发黑
                mat += "D"
            if rng.random() < .012:                      # 掉了一块，露出沙土
                flat(m, "SoilDry", a, a + wx, b, b + w, .046)
                put(str(rng.choice(["WeedA", "GrassC"])), a + .25, b + .25, .04, None, rng.uniform(.4, .8))
                continue
            F.box(mat, a + .003, a + wx - .003, b + .004, b + w - .004, .03, z, "u", .006)
            if rng.random() < .045:
                ag.crack(m, rng, a + rng.uniform(.05, .2), b + .04, rng.uniform(.6, 2.2), .55, z + .002, lambda x, y, a=a, b=b: a + .01 < x < a + w - .01 and b + .01 < y < b + w - .01, 0, .004)
            if rng.random() < .10:
                put(str(rng.choice(["GrassC", "WeedA"])), a + (0 if rng.random() < .5 else rng.uniform(0, w)), b, .055, None, rng.uniform(.18, .45))
    for x in (CROSS[0] + .07, CROSS[1] - .07):
        nt.curb_line(m, rng, [(x, y0 + .3), (x, y1)], (-1 if x < 556 else 1, 0), .10, -.05, .075)
    for _ in range(9):
        r = rng.uniform(.2, .5)
        k = int(rng.integers(2))
        ag.stain(m, rng, ("Silt", "SoilDry", "OldConcreteD")[k], rng.uniform(CROSS[0] + .7, CROSS[1] - .7), rng.uniform(y0 + 1, y1 - 1), min(r, .55), .0735 + .0036 * k, rng.uniform(.4, .9), rng.uniform(0, 3))


def street_things(m):
    """路边的东西：弯臂路灯、红色宣传牌、三联垃圾桶、刻字石、配电箱。"""
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    for x in (447.4, 484.6, 522.0, 565.4, 601.6, 638.0):
        for sg in (-1, 1):
            a = x + rng.normal(0, .3)
            y = yc(a) + sg * 6.35
            F.box("Mortar", a - .34, a + .34, y - .34, y + .34, -.05, .105, "u", .025), nt.high_lamp(m, rng, a, y, .10, -sg)
            LAMPS.append((a, y - sg * 2.6, 8.4, 15, .5))
    for x, sg, k in ((456.0, -1, 1), (457.2, 1, 2), (492.5, -1, 2), (494.0, 1, 1), (530.5, 1, 2), (573.0, -1, 1), (574.2, 1, 2), (609.0, 1, 1), (610.0, -1, 2), (646.0, -1, 1)):
        y = yc(x) + sg * 6.05
        for d in (-1, 1):                                  # 牌子横着立，朝路两头都有画
            G = Frame(m, (x, y), (0, -d), (d, 0))
            if d == 1:
                for s in (-.40, .40):
                    G.box("BoardRed", s - .035, s + .035, -.035, .035, 0, 2.22, "u", .006)
                for z in (.52, .60, 2.05, 2.16):
                    G.box("BoardRed", -.37, .37, -.02, .02, z, z + .035, "lr", .004)
                G.box("BoardRed", -.36, .36, -.03, .03, .78, 1.98, "", .006), G.box("BoardGreen" if k == 1 else "BoardRed", -.37, .37, -.038, .038, 1.90, 2.05, "", .004)
                G.box("Mortar", -.5, .5, -.12, .12, -.05, .075, "u", .02)
            pic(G, "栏%d" % k, -.31, .31, .84, 1.88, .037)
    for x, y, d in ((444.2, yc(444) - 6.25, 1), (561.8, yc(562) + 6.5, -1), (596, yc(596) - 6.4, 1)):
        bin3(m, x, y, d)
    x, y = 446.4, yc(446) + 6.75                         # 刻字的白石头
    nt.rock_lump(m, rng, x, y, 0, .62, 1.12) if hasattr(nt, "rock_lump") else boulder(m, x, y, .66, 1.15)
    put("BallA", 447.5, yc(447) + 7.7, .03, None, .78)
    x, y = 443.0, yc(443) + 7.35                         # 灰色配电箱，立在水泥墩上
    F.box("OldConcrete", x - .55, x + .55, y - .42, y + .42, -.1, .22, "u", .02), F.box("GateStoneD", x - .42, x + .42, y - .28, y + .28, .22, 1.62, "u", .012), F.box("GateStoneX", x - .47, x + .47, y - .33, y + .33, 1.62, 1.69, "", .01)
    for sg in (-1, 1):
        F.box("SteelGrey", x + sg * .02 - (.36 if sg < 0 else 0), x + sg * .02 + (.36 if sg > 0 else 0), y - .30, y - .28, .32, 1.52, "f", .004)


def boulder(m, x, y, r, h):
    """一块带层理的灰白石头，朝路的一面磨平了刻着红字（字看不清，做成浅刻的笔画）。"""
    U, V = np.meshgrid(np.linspace(0, 2 * math.pi, 57), np.linspace(-.5, math.pi / 2, 27))
    u, v = np.cos(U) * np.cos(V), np.sin(U) * np.cos(V)
    k = 1 + .16 * np.sin(2 * U + 1) + .10 * np.sin(3 * U + 2 * V) + .10 * nt.noise(u * 3 + 5, np.sin(V) * 3 + v, 1.0, 61) + .035 * nt.noise(u * 9, np.sin(V) * 9 + v * 5, 1.0, 62) + .030 * np.sin(np.sin(V) * 26 + 3 * u)
    P = np.dstack([x + r * k * u, y + .52 * r * k * v, h * np.clip(.42 + .60 * np.sin(V) * (1 + .12 * np.sin(3 * U)), -.05, None)])
    P[:, -1] = P[:, 0]
    N = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    N /= np.linalg.norm(N, axis=2)[..., None] + 1e-9
    N *= np.where((N * np.dstack([u, v, np.sin(V)])).sum(2)[..., None] < 0, -1, 1)
    m.grid("TaihuWhite", P, N, np.dstack([U * r, -V * h]))
    G = Frame(m, (x, y - .52 * r * 1.02), (1, 0), (0, -1))
    for i in range(5):
        for _ in range(4):
            spiral(m, G, -.34 + i * .17 + rng.uniform(-.03, .03), -.01, .60 + rng.uniform(-.06, .06), rng.uniform(.03, .06), rng.choice((-1, 1)), rng.uniform(.25, .6), rng.uniform(0, 6), "SignRed", .007)


def bin3(m, x, y, d):
    """不锈钢三联垃圾桶：黑、红、蓝三个门，侧面贴禁烟，边角磕瘪、门上有划痕。d：门朝 y 的哪边。"""
    G = Frame(m, (x, y), (d, 0), (0, d))
    G.box("BinSteel", -.66, .66, -.36, 0, .05, 1.06, "f", .012), G.box("BinSteel", -.69, .69, -.40, .05, 1.06, 1.10, "", .010), G.box("Dark", -.63, .63, -.30, -.03, .08, 1.04, "", 0)
    for s in (-.66, -.22, .22, .64):
        G.box("BinSteel", s - .0, s + .02, -.06, .012, .05, 1.06, "b", .004)
    for i in range(3):
        a, b = -.64 + i * .44, -.22 + i * .44
        G.box("BinSteel", a + .02, b, -.03, .008, .74, .79, "b", .004), G.box("BinSteel", a + .02, b, -.03, .008, 1.00, 1.06, "b", .004)
        G.box("Dark", a + .03, b - .01, -.20, -.12, .79, 1.0, "", 0)
    pic(G, "桶", -.62, .64, .10, .74, .0105)
    E = Frame(m, G.pt(-.66, 0, 0)[:2], G.vec(0, 1, 0)[:2], G.vec(-1, 0, 0)[:2])
    pic(E, "烟", -.30, -.08, .58, .92, .004)
    G.box("BinSteel", -.64, .64, -.33, -.02, 0, .05, "u", 0)
    for _ in range(4):
        p = G.pt(rng.uniform(-.9, .9), rng.uniform(.05, .5), 0)
        put("LitterA", p[0], p[1], .07, None, rng.uniform(.4, .8))


def plants():
    """两边香樟：一棵挨一棵、圆蓬蓬连成排，高低粗细不一，有两处是后补的小树；树之间是剪圆的球。东边再一片林子到操场。"""
    lamps = (447.4, 484.6, 522.0, 565.4, 601.6, 638.0)
    for sg in (-1, 1):
        x = 441.5 if sg < 0 else 449.8
        while x < 661:
            if CROSS[0] - 1.8 < x < CROSS[1] + 1.8:
                x = CROSS[1] + 2.1
            if min(abs(x - v) for v in lamps) < 1.0:
                x += 1.2
            q = rng.random()
            s = rng.uniform(.80, 1.02) if q > .07 else rng.uniform(.48, .62)
            put(str(rng.choice(["CampA", "CampB", "CampC"])), x, yc(x) + sg * (7.75 + rng.normal(0, .13)), .03, None, [s * rng.uniform(.92, 1.04), s * rng.uniform(.92, 1.04), s * rng.uniform(.96, 1.10)])
            e = x + rng.uniform(4.9, 6.3)
            if rng.random() < .8 and min(abs((x + e) / 2 - v) for v in lamps) > .9 and not CROSS[0] - 1.4 < (x + e) / 2 < CROSS[1] + 1.4:
                put("BallA" if rng.random() < .6 else "BallB", (x + e) / 2 + rng.normal(0, .3), yc(x) + sg * (7.35 + rng.normal(0, .15)), .03, None, rng.uniform(.62, 1.02))
            x = e
    for y, gap, kinds, lo, hi in ((36.0, 5.6, ("CampA", "CampB", "CampC"), .62, .85), (40.6, 5.9, ("CampA", "CampB", "CampC", "TreeB"), .85, 1.12), (45.4, 6.6, ("MetaA", "MetaB"), .72, 1.02)):
        x = 443.0 + rng.uniform(0, 3)
        while x < 664:
            if not CROSS[0] - 1.6 < x < CROSS[1] + 1.6 and rng.random() < .95:
                put(str(rng.choice(kinds)), x + rng.normal(0, .5), y + rng.normal(0, .45) + (.6 if y > 44 else 0), 0, None, rng.uniform(lo, hi))
            x += gap * rng.uniform(.85, 1.2)


def woods():
    """北墙根的林子（航拍）：路西边从北池一直密到墙，深绿；操场北头一排浅一点的柳和水杉，后面还有两排。"""
    for x, y0, y1, gap, kinds, lo, hi in ((665.4, -124, 6.5, 5.2, ("TreeB", "TreeD", "CampA", "CampB", "CampC"), .8, 1.15), (660.0, -122, 9.0, 5.6, ("CampA", "CampB", "CampC", "TreeD", "TreeB"), .85, 1.2), (654.2, -118, 9.0, 6.2, ("CampA", "TreeB", "TreeD", "MetaA"), .75, 1.15), (648.4, -112, 8.0, 7.4, ("CampB", "TreeB", "RoundA"), .7, 1.05),
                                         (665.6, 33.5, 146, 5.4, ("TreeD", "TreeB", "CampC", "MetaB"), .85, 1.2), (660.2, 52, 145, 5.8, ("WillowA", "WillowB", "CampA", "RoundA"), .75, 1.05), (654.8, 54, 143, 6.6, ("RoundA", "RoundB", "CampB"), .8, 1.15)):
        y = y0 + rng.uniform(0, 3)
        while y < y1:
            if rng.random() < .93:
                put(str(rng.choice(kinds)), x + rng.normal(0, .9), y + rng.normal(0, .6), 0, None, rng.uniform(lo, hi))
            y += gap * rng.uniform(.8, 1.25)
    for _ in range(150):
        x, y = rng.uniform(646, 667.5), rng.uniform(-122, 7) if rng.random() < .55 else rng.uniform(52, 145)
        put(str(rng.choice(["BallA", "BallB", "WeedB", "WeedA", "GrassC"])), x, y, 0, None, rng.uniform(.5, 1.1))


# ---------------------------------------------------------------- 门外：路口、人行道、徐福路
def outside(m):
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    g0, g1 = 6.0, 34.0                                   # 门前那段路口
    A, B = 682.0, 708.0                                  # 徐福路南边、北边
    Y0, Y1 = -190, 185
    m.quad("OutAsphalt", (XB + .4, g0, .064), (A, g0 - 5, .064), (A, g1 + 5, .064), (XB + .4, g1, .064), (0, 0, 1))
    m.quad("OutAsphalt", (A, Y0, .064), (B, Y0, .064), (B, Y1, .064), (A, Y1, .064), (0, 0, 1))
    ok = lambda x, y: A + .3 < x < B - .3 or (XB + .7 < x <= A + .3 and g0 + .6 < y < g1 - .6)  # noqa: E731
    z = lambda x: .064  # noqa: E731
    for a, b in ((Y0, g0 - 1.6), (g1 + 1.6, Y1)):        # 人行道灰砖、花坛
        F.box("SlabWalk", WALL + .3, 677.4, a, b, -.1, .16, "u", .015)
        nt.curb_line(m, rng, [(677.5, a), (677.5, b)], (-1, 0), .14, -.1, .20), nt.curb_line(m, rng, [(A - .02, a), (A - .02, b)], (-1, 0), .16, -.1, .20)
        F.box("SoilDry", 677.6, A - .2, a, b, -.1, .13, "u", 0)
        for _ in range(int((b - a) * .42)):
            r = rng.uniform(.25, .9)
            ag.stain(m, rng, "Silt", rng.uniform(WALL + 1.2, 676.4), rng.uniform(a + 1, b - 1), r, .1650, rng.uniform(.4, .9), rng.uniform(0, 3))
        for y in np.arange(a + 1, b - .5, .95):
            if rng.random() < .93 and abs(y + 26) > .6:
                put("ClipH" if rng.random() < .5 else "ClipI", 680.9, y, .11, 90 + rng.normal(0, 2), [.98, rng.uniform(.9, 1.2), rng.uniform(.75, 1.0)])
        for y in np.arange(a + 2.5, b, 6.2):
            if rng.random() < .85:
                put(str(rng.choice(["CampA", "CampB", "CampC", "TreeD"])), 679.2 + rng.normal(0, .2), y + rng.normal(0, .4), .1, None, rng.uniform(.62, .92))
        for _ in range(int((b - a) * 1.7)):
            put(str(rng.choice(["GrassA", "GrassC", "WeedA", "WeedB", "LitterA"])), rng.uniform(677.8, 681.6), rng.uniform(a, b), .12, None, rng.uniform(.5, 1.1))
    for x, w, mat, dash in ((A + .6, .15, "LineWhite", 0), (B - .6, .15, "LineWhite", 0), (694.75, .15, "LineYellow", 0), (695.25, .15, "LineYellow", 0), (688.4, .15, "LineWhite", 1), (701.6, .15, "LineWhite", 1)):
        for y in np.arange(Y0, Y1, 10.0 if dash else 6.0):
            if (g0 - 3 < y < g1 + 1 and x < 700) or 31 < y < 41.5 or rng.random() < .04:
                continue
            flat(m, mat if rng.random() < .6 or mat != "LineWhite" else "LineWorn", x - w / 2, x + w / 2, y, y + (4.0 if dash else 5.98), .064 + .0195)
    for i in range(9):                                   # 过门口的斑马线
        flat(m, "LineWorn" if rng.random() < .6 else "LineWhite", A + 3.2 + i * 2.35, A + 4.3 + i * 2.35, 37.5, 41.0, .064 + .0195)
    for _ in range(130):
        x, y = rng.uniform(A + 1.5, B - 1.5), rng.uniform(Y0 + 5, Y1 - 5)
        k = rng.random() < .6
        ag.stain(m, rng, "AsphaltDark" if k else "AsphaltDust", x, y, rng.uniform(.5, 1.9), .064 + (.0036 if k else .0072), rng.uniform(.25, .7), math.pi / 2 + rng.normal(0, .15))
    for i in range(150):                                 # 门前这块天天轧：深浅不匀、有油印，边角积沙长草
        x, y = rng.uniform(XB + 1.6, A - .5), rng.uniform(g0 + 1.2, g1 - 1.2)
        k = i % 3
        ag.stain(m, rng, ("AsphaltDark", "AsphaltDust", "OutAsphaltB")[k], x, y, rng.uniform(.35, 1.9), z(x) + (.0036, .0072, .0108)[k], rng.uniform(.3, .85), rng.uniform(0, 3))
    for x, y, lx, ly in ((671.8, 23.5, 2.4, 3.6), (675.5, 14.2, 3.2, 1.5), (679.2, 26.4, 1.6, 5.2), (673.4, 9.2, 2.6, 1.9)):
        ag.patch(m, rng, x, y, lx, ly, z(x) + .0144, rng.normal(0, .06))
    for _ in range(34):
        x = rng.uniform(XB + 1, A)
        ag.crack(m, rng, x, rng.uniform(g0 + 1, g1 - 1), rng.choice((-1, 1)) * math.pi / 2 + rng.normal(0, .5), rng.uniform(1, 4), z(x) + .0170, lambda x, y: XB + .9 < x < A and g0 + .8 < y < g1 - .8, .7)
    for _ in range(260):
        y = g0 - .6 + rng.exponential(.5) if rng.random() < .5 else g1 + .6 - rng.exponential(.5)
        put(str(rng.choice(["LitterA", "LitterB", "GrassC", "WeedA"], p=[.35, .3, .2, .15])), rng.uniform(XB + 1.4, A), y, .05, None, rng.uniform(.3, .8))
    for _ in range(46):
        x, y = rng.uniform(A + 1, B - 1), rng.uniform(-60, 95)
        ag.crack(m, rng, x, y, rng.uniform(0, 6.3), rng.uniform(1.5, 6), .064 + .0170, ok, .7)
    for x, y, lx, ly in ((686, -12, 2, 5), (699, 24, 1.6, 3.2), (690, 55, 2.4, 2.0), (704, 3, 1.5, 6.5)):
        ag.patch(m, rng, x, y, lx, ly, .064 + .0144, rng.normal(0, .03))
    # 路北：一段段长方形绿岛，中间是进出口；再过去是店门前的水泥地
    F.box("OldConcrete", B + 5.6, 720.2, Y0, Y1, -.1, .10, "u", .02)
    for y in np.arange(-186, 180, 23.0):
        a, b = y + rng.uniform(-.6, .6), y + 14.6 + rng.uniform(-.6, .6)
        F.box("Curb", B + .4, B + 5.2, a, b, -.1, .19, "u", .03), F.box("SoilDry", B + .58, B + 5.02, a + .18, b - .18, .1, .20, "u", 0)
        m.quad("OutAsphalt", (B, b, .064), (B + 5.6, b, .080), (B + 5.6, a + 23.6, .080), (B, a + 23.6, .064), (0, 0, 1))
        for q in np.arange(a + .7, b - .5, .95):
            for x in (B + 1.0, B + 4.6):
                put("ClipH" if rng.random() < .5 else "ClipI", x, q, .17, 90 + rng.normal(0, 2), [.98, 1.0, rng.uniform(.8, 1.05)])
        for q in np.arange(a + 2.4, b - 1, 4.4):
            if rng.random() < .9:
                put(str(rng.choice(["CampA", "CampB", "CampC", "TreeD", "RoundA"])), B + 2.8 + rng.normal(0, .3), q, .16, None, rng.uniform(.55, .85))
    m.quad("OutAsphalt", (B, Y0, .055), (B + 5.6, Y0, .066), (B + 5.6, Y1, .066), (B, Y1, .055), (0, 0, 1))


if __name__ == "__main__":
    m = Mesh()
    gate(m), road(m), beds(m), footpath(m), street_things(m), plants(), woods(), outside(m)
    m.save(ROOT / "generated" / "meshes" / "SM_NorthGate.glb")
    nt.dump(ROOT / "generated" / "instances_NorthGate.json", INST, 1929, None)
    ang, (ox, oy) = math.radians(3), c.to_world([(500, 1524)])[0]
    (ROOT / "generated" / "lamps_NorthGate.json").write_text(json.dumps([[float(ox + (x * math.cos(ang) - y * math.sin(ang)) * 100), float(oy + (x * math.sin(ang) + y * math.cos(ang)) * 100), z * 100, r * 100, i] for x, y, z, r, i in LAMPS]))
    print("北门", m.count(), sorted(m.d)), print({q: len(v) for q, v in INST.items()}, len(LAMPS))
