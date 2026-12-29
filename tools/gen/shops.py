"""食堂北边那栋两层白方砖楼（餐厅-2、美术馆、美术教育中心、新华书店、银行网点），和它跟食堂之间的两层外走廊房。

尺寸从抖音 2023 年初航拍 6 帧、2023-09 正面照 1 张联立反求（docs/校园资料.md），只在网页上看，没有下载。
西面、走廊房西面没有任何照片：只做素墙和落水管，不编门窗。
用法：python tools/gen/shops.py → SM_Shops.glb、instances_Shops.json
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "gen")]
import ageing as ag  # noqa: E402
import letters as lt  # noqa: E402
import natural as nt  # noqa: E402
import south_court as sc  # noqa: E402
from meshkit import Frame, Mesh  # noqa: E402

rng, m, INST = np.random.default_rng(3811), Mesh(), {}
sc.rng = np.random.default_rng(77)
TL, TD, TN, PK, BS, PW, GD = "SquareTile", "SquareTileD", "SquareTileN", "SquareTileT", "BaseTile", "PaintWhite", "GraniteDark"
GF, F2, ZR, ZT = .75, 5.3, 11.5, 12.1             # 一层地坪、二层楼面、屋面、女儿墙顶
XS, XN, XB, XE = 346.63, 367.8, 381.0, 398.2      # 南墙、圆头北边直墙、书店块南墙、北墙
YE, YB, YG, YW, YT = -93.05, -89.45, -95.5, -127.0, -120.5   # 入口墙（二层）、书店东墙、入口一层玻璃、西墙、西南露台边
UP = [(0, 1), (1, 1), (1, 0), (0, 0)]
W3 = Frame(m, (0, 0), (1, 0), (0, 1))
# 立面：s 就是本地坐标 x 或 y，朝外看字不反
E = lambda y: Frame(m, (0, y), (1, 0), (0, 1))    # noqa: E731
W = lambda y: Frame(m, (0, y), (1, 0), (0, -1))   # noqa: E731
S = lambda x: Frame(m, (x, 0), (0, 1), (-1, 0))   # noqa: E731
N = lambda x: Frame(m, (x, 0), (0, 1), (1, 0))    # noqa: E731
# 招牌拼图里每一块的位置（像素，2048 见方），画在 textures.py 的 shop_signs()
SIGN = {"book": (0, 0, 896, 2048), "art": (896, 0, 1152, 1616), "blue": (1152, 0, 1664, 256), "white": (1152, 256, 1664, 416), "red": (1152, 416, 1664, 736), "bank": (1152, 736, 1664, 1248), "room": (1152, 1248, 1664, 1504)}


def put(kind, x, y, z=0.0, yaw=None, s=1.0):
    INST.setdefault(kind, []).append((x, y, z, rng.uniform(0, 360) if yaw is None else yaw, s))


def flat(mat, x0, x1, y0, y1, z, up=1):
    m.quad(mat, (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), (0, 0, up))


def ring(mat, c, r0, r1, a0, a1, z, up=1, n=40):
    t = np.radians(np.linspace(a0, a1, n + 1))
    k = np.column_stack([np.cos(t), np.sin(t)])
    P = np.stack([np.c_[np.array(c) + k * r, np.full(n + 1, z)] for r in (r0, r1)])
    m.grid(mat, P, np.full(P.shape, [0, 0, float(up)]), P[..., [1, 0]])


def sign(F, key, s0, s1, z0, z1, o, t=.02, side="Alu"):
    a, b, c, d = (v / 2048 for v in SIGN[key])
    F.box(side, s0, s1, o, o + t, z0, z1, "f", .004)
    F.face("ShopSigns", s0, s1, z0, z1, o + t, [(a + 1e-3, d - 1e-3), (c - 1e-3, d - 1e-3), (c - 1e-3, b + 1e-3), (a + 1e-3, b + 1e-3)])


# ---------------------------------------------------------------- 墙
def wall(F, s0, s1, z0, z1, holes=(), depth=.16, o=0.0, mat=TL, par=False, base=.62, k=1.0):
    """方砖墙：墙脚三皮灰色大砖，上面白方砖；带水痕、换过的砖、掉砖。par 是上面有女儿墙：补里侧和顶面。"""
    H = list(holes)
    lo = [(q[0], q[1], max(q[2], z0), min(q[3], base)) for q in H if q[2] < base]
    if base > z0 + .05:
        F.wall(BS, s0, s1, z0, base, lo, depth, o + .012), F.m.quad(BS, F.pt(s0, o, base), F.pt(s1, o, base), F.pt(s1, o + .012, base), F.pt(s0, o + .012, base), (0, 0, 1)) if not lo else None
        ag.square_wall(F, rng, s0, s1, z0, base, lo, o + .012, ("BaseTileD", "BaseTile", "Mortar"), .11, .5)
    z = max(z0, base)
    hi = [(q[0], q[1], max(q[2], z), q[3]) for q in H if q[3] > z]
    F.wall(mat, s0, s1, z, z1, hi, depth, o)
    d = {TL: (TD, TN, "Mortar"), PK: ("SquareTileTD", PK, "Mortar")}[mat]
    ag.square_wall(F, rng, s0, s1, z, z1, hi, o, d, .11, k * .55)
    if par:
        m.quad(TD, F.pt(s0, o, z1), F.pt(s1, o, z1), F.pt(s1, o - .24, z1), F.pt(s0, o - .24, z1), (0, 0, 1))
        m.quad(TD, F.pt(s0, o - .24, ZR), F.pt(s1, o - .24, ZR), F.pt(s1, o - .24, z1), F.pt(s0, o - .24, z1), F.vec(0, -1, 0))
        for s in np.arange(s0 + rng.uniform(1.5, 3), s1 - 1, 6.2):         # 压顶上的裂口、溢水口
            F.box("Dark", s, s + .11, o - .01, o + .004, ZR - .12, ZR + .22, "b", 0), ag.run(F, rng, d[0], s + .055, ZR - .12, .16, rng.uniform(.5, 1.6), o + .0045)


def curtain(F, s0, s1, z0, z1, o, mat="Curtain", wave=.034):
    """真的有褶的窗帘。"""
    n = max(6, int((s1 - s0) / .035))
    s, f = np.linspace(s0, s1, n + 1), rng.uniform(13, 19)
    d = o + wave * np.sin(s * 2 * math.pi * f / 2.2 + 1.3 * np.sin(s * 3.1 + rng.uniform(0, 6))) + rng.normal(0, .004, n + 1)
    g = np.gradient(d, s)
    P = np.stack([np.array([F.pt(a, b, z) for a, b in zip(s, d)]) for z in (z0, z1)])
    Q = np.array([F.vec(-q, 1, 0) for q in g], float)
    Q /= np.linalg.norm(Q, axis=1)[:, None]
    m.grid(mat, P, np.stack([Q, Q]), np.stack([np.c_[s, np.full(n + 1, -z)] for z in (z0, z1)]))


def lite(F, s0, s1, z0, z1, cols, rows, o=-.12, frame="Alu", w=.06, cur=None, back=1.2, mat="Curtain", bars=False, inner=False, tilt=.005):
    """真的能看进去的窗：框、每块略歪的玻璃、后面的窗帘，再后面是暗的屋子。cols、rows 是分档位置或份数。"""
    C = np.linspace(s0, s1, cols + 1) if np.isscalar(cols) else np.asarray(cols, float)
    R = np.linspace(z0, z1, rows + 1) if np.isscalar(rows) else np.asarray(rows, float)
    for a, b in zip(C, C[1:]):
        for c, d in zip(R, R[1:]):
            n = np.array(F.vec(0, 1, 0), float) + rng.normal(0, tilt, 3)
            m.quad("ClearGlass", F.pt(a, o, c), F.pt(b, o, c), F.pt(b, o, d), F.pt(a, o, d), n)
    for i, s in enumerate(C):
        k = w * (1.35 if i in (0, len(C) - 1) else 1)
        F.box(frame, max(s - k / 2, s0), min(s + k / 2, s1), o - .05, o + .03, z0, z1, "ut", .006)
    for z in R:
        F.box(frame, s0, s1, o - .045, o + .035, max(z - w / 2, z0), min(z + w / 2, z1), "lr", .006)
    q = o - back
    F.box("RoomDark", s0 - .02, s1 + .02, q, o - .06, z0 - .01, z1 + .01, "f", 0) if False else None
    for A, B, nn in (((s0, q), (s1, q), (0, 1)), ((s0, q), (s0, o), (1, 0)), ((s1, q), (s1, o), (-1, 0))):
        m.quad("RoomDark", F.pt(*A, z0), F.pt(*B, z0), F.pt(*B, z1), F.pt(*A, z1), F.vec(*nn, 0))
    for z, u in ((z0 + .008, 1), (z1 - .008, -1)):
        m.quad("RoomGrey", F.pt(s0, q, z), F.pt(s1, q, z), F.pt(s1, o - .06, z), F.pt(s0, o - .06, z), (0, 0, u))
    for a, b in cur or ():
        curtain(F, s0 + (s1 - s0) * a, s0 + (s1 - s0) * b, z0 + .03, z1 - .10, o - .20, mat)
    if inner:                                             # 窗里面的白栏杆
        F.box(PW, s0, s1, o - .11, o - .085, z0 + .95, z0 + .985, "lr", 0), F.box(PW, s0, s1, o - .105, o - .09, z0 + .12, z0 + .145, "lr", 0)
        for s in np.arange(s0 + .1, s1, .125):
            F.box(PW, s - .008, s + .008, o - .106, o - .090, z0 + .14, z0 + .95, "ut", 0)
    if bars:
        for s in np.arange(s0 + .02, s1, .135):
            F.box("Steel", s - .008, s + .008, o + .13, o + .146, z0 - .05, z1 + .05, "", 0)
        for z in np.linspace(z0, z1, 9):
            F.box("Steel", s0 - .03, s1 + .03, o + .125, o + .15, z - .010, z + .010, "", 0)


def ac(F, s, z, o=0.0, drip=True):
    sc.ac_unit(F, s, z, o)
    if drip:
        ag.run(F, rng, TD, s + .1, z - .06, rng.uniform(.08, .22), rng.uniform(.7, 1.9), o + .0065)


def pipe(F, s, z0, z1, o=.09):
    p = F.pt(s, o, 0)
    m.cyl(PW, p[0], p[1], .055, z0 + .15, z1 - .25, n=12), F.box(PW, s - .13, s + .13, o - .085, o + .12, z1 - .28, z1, "", .02)
    for z in np.arange(z0 + .9 + rng.uniform(0, .5), z1 - .5, 1.85):
        m.cyl("PaintDirty", p[0], p[1], .066, z, z + .05, n=12, cap=True)
    m.tube(PW, [F.pt(s, o, z0 + .22), F.pt(s, o + .02, z0 + .1), F.pt(s, o + .16, z0 + .04)], .055, 8)


def steps(F, s0, s1, top, n, o, tread=.30, mat="StepStone"):
    """n 级台阶，从 o 往外往下。"""
    r = top / n
    for i in range(n):
        F.box(mat, s0, s1, o - .05, o + tread * (n - i), i * r if i else -.12, (i + 1) * r, "bulr" if i < n - 1 else "bulr", .012)
        F.box("StepEdge", s0, s1, o + tread * (n - i) - .001, o + tread * (n - i) + .012, (i + 1) * r - .035, (i + 1) * r + .004, "bulr", .004)


# ---------------------------------------------------------------- 圆头：一格格落地窗、白墩子
def drum(c, R, a0, a1, piers, z1g=4.1):
    """c 圆心、R 半径、a 角度（0 朝北、90 朝东）。二层落地窗挂灰蓝窗帘，一层玻璃退进去、外面细白柱。"""
    cx, cy = c
    n = int((a1 - a0) / 3)
    for z0, z1, r in ((z1g, F2, R - .14), (10.0, ZT, R)):
        m.cyl(TL, cx, cy, r, z0, z1, a0, a1, n)
    ring(PW, c, R - 1.56, R - .14, a0, a1, z1g, -1, n), ring(TD, c, R - .24, R, a0, a1, ZT, 1, n), m.cyl(TD, cx, cy, R - .24, ZR, ZT, a0, a1, n, inward=True)
    ring(TL, c, R - .35, R - .14, a0, a1, F2 + .002, 1, n), ring(TL, c, R - .4, R, a0, a1, 10.0, -1, n), ring("RoomGrey", c, R - 1.9, R - .2, a0, a1, F2 + .03, 1, n), ring("RoomGrey", c, R - 1.9, R - .2, a0, a1, 9.98, -1, n)
    m.cyl("RoomDark", cx, cy, R - 1.9, F2, 10.0, a0, a1, n)
    at = lambda a, r: (cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a)))   # noqa: E731
    ends = [a0, *piers, a1]
    hw = math.degrees(.30 / R)
    for i, p in enumerate(ends):                          # 墩子
        lo, hi = p - (hw if i else 0), p + (hw if i < len(ends) - 1 else 0)
        A, B = at(lo, R), at(hi, R)
        mid = math.radians((lo + hi) / 2)
        F = Frame(m, A, np.subtract(B, A), (math.cos(mid), math.sin(mid)))
        L = math.dist(A, B)
        F.box(TL, 0, L, -.50, -.01, z1g - .02, 10.0, "tb", .012), ag.square_wall(F, rng, 0, L, z1g, 10.0, (), -.01, (TD, TN, "Mortar"), .11, .7)
        x, y = at((lo + hi) / 2, R - .32)
        m.cyl(PW, x, y, .16, .40, z1g, n=18), m.cyl("PaintDirty", x, y, .17, .40, .52, n=18, cap=True)
    for i, (p, q) in enumerate(zip(ends, ends[1:])):      # 一格四扇
        lo, hi = p + (hw if i else 0), q - (hw if i < len(ends) - 2 else 0)
        T = np.linspace(lo, hi, 5)
        op = rng.integers(0, 4) if rng.random() < .6 else -1
        for j, (a, b) in enumerate(zip(T, T[1:])):
            A, B, mid = at(a, R - .27), at(b, R - .27), math.radians((a + b) / 2)
            F, L = Frame(m, A, np.subtract(B, A), (math.cos(mid), math.sin(mid))), math.dist(A, B)
            for c0, c1 in ((F2, 6.30), (6.30, 10.0)):
                nn = np.array(F.vec(0, 1, 0), float) + rng.normal(0, .004, 3)
                m.quad("ClearGlass", F.pt(0, 0, c0), F.pt(L, 0, c0), F.pt(L, 0, c1), F.pt(0, 0, c1), nn)
            for s in ((0, .035), (L - .035, L)):
                F.box("Alu", *s, -.05, .03, F2, 10.0, "ut", .005)
            for z in (F2 + .04, 6.30, 9.96):
                F.box("Alu", 0, L, -.05, .035, z - .035, z + .035, "lr", .005)
            F.box(PW, 0, L, -.16, -.135, 6.22, 6.255, "lr", 0)
            for s in np.arange(.08, L, .125):
                F.box(PW, s - .008, s + .008, -.155, -.139, F2 + .1, 6.22, "ut", 0)
            F.box("Pelmet", -.01, L + .01, -.42, -.20, 9.62, 9.96, "lrb", 0)
            u, v = (0, 1) if j != op else ((0, rng.uniform(.25, .6)) if rng.random() < .5 else (rng.uniform(.4, .75), 1))
            curtain(F, L * u, L * v, F2 + .05, 9.66, -.31, "CurtainBlue", .038)
        # 一层：退进 1.6 米的玻璃
        G = [at(a, R - 1.6) for a in np.linspace(p, q, 5)]
        for j, (A, B) in enumerate(zip(G, G[1:])):
            d = np.subtract(B, A)
            F, L = Frame(m, A, d, (d[1], -d[0]) if a1 < a0 else (np.add(A, B) / 2 - c)), math.dist(A, B)
            lite(F, 0, L, .40, z1g, 1, [.40, 1.35, 3.2, z1g], 0, "Alu", .06, [(0, 1)] if rng.random() < .55 else None, 1.0, "Curtain", False, False, .004)
    for a, sg in ((a0, 1), (a1, -1)):                      # 两头封口
        A, B, t = at(a, R - 1.9), at(a, R), math.radians(a)
        for z0, z1, mat in ((.40, z1g, TL), (F2, 10.0, "PanelWhite")):
            m.quad(mat, (*A, z0), (*B, z0), (*B, z1), (*A, z1), (-math.sin(t) * sg, math.cos(t) * sg, 0))
    ring("StepStone", c, R - 1.56, R + .02, a0, a1, .40, 1, n), m.cyl(BS, cx, cy, R + .02, -.1, .40, a0, a1, n)
    for a in np.arange(a0 + 2, a1 - 2, 3.1):               # 弧墙上的水痕
        for z in (ZT, F2):
            if rng.random() < .62:
                b = a + rng.uniform(-1, 1)
                if z == F2 and any(abs(b - p) < hw + .8 for p in ends):
                    continue
                x, y = at(b, R if z == ZT else R - .14)
                q = math.atan2(y - cy, x - cx)
                F = Frame(m, (x, y), (-math.sin(q), math.cos(q)), (math.cos(q), math.sin(q)))
                ag.run(F, rng, TD, 0, z - .01, rng.uniform(.05, .22), min(rng.gamma(2, .42) + .2, 1.95 if z == ZT else 1.1), .008)
    for a in np.arange(a0 + 12, a1 - 6, 24.7):
        x, y = at(a, R)
        q = math.radians(a)
        F = Frame(m, (x, y), (-math.sin(q), math.cos(q)), (math.cos(q), math.sin(q)))
        F.box("Dark", -.055, .055, -.01, .008, 11.35, 11.72, "b", 0)


CS, RS, AS = (357.2, -84.0), 11.0, (16.0, 164.0)
CN, RN, AN = (402.1, -100.2), 10.3, (-111.6, 90.0)


def south_block():
    drum(CS, RS, *AS, (41, 65, 90, 115, 139))
    # 朝北的直墙：没有窗，一根落水管（正面照左边那面大白墙）
    F = N(XN)
    wall(F, YE, -80.97, 0, ZT, par=True, k=1.2), pipe(F, -82.3, .1, 11.75)
    for y in (-83.0, -85.1):
        W3.box(PW, XN - .30, XN + .015, y - .45, y + .45, ZT + .02, ZT + .72, "", .02), F.face("AC", y - .45, y + .45, ZT + .02, ZT + .72, .023, UP), W3.box("Rust", XN - .34, XN + .06, y - .36, y - .30, ZT, ZT + .02, "u", 0), W3.box("Rust", XN - .34, XN + .06, y + .30, y + .36, ZT, ZT + .02, "u", 0)
        m.tube("RailGrey", [F.pt(y + .1, .03, ZT + .1), F.pt(y + .02, .03, 11.2), F.pt(y - .15, .03, 10.4), F.pt(y - .55, .03, 10.1), F.pt(y - .8, .03, 10.6), F.pt(y - .85, .02, 11.6)], .012, 5)
    F.box("SteelGrey", -92.6, -82.6, .02, .035, 3.42, 3.445, "", 0)   # 墙上拉的一根线
    wall(F, YG, YE, 0, 5.75, k=.7)                                   # 门廊里面那一截
    # 朝南：走廊房以西
    F = S(XS)
    win = [(-119.1, -115.3, 6.3, 9.5), (-112.05, -108.6, 6.3, 9.5), (-105.0, -103.6, 6.3, 9.5)]
    low = [(-125.5, -122.3, 2.8, 4.1), (-119.1, -115.5, 2.8, 4.1)]
    wall(F, YT, -103.5, 0, ZT, [*win, low[1]], par=True)
    for a, b, c, d in win:
        lite(F, a, b, c, d, 4, [c, d - .95, d], -.12, "Alu", .055, [(0, .5), (.5, 1)], mat="BlindWhite", bars=True)
        F.box("CapDirty", a - .06, b + .06, -.02, .07, c - .07, c, "b", .01)
    for a, b, c, d in low:
        lite(F, a, b, c, d, 4, 1, -.12, "Alu", .05, None, bars=True)
    ac(F, -118.4, 5.42), ac(F, -109.0, 5.5), ac(F, -119.75, 3.1), ac(F, -114.85, 3.1), pipe(F, -107.4, .1, 11.4), pipe(F, -120.0, 6.0, 11.4)
    # 西南角低一层，上面是露台
    wall(F, YW, YT, 0, 5.95, [low[0]]), F.box("CapDirty", YW, YT, -.24, .02, 5.95, 6.03, "", .01), m.quad(TD, F.pt(YW, -.24, 5.6), F.pt(YT, -.24, 5.6), F.pt(YT, -.24, 5.96), F.pt(YW, -.24, 5.96), F.vec(0, -1, 0))
    for y in (YW + .15, -124.6, YT - .15):                # 露台边上的白框架
        W3.box("PanelWhite", XS + .02, XS + .26, y - .12, y + .12, 6.03, 7.35, "ut", .012)
    W3.box("PanelWhite", XS, XS + .28, YW + .03, YT, 7.35, 7.62, "", .014), W3.box("PanelWhite", XS + .28, 360.6, YW + .03, YW + .27, 7.35, 7.62, "", .014)
    for x in (351.5, 356.0, 360.4):
        W3.box("PanelWhite", x - .12, x + .12, YW + .03, YW + .27, 6.03, 7.35, "ut", .012)
    flat("RoofShopD", XS + .2, 360.6, YW + .2, YT, 5.62)
    G = W(YT)
    wall(G, XS, 360.6, 5.6, ZT, par=True), wall(S(360.6), YW, YT, 5.6, ZT, par=True)
    # 墙根一条橙红窄披檐，外面一道矮围墙
    for a, b in ((YW, -121.6), (-121.4, -117.2), (-117.0, -113.0)):
        m.quad("AwningOrange" if a > -122 else "AwningOld", F.pt(a, 0, 2.62), F.pt(b, 0, 2.62), F.pt(b, .85, 2.36), F.pt(a, .85, 2.36), F.vec(0, .3, 1)), m.quad("Rust", F.pt(a, 0, 2.60), F.pt(b, 0, 2.60), F.pt(b, .85, 2.34), F.pt(a, .85, 2.34), F.vec(0, -.3, -1))
        F.box("AwningOrange" if a > -122 else "AwningOld", a, b, .835, .86, 2.26, 2.37, "", .004)
        for s in np.arange(a + .4, b, 1.35):
            m.tube("Rust", [F.pt(s, .02, 2.05), F.pt(s, .78, 2.34)], .016, 5)
    G = S(342.0)
    G.box("OldConcrete", YW - .5, -105.2, -.12, .12, -.1, 1.9, "u", .02), G.box("CapStone", YW - .55, -105.15, -.16, .16, 1.9, 1.99, "", .02)
    ag.weather(G, rng, YW - .4, -105.3, .02, 1.88, (), .12, "OldConcreteD", None, "Mortar", 1.6)
    # 二层挑台、挑台后面的褐框大窗、下面的过道
    a, b = -94.35, -86.9
    F.wall(TL, a, -80.97, 4.6, ZT, [(a + .1, -90.0, 5.95, 9.1)], .16), ag.square_wall(F, rng, a, -80.97, 4.6, ZT, [(a + .1, -90.0, 5.95, 9.1)], 0, (TD, TN, "Mortar"), .11, 1.0)
    m.quad(TD, F.pt(a, 0, ZT), F.pt(-80.97, 0, ZT), F.pt(-80.97, -.24, ZT), F.pt(a, -.24, ZT), (0, 0, 1)), m.quad(TD, F.pt(a, -.24, ZR), F.pt(-80.97, -.24, ZR), F.pt(-80.97, -.24, ZT), F.pt(a, -.24, ZT), F.vec(0, -1, 0))
    lite(F, a + .1, -90.0, 5.95, 9.1, 3, [5.95, 8.2, 9.1], -.10, "WineFrame", .09, [(0, .3)], mat="Curtain")
    wall(F, b, -80.97, 0, 4.6)
    F.box(TL, a, b, -.2, XS - 344.6, 4.9, 5.3, "", .012), F.box("CapStone", a, b, 0, XS - 344.6 + .02, 5.3, 5.33, "ub", .006), F.box("PaintDirty", a + .05, b - .02, 0, XS - 344.62, 4.89, 4.9, "tblrf", 0)
    P = [(a + .15, XS - 344.66), (b - .04, XS - 344.66)]
    sc.rail(F, P, 5.33, 1.0, .13)
    for s in np.linspace(a + .3, b - .3, 4):
        x, y, _ = F.pt(s, 1.85, 0)
        m.cyl(PW, x, y, .085, .1, 4.9, n=14), m.cyl("PaintDirty", x, y, .095, .1, .35, n=14, cap=True)
    # 过道里面：退进 2.6 米的墙，一扇褐色门
    G = S(XS + 2.6)
    G.wall("PanelWhite", a, b, .1, 4.6, [(-91.9, -89.9, .12, 2.6)], .12), ag.weather(G, rng, a + .1, b - .1, .12, 4.5, [(-91.9, -89.9, .12, 2.6)], 0, "PanelWhiteD", None, "Mortar", .5)
    G.box("DoorRust", -91.9, -89.9, -.10, -.05, .12, 2.6, "b", .006), G.box("Dark", -90.91, -90.89, -.05, -.044, .14, 2.58, "b", 0)
    flat("StepStone", XS, XS + 2.6, a, b, .11), flat(PW, XS, XS + 2.6, a, b, 4.6, -1)
    for y, o in ((a, 1), (b, -1)):
        m.quad("PanelWhite", (XS, y, .1), (XS + 2.6, y, .1), (XS + 2.6, y, 4.6), (XS, y, 4.6), (0, o, 0))


def museum():
    """穆家善美术馆的立柱：朝南的肉粉色端面上贴字，两侧白方砖。"""
    x0, y0, y1, zt = 340.3, -86.9, -83.35, 13.5
    F = S(x0)
    wall(F, y0, y1, 0, zt, mat=PK)
    m.quad(TD, F.pt(y0, 0, zt), F.pt(y1, 0, zt), F.pt(y1, -.24, zt), F.pt(y0, -.24, zt), (0, 0, 1)), m.quad(TD, F.pt(y0, -.24, zt - .6), F.pt(y1, -.24, zt - .6), F.pt(y1, -.24, zt), F.pt(y0, -.24, zt), F.vec(0, -1, 0))
    for i, ch in enumerate("穆家善美术馆"):
        lt.put(F, "Dark", ch, -84.42 + rng.normal(0, .02), 11.35 - 1.16 * i, 1.12, .012, .05, "STXINGKA.TTF")
    for t, z in (("Mu Jiashan", 11.75), ("Museum", 11.28), ("of Art", 10.81)):
        for i, ch in enumerate(t):
            lt.put(F, "Dark", ch, -86.62 + .155 * i, z, .36, .012, .03, "timesbd.ttf")
    F.box("Red", -86.35, -86.12, .01, .018, 9.55, 9.78, "b", 0)
    for i in range(5):
        F.box("Dark", -86.33, -86.33 + rng.uniform(.12, .2), .01, .016, 10.28 - .12 * i, 10.33 - .12 * i, "b", 0)
    hs = [(341.3, 342.7, 5.25, 9.9), (341.3, 342.7, 1.0, 4.6)]
    G = E(y1)
    wall(G, x0, XS, 0, zt, hs)
    for h in hs:
        lite(G, *h, 2, 3 if h[2] > 5 else 2, -.12, "MullDark", .055, None)
    wall(W(y0), x0, 344.6, 0, zt), wall(W(y0), 344.6, XS, 5.3, zt, base=0), wall(N(XS + .02), y0, y1, ZT, zt, base=0), wall(W(y0), 344.6, XS, 0, 4.9)
    flat("RoofShopD", x0 + .2, XS, y0 + .2, y1 - .2, zt - .6), pipe(E(y1), XS - .25, .1, 11.4)
    m.quad(TD, (XS, y0, zt), (XS, y1, zt), (XS - .24, y1, zt), (XS - .24, y0, zt), (0, 0, 1)), m.quad(TD, (XS - .24, y0, zt - .6), (XS - .24, y1, zt - .6), (XS - .24, y1, zt), (XS - .24, y0, zt), (-1, 0, 0))
    for x in (y0, y1):
        m.quad(TD, (x0, x, zt), (XS, x, zt), (XS, x - .24 * np.sign(x + 85.1), zt), (x0, x - .24 * np.sign(x + 85.1), zt), (0, 0, 1))
        m.quad(TD, (x0, x - .24 * np.sign(x + 85.1), zt - .6), (XS, x - .24 * np.sign(x + 85.1), zt - .6), (XS, x - .24 * np.sign(x + 85.1), zt), (x0, x - .24 * np.sign(x + 85.1), zt), (0, -np.sign(x + 85.1), 0))


# ---------------------------------------------------------------- 正门：美术教育中心
def entrance():
    F = E(YE)
    H = [(368.66, 370.04), (371.40, 372.80), (373.76, 375.16), (376.10, 377.50), (378.83, 380.20)]
    H = [(a, b, 6.3, 9.62) for a, b in H]
    wall(F, XN, XB, 5.2, ZT, H, base=0, par=True, k=1.2)
    for i, h in enumerate(H):
        cur = [[(0, .1), (.88, 1)], [(.0, .42)], [(.5, 1)], [(0, .47), (.5, 1)], [(0, .4)]][i]
        lite(F, *h, 2, [6.3, 8.26, 9.62], -.11, "Alu", .055, cur, bars=i == 4)
        F.box("CapDirty", h[0] - .05, h[1] + .05, -.02, .06, 6.22, 6.3, "b", .01)
    for a, b in ((370.75, 371.15), (377.65, 378.05)):      # 两条微微凸出来的方砖壁柱
        F.box(TL, a, b, 0, .035, 5.2, 11.3, "bu", .006)
    ac(F, 369.4, 5.35), ac(F, 375.6, 5.32), ac(F, 378.2, 5.35)
    # 一层退进去：挑出来那截的底边包浅灰铝板，下面是门廊
    F.box("AluPanel", XN, XB, -.14, .03, 4.6, 5.2, "lrb", .01)
    for x in np.arange(XN + .95, XB, .95):
        F.box("Dark", x - .008, x + .008, .03, .033, 4.6, 5.2, "b", 0)
    for x in rng.uniform(XN + .3, XB - .3, 9):
        ag.run(F, rng, "AluPanelD", x, 5.19, rng.uniform(.08, .3), rng.uniform(.25, .55), .036)
    flat("AluPanelD", XN, XB, YG - .1, YE - .14, 4.6, -1)
    for x in (369.4, 379.4):
        F.box("Lamp", x - .6, x + .6, -1.3, -1.15, 4.57, 4.6, "t", 0)
    G = E(YG)
    d0, d1 = 371.55, 377.40
    hw = [(368.15, 370.85, 1.0, 4.4), (378.05, 380.78, 1.0, 4.4)]
    G.wall(TL, XN, XB, GF, 4.6, [*hw, (d0, d1, GF, 4.5)], .14), ag.square_wall(G, rng, XN, XB, GF, 4.6, [*hw, (d0, d1, GF, 4.5)], 0, (TD, TN, "Mortar"), .11, 1.0)
    for i, h in enumerate(hw):
        lite(G, *h, 3, [1.0, 2.25, 3.52, 4.4], -.10, "Alu", .07, [(.25, .4)] if i else [(.33, .62)], inner=True)
    # 金框玻璃门：中间四扇门，门后黑帘；上面三块亮子，一条金横梁
    zb = 2.80
    lite(G, d0, d1, zb, 4.5, [d0, 373.42, 375.38, d1], 1, -.12, "GoldG3", .09, None, 2.0)
    P = [d0, 372.62, 374.45, 376.30, d1]
    lite(G, d0, d1, GF, zb, P, 1, -.12, "GoldG3", .045, [(.22, .98)], 2.0, "CurtainBlack")
    G.box("GoldG3", d0 - .02, d1 + .02, -.17, .03, zb - .09, zb + .10, "lr", .012), G.box("GoldG3", d0, d1, -.16, -.02, GF, GF + .16, "lru", .01)
    for s in (372.54, 372.72, 374.37, 374.54, 376.22, 376.40):  # 竖着的金色长拉手
        m.tube("GoldG3", [G.pt(s, -.11, GF + .42), G.pt(s, -.05, GF + .46), G.pt(s, -.05, GF + 1.62), G.pt(s, -.11, GF + 1.66)], .018, 8)
    for s in (371.98, 376.86):                             # 圆的蓝白贴
        x, y, _ = G.pt(s, -.10, 0)
        a = np.linspace(0, 2 * math.pi, 25)
        for mat, r, o in ((PW, .15, -.112), ("PanelBlue", .125, -.106), (PW, .07, -.100)):
            q = [G.pt(s + r * math.cos(t), o, 2.02 + r * math.sin(t)) for t in a]
            t = np.array([[G.pt(s, o, 2.02), u, v] for u, v in zip(q, q[1:])])
            m.tris(mat, t, np.full(t.shape, G.vec(0, 1, 0), float), t[..., [0, 2]])
    sign(G, "red", 375.55, 376.55, 2.98, 3.52, -.10, .012)
    for a, b in ((d0 - .52, d0 - .06), (d1 + .06, d1 + .52)):   # 门两边包着的红褐石头，挂小牌
        G.box("PillarStone", a, b, 0, .06, GF, 4.5, "b", .01), sign(G, "white", a + .06, b - .06, 2.72, 2.90, .06, .012), sign(G, "white", a + .14, b - .1, 1.95, 2.08, .06, .012)
    # 地坪、五级台阶（两墙之间通长）
    O = E(-91.8)
    steps(O, XN, XB, GF, 5, 0), flat("StepStone", XN, XB, YG + .002, -91.8, GF - .002)
    for x in np.arange(XN + 1.2, XB, 1.2):
        W3.box("Mortar", x - .004, x + .004, YG, -91.82, GF - .01, GF + .006, "u", 0)
    # 雨篷
    y0, x1, zs = -86.72, 382.98, 5.75
    W3.box("CanopyTop", XN, x1, YE, y0 - .02, zs + .02, 6.02, "lb", .01)
    flat("AluPanel", XN + .01, x1 - .01, YE + .03, y0 - .25, zs - .003, -1)
    C = E(y0)
    C.box("BoardGreen", XN, x1 + .02, -.22, .10, 5.15, 6.3, "l", .012), C.box("SteelGrey", XN, x1 + .03, -.24, .115, 6.3, 6.34, "", .006), C.box("AluPanelD", XN, x1, -.22, .09, 5.12, 5.15, "tlr", 0)
    for x in np.arange(XN + 2.44, x1, 2.44):               # 铝塑板拼缝
        C.box("Dark", x - .004, x + .004, .1, .1025, 5.16, 6.29, "b", 0)
    for x in rng.uniform(XN + .4, x1 - .3, 14):
        ag.run(C, rng, "BoardGreenD", x, 6.28, rng.uniform(.04, .16), rng.uniform(.25, .9), .107)
    lt.line(C, "PaintWhite", "滨海湿地生物教育课程基地", 369.72, 380.35, 5.70, .98, o=.13, thick=.05, font="STXINGKA.TTF", side="Alu")
    K = N(x1)                                              # 北头侧板是肉色的
    K.box("PeachPanel", YB, y0, -.05, .03, 5.15, 6.3, "", .01), ag.weather(K, rng, YB + .1, y0 - .1, 5.17, 6.28, (), .03, "RoofShopD", None, None, 2.4, cracks=False)
    for _ in range(26):                                    # 篷顶积灰、水渍
        ag.stain(m, rng, str(rng.choice(["RoofShopD", "Silt", "RoofPale"])), rng.uniform(XN + 1.3, x1 - 1.3), rng.uniform(YE + 1.2, y0 - 1.3), rng.uniform(.3, 1.0), 6.03 + .0065 * (_ % 3), rng.uniform(.3, .8), rng.uniform(0, 3))
    # 两根柱之间低一截的吊顶
    a, b, z = 371.25, 377.35, 4.55
    W3.box("AluPanel", a, b, YE + .03, -87.86, z, zs - .005, "tub", .012), flat("AluPanel", a, b, YE + .04, -87.86, z, -1)
    for x in np.arange(a + .95, b - .2, .95):
        W3.box("Dark", x - .007, x + .007, YE + .03, -87.853, z - .004, z + .01, "t", 0), E(-87.86).box("Dark", x - .007, x + .007, 0, .004, z, zs - .01, "b", 0)
    for y in np.arange(-92.2, -87.9, .95):
        W3.box("Dark", a, b, y - .007, y + .007, z - .003, z + .01, "t", 0)
    W3.box("AluPanelD", 373.7, 374.9, -90.6, -90.3, z - .012, z, "t", 0)
    for k in range(9):
        W3.box("Alu", 373.72, 374.88, -90.585 + .033 * k, -90.572 + .033 * k, z - .022, z - .012, "t", 0)
    # 四根红褐花岗石方柱
    for x, y, zt, p in ((371.45, -86.95, zs, .47), (377.15, -87.2, zs, .47), (371.45, -90.05, z, .36), (377.2, -90.35, z, .36)):
        W3.box("PillarStone", x - .275, x + .275, y - .275, y + .275, p, zt, "ut", .012), W3.box(GD, x - .31, x + .31, y - .31, y + .31, 0, p, "u", .014)
        for q in np.arange(p + .82, zt, .82):
            W3.box("Mortar", x - .2765, x + .2765, y - .2765, y + .2765, q - .002, q + .002, "ut", 0)
    A, B = E(-86.95 + .275), E(-87.2 + .275)
    sign(A, "blue", 371.25, 371.65, 2.02, 2.24, .002), sign(A, "white", 371.2, 371.67, 1.32, 1.46, .002), sign(B, "art", 376.98, 377.36, .82, 3.22, .002, .03)
    J = E(-90.35 + .275)
    sign(J, "white", 377.12, 377.32, 2.02, 2.11, .002, .01), sign(E(-90.05 + .275), "white", 371.38, 371.55, 2.05, 2.16, .002, .01)
    # 右边侧墙上的红告示和白箱子、左边的摄像头和挂线
    Q = S(XB)
    wall(Q, YG, YB, 0, 5.75, k=.9)
    wall(Q, YE, YB, 5.75, ZT, base=0, par=True, k=1.1)
    sign(Q, "red", -94.7, -94.1, 1.85, 2.45, .002), Q.box("Alu", -93.95, -93.6, 0, .12, 1.7, 2.6, "b", .012), Q.box("Dark", -93.88, -93.67, .12, .125, 2.2, 2.45, "b", 0)
    L = N(XN)
    m.tube("RailGrey", [L.pt(-94.6 + .1 * math.sin(t * 5), .02, 4.2 - t * 2.6) for t in np.linspace(0, 1, 14)], .008, 5)
    for x, y, d in ((XN + .15, -93.0, 1), (XB - .15, -93.0, -1)):
        m.tube(PW, [(x, y, 4.55), (x, y, 4.35)], .015, 6), m.tube(PW, [(x - .05 * d, y, 4.34), (x + .16 * d, y + .16, 4.28)], .042, 10)


# ---------------------------------------------------------------- 新华书店
def bookshop():
    F = E(YB)
    hi = [(384.72, 387.70, 6.47, 9.86), (388.35, 394.65, 6.47, 9.86), (395.20, 398.10, 6.47, 9.86)]
    d1, d2 = (384.80, 387.85, GF, 4.5), (388.42, 391.25, GF, 4.5)
    bk = (391.6, 398.0, GF, 5.2)
    wall(F, XB, XE, 0, ZT, [*hi, d1, d2, bk], par=True, k=1.35)
    R = [6.47, 7.59, 8.73, 9.86]
    lite(F, *hi[0], 3, R, -.12, "Alu", .06, [(.5, .98)], inner=True, back=2.4)
    lite(F, *hi[1], [388.35, 389.33, 390.33, 390.45, 391.45, 392.5, 392.62, 393.6, 394.65], R, -.12, "Alu", .06, [(.0, .47), (.52, .60), (.66, .74), (.83, .98)], inner=True, back=2.4)
    lite(F, *hi[2], 3, R, -.12, "Alu", .06, [(.4, .95)], inner=True, back=2.4)
    F.box("SportGreen" if False else "PanelBlue", 393.6, 394.5, -.6, -.55, 6.5, 7.9, "b", 0)     # 窗里那块蓝布
    for h in hi:
        F.box("Alu", h[0], h[1], -.10, .03, h[2] - .05, h[2] + .006, "b", .008)
    # 立体字
    for mat, k in (("GoldPale", "@phoenix_gold"), ("SignRed", "@phoenix_red")):
        lt.put(F, mat, k, 382.52, 11.13, 1.38, .03, .05)
    for ch, x in zip("新華書店", (383.90, 385.32, 386.78, 388.22)):
        lt.put(F, "SignRed", ch, x, 11.12, 1.30, .03, .06, "FZSTK.TTF")
    lt.line(F, "SignRed", "赣榆高级中学校园书店", 389.80, 397.30, 11.22, .66, o=.03, thick=.05, font="msyhbd.ttc")
    for x in np.arange(382.2, 397.5, .33):                 # 字脚下淌的锈水
        if rng.random() < .5:
            ag.run(F, rng, TD, x + rng.uniform(-.1, .1), 10.75 + rng.uniform(-.2, .1), rng.uniform(.04, .16), rng.uniform(.25, .9 if x > 384 else 2.6), .008)
    for x in (383.35, 386.6, 389.34, 392.23, 395.32):       # 女儿墙顶上照字的黑射灯
        m.tube("RailBlack", [F.pt(x, -.12, ZT), F.pt(x, -.12, ZT + .16), F.pt(x, .16, ZT + .22)], .014, 5), F.box("RailBlack", x - .16, x + .16, .05, .26, ZT + .17, ZT + .29, "", .015)
    ac(F, 382.5, 6.95), ac(F, 383.75, .42, drip=False), m.tube(PW, [F.pt(382.2, .03, .92), F.pt(382.35, .05, .62), F.pt(382.75, .06, .45), F.pt(383.3, .12, .55)], .02, 6)
    sign(F, "book", 381.15, 383.05, .95, 5.30, .03, .05)
    # 两个店门：深灰框，玻璃后面白百叶、白帘；左扇开着
    for (a, b, c, d), J in ((d1, (385.22, 386.30, 387.38)), (d2, (388.72, 389.75, 390.78))):
        fr = "MullDark"
        T = [a, J[0], J[2], b]
        lite(F, a, b, 3.33, d, T, 1, -.10, fr, .075, None, 1.6), lite(F, a, J[0], c, 3.33, 1, 1, -.10, fr, .075, [(0, 1)], 1.6, "BlindWhite"), lite(F, J[2], b, c, 3.33, 1, 1, -.10, fr, .075, [(0, 1)], 1.6, "BlindWhite")
        for z in np.arange(3.40, d - .05, .045):           # 亮子后面的横百叶
            F.box("BlindWhite", J[0] + .05, J[2] - .05, -.24, -.215, z, z + .036, "lrb", 0)
        lite(F, J[1], J[2], c, 3.33, 1, 1, -.10, fr, .085, [(0, 1)], 1.6, "BlindWhite")
        for A, B, nn in (((J[0], -1.7), (J[1], -1.7), (0, 1)), ((J[0], -1.7), (J[0], -.1), (1, 0))):
            m.quad("RoomDark", F.pt(*A, c), F.pt(*B, c), F.pt(*B, 3.33), F.pt(*A, 3.33), F.vec(*nn, 0))
        flat("StepStone", J[0], J[1], YB - 1.7, YB - .08, c + .01), curtain(F, J[0] + .1, J[1], c + .05, 3.3, -1.3, "BlindWhite")
        t = math.radians(rng.uniform(52, 66))              # 往外开的那扇
        D = Frame(m, F.pt(J[0] + .04, -.07, 0)[:2], F.vec(math.cos(t), math.sin(t), 0)[:2], F.vec(-math.sin(t), math.cos(t), 0)[:2])
        L = J[1] - J[0] - .05
        m.quad("ClearGlass", D.pt(0, 0, c + .03), D.pt(L, 0, c + .03), D.pt(L, 0, 3.27), D.pt(0, 0, 3.27), D.vec(0, 1, 0)), m.quad("ClearGlass", D.pt(0, -.01, c + .03), D.pt(L, -.01, c + .03), D.pt(L, -.01, 3.27), D.pt(0, -.01, 3.27), D.vec(0, -1, 0))
        for p in ((0, .085), (L - .085, L)):
            D.box(fr, *p, -.03, .03, c + .03, 3.27, "", .006)
        for z in (c + .03, 3.18):
            D.box(fr, .08, L - .08, -.03, .03, z, z + .09, "lr", .006)
        for o in (-.07, .07):
            m.tube("Dark", [D.pt(L - .14, o, c + .5), D.pt(L - .14, o, c + 1.75)], .017, 8)
        m.tube("Dark", [F.pt(J[1] + .14, -.02, c + .5), F.pt(J[1] + .14, -.02, c + 1.75)], .017, 8)
    for x, z in ((384.42, 4.13), (384.42, 3.30), (388.13, 4.13), (388.13, 3.30)):   # 出口
        lt.put(F, "SignRed", "出" if z > 4 else "口", x, z, .50 if z > 4 else .58, .012, .012, "msyhbd.ttc")
    m.tube("SteelGrey", [F.pt(384.10, 0, 4.02), F.pt(384.10, .16, 4.05)], .015, 6), F.box("SteelGrey", 383.98, 384.22, .12, .42, 3.94, 4.04, "", .02)
    # 阳光板雨棚：深灰框，铁支架
    a, b = 383.65, 391.15
    prof = [(0, 5.12), (.35, 5.13), (.75, 5.09), (1.05, 5.00), (1.22, 4.90)]
    for (o0, z0), (o1, z1) in zip(prof, prof[1:]):
        for u, q in ((1, .008), (-1, 0)):
            m.quad("PolySheet", F.pt(a, o0, z0 + q), F.pt(b, o0, z0 + q), F.pt(b, o1, z1 + q), F.pt(a, o1, z1 + q), np.multiply(F.vec(0, (z0 - z1) / (o1 - o0), 1), u))
    for x in np.linspace(a, b, 9):
        m.tube("MullDark", [F.pt(x, o, z + .015) for o, z in prof], .018, 6)
    m.tube("MullDark", [F.pt(a, 1.22, 4.90), F.pt(b, 1.22, 4.90)], .026, 6), m.tube("MullDark", [F.pt(a, .02, 5.12), F.pt(b, .02, 5.12)], .026, 6)
    for x in (384.55, 387.05, 389.35, 390.9):
        m.tube("MullDark", [F.pt(x, .02, 5.09), F.pt(x, .02, 4.55)], .02, 6), m.tube("MullDark", [F.pt(x, .02, 4.62), F.pt(x, 1.08, 4.94)], .02, 6)
    # 门前平台、五级台阶、左头的灰砖矮墙和不锈钢栏杆
    p0, p1, yf = 384.72, XE, -87.0
    steps(E(yf), p0, p1, GF, 5, 0), flat("StepStone", p0, p1, YB + .002, yf, GF - .002)
    W3.box("BaseTile", 384.4, 384.72, YB, -85.62, -.1, .98, "ub", .01), W3.box("CapStone", 384.37, 384.75, YB, -85.58, .98, 1.03, "b", .008)
    ag.square_wall(S(384.4), rng, YB, -85.62, 0, .98, (), 0, ("BaseTileD", "BaseTile", "Mortar"), .11, .8)
    G = S(384.56)
    for y in (-89.3, -88.05, -86.8, -85.75):
        m.tube("Steel", [(384.56, y, 1.03), (384.56, y, 1.93)], .024, 8)
    m.tube("Steel", [(384.56, -89.35, 1.95), (384.56, -85.65, 1.95)], .03, 10), m.tube("Steel", [(384.56, -89.35, 1.66), (384.56, -85.65, 1.66)], .016, 8), m.tube("Steel", [(384.56, -89.35, 1.15), (384.56, -85.65, 1.15)], .016, 8)
    for y in np.arange(-89.2, -85.8, .115):
        m.cyl("Steel", 384.56, y, .008, 1.15, 1.66, n=5)
    F.box("StepStone", 384.72, 384.76, 0, 2.4, 0, .02, "", 0) if False else None
    bank(F)


def bank(F):
    """银行网点：白方盒雨篷（底沿一条蓝），白方柱，玻璃门。"""
    x0, x1, y0, zt = 391.4, XE, -86.4, 6.95
    G, K = E(y0), S(x0)
    W3.box("PanelWhite", x0, x1, YB, y0, 5.45, zt, "brt", .012), flat("RoofShopD", x0 + .25, x1, YB, y0 - .25, 6.2), flat("AluPanel", x0, x1, YB, y0, 5.445, -1)
    ag.weather(G, rng, x0 + .1, x1 - .05, 5.72, zt, (), 0, "PanelWhiteD", None, None, .7, cracks=False), ag.weather(K, rng, YB + .05, y0 - 1.1, 5.72, zt, (), 0, "PanelWhiteD", None, None, .7, cracks=False)
    m.quad(TD, (x0, y0, zt), (x1, y0, zt), (x1, y0 - .25, zt), (x0, y0 - .25, zt), (0, 0, 1)), m.quad(TD, (x0, YB, zt), (x0 + .25, YB, zt), (x0 + .25, y0 - .25, zt), (x0, y0 - .25, zt), (0, 0, 1))
    m.quad(TD, (x0, y0 - .25, 6.2), (x1, y0 - .25, 6.2), (x1, y0 - .25, zt), (x0, y0 - .25, zt), (0, -1, 0)), m.quad(TD, (x0 + .25, YB, 6.2), (x0 + .25, y0, 6.2), (x0 + .25, y0, zt), (x0 + .25, YB, zt), (1, 0, 0))
    G.box("PanelBlue", x0, x1, 0, .03, 5.45, 5.72, "b", .006), W3.box("PanelBlue", 390.38, x0 + .02, y0 - .5, y0 + .04, 5.18, 6.88, "", .015)
    for y, z in ((-86.72, .20), (-88.4, GF)):
        W3.box("PanelWhite", x0 + .02, x0 + .62, y - .3, y + .3, z, 5.45, "ut", .012), W3.box(BS, x0 + .005, x0 + .635, y - .315, y + .315, z, z + .45, "u", .01)
    I = E(YB)
    a, b = 392.15, 394.05
    I.wall("PanelWhite", 391.6, 398.0, GF, 5.2, [(a, b, GF, 3.1), (396.0, 396.32, GF, 1.5)], .16, -.02), ag.weather(I, rng, 391.7, 397.9, GF + .02, 5.1, [(a, b, GF, 3.1), (396.0, 396.32, GF, 1.5)], -.02, "PanelWhiteD", None, "Mortar", .4)
    lite(I, a, b, GF, 3.1, 4, [GF, 2.55, 3.1], -.14, "Alu", .08, None, 1.8), I.box("Dark", 396.0, 396.32, -.3, -.28, GF, 1.5, "b", 0)
    sign(I, "bank", 394.5, 395.62, 2.08, 2.84, -.018, .03)
    for x in (393.02, 393.18):
        m.tube("Steel", [I.pt(x, -.04, 1.4), I.pt(x, -.04, 2.0)], .015, 8)


def tower_ne():
    """东北角高出来的塔：长面白方砖，朝路的端面上半截肉粉色方砖，下面一个暗门洞。"""
    x0, x1, y0, y1, zt = XE, 402.0, -90.9, -82.45, 14.4
    F = E(y1)
    wall(F, x0, x1, 5.2, zt, mat=PK, base=0), wall(F, x0, x1, 0, 5.2, [(x0 + .35, x1 - .35, 0, 5.0)], .5)
    lite(F, x0 + .35, x1 - .35, 0, 5.0, 3, [0, 2.6, 5.0], -.5, "MullDark", .08, None, 1.5)
    wall(S(x0), YB, y1, 0, zt), wall(S(x0), y0, YB, ZT, zt, base=0), wall(N(x1), y0, y1, 0, zt), wall(W(y0), x0, x1, ZR, zt, base=0)
    for a, b, c, d in ((x0, x0 + .24, y0, y1), (x1 - .24, x1, y0, y1), (x0 + .24, x1 - .24, y0, y0 + .24), (x0 + .24, x1 - .24, y1 - .24, y1)):
        flat(TD, a, b, c, d, zt)
    for q, nn in (((x0 + .24, x0 + .24, y0, y1), (1, 0, 0)), ((x1 - .24, x1 - .24, y0, y1), (-1, 0, 0)), ((x0, x1, y0 + .24, y0 + .24), (0, 1, 0)), ((x0, x1, y1 - .24, y1 - .24), (0, -1, 0))):
        m.quad(TD, (q[0], q[2], zt - .7), (q[1], q[3], zt - .7), (q[1], q[3], zt), (q[0], q[2], zt), nn)
    flat("RoofShopD", x0 + .2, x1 - .2, y0 + .2, y1 - .2, zt - .7)


def west():
    """西翼：没有照片，只有素墙和落水管。"""
    F = W(YW)
    wall(F, 360.6, XE, 0, ZT, par=True), wall(F, XS, 360.6, 0, 5.95), F.box("CapDirty", XS, 360.6, -.24, .02, 5.95, 6.03, "", .01)
    for x in (361.2, 373.0, 385.4, 397.6):
        pipe(F, x, .1, 11.4)
    G = N(XE)
    wall(G, YW, -109.8, 0, ZT, par=True), pipe(G, -110.4, .1, 11.4)


# ---------------------------------------------------------------- 屋顶
def tank(x, y, z0, z1, r=1.05):
    m.cyl("TankSteel", x, y, r, z0, z1, n=36), m.cyl("TankSteel", x, y, r, z1, z1 + .28, r1=.12, n=36, cap=True), m.cyl("TankSteel", x, y, .16, z1 + .26, z1 + .40, n=14, cap=True)
    m.poly("Dark", [(x + r * math.cos(t), y + r * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 24, endpoint=False)], z0, False)
    for z in np.arange(z0 + .3, z1, .42):
        m.cyl("TankSteel", x, y, r + .018, z, z + .05, n=36)
    for k in range(4):
        t = math.pi / 4 + math.pi / 2 * k
        a, b = x + (r - .1) * math.cos(t), y + (r - .1) * math.sin(t)
        t2 = t + math.pi / 2
        c, d = x + (r - .1) * math.cos(t2), y + (r - .1) * math.sin(t2)
        m.tube("RailBlack", [(a, b, ZR), (a, b, z0)], .035, 6), m.tube("RailBlack", [(a, b, z0 - .03), (c, d, z0 - .03)], .03, 6), m.tube("RailBlack", [(a, b, ZR + .1), (c, d, z0 - .1)], .016, 5)
    m.tube(PW, [(x + r + .1, y, z1 - .3), (x + r + .16, y, z1 - .4), (x + r + .16, y, ZR + .12), (x + r + 2.4, y + .4, ZR + .12)], .03, 8)


def deck(mat, x0, x1, y0, y1, z=ZR, k=1.0, ns=False):
    """一片防水屋面：每米一道搭接缝，补过的块，积水干了的印子。"""
    flat(mat, x0, x1, y0, y1, z)
    if ns:                                                # 南块：顺着南北向一道道黑白相间
        for y in np.arange(math.ceil(y0), y1, 1.0):
            x = x0
            while x < x1:
                e = min(x + rng.uniform(1.5, 6), x1)
                h = rng.uniform(.10, .24)
                W3.box("RoofShopD" if rng.random() < .75 else "RoofBlackL", x, e, max(y - h, y0), min(y + h * rng.uniform(.3, 1), y1), z, z + .008, "ulrfb", 0)
                x = e
    for x in () if ns else np.arange(math.ceil(x0), x1, 1.0):
        W3.box("RoofSeam", x - .035, x + .035, y0, y1, z, z + .007, "ulr", 0)
    A = (x1 - x0) * (y1 - y0)
    for _ in range(int(A / 16 * k)):
        r = rng.uniform(.35, 1.3)
        if x1 - x0 > 3 * r and y1 - y0 > 3 * r:
            ag.stain(m, rng, str(rng.choice(["RoofShopD", "RoofBlackL", "RoofPale"], p=[.5, .2, .3])), rng.uniform(x0 + r * 1.4, x1 - r * 1.4), rng.uniform(y0 + r * 1.4, y1 - r * 1.4), r, z + .014 + .0065 * (_ % 3) if mat != "RoofWhite" else z + .014, rng.uniform(.15, .6), math.pi / 2 + rng.normal(0, .2))
    for _ in range(int(A / 70 * k)):
        a, b = rng.uniform(x0 + .5, x1 - 1.6), rng.uniform(y0 + .5, y1 - 3)
        flat(str(rng.choice(["Tar", "RoofPale"])), a, a + 1.0, b, b + rng.uniform(1, 2.8), z + .032 + .001 * _)


def dwarf(x, y0, y1):
    """变形缝上的矮墙，隔一段一个混凝土墩。"""
    W3.box("CapDirty", x - .16, x + .16, y0, y1, ZR, ZR + .38, "u", .015), W3.box("CapStone", x - .22, x + .22, y0 - .03, y1 + .03, ZR + .38, ZR + .45, "", .012)
    for y in np.arange(y0 + .8, y1, 2.1):
        W3.box("OldConcrete", x + .3, x + .62, y, y + .32, ZR, ZR + .26, "u", .02)


def roofs():
    a, b, c, d = 367.0, 372.0, -112.0, -104.0             # 天井
    y0, y1 = YW + .2, YE - .2
    deck("RoofShop", 360.6, a, y0, y1), deck("RoofShop", b, XE - .2, y0, y1), deck("RoofShop", a, b, y0, c), deck("RoofShop", a, b, d, y1), deck("RoofShop", XB + .2, XE, y1, YB - .2), deck("RoofShop", XS + .2, 360.6, YT + .2, -80.97, ns=True), deck("RoofShop", 360.6, XN - .2, y1, -80.97, ns=True)
    for (cx, cy), r, (p, q), mat in ((CS, RS, AS, "RoofShop"), (CN, RN, AN, "RoofShop")):
        t = np.radians(np.linspace(p, q, 50))
        m.poly(mat, list(zip(cx + (r - .2) * np.cos(t), cy + (r - .2) * np.sin(t))), ZR)
    for y in np.arange(-80.5, -73.6, 1.0):                  # 圆头那一片的条纹
        w = math.sqrt((RS - .3) ** 2 - (y - CS[1]) ** 2)
        x = CS[0] - w
        while x < CS[0] + w:
            e, h = min(x + rng.uniform(1.5, 5), CS[0] + w), rng.uniform(.10, .22)
            W3.box("RoofShopD" if rng.random() < .75 else "RoofBlackL", x, e, y - h, y + h * rng.uniform(.3, 1), ZR, ZR + .008, "ulrfb", 0)
            x = e
    flat("RoofShop", XE - .2, 402.1, -109.6, -90.9, ZR)
    for x0, x1, u, v, nn in ((a, a, c, d, (1, 0, 0)), (b, b, c, d, (-1, 0, 0)), (a, b, c, c, (0, 1, 0)), (a, b, d, d, (0, -1, 0))):
        m.quad(TL, (x0, u, 5.6), (x1, v, 5.6), (x1, v, ZR + .55), (x0, u, ZR + .55), nn), m.quad(TD, (x0, u, ZR), (x1, v, ZR), (x1, v, ZR + .55), (x0, u, ZR + .55), np.multiply(nn, -1)) if False else None
    for q in ((a - .24, a, c - .24, d + .24), (b, b + .24, c - .24, d + .24), (a, b, c - .24, c), (a, b, d, d + .24)):
        W3.box(TL, *q, ZR, ZR + .55, "u", .01)
    flat("OldConcreteD", a, b, c, d, 5.62)
    W3.box("PanelWhite", 373.2, 376.0, -111.6, -107.9, ZR, ZR + 2.35, "u", .015), W3.box("CapDirty", 373.05, 376.15, -111.75, -107.75, ZR + 2.35, ZR + 2.47, "", .015)   # 天井边的小白房
    ag.weather(E(-107.9), rng, 373.3, 375.9, ZR + .02, ZR + 2.3, [(374.1, 375.0, ZR, ZR + 2.0)], 0, "PanelWhiteD", None, "Mortar", 2), E(-107.9).box("DoorRust", 374.1, 375.0, 0, .03, ZR + .05, ZR + 2.0, "b", .005)
    # 蓝色小棚
    x0, x1, u, v = 378.4, 382.0, -110.0, -103.5
    for x in (x0 + .15, x1 - .15):
        for y in (u + .2, (u + v) / 2, v - .2):
            m.tube("SteelGrey", [(x, y, ZR), (x, y, ZR + (2.35 if x < 380 else 2.05))], .03, 6)
    for s, q in ((1, .03), (-1, 0)):
        m.quad("RoofBlueSheet", (x0 - .1, u, ZR + 2.38 + q), (x1 + .1, u, ZR + 2.05 + q), (x1 + .1, v, ZR + 2.05 + q), (x0 - .1, v, ZR + 2.38 + q), (.09 * s, 0, s))
    dwarf(381.7 + .9, -119.0, -113.7), dwarf(364.4, -113.8, -94.2), dwarf(397.6, -109.4, -94.5)
    tank(394.6, -113.4, 12.3, 14.55)
    flat("RoofBlueSheet", 348.4, 352.0, -86.4, -83.2, ZR + .03)
    for x, y in ((377.0, -97.5), (386.4, -104.2), (391.2, -118.3), (369.5, -120.4), (355.0, -108.0), (352.6, -95.6), (388.9, -97.4), (405.0, -100.0)):
        m.cyl("SteelGrey", x, y, .055, ZR, ZR + rng.uniform(.6, .9), n=10, cap=True), m.cyl("Tar", x, y, .12, ZR, ZR + .1, r1=.06, n=10)
    m.tube(PW, [(362.0, -118.0, ZR + .14), (380.0, -118.4, ZR + .14), (393.5, -115.2, ZR + .14)], .04, 8)
    for x in np.arange(363.5, 380, 2.6):
        W3.box("OldConcrete", x - .1, x + .1, -118.35, -118.0, ZR, ZR + .1, "u", .01)


# ---------------------------------------------------------------- 接食堂的两层外走廊房
def gallery():
    x0, x1, yc, yi, yw, zt = 309.0, XS, -94.35, -96.75, -103.5, 11.8
    F, G = E(yc), E(yi)
    col = (345.0, 340.6, 336.5, 332.5, 328.55, 320.9, 317.0, 313.1, 309.42)
    sx = (322.6, 329.0)                                    # 楼梯塔占的那段
    seg = ((x0, sx[0]), (sx[1], x1))
    for a, b in seg:
        F.box(TL, a, b, -.232, 0, 10.0, zt, "lrb", .01), F.box(TL, a, b, -.232, .02, 4.6, 6.35, "lrb", .01), F.box("CapStone", a, b, -.28, .05, 6.35, 6.41, "lr", .008), F.box(TL, a, b, -.2, 0, .1, 1.86, "ulr", .01), F.box("CapStone", a, b, -.24, .04, 1.86, 1.92, "lr", .008)
        for z0, z1 in ((10.0, zt), (4.6, 6.35), (.1, 1.86)):
            ag.square_wall(F, rng, a, b, z0, z1, (), .02 if z0 == 4.6 else 0, (TD, TN, "Mortar"), .11, 1.2)
        flat("G3Floor", a, b, yi, yc - .2, GF), flat("G3Floor", a, b, yi, yc - .2, F2 + .02), flat(PW, a, b, yi, yc - .2, 4.9, -1), flat(PW, a, b, yi, yc - .2, 10.35, -1)
        m.quad(PW, F.pt(a, -.24, 4.6), F.pt(b, -.24, 4.6), F.pt(b, -.24, 6.35), F.pt(a, -.24, 6.35), F.vec(0, -1, 0)), m.quad(PW, F.pt(a, -.24, 10.0), F.pt(b, -.24, 10.0), F.pt(b, -.24, 10.4), F.pt(a, -.24, 10.4), F.vec(0, -1, 0))
        # 走廊里：灰泥白墙、褐色门、铝窗、黑牌子、告示；每间不一样
        n = max(1, round((b - a) / 3.95))
        w, holes = (b - a) / n, {0: [], 1: []}
        for f, z in ((0, GF), (1, F2 + .02)):
            for i in range(n):
                s, fl = a + w * i, rng.random() < .5
                d = (s + .45, s + 1.40) if fl else (s + w - 1.40, s + w - .45)
                v = (s + 1.85, s + w - .35) if fl else (s + .35, s + w - 1.85)
                holes[f].append((*d, z, z + 2.55, "d")), holes[f].append((*v, z + .95, z + 2.65, "w"))
            top = 4.9 if f == 0 else 10.35
            hs = [q[:4] for q in holes[f]]
            G.wall("PanelWhite", a, b, z, top, hs, .12), ag.weather(G, rng, a + .1, b - .1, z + .02, top - .05, hs, 0, "PanelWhiteD", None, "Mortar", .45)
            G.box("G3Floor", a, b, 0, .015, z, z + .12, "bu", 0)
            for q in holes[f]:
                if q[4] == "w":
                    sc.window(G, *q[:4], -.10, 3, .70, bars=f == 0 and rng.random() < .6)
                else:
                    G.box("DoorRust", q[0], q[1], -.10, -.05, q[2], q[3] - .42, "bu", .006), G.face("GlassDark", q[0], q[1], q[3] - .42, q[3], -.07), G.box("WineFrame", q[0], q[1], -.10, -.04, q[3] - .46, q[3] - .40, "b", 0)
                    G.box("Steel", q[1] - .16, q[1] - .10, -.05, .0, q[2] + 1.0, q[2] + 1.16, "b", .004)
                    sign(G, "room", q[1] + .08, q[1] + .40, q[2] + 1.75, q[2] + 1.91, .0, .015)
                    if f == 0 and rng.random() < .7:
                        G.face("Notice", q[1] + .10, q[1] + .10 + .62, q[2] + 1.0, q[2] + 1.62, .008, UP) if q[1] + .8 < b else None
        for x in np.arange(a + 2, b, 3.95):
            for z in (4.9, 10.35):
                m.cyl("Lamp", x, (yi + yc) / 2, .14, z - .07, z, n=16, cap=True)
    for i, x in enumerate(col):
        a, b = max(x - .40, x0), min(x + .40, x1)
        F.box(TL, a, b, -.55, .10, 0, 10.0, "ut", .012), F.box(BS, a - .015, b + .015, -.565, .115, 0, .45, "u", .01)
        ag.square_wall(F, rng, a + .02, b - .02, .47, 9.98, (), .102, (TD, TN, "Mortar"), .11, .9)
    # 楼梯塔：褐粉砖竖墙、开敞的平台、外挑的栏板；屋面上再高出一截
    a, b = sx
    F.box(PK, a, 325.0, -.3, .16, .9, zt, "u", .012), F.box("BrownStone", a - .02, 325.02, -.3, .2, 0, .9, "u", .015), ag.square_wall(F, rng, a, 325.0, .9, zt, (), .16, ("SquareTileTD", PK, "Mortar"), .11, 1.4)
    G.wall("PanelWhite", a, b, .1, zt, (), .1), ag.weather(G, rng, a + .1, b - .1, .1, zt - .1, (), 0, "PanelWhiteD", None, "Mortar", .6)
    for z in (3.05, 7.6):                                  # 半层平台：栏板挑出来 0.45
        F.box(TL, 325.13, b - .13, .33, .45, z - .19, z + 1.15, "lr", .01), F.box("CapStone", 325.0, b, .29, .49, z + 1.15, z + 1.21, "", .008), W3.box(PW, 325.13, b - .13, yc - 1.3, yc + .33, z - .2, z, "lr", .01)
        F.box(TL, 325.0, 325.12, -.2, .45, z - .2, z + 1.15, "", .01), F.box(TL, b - .12, b, -.2, .45, z - .2, z + 1.15, "", .01), ag.square_wall(F, rng, 325.1, b, z - .2, z + 1.15, (), .45, (TD, TN, "Mortar"), .11, 1.5)
    F.box(TL, 325.0, b, -.2, .45, 10.3, 10.9, "", .012), ag.square_wall(F, rng, 325.0, b, 10.3, 10.9, (), .45, (TD, TN, "Mortar"), .11, 1.5), F.box(TL, 325.0, b, -.24, 0, 10.9, zt, "lru", .01)
    for f, z in ((0, GF), (1, F2 + .02)):                  # 走廊和平台之间一上一下两跑
        flat("G3Floor", a, b, yi, yc - 1.3, z)
        zm = 3.05 if f == 0 else 7.6
        for k, (ya, yb) in enumerate(((yi + .05, yi + 1.12), (yi + 1.2, yc - 1.32 + 1.1))):
            za, zb = (z, zm) if k == 0 else (zm, F2 + .02 if f == 0 else 10.2)
            if f and k:
                continue
            xa, xb = (a + .4, 325.1) if k == 0 else (325.1, a + .4)
            for j in range(12):
                p, q = xa + (xb - xa) * j / 12, xa + (xb - xa) * (j + 1) / 12
                W3.box("CapStone", min(p, q), max(p, q), ya, yb, za + (zb - za) * j / 12 - .02, za + (zb - za) * (j + 1) / 12, "u", 0)
            m.quad(PW, (xa, ya, za - .18), (xa, yb, za - .18), (xb, yb, zb - .18), (xb, ya, zb - .18), (0, 0, -1))
    for z in np.arange(1.1, 4.5, .42):                     # 楼梯间一层那片横条百叶
        F.box("SquareTileTD", a + .12, 324.9, .16, .20, z, z + .16, "b", .006)
    steps(E(yc + .02), 325.05, 328.9, GF, 5, 0), flat("StepStone", 325.0, b, yc - 1.3, yc + .05, GF - .003)
    # 塔顶
    t0, t1, u0, u1, tt = 323.4, 328.8, -105.5, -95.5, 14.95
    wall(E(u1), t0, t1, zt - .4, tt, mat=PK, base=0), wall(S(t0), u0, u1, zt - .4, tt, base=0), wall(N(t1), u0, u1, zt - .4, tt, base=0), wall(W(u0), t0, t1, 0, tt)
    zi = tt - .95                                          # 女儿墙里面黑乎乎的，凹下去一米
    for q in ((t0, t0 + .22, u0, u1), (t1 - .22, t1, u0, u1), (t0 + .22, t1 - .22, u0, u0 + .22), (t0 + .22, t1 - .22, u1 - .22, u1)):
        flat("CapDirty", *q, tt)
    for q, nn in (((t0 + .22, t0 + .22, u0, u1), (1, 0, 0)), ((t1 - .22, t1 - .22, u0, u1), (-1, 0, 0)), ((t0, t1, u0 + .22, u0 + .22), (0, 1, 0)), ((t0, t1, u1 - .22, u1 - .22), (0, -1, 0))):
        m.quad("OldConcreteD", (q[0], q[2], zi), (q[1], q[3], zi), (q[1], q[3], tt), (q[0], q[2], tt), nn)
    flat("RoofShopD", t0 + .2, t1 - .2, u0 + .2, u1 - .2, zi)
    N(t1).box("DoorRust", -98.0, -97.1, 0, .03, zt - .35, zt + 1.75, "b", .005)
    J = S(t0)                                              # 朝南：一扇小窗、一条竖长窗、一架爬梯
    J.box("MullDark", -104.3, -103.3, 0, .03, 12.5, 13.5, "b", .006), J.box("GlassDark", -104.22, -103.38, .03, .04, 12.58, 13.42, "b", 0), J.box("MullDark", -96.5, -96.1, 0, .03, 12.1, 14.2, "b", .006), J.box("GlassDark", -96.44, -96.16, .03, .04, 12.16, 14.14, "b", 0)
    for y in (-98.5, -98.05):
        m.tube("Rust", [J.pt(y, .16, 11.3), J.pt(y, .16, tt + .3)], .018, 6)
    for z in np.arange(11.6, tt + .2, .33):
        m.tube("Rust", [J.pt(-98.5, .16, z), J.pt(-98.05, .16, z)], .012, 5)
    solar(326.2, -102.6, zi + .02, .62)
    W3.box(PW, 324.3, 325.2, -98.6, -97.4, zi, zi + .75, "u", .06)
    # 屋面、西墙、南山墙
    deck("RoofWhite", x0 + .2, x1, yw + .2, yc - .2, 11.2, .5)
    for a, b in seg:
        m.quad(TD, F.pt(a, -.24, 11.2), F.pt(b, -.24, 11.2), F.pt(b, -.24, zt), F.pt(a, -.24, zt), F.vec(0, -1, 0))
    K = W(yw)
    for a, b in ((x0, t0), (t1, x1)):
        wall(K, a, b, 0, zt), m.quad(TD, K.pt(a, 0, zt), K.pt(b, 0, zt), K.pt(b, -.24, zt), K.pt(a, -.24, zt), (0, 0, 1)), m.quad(TD, K.pt(a, -.24, 11.2), K.pt(b, -.24, 11.2), K.pt(b, -.24, zt), K.pt(a, -.24, zt), K.vec(0, -1, 0))
        P = [(q, -.6) for q in (a + .5, b - .5)]
        m.tube("SteelGrey", [K.pt(P[0][0], -.6, 12.3), K.pt(P[1][0], -.6, 12.3)], .012, 5)
        for q in np.arange(a + .5, b, 2.3):
            m.cyl("SteelGrey", *K.pt(q, -.6, 0)[:2], .018, 11.2, 12.32, n=6)
    for x in (310.0, 321.5, 331.0, 345.8):
        pipe(K, x, .1, 11.0)
    J = S(x0)
    wall(J, yw, yi, 0, zt), J.box(TL, yi, yc, -.24, 0, 10.0, zt, "", .01), J.box(TL, yi, yc, -.24, 0, 4.6, 6.35, "", .01), J.box(TL, yi, yc, -.24, 0, .1, 1.86, "u", .01)
    m.quad(TD, J.pt(yw, 0, zt), J.pt(yi, 0, zt), J.pt(yi, -.24, zt), J.pt(yw, -.24, zt), (0, 0, 1)), m.quad(TD, J.pt(yw, -.24, 11.2), J.pt(yc, -.24, 11.2), J.pt(yc, -.24, zt), J.pt(yw, -.24, zt), J.vec(0, -1, 0))
    for y in (yi, ):                                       # 走廊尽头
        m.quad("PanelWhite", (x1 + .01, yi, .1), (x1 + .01, yc, .1), (x1 + .01, yc, 10.4), (x1 + .01, yi, 10.4), (-1, 0, 0))
    m.quad(TL, (x1 + .02, yw, zt - .7), (x1 + .02, yc, zt - .7), (x1 + .02, yc, ZT), (x1 + .02, yw, ZT), (-1, 0, 0)), flat(TD, x1 + .02, x1 + .26, yw, yc, ZT), m.quad(TD, (x1 + .26, yw, ZR), (x1 + .26, yc, ZR), (x1 + .26, yc, ZT), (x1 + .26, yw, ZT), (1, 0, 0))


def solar(x, y, z, up=0.0):
    """太阳能热水器：斜的一排黑管子，上头横着一个白圆筒。"""
    z += up                                                # 架子垫高，板子露出女儿墙
    for p in (y - .95, y + .9):
        for q in (x - 1.3, x + .15):
            m.tube("Steel", [(q, p, z - up), (q, p, z + .05)], .02, 6)
    for i in range(18):
        p = y - 1.0 + i * .115
        m.tube("Dark", [(x - 1.25, p, z + .28), (x - .05, p, z + 1.18)], .029, 8)
    m.tube(PW, [(x + .08, y - 1.15, z + 1.28), (x + .08, y + 1.1, z + 1.28)], .235, 20)
    for p in (y - 1.15, y + 1.1):
        q = np.linspace(0, 2 * math.pi, 20, endpoint=False)
        c = [(x + .08 + .235 * math.cos(t), p, z + 1.28 + .235 * math.sin(t)) for t in q]
        t = np.array([[c[0], c[i], c[i + 1]] for i in range(1, 19)])
        m.tris("Dark", t, np.full(t.shape, [0, np.sign(p - y), 0.]), t[..., [0, 2]])
    for p in (y - .95, y + .9):
        m.tube("Steel", [(x - 1.3, p, z), (x - 1.25, p, z + .25), (x - .05, p, z + 1.12), (x + .1, p, z + 1.05), (x + .15, p, z)], .02, 6), m.tube("Steel", [(x - 1.3, p, z + .02), (x + .15, p, z + .02)], .02, 6)


# ---------------------------------------------------------------- 门前的地
def slabs(rects, z, gx=372.9, gy=-80.5, g=2.58):
    """浅米色石板：2.58 米一格黑石条，格里 3×3 块（正面照量的）。整片共用一套格线，按矩形裁边。"""
    e = .075
    t = (g - 2 * e) / 3
    X0, X1, Y0, Y1 = min(r[0] for r in rects), max(r[1] for r in rects), min(r[2] for r in rects), max(r[3] for r in rects)
    I, J = range(math.floor((X0 - gx) / g) - 1, math.ceil((X1 - gx) / g) + 1), range(math.floor((Y0 - gy) / g) - 1, math.ceil((Y1 - gy) / g) + 1)

    def cut(a, b, c, d):
        for r in rects:
            q = max(a, r[0]), min(b, r[1]), max(c, r[2]), min(d, r[3])
            if q[1] - q[0] > .03 and q[3] - q[2] > .03:
                yield q
    for r in rects:
        flat("Tar", *r, z - .011)
    for i in I:
        for j in J:
            x, y = gx + i * g, gy + j * g
            for u in range(3):
                for v in range(3):
                    k = x + e + u * t, y + e + v * t
                    for a, b, c, d in cut(k[0] + .0025, k[0] + t - .0025, k[1] + .0025, k[1] + t - .0025):
                        w = .5 * float(nt.noise(a, c, 5.0, 131)) + rng.normal(0, .30)
                        dz, tx, ty = rng.normal(0, .0011) + (.005 if rng.random() > .985 else 0), rng.normal(0, .0013), rng.normal(0, .0013)
                        h = lambda p, q: z + dz + (p - a) * tx + (q - c) * ty   # noqa: B023,E731
                        o = rng.uniform(0, 7, 2)
                        m.quad("ShopPave" + ("D" if w < -.72 else "B" if w < -.2 else "A" if w < .42 else "C"), (a, c, h(a, c)), (b, c, h(b, c)), (b, d, h(b, d)), (a, d, h(a, d)), (0, 0, 1), [(c + o[0], a + o[1]), (c + o[0], b + o[1]), (d + o[0], b + o[1]), (d + o[0], a + o[1])])
            for u in range(3):                             # 黑条：每块石头一截
                for q in (*cut(x - e, x + e, y + e + u * t + .002, y + e + (u + 1) * t - .002), *cut(x + e + u * t + .002, x + e + (u + 1) * t - .002, y - e, y + e), *(cut(x - e, x + e, y - e, y + e) if not u else ())):
                    W3.box("GraniteDark", *q, z - .02, z + .012 + rng.normal(0, .0008), "u", .003)
    A = sum((r[1] - r[0]) * (r[3] - r[2]) for r in rects)
    ok = lambda x, y: any(r[0] + .05 < x < r[1] - .05 and r[2] + .05 < y < r[3] - .05 for r in rects)   # noqa: E731
    for _ in range(int(A / 22)):
        r = rects[int(rng.integers(len(rects)))]
        x, y = rng.uniform(*r[:2]), rng.uniform(*r[2:])
        ag.crack(m, rng, x, y, rng.uniform(0, 6), rng.uniform(.5, 2.0), z + .0205, ok, .4, .003)
    for _ in range(int(A / 16)):
        r = rects[int(rng.integers(len(rects)))]
        x, y, q = rng.uniform(*r[:2]), rng.uniform(*r[2:]), rng.uniform(.2, .7)
        if all(ok(x + q * 1.3 * i, y + q * 1.3 * j) for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1))):
            ag.stain(m, rng, "ShopPaveB" if rng.random() < .7 else "ShopPaveD", x, y, q, z + .0165, rng.uniform(.3, .9), rng.uniform(0, 3))


def curbed(P, z=.02, h=.17):
    nt.curb_line(m, rng, P, -np.asarray(P, float) + np.mean(P, 0), .14, z - .1, h)


def grounds():
    yr = -70.35                                            # 路的西边线
    z = .085
    xl, xr, yi = 370.85, 377.42, -80.9                     # 进门石板路两边的路缘、绿篱岛的西边（正面照）
    slabs([(XN, XB, -90.32, -85.8), (xl, xr, -85.8, yr), (xr, XB, -85.8, yi), (XB, 384.4, YB, yi), (384.4, 391.5, -85.5, yi), (391.5, 399.3, -85.5, yr)], z)
    # 左边花池：路缘、一溜绿篱
    curbed([(xl, yr - .1), (xl, -85.4), (xl - .4, -85.8), (XN + .05, -85.8), (XN + .05, yr - .1)])
    # 绿篱岛：四面路缘石，临门那角是弧的
    r = 1.3
    t = np.linspace(0, math.pi / 2, 9)
    a, b, c, d = xr + .04, 391.45, yi + .04, -70.55
    P = [(a + r - r * math.sin(q), c + r - r * math.cos(q)) for q in t] + [(a + r - r * math.cos(q), d - r + r * math.sin(q)) for q in t] + [(b, d), (b, c), (a + r, c)]
    curbed(P)
    m.poly("Soil", P, .085)
    nt.lawn(m, put, rng, a + .6, b - .3, c + .5, d - .4, .10, dens=.8)
    H = lambda *q, **k: nt.hedge(m, put, rng, *q, z=.10, **k)   # noqa: E731
    H(xl - .62, -85.2, xl - .62, -76.8, w=.85, h=.68, red=False), H(xl - .62, -76.4, xl - .62, yr - .5, w=.85, h=.72, red=False)
    H(a + .60, c + .9, a + .60, d - .9, w=.95, h=.70, red=True), H(a + 1.2, c + .55, b - 4.3, c + .55, w=.85, h=.66, red=True), H(b - 4.0, c + .5, b - .4, c + .5, w=.9, h=.95, red=True), H(b - .55, c + 1.2, b - .55, d - .5, w=.8, h=.8, red=True), H(a + 1.4, d - .6, b - .8, d - .6, w=.8, h=.7, red=False)
    for x, y, k in ((382.6, -78.3, .95), (386.4, -76.0, 1.05), (389.0, -78.6, .9), (381.2, -74.2, 1.0)):
        put("PineBush", x, y, .10, None, k)
    put("DeodarB", 379.6, -76.6, .08, None, .36), put("DeodarB", 385.6, -78.6, .08, None, .42), put("Osmanthus", 388.6, -74.2, .08, None, .9)
    m.cyl("PeachPanel", 383.5, -85.68, .09, .08, .30, n=14), m.cyl("PeachPanel", 383.5, -85.68, .11, .30, .36, n=14, cap=True), m.cyl("PeachPanel", 383.5, -85.68, .05, .36, .46, n=10, cap=True)   # 消火栓一样的小粉桩
    # 美术馆门前的石板走道（黑条分格），外侧浅色路缘
    slabs([(309.0, 344.4, -93.4, -88.0), (344.4, XS, -94.3, -87.0), (328.0, 332.0, -88.0, yr)], z)
    nt.curb_line(m, rng, [(309.0, -88.0), (328.0, -88.0)], (0, 1), .14, -.08, .15), nt.curb_line(m, rng, [(332.0, -88.0), (340.0, -88.0)], (0, 1), .14, -.08, .15)
    W3.box("OldConcrete", 309.0, 344.4, -94.35, -93.4, -.1, .10, "u", .01)
    # 圆头外一圈散水
    ring("OldConcrete", CS, RS, RS + .9, AS[0] + 4.5, AS[1], .062, 1, 50), ring("OldConcrete", CN, RN, RN + .9, *AN, .075, 1, 60)
    for f, s0, s1 in ((W(YW), XS, XE), (N(XE), YW, -109.8)):
        f.box("OldConcrete", s0, s1, 0, .9, -.1, .075, "bu", .01)
    H(310.0, -86.9, 327.4, -86.9, w=1.1, h=.62, red=True), H(332.6, -86.9, 339.6, -86.9, w=1.1, h=.62, red=False)
    for x, y in ((312.0, -83.0), (317.6, -83.6), (323.2, -82.6)):
        put("TreeM", x, y, .05, None, rng.uniform(.72, .92))
    for x, y, k in ((362.2, -72.3, .98), (366.4, -73.9, .82), (350.4, -72.5, .62), (343.0, -72.3, 1.06), (335.3, -71.8, .80)):   # 圆头和路之间的广玉兰：位置、高矮按航拍（14.0 秒）反算
        put("TreeM", x, y, .05, None, k)
    for x, y, k in ((403.8, -87.8, .95), (408.4, -90.7, 1.02), (416.4, -93.0, .95), (405.2, -76.8, .85)):
        put("Cedar", x, y, .05, None, k)
    # 路边歪着的蓝绿小展示牌
    F = Frame(m, (366.9, -71.35), (math.cos(.25), math.sin(.25)), (-math.sin(.25), math.cos(.25)))
    for s in (-.42, .42):
        m.tube("PanelBlue", [F.pt(s, 0, 0), F.pt(s, -.05, .72)], .028, 6)
    m.quad("PanelGreen", F.pt(-.6, .16, .62), F.pt(.6, .16, .62), F.pt(.6, -.20, 1.12), F.pt(-.6, -.20, 1.12), F.vec(0, .8, .6)), m.quad("PanelBlue", F.pt(-.6, .15, .60), F.pt(.6, .15, .60), F.pt(.6, -.21, 1.10), F.pt(-.6, -.21, 1.10), F.vec(0, -.8, -.6))


if __name__ == "__main__":
    for f in (south_block, museum, entrance, bookshop, tower_ne, west, roofs, gallery):
        f()
    drum(CN, RN, *AN, tuple(np.linspace(AN[0], AN[1], 9)[1:-1]))
    grounds()
    m.save(ROOT / "generated" / "meshes" / "SM_Shops.glb"), print("书店楼", m.count(), sorted(m.d))
    nt.dump(ROOT / "generated" / "instances_Shops.json", INST, 911, None), print({k: len(v) for k, v in INST.items()})
