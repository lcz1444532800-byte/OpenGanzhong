"""文昌楼外观和楼前半圆广场。

坐标和 south_court.py 一样（原点在南区广场中间，x 朝北、y 朝东，整体转 3°）。
轮廓从卫星图量，层高、开间对照航拍和门头近照推算，没有实测。
用法：python tools/gen/wenchang.py，输出 SM_Wenchang.glb 和 instances_Wenchang.json。
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "gen")]
import campus_layout as c  # noqa: E402
import letters as lt  # noqa: E402
import natural as nt  # noqa: E402
from meshkit import Frame, Mesh  # noqa: E402
from south_court import rail, window  # noqa: E402

rng = np.random.default_rng(2023)
m = Mesh()
X0, X1, Y0, Y1 = 184.4, 235.9, -54.4, -3.9          # 下部大楼外皮
F0, F1, FH, HEAD, PAR, TER = .6, 4.7, 3.85, 20.1, 22.4, 21.2  # 室内地面、二层底、层高、窗顶、女儿墙顶、露台
D, G = 1.0, 2.7                                      # 窗比外皮退进多少、底层玻璃退进多少
UB, UT, INSET = 24.4, 31.0, 2.6                      # 顶上那一层：底、顶、比下部缩进多少
P, PH = "Panel", "PanelH"
MID = (Y0 + Y1) / 2
INST = {}


def put(kind, x, y, z=0.0, s=1.0):
    INST.setdefault(kind, []).append((x, y, z, rng.uniform(0, 360), s))


def fins(F, a, b, z0, z1, o):
    """窗下的灰色竖向格栅。"""
    F.face("FinGrey", a, b, z0, z1, o)
    n = max(2, round((b - a) / .13))
    for i in range(n):
        s = a + (b - a) * (i + .5) / n
        F.box("FinGrey", s - .033, s + .033, o, o + .07, z0, z1, "bu")
    F.box("FinGrey", a, b, o, o + .09, z0 - .05, z0, "b"), F.box("FinGrey", a, b, o, o + .09, z1 - .05, z1, "b")


def bay(F, a, b, centre=False, door=False):
    """一个开间：两边折面柱向里收，四层窗，窗顶是往外张开的斜板。"""
    e, i0, i1 = .15, a + .75, b - .75
    base = F1 + FH if door else F1
    for s0, s1, sg in ((a + e, i0, 1), (b - e, i1, -1)):
        n = F.vec(sg * D, abs(s1 - s0), 0)
        F.m.quad(PH, F.pt(s0, 0, 0), F.pt(s1, -D, 0), F.pt(s1, -D, HEAD), F.pt(s0, 0, PAR), n)
        # 底层柱子是独立的，补上背面
        F.m.quad(PH, F.pt(s1, -D, 0), F.pt(s1 - sg * .75, -D, 0), F.pt(s1 - sg * .75, -D, base), F.pt(s1, -D, base), F.vec(0, -1, 0))
    F.m.quad(P, F.pt(i0, -D, HEAD), F.pt(i1, -D, HEAD), F.pt(b - e, 0, PAR), F.pt(a + e, 0, PAR), F.vec(0, PAR - HEAD, 0)[:2] + (-D,))
    o = -D
    r = .54  # 红褐条宽是窗宽的四成（P0004）
    for s0, s1 in ((i0, i0 + r), (i1 - r, i1)):
        F.box("RedMesh", s0, s1, o - .05, o + .05, base, HEAD, "bt", 0)
        n = max(3, round((s1 - s0) / .075))               # 陶板竖着一道道棱，每两米多一条横缝
        for i in range(n):
            q = s0 + (s1 - s0) * (i + .5) / n
            F.box("RedMesh", q - .021, q + .021, o + .05, o + .078, base + .012, HEAD, "btu", 0)
        for q in np.arange(base + 1.93, HEAD, 1.925):
            F.box("Dark", s0, s1, o + .05, o + .0795, q - .006, q + .006, "b", 0)
    for s in (i0 + r, i1 - r - .08):
        F.box("TrimWhite", s, s + .08, o - .02, o + .17, base, HEAD, "bt")
    w0, w1 = i0 + r + .08, i1 - r - .08
    parts = [(w0, w0 + .62), (w0 + .70, w1 - .70), (w1 - .62, w1)] if centre else [(w0, w1)]
    if centre:
        for s in (w0 + .62, w1 - .70):
            F.box("TrimWhite", s, s + .08, o - .02, o + .15, base, HEAD, "bt")
    z = base
    while z < HEAD - .1:
        for s0, s1 in parts:
            fins(F, s0, s1, z, z + 1.12, o)
            window(F, s0, s1, z + 1.12, z + FH, o - .06, 2 if s1 - s0 > 2 else 1, .30, "Dark")
            if rng.random() < .38:                        # 拉下来一截的百叶帘，长短不一
                d_ = rng.choice([.45, .8, 1.3, 1.85, 2.4], p=[.3, .25, .2, .15, .1]) * rng.uniform(.85, 1.1)
                F.face("BlindGlass", s0 + .06, s1 - .06, z + FH - .06 - d_, z + FH - .06, o - .082)
                for q in np.arange(z + FH - .06 - d_, z + FH - .1, .16):
                    F.box("FinGrey", s0 + .06, s1 - .06, o - .082, o - .074, q, q + .010, "b", 0)
            for q in np.arange(s0 + .1, s1, .12):  # 窗里的白色护栏
                F.box("TrimWhite", q - .008, q + .008, o - .16, o - .145, z + 1.12, z + 1.95, "btu")
        z += FH
    # 二层楼板底和底层退进去的玻璃
    F.m.quad(P, F.pt(a, -D, base), F.pt(b, -D, base), F.pt(b, -G, base), F.pt(a, -G, base), (0, 0, -1))
    F.box("FinGrey", a + .34, b - .34, -D - .2, -.30, base - .20, base - .02, "", .008)      # 窗下通长一根深灰横梁，挑在两柱中间
    F.box("FinGrey", a + .34, b - .34, -.34, -.27, base - .24, base - .16, "", .004)
    for q in np.arange(-G + .15, -D - .2, .16):           # 梁后面一条条深灰格片吊顶
        F.box("Dark", a, b, q, q + .05, base - .12, base - .02, "bu", 0)
    n = 6 if centre else 4
    window(F, a, b, F0, F1 - .5, -G, n, .72, "Dark")
    for i in range(n):                                    # 玻璃上的防撞条、圆贴纸、拉手
        s0, s1 = a + (b - a) * i / n + .08, a + (b - a) * (i + 1) / n - .08
        F.box("TrimWhite", s0, s1, -G - .028, -G - .020, F0 + 1.28, F0 + 1.36, "b", 0), F.box("ClothRed", s0 + .1, s1 - .1, -G - .020, -G - .013, F0 + 1.305, F0 + 1.335, "b", 0)
        if 0 < i < n - 1:
            F.box("Alu", (s1 - .10) if i % 2 else (s0 + .07), (s1 - .07) if i % 2 else (s0 + .10), -G - .03, -G + .04, F0 + .8, F0 + 1.7, "b", 0)
            if rng.random() < .5:
                q = F.pt((s0 + s1) / 2, -G - .022, 0)
                F.box("Paper", (s0 + s1) / 2 - .12, (s0 + s1) / 2 + .12, -G - .028, -G - .021, F0 + 1.55, F0 + 1.78, "b", 0)
    F.box("FinGrey", a, b, -G - .02, -G + .05, F1 - .5, F1, "b")
    if door:
        window(F, a, b, F1, base, -G, n, .3, "Dark")


def column(F, s):
    """折面柱最前面的窄边：两条白线夹一道缝。"""
    F.face(P, s - .15, s + .15, 0, PAR, -.01)
    for q in (-.15, .07):
        F.box("TrimWhite", s + q, s + q + .08, -.01, .035, 0, PAR, "bu")


def led(F, s0, s1, z0, z1, o, w=.054):
    """晚上亮的金色灯带：一根一根两米长的硬灯条接起来，接头有缝，个别一根发暗（用户给的 2026-06-24 夜景；白天是乳白灯罩）。"""
    up = z1 - z0 > s1 - s0
    a, b = (z0, z1) if up else (s0, s1)
    cut = np.linspace(a, b, max(2, round((b - a) / 2.0) + 1))
    for p, q in zip(cut, cut[1:]):
        mat = "LedGoldD" if glim.random() < .035 else "LedGold"
        if up:
            F.box(mat, s0 - w / 2, s0 + w / 2, o, o + .02, p + .004, q - .004, "b", 0)
        else:
            F.box(mat, p + .004, q - .004, o, o + .02, z0 - w / 2, z0 + w / 2, "b", 0)


glim = np.random.default_rng(624)
GLOW = Mesh()                                             # 灯带的光晕，单独一个模型（半透明的不能和墙放一起）


def halo(s0, z0, s1, z1, pair=False, x=X0, y=Y0, o=.10, R=1.1):
    """沿一条灯带贴一张面片，两头是半圆收口；UV 记的是离灯带几米，光晕由材质算。"""
    F, mat = Frame(GLOW, (x, y), (0, 1), (-1, 0)), "HaloGoldP" if pair else "HaloGold"
    L = math.hypot(s1 - s0, z1 - z0)
    ts, tz = (s1 - s0) / L, (z1 - z0) / L
    P_ = lambda a, b: F.pt(s0 + ts * a - tz * b, o, z0 + tz * a + ts * b)  # noqa: E731
    for a, b, ua, ub in ((-R, 0, -R, 0), (0, L, 0, 0), (L, L + R, 0, R)):
        GLOW.quad(mat, P_(a, -R), P_(b, -R), P_(b, R), P_(a, R), F.vec(0, 1, 0), [(-R, ua), (-R, ub), (R, ub), (R, ua)])


def facade(F, L, widths, doors=(), centre=-1, lit=False):
    end = (L - sum(widths)) / 2
    edges = end + np.concatenate([[0], np.cumsum(widths)])
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        bay(F, a, b, i == centre, i in doors)
        if i:
            column(F, a)
    for a, b, q, sg in ((0, end + .15, edges[0] + .75, 1), (L - end - .15, L, edges[-1] - .75, -1)):
        F.face(P, a, b, 0, PAR)
        F.m.quad(P, F.pt(q, -D, 0), F.pt(G if sg > 0 else L - G, -G, 0), F.pt(G if sg > 0 else L - G, -G, F1), F.pt(q, -D, F1), F.vec(sg, 0, 0))
    F.box("Slab", G - .1, L - G + .1, -G - .1, -.45, -.1, F0, "bu")
    if lit:                                               # 每根柱子两条，墙角各一条，顶边通长一条
        for s in edges[1:-1]:
            led(F, s - .11, s - .11, .35, PAR - .04, .035), led(F, s + .11, s + .11, .35, PAR - .04, .035), halo(s, .35, s, PAR - .04, True)
        for s in (.05, L - .05):
            led(F, s, s, .35, PAR - .04, 0), halo(s, .35, s, PAR - .04)
        led(F, 0, L, PAR + .03, PAR + .03, .04), halo(0, PAR + .03, L, PAR + .03)
    # 女儿墙顶
    F.box("AluPanel", 0, L, -.55, .04, PAR, PAR + .06, "b")
    F.face(P, 0, L, TER, PAR, -.55)
    F.m.quad(P, F.pt(.55, -.55, TER), F.pt(L - .55, -.55, TER), F.pt(L - .55, -.55, PAR), F.pt(.55, -.55, PAR), F.vec(0, -1, 0))
    return edges


def neck(F, L):
    """上下两块之间退进去的一圈玻璃。"""
    n = round(L / 2.2)
    for i in range(n):
        window(F, L * i / n, L * (i + 1) / n, TER + .25, UB, 0, 2, .72, "Dark")
        if i % 4 == 0:
            F.box("Cream", L * i / n - .2, L * i / n + .2, -.05, .1, TER, UB, "btu")
    F.box("Dark", 0, L, -.05, .06, TER, TER + .25, "bu")


def crown(F, L, n):
    """顶上那一层：每格是四面往里收的斗形石板，中间一扇窄长窗。"""
    e = .9
    w = (L - 2 * e) / n
    z0, z1, w0, w1, d = 24.95, 30.55, 26.15, 29.3, .55
    F.face(P, 0, L, UB, z0), F.face(P, 0, L, z1, UT)
    F.face(P, 0, e, z0, z1), F.face(P, L - e, L, z0, z1)
    for i in range(n):
        a, b = e + w * i, e + w * (i + 1)
        s0, s1 = a + .36, a + 1.22
        A, B, C, E = (a, 0, z0), (b, 0, z0), (b, 0, z1), (a, 0, z1)
        q0, q1, q2, q3 = (s0, -d, w0), (s1, -d, w0), (s1, -d, w1), (s0, -d, w1)
        for p, nn in (((A, B, q1, q0), (0, w0 - z0, d)), ((E, C, q2, q3), (0, z1 - w1, -d)), ((A, E, q3, q0), (d, s0 - a, 0)), ((B, C, q2, q1), (-d, b - s1, 0))):
            pts = [F.pt(*k) for k in p]
            uv = [(k[0], -k[2]) for k in p] if nn[0] == 0 else [(k[1], -k[2]) for k in p]
            F.m.quad("Panel" if nn[0] == 0 else PH, *pts, F.vec(nn[0], nn[1], 0)[:2] + (nn[2],), uv)
        window(F, s0, s1, w0, w1, -d - .02, 1, .32, "Dark")
        for s in (a, b) if i == n - 1 else (a,):
            F.box("TrimWhite", s - .03, s + .03, -.01, .07, z0 - .3, z1 + .25, "b")
    F.box("AluPanel", 0, L, -.45, .05, UT, UT + .07, "b")


def rect(x0, x1, y0, y1):
    """四个立面：(坐标系, 长度)，顺序南、北、西、东。"""
    return [(Frame(m, (x0, y0), (0, 1), (-1, 0)), y1 - y0), (Frame(m, (x1, y0), (0, 1), (1, 0)), y1 - y0),
            (Frame(m, (x0, y0), (1, 0), (0, -1)), x1 - x0), (Frame(m, (x0, y1), (1, 0), (0, 1)), x1 - x0)]


W5 = [4.15] * 5
S, No, We, Ea = rect(X0, X1, Y0, Y1)
edges = facade(*S, W5 + [5.8] + W5, (4, 5, 6), 5, True)
OFF = []                                              # 夜景里正面二到五层不亮灯，只有门厅和顶层两头亮


def darken(first, keep=lambda i, q: False, to="GlassTealOff"):
    """把 Glass 里从第 first 块起、不满足 keep 的窗换成不亮的玻璃。"""
    g = m.d["Glass"]
    new, g[first:] = g[first:], []
    for i, q in enumerate(new):
        (g if keep(i, q) else m.d.setdefault(to, [])).append(q)


darken(0, lambda i, q: q[0][:, 2].max() < F1 + .1)
facade(*No, W5 + [5.8] + W5)
facade(*We, [4.04] * 12), facade(*Ea, [4.04] * 12)
m.poly("Roof", [(X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1)], TER)
u0, u1, v0, v1 = X0 + INSET, X1 - INSET, Y0 + INSET, Y1 - INSET
for k, (F, L) in enumerate(rect(u0 + .8, u1 - .8, v0 + .8, v1 - .8)):
    n0 = len(m.d["Glass"])
    neck(F, L)
    if not k:
        darken(n0)
for k, (F, L) in enumerate(rect(u0, u1, v0, v1)):
    n0 = len(m.d["Glass"])
    crown(F, L, 22 if L < 46 else 23)
    if k:
        continue
    for q in m.d["Glass"][n0:][:5] + m.d["Glass"][n0:][16:]:      # 顶层左边五扇、右边六扇亮白灯
        i_, j_ = divmod(int(glim.integers(16)), 4)
        while (i_ * .3819 + j_ * .7549) % 1 < .32:                # 和材质里挑亮灯房间的算法一致
            i_, j_ = divmod(int(glim.integers(16)), 4)
        q[2][:] += np.array([i_, j_]) - np.floor(q[2].mean(0))
        m.d.setdefault("GlassLit", []).append(q)
    del m.d["Glass"][n0 + 16:], m.d["Glass"][n0:n0 + 5]
    darken(n0)
    led(F, 0, L, UT + .035, UT + .035, .05), led(F, 0, L, UB + .05, UB + .05, 0)
    halo(0, UT + .035, L, UT + .035, x=u0, y=v0), halo(0, UB + .05, L, UB + .05, x=u0, y=v0)
    for s in (.04, L - .04):
        led(F, s, s, UB + .08, UT, 0), halo(s, UB + .08, s, UT, x=u0, y=v0)
m.poly(P, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)], UB, False)

# 屋顶：中间一个天井，两边各一个机房，四周空调外机
RZ, cx, cy = UT - .6, (u0 + u1) / 2, (v0 + v1) / 2
wx0, wx1, wy0, wy1 = cx - 9.4, cx + 12.2, cy - 6.1, cy + 6.1
for a, b, e, f in ((u0, wx0, v0, v1), (wx1, u1, v0, v1), (wx0, wx1, v0, wy0), (wx0, wx1, wy1, v1)):
    m.poly("Roof", [(a, e), (b, e), (b, f), (a, f)], RZ)
for F, L in rect(u0 + .45, u1 - .45, v0 + .45, v1 - .45):
    m.quad(P, F.pt(0, 0, RZ), F.pt(L, 0, RZ), F.pt(L, 0, UT), F.pt(0, 0, UT), F.vec(0, -1, 0))
for F, L in rect(wx0, wx1, wy0, wy1):
    m.quad(P, F.pt(0, 0, TER), F.pt(L, 0, TER), F.pt(L, 0, UT), F.pt(0, 0, UT), F.vec(0, -1, 0))
    F.box("AluPanel", -.0, L, 0, .25, RZ, UT, "bu")
m.poly("SkyGlass", [(wx0, wy0), (wx1, wy0), (wx1, wy1), (wx0, wy1)], TER + .1)
T = Frame(m, (0, 0), (1, 0), (0, 1))
for a, b in ((cy - 15.8, cy - 7.0), (cy + 7.0, cy + 15.8)):
    T.box(P, cx - 6.9, cx + 10.2, a, b, RZ, RZ + 3.5, "u")
    T.box("AluPanel", cx - 7.05, cx + 10.35, a - .15, b + .15, RZ + 3.5, RZ + 3.65)
    F = Frame(m, (cx - 6.9, a), (0, 1), (-1, 0))
    F.box("Dark", 1.5, 2.6, 0, .03, RZ + .1, RZ + 2.2, "b")
    window(F, 5.2, 6.4, RZ + 1.5, RZ + 2.4, .02, 2, 0, "Dark")
for k, x in enumerate((u1 - 3.0, u1 - 5.2, u0 + 2.6)):
    for y in np.arange(v0 + 4, v1 - 4, 1.45):
        if rng.random() < .12:
            continue
        F = Frame(m, (x, y), (0, 1), (-1, 0))
        F.box("PaintWhite", 0, 1.0, -.38, .38, RZ + .15, RZ + 1.75, "f")
        for z in (.15, .95):
            F.face("AC", 0, 1.0, RZ + z, RZ + z + .8, .38, [(0, 1), (1, 1), (1, 0), (0, 0)])
        F.box("Steel", .05, .95, -.3, .3, RZ, RZ + .15, "tu")
    m.tube("PaintWhite", [(x + .7, v0 + 3, RZ + .3), (x + .7, v1 - 3, RZ + .3)], .07, 8)

for y in np.arange(cy + .8, v1 - 1.6, 1.72):          # 屋顶南沿东半边一排光伏板（V0001:304）
    F = Frame(m, (u0 + 1.0, y), (0, 1), (-1, 0))
    a_, b_ = (0, RZ + .75), (-1.55, RZ + 1.35)
    m.quad("GlassDark", F.pt(0, *a_), F.pt(1.62, *a_), F.pt(1.62, *b_), F.pt(0, *b_), F.vec(0, .36, 0)[:2] + (.93,))
    m.quad("AluPanel", F.pt(0, a_[0], a_[1] - .04), F.pt(1.62, a_[0], a_[1] - .04), F.pt(1.62, b_[0], b_[1] - .04), F.pt(0, b_[0], b_[1] - .04), (0, 0, -1))
    for t_ in np.linspace(0, 1, 7):
        o_, z_ = a_[0] + (b_[0] - a_[0]) * t_, a_[1] + (b_[1] - a_[1]) * t_
        m.tube("Alu", [F.pt(0, o_, z_ + .004), F.pt(1.62, o_, z_ + .004)], .008, 4)
    for s_ in (0, .54, 1.08, 1.62):
        m.tube("Alu", [F.pt(s_, a_[0], a_[1] + .004), F.pt(s_, b_[0], b_[1] + .004)], .008, 4)
    for s_ in (.3, 1.3):
        m.tube("Steel", [F.pt(s_, b_[0] + .1, b_[1] - .05), F.pt(s_, b_[0] + .1, RZ)], .025, 5), m.tube("Steel", [F.pt(s_, a_[0] - .1, a_[1] - .02), F.pt(s_, a_[0] - .1, RZ)], .025, 5)

# ---- 门头：钢架玻璃雨篷、斜拉杆、立在前沿的金字、台阶
F = S[0]
a, b, sc = edges[4] - .7, edges[7] + .7, (edges[5] + edges[6]) / 2
cz, co = 4.45, 4.6
F.box("SkyGlass", a, b, -.4, co + .15, cz + .16, cz + .185)
for s in np.linspace(a + .1, b - .1, 9):
    big = .26 if round((s - a) / (b - a) * 8) % 2 == 0 else .15
    F.m.quad("FinGrey", F.pt(s, -.6, cz + .15), F.pt(s, co, cz + .15), F.pt(s, co, cz + .04), F.pt(s, -.6, cz - big), F.vec(1, 0, 0))
    F.m.quad("FinGrey", F.pt(s - .12, -.6, cz + .15), F.pt(s - .12, co, cz + .15), F.pt(s - .12, co, cz + .04), F.pt(s - .12, -.6, cz - big), F.vec(-1, 0, 0))
    F.m.quad("FinGrey", F.pt(s - .12, -.6, cz - big), F.pt(s, -.6, cz - big), F.pt(s, co, cz + .04), F.pt(s - .12, co, cz + .04), F.vec(0, .1, 0)[:2] + (-1,))
for o in np.arange(.2, co, .72):
    F.box("FinGrey", a, b, o - .04, o + .04, cz + .03, cz + .13)
F.box("FinGrey", a - .05, b + .05, co - .02, co + .12, cz - .02, cz + .16)
for s in edges[4:8]:
    F.m.tube("FinGrey", [F.pt(s, .02, 8.7), F.pt(s, 3.7, cz + .15)], .065, 10)
    F.box("FinGrey", s - .1, s + .1, -.05, .16, 8.45, 8.95)
z0 = cz + .42
F.box("Alu", a + .7, b - .7, 4.02, 4.08, z0 - .06, z0)
for s in np.linspace(a + 1, b - 1, 10):
    F.box("Alu", s - .025, s + .025, 4.02, 4.07, cz + .15, z0)
for ch, s in zip("文昌樓", (sc - 4.13, sc, sc + 4.13)):  # 淡金色立体字，每个字背后两根撑
    lt.put(F, "GoldPale", ch, s, z0 + 1.02, 1.95, 4.10, .10, "FZSTK.TTF")
for i in range(11):                                   # 右边一行竖的落款和一方红印
    F.box("GoldPale", sc + 5.55, sc + 5.55 + rng.uniform(.10, .17), 4.10, 4.14, z0 + 1.62 - .135 * i, z0 + 1.71 - .135 * i, "b", 0)
F.box("Red", sc + 5.80, sc + 5.98, 4.10, 4.14, z0 + .50, z0 + .68, "b", 0)
for z in (z0 + .1, z0 + 1.75):
    F.box("Alu", sc + 5.44, sc + 5.80, 4.05, 4.08, z, z + .03, "", 0)
F.box("Alu", sc + 5.46, sc + 5.50, 4.05, 4.08, z0, z0 + 1.8, "", 0)
for s in (sc - 4.13, sc, sc + 4.13):
    for q in (-.28, .28):
        F.m.tube("Alu", [F.pt(s + q, 4.04, z0), F.pt(s + q, 4.04, z0 + 1.35)], .02, 6)
F.box("Slab", a + .6, b - .6, -.45, 2.6, -.1, F0, "bu")
for k in range(1, 4):
    F.box("Slab", a + .6, b - .6, 2.6, 2.6 + .36 * k, -.1, F0 - .15 * k, "bu")

# ---- 楼前半圆广场：浅色石板，深色弧带和放射条，外圈路缘石
R, C = 31.0, (X0 + .5, MID)


def arc(mat, r0, r1, z, a0=-90.0, a1=90.0, n=72):
    t = np.radians(np.linspace(a0, a1, n + 1))
    for p, q in zip(t, t[1:]):
        k = [(C[0] - r * math.cos(w), C[1] + r * math.sin(w)) for r, w in ((r0, p), (r1, p), (r1, q), (r0, q))]
        m.quad(mat, *[(x, y, z) for x, y in k], (0, 0, 1))


arc("Slab", 0, R, .075)
for r0, r1 in ((12.0, 14.2), (18.6, 20.8), (R - 1.0, R - .5)):
    arc("SlabDark", r0, r1, .090)
for w in np.arange(-82.5, 90, 15):
    d = math.degrees(.22 / 25)
    arc("SlabDark", 20.8, R - 1.0, .090, w - d, w + d, 1)
t = np.radians(np.linspace(-90, 90, 97))
for p, q in zip(t, t[1:]):
    for r, z0_, z1_, sg in ((R + .18, 0, .2, 1), (R, .07, .2, -1)):
        k = [(C[0] - r * math.cos(w), C[1] + r * math.sin(w)) for w in (p, q)]
        w = (p + q) / 2
        m.quad("Curb", (*k[0], z0_), (*k[1], z0_), (*k[1], z1_), (*k[0], z1_), (-math.cos(w) * sg, math.sin(w) * sg, 0))
arc("Curb", R, R + .18, .2, n=96)
for q in ((X0 + .5, X1 + 6.5, C[1] - R, Y0 + 3), (X0 + .5, X1 + 6.5, Y1 - 3, C[1] + R), (X1 - 3, X1 + 6.5, Y0 + 3, Y1 - 3)):
    m.quad("Slab", (q[0], q[2], .075), (q[1], q[2], .075), (q[1], q[3], .075), (q[0], q[3], .075), (0, 0, 1))
for y in (C[1] - R - .18, C[1] + R):
    T.box("Curb", X0 + .5, X1 + 6.5, y, y + .18, -.05, .2, "u")


def bed(F, a, b, w=2.7):
    """墙根的花坛。"""
    F.box("Curb", a, b, .1, w, -.05, .17, "bu")
    F.box("Soil", a + .12, b - .12, .1, w - .12, .1, .19, "bu")
    for s in np.arange(a + .9, b - .6, 1.75):
        x, y, _ = F.pt(s + rng.uniform(-.2, .2), 1.35 + rng.uniform(-.4, .4), 0)
        put("BallB", x, y, .16, rng.uniform(.75, 1.15))        # 紫红色的圆球（V0001:304、2022 图文）
    for s in np.arange(a + .5, b - .3, .62):
        x, y, _ = F.pt(s, 2.25, 0)
        put("BallA", x, y, .12, rng.uniform(.28, .4))


bed(F, .3, a + .2), bed(F, b - .2, S[1] - .3)
for G_, L in (We, Ea):
    bed(G_, .3, L - .3, 2.2)
for side in (-1, 1):  # 种在圆石圈里的景观树，四根木撑
    for r, w in ((26.2, 28), (26.2, 42), (26.2, 56), (26.2, 70), (22.9, 35), (22.9, 50), (22.9, 65)):
        x, y = C[0] - r * math.cos(math.radians(w)), C[1] + side * r * math.sin(math.radians(w))
        m.cyl("Slab", x, y, 1.0, 0, .48, n=36), m.cyl("Slab", x, y, .82, .3, .48, n=36, inward=True)
        for t0, t1 in zip(np.linspace(0, 2 * math.pi, 37), np.linspace(0, 2 * math.pi, 37)[1:]):
            m.quad("Slab", *[(x + q * math.cos(v), y + q * math.sin(v), .48) for q, v in ((.82, t0), (1.0, t0), (1.0, t1), (.82, t1))], (0, 0, 1))
        m.cyl("Soil", x, y, .82, .3, .4, n=24, cap=True)
        for v in np.radians((45, 135, 225, 315)):
            m.tube("Bark", [(x + .62 * math.cos(v), y + .62 * math.sin(v), .38), (x + .06 * math.cos(v), y + .06 * math.sin(v), 1.5)], .028, 6)
        put("TreeF", x, y, .38, rng.uniform(.95, 1.15))


if __name__ == "__main__":
    nt.warp(m, tall=False)
    out = nt.dump(ROOT / "generated" / "instances_Wenchang.json", INST, 83, nt.relief)
    m.d["GlassTeal"] = m.d.pop("Glass")
    m.save(ROOT / "generated" / "meshes" / "SM_Wenchang.glb"), GLOW.save(ROOT / "generated" / "meshes" / "SM_WenchangGlow.glb")
    (ox, oy), al = c.to_world([(500, 1524)])[0], math.radians(3)          # 灯带真正照到墙和广场上的光：竖着的长灯管，上半截、下半截各一根
    out_ = [((X0 - .9), Y0 + s, z, 13.0, k, 900.0) for s in (.05, *edges[1:-1], S[1] - .05) for z, k in ((6.0, .30), (16.8, .30))]
    (ROOT / "generated" / "lamps_Wenchang.json").write_text(json.dumps([[float(ox + (x * math.cos(al) - y * math.sin(al)) * 100), float(oy + (x * math.sin(al) + y * math.cos(al)) * 100), z * 100, r * 100, k, t_] for x, y, z, r, k, t_ in out_]))
    print("文昌楼", m.count(), sorted(m.d), {k: len(v) for k, v in out.items()})
