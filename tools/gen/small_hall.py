"""小报告厅：粉色墙面的两层厅、北头半圆厅、深红花岗岩门廊、门前花砖广场和「团结奉献 务实争先」石墙。

依据：P0009（半圆厅）、P0010（石墙）、P0011（正面）、V0002:20（南墙和过道）、V0001:513（航拍）。
用法：python tools/gen/small_hall.py，输出 SM_SmallHall.glb、instances_SmallHall.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "gen")]
import campus_layout as c  # noqa: E402
import natural as nt  # noqa: E402
from meshkit import Frame, Mesh  # noqa: E402
from river_garden import path_x  # noqa: E402
from south_court import B0, pipe, window  # noqa: E402

rng = np.random.default_rng(83)
m, INST = Mesh(), {}
XS, XN, YW, YB = 57.2, 72.4, 9.8, 23.4     # 主体南墙、北端、西墙、东墙
WS = 49.0                                   # 文晟楼北墙
CX, CY, RD = 72.4, 16.9, 6.5                # 半圆厅圆心、半径
T1, T2 = 6.35, 8.7                          # 白挑檐顶、女儿墙顶
PK, GB, WH = "PinkStucco", "GreyBrick", "PaintWhite"


def put(kind, x, y, z=0.0, yaw=None, s=1.0):
    INST.setdefault(kind, []).append((x, y, z, rng.uniform(0, 360) if yaw is None else yaw, s))


def grille(F, s0, s1, z0, z1, o=.10):
    """白色防盗窗：竖条，上部弯成交叠的尖拱（P0011）。"""
    m_ = F.m
    zt = z1 - (s1 - s0) * .30
    n = round((s1 - s0) / .13)
    for i in range(n + 1):
        s = s0 + (s1 - s0) * i / n
        m_.tube("SteelWhite", [F.pt(s, o, z0), F.pt(s, o, zt)], .008, 4)
    w = (s1 - s0) / 3
    for i in range(4):
        for sg in (-1, 1):
            a = s0 + w * i
            t = np.linspace(0, 1, 8)
            q = [(a + sg * w * (1 - math.cos(v * math.pi / 2)), zt + (z1 - zt - .03) * math.sin(v * math.pi / 2)) for v in t]
            q = [k for k in q if s0 - .01 <= k[0] <= s1 + .01]
            if len(q) > 1:
                m_.tube("SteelWhite", [F.pt(s, o, z) for s, z in q], .008, 4)
    for z in (z0 + .02, (z0 + zt) / 2, zt, z1 - .02):
        F.box("SteelWhite", s0, s1, o - .012, o + .012, z - .012, z + .012, "blr")
    for s in (s0, s1):
        for z in (z0 + .1, z1 - .1):
            m_.tube("SteelWhite", [F.pt(s, 0, z), F.pt(s, o, z)], .01, 4)


def main_block():
    F = Frame(m, (XS, YW), (1, 0), (0, -1))  # 西立面，s 向北
    L, zu = XN - XS + 1.4, 5.05
    W = [(1.0 + 2.62 * i, 1.0 + 2.62 * i + 1.95) for i in range(5)]
    F.wall(PK, 0, L, 1.95, T2, [(a, b, 2.0, 4.35) for a, b in W] + [(a, b, zu, 5.98) for a, b in W], .16)
    F.box(GB, 0, L, -.1, .05, -.2, 1.95, "bu")
    for a, b in W:
        window(F, a, b, 2.0, 4.35, -.11, 4, .7), window(F, a, b, zu, 5.98, -.11, 4, 0)
        grille(F, a, b, 2.03, 4.32)
        F.box(PK, a - .33, a - .12, 0, .30, zu - .05, 5.95, "b")  # 托着挑檐的小牛腿
    F.box(WH, -.9, L, -.02, .95, 6.0, T1, "b")
    F.box(WH, -.02, L, -.1, .06, T2, T2 + .16, "")
    S = Frame(m, (XS, YW), (0, 1), (-1, 0))  # 南墙，朝过道
    M = YB - YW
    D = [(1.2, 2.7), (9.6, 11.1)]
    S.wall("Terracotta2", 0, M, 1.95, 6.0, [(a, b, 1.95, 3.55) for a, b in D], .16), S.wall(PK, 0, M, 6.0, T2, [(1.0 + 3.7 * i, 1.0 + 3.7 * i + 2.8, 6.9, 7.8) for i in range(3)], .12)
    S.wall(GB, 0, M, B0 - .3, 1.95, [(a, b, B0, 1.95) for a, b in D], .16, .03)
    for i in range(3):
        S.face(PK, 1.0 + 3.7 * i, 3.8 + 3.7 * i, 6.9, 7.8, -.12)
    for a, b in D:
        S.box("DoorRed", a, b, -.14, -.09, B0, 3.55, "bu")
        for u in (a + .06, (a + b) / 2 + .04):
            for z0, z1 in ((B0 + .15, B0 + .95), (B0 + 1.1, 2.75), (2.86, 3.42)):
                S.box("DoorRed", u, u + (b - a) / 2 - .10, -.09, -.065, z0, z1, "b")
        S.box("Gold", (a + b) / 2 - .10, (a + b) / 2 - .06, -.09, -.02, 1.85, 2.15, "b"), S.box("Gold", (a + b) / 2 + .06, (a + b) / 2 + .10, -.09, -.02, 1.85, 2.15, "b")
    # 东头那扇门两边：右边上下两块铜牌，左边两块铜牌、两张告示；墙角立着灭火器箱（V0002:22～24，字不抄）
    for s0, z0, w_, h_ in ((11.32, 2.80, .66, .46), (11.32, 2.32, .66, .46), (8.18, 2.86, .50, .36), (8.76, 2.86, .50, .36)):
        S.box("Gold", s0, s0 + w_, 0, .022, z0, z0 + h_, "b", .004)
    for s0, w_ in ((8.18, .50), (8.76, .50), (5.0, .55)):
        S.box("Alu", s0, s0 + w_, 0, .025, 2.0, 2.78, "b", .004), S.box("Paper", s0 + .03, s0 + w_ - .03, .025, .029, 2.03, 2.75, "b", 0)
    S.box("Red", 11.95, 12.32, .04, .26, B0, B0 + .78, "u"), S.box("Red", 11.91, 12.36, .02, .29, B0 + .78, B0 + .81, "u"), S.box("SteelWhite", 12.0, 12.27, .26, .264, B0 + .08, B0 + .42, "b", 0), S.box("Dark", 12.0, 12.27, .26, .263, B0 + .46, B0 + .72, "b", 0)
    for s0 in (12.07, 12.20):
        q_ = S.pt(s0, .275, 0)
        m.cyl("Red", q_[0], q_[1], .045, B0 + .44, B0 + .68, n=12, cap=True)
    S.box("SteelWhite", 3.4, 3.8, 0, .16, 2.3, 2.9, "b")
    S.box(WH, -.95, M, -.02, .95, 6.0, T1, "b"), S.box(WH, -.06, M, -.1, .06, T2, T2 + .16)
    pipe(S, 8.6, T1, T2)
    E = Frame(m, (XS, YB), (1, 0), (0, 1))
    m_box = Frame(m, (0, 0), (1, 0), (0, 1))
    m_box.box(GB, XS - .045, XS + .10, YB - .12, YB + .065, -.2, 1.96, "")  # 墙角砌实，不然漏光
    # 东墙朝着和教学楼之间的窄道：灰砖勒脚、带尖拱铁栅的长窗，地面水磨石带粉边（V0002:33～40）
    M2, W2 = XN - XS + 1.4, [(1.1 + 3.0 * i, 1.1 + 3.0 * i + 2.0) for i in range(5)]
    E.wall(PK, 0, M2, 1.5, T2, [(a, b, 1.75, 3.9) for a, b in W2], .16), E.box(WH, 0, M2, -.1, .06, T2, T2 + .16), E.box(GB, 0, M2, -.1, .05, -.2, 1.5, "bu")
    for a, b in W2:
        window(E, a, b, 1.75, 3.9, -.11, 3, .7), grille(E, a, b, 1.78, 3.87)
    E.box(WH, -.95, M2, -.02, .60, 6.0, T1, "b")
    Q = Frame(m, (0, 0), (1, 0), (0, 1))
    Q.box("Floor2", XS, 63.6, YB + .05, 26.05, -.2, B0 - .025, "ulbf")
    m.quad("Floor2", (XS - .06, YB + .05, B0 - .022), (XS + .06, YB + .05, B0 - .022), (XS + .06, 26.05, B0 - .022), (XS - .06, 26.05, B0 - .022), (0, 0, 1))  # 盖住两块地面的接缝
    for y in (YB + .07, 25.75):
        m.quad("PinkDeep", (XS, y, B0 - .018), (63.6, y, B0 - .018), (63.6, y + .24, B0 - .018), (XS, y + .24, B0 - .018), (0, 0, 1))
    for k in range(1, 6):  # 窄道北头下到花架的台阶
        Q.box("GraniteSteps", 63.58, 63.6 + .32 * k, YB + .05, 27.2, -.2, B0 - .025 - .147 * k, "ulb", .008)
    N = Frame(m, (XN + 1.4, YW), (0, 1), (1, 0))  # 半圆厅两边的北墙
    N.wall(PK, 0, CY - RD - YW + .3, 0, T2, [], .1), N.box(GB, 0, CY - RD - YW + .3, 0, .05, -.2, 1.95, "bu")
    N.box(WH, -.95, CY - RD - YW + .4, -.02, .95, 6.0, T1, "b"), N.box(WH, -.06, M, -.1, .06, T2, T2 + .16)
    N.wall(PK, 0, M, T1 - .4, T2, [], .1)
    m.quad("RoofGrey", (XS, YW, T2 - .55), (XN + 1.4, YW, T2 - .55), (XN + 1.4, YB, T2 - .55), (XS, YB, T2 - .55), (0, 0, 1))
    for x0, x1, y0, y1, o in ((XS, XN + 1.4, YW, YW, (0, 1)), (XS, XN + 1.4, YB, YB, (0, -1)), (XS, XS, YW, YB, (1, 0)), (XN + 1.4, XN + 1.4, YW, YB, (-1, 0))):
        q = .1
        a, b = (x0 + o[0] * q, y0 + o[1] * q), (x1 + o[0] * q, y1 + o[1] * q)
        m.quad(PK, (*a, T2 - .55), (*b, T2 - .55), (*b, T2), (*a, T2), (*o, 0))
    F.box("Concrete", 6, L - .3, -8.3, -8.0, T2 - .55, T2 + .75)  # 屋顶上旧的混凝土字牌架


def drum():
    """北头半圆厅：两层弧形玻璃、粉柱、两圈白挑檐，屋顶平台上再退一圈矮墙（P0009）。"""
    cx = XN + 1.4
    th = np.radians(np.linspace(-90, 90, 73))

    def band(mat, r, z0, z1, sg=1):
        pos = np.array([[(cx + r * math.cos(t), CY + r * math.sin(t), z) for t in th] for z in (z0, z1)])
        nr = np.array([[(sg * math.cos(t), sg * math.sin(t), 0) for t in th]] * 2)
        m.grid(mat, pos, nr, np.array([[(r * t, -z) for t in th] for z in (z0, z1)]))

    def ring(mat, r0, r1, z, up):
        pos = np.array([[(cx + r * math.cos(t), CY + r * math.sin(t), z) for t in th] for r in (r0, r1)])
        m.grid(mat, pos, np.full(pos.shape, [0, 0, up], float), pos[..., [1, 0]])
    for z0, z1 in ((-.2, .95), (3.45, 3.95), (5.55, 6.0)):
        band(GB if z0 < 0 else PK, RD, z0, z1), ring(PK, RD - .2, RD, z1, 1), ring(PK, RD - .2, RD, z0, -1)
    for z0, z1 in ((.95, 3.45), (3.95, 5.55)):  # 玻璃和帘子
        for i in range(6):
            a, b = -90 + 30 * i + 3.0, -90 + 30 * i + 27.0
            t = np.radians(np.linspace(a, b, 9))
            pos = np.array([[(cx + (RD - .15) * math.cos(v), CY + (RD - .15) * math.sin(v), z) for v in t] for z in (z0, z1)])
            nr = np.array([[(math.cos(v), math.sin(v), 0) for v in t]] * 2)
            m.grid("Curtain" if z0 < 1 else "SkyGlass", pos, nr, np.array([[(RD * v, -z) for v in t] for z in (z0, z1)]))
            for v in np.radians(np.linspace(a, b, 4)):
                m.cyl("Alu", cx + (RD - .13) * math.cos(v), CY + (RD - .13) * math.sin(v), .03, z0, z1, n=6)
        for i in range(7):  # 柱子
            v = math.radians(-90 + 30 * i)
            K = Frame(m, (cx + RD * math.cos(v), CY + RD * math.sin(v)), (-math.sin(v), math.cos(v)), (math.cos(v), math.sin(v)))
            K.box("PinkDeep", -.36, .36, -.22, .02, z0, z1, "bu")
    for r0, r1, z0, z1, mt in ((RD - .3, RD + 1.15, 6.0, T1, WH), (3.6, 5.0, 7.75, 8.0, WH)):
        band(mt, r1, z0, z1), ring(mt, r0, r1, z0, -1), ring(mt, r0, r1, z1, 1), band(mt, r0, z0, z1, -1)
    ring("RoofGrey", 0, RD + .1, T1 + .01, 1), band(PK, RD - .4, T1, T1 + .75), band(PK, RD - .6, T1, T1 + .75, -1), ring(WH, RD - .65, RD - .35, T1 + .75, 1)
    band(PK, 4.2, T1, 7.75), ring("RoofGrey", 0, 3.7, 7.9, 1)
    for v in np.radians((-60, -20, 20, 60)):
        put("BallA", cx + 5.0 * math.cos(v), CY + 5.0 * math.sin(v), T1, None, .9)


def porch():
    """深红花岗岩门廊：一头搭在文晟楼北墙上，方柱、厚梁、白格栅顶，下面六级通长台阶（P0011）。"""
    x0, x1, yf = WS, 68.6, 4.4
    F = Frame(m, (x0, yf), (1, 0), (0, -1))
    L, z0, z1 = x1 - x0, 4.55, 5.85
    for a, b, o0, o1 in ((0, L, -.55, 0), (L - .55, L, YW * -1 + yf, -.55)):
        F.box("GraniteMaroon", a, b, o0, o1, z0, z1, "")
    F.box("Concrete", 0, L - .5, -(YW - yf), -.5, z1 - .32, z1 - .12)
    for s in np.arange(.4, L - .6, .62):  # 白色梁格
        F.box(WH, s - .06, s + .06, -(YW - yf), -.55, z0 + .30, z1 - .32, "t")
    for s in np.arange(1.96, L, 1.96):  # 面板的竖缝
        F.box("Dark", s - .004, s + .004, .0, .002, z0, z1, "b")
    cols = [(L - .30, -.30), (L - 4.75, -.30), (L - 9.2, -.30), (L - 13.9, -.30), (L - 13.9, -3.2), (L - 18.6, -.30)]
    for s, o in cols:
        F.box("GraniteMaroon", s - .31, s + .31, o - .31, o + .31, B0 + .18, z0, "tu"), F.box("GraniteDark", s - .36, s + .36, o - .36, o + .36, B0, B0 + .18, "u")
    F.face("SignSmallHall", L / 2 - .4, L / 2 + 7.2, z0 + .05, z0 + .05 + 7.6 * 512 / 4096 * 1.28, .035, [(1, 1), (0, 1), (0, 0), (1, 0)])
    for k in range(1, 4):
        F.face("SignSmallHall", L / 2 - .4, L / 2 + 7.2, z0 + .05, z0 + .05 + 7.6 * 512 / 4096 * 1.28, .035 + .012 * k, [(1, 1), (0, 1), (0, 0), (1, 0)])
    # 平台、过道地面和台阶
    F.box("GraniteSteps", 0, L + .6, -(YW - yf), .8, -.2, B0, "bu")
    P = Frame(m, (WS, YW), (1, 0), (0, 1))
    P.box("Floor2", 0, XS - WS, 0, 26.6 - YW, -.2, B0 - .025, "bfu")
    for k in range(1, 6):
        F.box("GraniteSteps", 0, L + .6 + .34 * k, -(YW - yf), .8 + .34 * k, -.2, B0 - .15 * k, "bu", .008)


def plaza():
    """门前广场：红白黄花砖格子，边上一圈铸铁箅子，北边一条乱石铺的小路。"""
    x0, x1, y0, y1 = 49.6, 79.0, -20.4, 1.9
    z = .10
    P4 = nt.plaid(4, 1, False)

    def kind(i, j):                                    # 北边三排错开的白方块（V0001:513 航拍、2023-09 图文第 9 张），其余红底黄绿线
        k = 157 - i
        if k < 9:
            return "PvWhite" if k % 3 < 2 and (j + k // 3) % 3 < 2 else "PvRed"
        return "PvWhite" if j in (1, 2) and i % 3 < 2 else P4(i, j)
    nt.relief_yard(m, put, rng, x0, x1, y0, y1, z, kind)
    G = Frame(m, (0, 0), (1, 0), (0, 1))
    nt.curb(m, rng, x0 - .15, x0, y0, y1, -.05, .15)
    # 靠主路一边：一截截铸铁箅子，框边生锈，再往里是一条后补的粉色水泥（P0001）
    for lx, a, b, e, f, z_ in ((0, x1, x1 + .42, y0, 6.0, .104), (1, x0, x1, y0 - .42, y0 - .04, .088)):
        n = round(((b - a) if lx else (f - e)) / .5)
        for i in range(n):
            q = (a + (b - a) * i / n, a + (b - a) * (i + 1) / n, e, f) if lx else (a, b, e + (f - e) * i / n, e + (f - e) * (i + 1) / n)
            z1, t = z_ + rng.normal(0, .0035), rng.normal(0, .003)
            m.quad("Drain", (q[0], q[2], z1 - t), (q[1], q[2], z1 + t), (q[1], q[3], z1 + t), (q[0], q[3], z1 - t), (0, 0, 1))
            G.box("Rust", *((q[1] - .006, q[1] + .006, q[2], q[3]) if lx else (q[0], q[1], q[3] - .006, q[3] + .006)), 0, z_ + .008, "u")
        for q in (((a, b, e, e + .02), (a, b, f - .02, f)) if lx else ((a, a + .02, e, f), (b - .02, b, e, f))):
            G.box("Rust", *q, 0, z_ + .008, "u")
    s_ = np.arange(x0, x1 + .01, .11)
    e_ = .40 * (1 + .30 * nt.noise(s_, 0 * s_, 1.3, 63) + .22 * nt.noise(s_, 0 * s_, .37, 64)) + rng.normal(0, .012, len(s_))
    g_ = np.array([[(p, y0 - .05, .098) for p in s_], [(p, y0 + q * .85, .104) for p, q in zip(s_, e_)], [(p, y0 + q, .098) for p, q in zip(s_, e_)]])
    m.grid("PatchPink", g_, np.broadcast_to([0., 0, 1], g_.shape).copy(), g_[..., [1, 0]] * [1, -1])
    nt.crazy(m, rng, lambda s, t: (x1 + 2.91 + t, s), y0, 6.0, -2.49, 2.49, .095)
    nt.curb(m, rng, x1 + 5.4, x1 + 5.55, y0, 6.0, -.05, .16)
    for x, y in ((54.6, -17.6), (70.6, -17.6)):  # 广场上两棵广玉兰
        G.box("Curb", x - 1.25, x + 1.25, y - 1.25, y + 1.25, 0, .24, "u"), G.box("Soil", x - 1.13, x + 1.13, y - 1.13, y + 1.13, .2, .245, "u")
        put("TreeM", x, y, .2, None, rng.uniform(.86, .95))
        for _ in range(7):
            put("GrassA", x + rng.uniform(-.6, .6), y + rng.uniform(-.6, .6), .24, None, .8)


def rock_wall():
    """「团结奉献 务实争先」：一整条劈裂面的灰白花岗石，红色行书，下面黑石座（P0010）。"""
    # 在台阶北边、广场东北角，和报告厅正面平行，字朝西对着主路（V0001:513 航拍；2026-12-22 用户问起后核对，原来横在广场北边是错的）
    L, H, D = 7.6, 1.45, .62
    F = Frame(m, (71.5, 2.35), (1, 0), (0, -1))
    F.box("GraniteDark", -.5, L + .5, -D - .3, .3, 0, .22, "u"), F.box("GraniteDark", -.2, L + .2, -D - .15, .15, .22, .34, "u")
    r = np.random.default_rng(9)
    nu, nv = 85, 17
    U, V = np.meshgrid(np.linspace(0, L, nu), np.linspace(.34, .34 + H, nv))
    top = .05 * np.sin(np.linspace(0, 7, nu)) + r.normal(0, .012, nu) + np.linspace(-.12, .05, nu)
    V = .34 + (V - .34) * (1 + top / H)
    for o, sg in ((0, 1), (-D, -1)):
        d = r.normal(0, .016, U.shape) + .012 * np.sin(U * 6 + V * 9)
        pos = np.stack([np.stack([np.array(F.pt(U[i, j], o + sg * d[i, j], V[i, j])) for j in range(nu)]) for i in range(nv)])
        n = np.cross(np.gradient(pos, axis=1), np.gradient(pos, axis=0))
        n /= np.linalg.norm(n, axis=2)[..., None]
        n *= np.where((n @ np.array(F.vec(0, sg, 0))) < 0, -1, 1)[..., None]
        m.grid("RockFace", pos, n, np.dstack([U, -V]))
        if sg > 0:
            front = pos
        else:
            back = pos
    for a, b, up in ((front[-1], back[-1], (0, 0, 1)), (front[:, 0], back[:, 0], F.vec(-1, 0, 0)), (front[:, -1], back[:, -1], F.vec(1, 0, 0))):
        g = np.stack([a, b])
        m.grid("RockFace", g, np.broadcast_to(np.array(up, float), g.shape).copy(), np.stack([np.stack([np.arange(len(a)) * .1, 0 * a[:, 0]], 1), np.stack([np.arange(len(a)) * .1, 0 * a[:, 0] + D], 1)]))
    F.face("SignUnity", .55, L - .55, .62, .62 + (L - 1.1) / 8, .05, [(1, 1), (0, 1), (0, 0), (1, 0)])


def green():
    for x, y, s in ((88.8, 12.5, .92), (77.4, 8.0, .74), (89.2, 19.6, 1.0), (78.6, 29.8, .9)):  # 半圆厅外的松树
        put("TreeP", x, y, 0, None, s)
    for i in range(16):
        v = math.radians(-80 + 160 * i / 15)
        x, y = XN + 1.4 + 7.9 * math.cos(v), CY + 7.9 * math.sin(v)
        if y < 22.6 and x < path_x(y) - 3.1:  # 让开花架和石板路
            put("BallA" if i % 3 else "BallB", x, y, 0, None, rng.uniform(.7, 1.1))
    px = lambda y: np.interp(y, [-20, 7, 10, 13, 16, 19], [81.91, 81.91, 82.4, 83.6, 84.35, 84.6])
    aw = lambda x, y: np.minimum(np.minimum(np.hypot(x - XN - 1.4, y - CY) - RD - .15, np.maximum(x - XN - 2, YW - y)), px(y) - 2.44 - x)
    for y0, y1 in ((8.6, 23.5), (27.3, 28.5)):
        nt.lawn(m, put, rng, 74.0, 82.3, y0, y1, .075, away=aw, weeds=.24)
    for y in np.arange(-18, 7, 2.6) + rng.normal(0, .4, 10):
        put("BallA", 85.6 + rng.normal(0, .12), y, 0, None, rng.uniform(.65, 1.3))
    for x in np.arange(75.0, 79, 1.1):
        put("BallA", x, 5.6 + rng.uniform(-.4, .4), 0, None, rng.uniform(.8, 1.1))


if __name__ == "__main__":
    main_block(), drum(), porch(), plaza(), rock_wall(), green()
    nt.warp(m, tall=False)
    out = nt.dump(ROOT / "generated" / "instances_SmallHall.json", INST, 53, nt.relief)
    m.save(ROOT / "generated" / "meshes" / "SM_SmallHall.glb")
    print("小报告厅", m.count(), sorted(m.d), {k: len(v) for k, v in out.items()})
