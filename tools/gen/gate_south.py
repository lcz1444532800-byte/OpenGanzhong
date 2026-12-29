"""南门：大挑檐雨棚、圆柱、门卫室、伸缩门、道闸、石球、校名墙，以及门外的金海路。

坐标和 south_court.py 一样。雨棚轮廓从卫星图量，高度和构件对照 2021、2025 年视频推算，没有实测。
用法：python tools/gen/gate_south.py，输出 SM_GateSouth.glb 和 instances_GateSouth.json。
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
from south_court import window  # noqa: E402

rng = np.random.default_rng(1682)
m = Mesh()
F = Frame(m, (0, 0), (1, 0), (0, 1))
CX0, CX1, CY0, CY1 = -97.0, -83.2, -58.8, -20.8  # 雨棚外缘
BOT = 5.9
INST = {}


def put(kind, x, y, z=0.0, yaw=None, s=1.0):
    INST.setdefault(kind, []).append((x, y, z, rng.uniform(0, 360) if yaw is None else yaw, s))


def flat(mat, x0, x1, y0, y1, z):
    m.quad(mat, (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), (0, 0, 1))


def sphere(mat, x, y, z, r, n=24):
    t = np.linspace(0, math.pi, 13)
    U, V = np.meshgrid(np.linspace(0, 2 * math.pi, n + 1), t)
    nr = np.dstack([np.sin(V) * np.cos(U), np.sin(V) * np.sin(U), -np.cos(V)])
    m.grid(mat, nr * r + [x, y, z], nr, np.dstack([U * r, V * r]))


# ---------------------------------------------------------------- 雨棚
def ring(mat, o0, z0, o1, z1, sides="snwe", inner=False):
    """沿雨棚四边走一圈的线脚，转角 45° 相接；o 是比外缘多出多少。"""
    def cor(o):
        return [(CX0 - o, CY0 - o), (CX1 + o, CY0 - o), (CX1 + o, CY1 + o), (CX0 - o, CY1 + o)]
    a, b = cor(o0), cor(o1)
    for i, (k, n) in enumerate((("w", (0, -1)), ("n", (1, 0)), ("e", (0, 1)), ("s", (-1, 0)))):
        if k in sides:
            j = (i + 1) % 4
            dz, do = z1 - z0, o1 - o0
            nn = (n[0] * dz, n[1] * dz, -do) if not inner else (-n[0], -n[1], 0)
            if abs(dz) < 1e-6:
                nn = (0, 0, 1)
            L = (a[i], a[j], b[j], b[i])
            uv = [(p[1] if k in "ns" else p[0], -z) for p, z in zip(L, (z0, z0, z1, z1))]
            m.quad(mat, (*a[i], z0), (*a[j], z0), (*b[j], z1), (*b[i], z1), nn, uv if abs(dz) > 1e-6 else None)


ring("GateAlu", -.35, BOT, -.35, 6.18)
ring("GateAlu", -.35, 6.18, -.5, 6.181)
ring("GateAlu", -.5, 6.18, -.5, 7.12)
ring("Alu", -.5, 7.12, -.36, 7.13)
ring("GateAlu", -.36, 7.13, -.24, 7.45)
ring("Alu", -.10, 7.45, -.08, 7.50)
ring("GateAluTop", -.06, 7.50, .26, 8.10)
ring("Alu", .26, 8.10, .27, 8.13), ring("Alu", .27, 8.13, -.02, 8.131)
ring("GateAlu", -.22, 7.55, -.02, 8.131, inner=True)
for o0, o1, z in ((-.36, -.06, 7.45),):  # 线脚底面
    for x0, x1, y0, y1 in ((CX0 - o1, CX0 - o0, CY0, CY1), (CX1 + o0, CX1 + o1, CY0, CY1), (CX0, CX1, CY0 - o1, CY0 - o0), (CX0, CX1, CY1 + o0, CY1 + o1)):
        m.quad("Dark", (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), (0, 0, -1))
S = Frame(m, (CX0, 0), (0, 1), (-1, 0))
s0, s1 = CY0 + 1.2, CY1 - 3.5  # 正面的条形屏，关着；东端位置按 2025-07 原图
S.box("Alu", s0 - .05, s1 + .05, -.50, -.425, 6.27, 7.04, "b"), S.face("LedOff", s0, s1, 6.32, 6.99, -.415)
# 蓝色压型钢板屋面，中间微微隆起
xm, e = (CX0 + CX1) / 2, .22
for x0, x1, z0, z1 in ((CX0 + e, xm, 7.62, 7.95), (xm, CX1 - e, 7.95, 7.62)):
    p = [(x0, CY0 + e, z0), (x1, CY0 + e, z1), (x1, CY1 - e, z1), (x0, CY1 - e, z0)]
    m.quad("RoofBlue", *p, (z0 - z1, 0, 7.0), [(k[1], k[0]) for k in p])
F.box("RoofBlue", CX0 + e, CX1 - e, (CY0 + CY1) / 2 - .15, (CY0 + CY1) / 2 + .15, 7.6, 7.98, "u")
# 底面不吊顶，露出钢架：外圈方管，中间纵横圆管加斜撑，上面是深色压型板
ZT = BOT + .62
m.quad("RoofUnder", (CX0 + .35, CY0 + .35, ZT), (CX1 - .35, CY0 + .35, ZT), (CX1 - .35, CY1 - .35, ZT), (CX0 + .35, CY1 - .35, ZT), (0, 0, -1))
for a_ in ((CX0 + .35, CX0 + .47, CY0 + .35, CY1 - .35), (CX1 - .47, CX1 - .35, CY0 + .35, CY1 - .35), (CX0 + .35, CX1 - .35, CY0 + .35, CY0 + .47), (CX0 + .35, CX1 - .35, CY1 - .47, CY1 - .35)):
    a_ = (a_[0] + .012, a_[1] - .012, a_[2] + .012, a_[3] - .012)  # 四面往里缩一点，不和铝板贴在同一个面上
    F.box("TrussGrey", *a_, BOT - .02, BOT + .12)
xs = np.linspace(CX0 + .41, CX1 - .41, 7)
ys = np.linspace(CY0 + .41, CY1 - .41, 17)
for x in xs:
    m.tube("TrussGrey", [(x, ys[0], BOT + .06), (x, ys[-1], BOT + .06)], .042, 8)
for i, y in enumerate(ys):
    m.tube("TrussGrey", [(xs[0], y, BOT + .06), (xs[-1], y, BOT + .06)], .042, 8)
    m.tube("TrussGrey", [(xs[0], y, ZT - .05), (xs[-1], y, ZT - .05)], .035, 6)
    for j, x in enumerate(xs[:-1]):
        z = (BOT + .06, ZT - .05) if (i + j) % 2 else (ZT - .05, BOT + .06)
        m.tube("TrussGrey", [(x, y, z[0]), (xs[j + 1], y, z[1])], .022, 6)
        if i < len(ys) - 1 and (i + j) % 2:
            m.tube("TrussGrey", [(x, y, BOT + .06), (xs[j + 1], ys[i + 1], BOT + .06)], .022, 6)
for y in np.arange(CY0 + 3, CY1, 6.2):
    for x in (-94.0, -86.2):
        m.cyl("Lamp", x, y, .16, BOT - .01, BOT + .03, n=20, cap=True)

for y in (-24.6, -56.6):
    for x in (-93.0, -87.2):
        for r0, r1, z0, z1 in ((.62, .62, 0, .05), (.62, .60, .05, .08), (.57, .57, .08, .14), (.57, .51, .14, .21)):  # 喇叭形柱脚
            m.cyl("StoneGrey", x, y, r0, z0, z1, r1=r1, n=56, cap=True)
        m.cyl("StoneGrey", x, y, .505, .21, .98, n=56)
        m.cyl("Steel", x, y, .512, .98, 1.02, n=56, cap=True)
        for k in range(8):
            z = 1.02 + .55 * k
            m.cyl("BrownStone", x, y, .488, z + .006, z + .51, n=56, cap=True)
            m.cyl("Steel", x, y, .496, z + .51, z + .55, n=56, cap=True)
        m.cyl("StoneGrey", x, y, .44, 5.42, 5.46, n=40, cap=True)
        for u, w in ((1, 0), (0, 1)):  # 柱头：上宽下窄的十字钢板
            for sg in (1, -1):
                q = [(sg * .06, 5.46), (sg * .30, 5.46), (sg * .46, BOT + .02), (sg * .06, BOT + .02)]
                for t_ in (.09, -.09):
                    m.quad("TrussGrey", *[(x + u * a_ + w * t_, y + w * a_ + u * t_, z_) for a_, z_ in q], (w * t_, u * t_, 0))
                a_, b_ = q[1], q[2]
                m.quad("TrussGrey", *[(x + u * k_[0] + w * t_, y + w * k_[0] + u * t_, k_[1]) for k_, t_ in ((a_, -.09), (a_, .09), (b_, .09), (b_, -.09))], (u * sg, w * sg, -.35))
        F.box("TrussGrey", x - .13, x + .13, y - .13, y + .13, 5.44, BOT + .1, "ut")
    m.tube("Dark", [(-93.0 + .1, y - .53, .1), (-93.0 + .1, y - .53, BOT)], .03, 8)

# ---------------------------------------------------------------- 门卫室：圆角，上面一圈实墙，下面玻璃
gx0, gx1, gy0, gy1, gr = -92.6, -82.6, -55.6, -40.9, 1.7
path = []
for (x, y), a0 in (((gx0 + gr, gy1 - gr), 90), ((gx0 + gr, gy0 + gr), 180), ((gx1 - gr, gy0 + gr), 270), ((gx1 - gr, gy1 - gr), 0)):
    for v in np.radians(np.linspace(a0, a0 + 90, 6)):
        path.append((x + gr * math.cos(v), y + gr * math.sin(v)))
# 按中心角排好，保证绕一圈
gc = ((gx0 + gx1) / 2, (gy0 + gy1) / 2)
path.sort(key=lambda p: math.atan2(p[1] - gc[1], p[0] - gc[0]))
path = [p for i, p in enumerate(path) if math.dist(p, path[i - 1]) > 1e-4]  # 圆角和直边交界处的重复点会让法线乱掉，冒尖刺
PN = len(path)
nrm = []
for i in range(PN):  # 每个转折点的外法线
    e0, e1 = np.subtract(path[i], path[i - 1]), np.subtract(path[(i + 1) % PN], path[i])
    q = np.array([e0[1], -e0[0]]) / (np.linalg.norm(e0) + 1e-9) + np.array([e1[1], -e1[0]]) / (np.linalg.norm(e1) + 1e-9)
    q = q / np.linalg.norm(q)
    nrm.append(q if q @ (np.array(path[i]) - gc) > 0 else -q)
Lp = np.concatenate([[0], np.cumsum([math.dist(path[i], path[(i + 1) % PN]) for i in range(PN)])])


def around(mat, z0, z1, o0, o1=None):
    """绕门卫室一圈的墙带；o 是比外墙线多出多少。"""
    o1 = o0 if o1 is None else o1
    idx = [i % PN for i in range(PN + 1)]
    pos = np.array([[(path[i][0] + nrm[i][0] * o, path[i][1] + nrm[i][1] * o, z) for i in idx] for o, z in ((o0, z0), (o1, z1))])
    k = np.array([[(*nrm[i], 0) if z1 > z0 else (0, 0, 1 if o1 < o0 else -1) for i in idx]] * 2, float)
    m.grid(mat, pos, k, np.array([[(l, -z) for l in Lp] for z in (z0, z1 + (abs(o1 - o0) if z1 == z0 else 0))]))


around("BrownStone", 0, .93, 0), around("Slab", .93, .97, .03), around("Slab", .97, .97, .03, -.2), around("Slab", .93, .93, 0, .03)
around("Dark", .97, 2.95, -.14)
for z in (3.42, 3.88, 4.34):  # 石材横缝嵌不锈钢条
    around("Alu", z, z + .03, .066), around("Alu", z + .03, z + .03, .066, .05)
around("BrownStone", 2.95, 4.80, .06), around("Dark", 2.95, 2.95, -.2, .06)
around("GateAlu", 4.80, 4.90, .11), around("GateAlu", 4.80, 4.80, .06, .11), around("GateAlu", 4.90, 4.90, .11, -.2)
for i, p in enumerate(path):
    q = path[(i + 1) % PN]
    d = math.dist(p, q)
    if d < 1e-6:
        continue
    n = np.array([q[1] - p[1], p[0] - q[0]]) / d
    n = n if n @ (np.array(p) - gc) > 0 else -n
    G = Frame(m, p, (q[0] - p[0], q[1] - p[1]), n)
    k = max(1, round(d / 1.5)) if d > 3 else 1
    for j in range(k):
        window(G, d * j / k, d * (j + 1) / k, .97, 2.95, -.05, 1, .7, "Alu")
m.poly("Roof", path, 4.8)
W_ = Frame(m, (gx0, 0), (0, 1), (-1, 0))  # 南面上半截墙上的三行红字
W_.face("SignValues", gy1 - gr - 6.4, gy1 - gr - .2, 3.10, 4.65, .066, [(0, 1), (1, 1), (1, 0), (0, 0)])
G = Frame(m, (0, gy1), (1, 0), (0, 1))  # 东侧的门
G.box("Dark", -86.6, -85.5, -.05, .09, .1, 2.5, "b"), G.box("Alu", -86.7, -85.4, .02, .11, 2.5, 2.58, "b")
G.box("Slab", -87.0, -85.1, 0, .9, 0, .12, "bu")


# ---------------------------------------------------------------- 伸缩门、道闸、石球
def folding(x, y0, y1, h=1.32):
    """不锈钢伸缩门：一排门框，中间交叉连杆。"""
    n = round(abs(y1 - y0) / .36)
    ys = np.linspace(y0, y1, n + 1)
    for i, y in enumerate(ys):
        for q in (-.17, .17):
            F.box("GateAluPost", x + q - .022, x + q + .022, y - .027, y + .027, .09, h - .05, "u", .008)
            m.cyl("GateAluPost", x + q, y, .030, h - .05, h, n=12, r1=.012, cap=True)
        for z in (.30, .80, h - .22):
            F.box("GateAluPost", x - .15, x + .15, y - .012, y + .012, z, z + .03, "lr", .004)
        if i % 2 == 0:
            for q in (-.17, .17):
                m.cyl("Dark", x + q, y, .045, 0, .09, n=12, cap=True)
        if i < n:
            for q in (-.17, .17):
                for za, zb in ((.18, .50), (.50, .18), (.50, .82), (.82, .50), (.82, 1.14), (1.14, .82)):
                    m.tube("GateAluPost", [(x + q, y, za), (x + q, ys[i + 1], zb)], .011, 6)


GX = -90.0
folding(GX, -25.2, -31.35, 1.5), folding(GX, -32.15, -36.2, 1.5)
for y in (-31.98, -31.56):  # 两个机头，顶上各有一对橙色警示灯
    F.box("Steel", GX - .22, GX + .22, y - .17, y + .17, .08, 1.52, bevel=.03), F.box("Dark", GX - .235, GX - .215, y - .11, y + .11, .95, 1.34, bevel=.01)
    F.box("Dark", GX - .24, GX + .24, y - .19, y + .19, .02, .12)
    m.tube("Red", [(GX - .236, y + .07 * math.cos(v), 1.17 + .07 * math.sin(v)) for v in np.linspace(0, 6.4, 20)], .008, 5)
    for q in (-.08, .08):
        m.cyl("LampOrange", GX, y + q, .05, 1.52, 1.63, n=16, r1=.035, cap=True)
flat("Steel", GX - .02, GX + .02, -36.3, -25.0, .068)

# ---------------------------------------------------------------- 电子屏：伸缩门西头的石座上，朝马路（2025-07 原图）
E = Frame(m, (-90.35, -39.25), (0, 1), (-1, 0))  # s 从西往东 0～2.85
E.box("BrownStone", 0, 2.7, -.85, 0, 0, .10, bevel=.01), E.box("BrownStone", .04, 2.66, -.82, -.03, .10, 1.86, bevel=.015)
for z in (.52, .96, 1.40):
    E.box("Dark", .035, 2.665, -.825, -.026, z, z + .008, "tu")
E.box("SteelGrey", -.06, 2.79, -.52, -.04, 1.90, 3.86, bevel=.02), E.box("Dark", .1, 2.6, -.45, -.12, 1.84, 1.92, "tu")
E.box("Dark", -.03, 2.76, -.05, -.028, 1.93, 3.83, bevel=.006), E.face("LedOff", 0, 2.73, 1.96, 3.80, -.018)
for z in (3.42, 3.62):  # 侧面的散热孔
    for o in (-.36, -.27):
        F.box("Dark", -90.35 - o - .025, -90.35 - o + .025, -36.462, -36.455, z, z + .12, "l")
E.box("GatePlaque", .14, .66, -.03, .015, .22, 1.80, "fb", .008), E.face("GatePlaque", .15, .65, .23, 1.79, .0155, [(0, 1), (1, 1), (1, 0), (0, 0)])
E.box("Alu", 1.86, 2.32, -.03, -.01, 1.40, 1.68, bevel=.004), E.box("PaintWhite", 1.88, 2.30, -.012, -.006, 1.42, 1.66)
for i, w in enumerate((.30, .22)):
    E.box("Dark", 2.09 - w / 2, 2.09 + w / 2, -.006, -.004, 1.57 - i * .08, 1.60 - i * .08, "b")
E.box("Steel", 2.12, 2.34, -.03, .01, .78, 1.06, bevel=.01)
# 斜靠的告示牌
n0 = np.array([-.97, 0, .24])
q = [E.pt(s, o, z) for s, o, z in ((1.0, .62, .10), (1.86, .62, .10), (1.86, .27, 1.38), (1.0, .27, 1.38))]
m.quad("Notice", *q, n0, [(0, 1), (1, 1), (1, 0), (0, 0)])
m.quad("PaintWhite", *[(x + .012, y, z - .004) for x, y, z in q], -n0)
for a_, b_ in ((0, 1), (1, 2), (2, 3), (3, 0)):
    m.tube("Alu", [q[a_], q[b_]], .017, 8)
for k_ in (0, 1):
    m.tube("Alu", [q[k_], (q[k_][0] - .02, q[k_][1], .0)], .017, 8), m.tube("Alu", [q[3 - k_], (-90.42, q[k_][1], .02)], .013, 8)
# 行人通道的闸机
F.box("SteelGrey", -90.9, -89.7, -39.52, -39.26, .02, 1.02, bevel=.05), F.box("Dark", -90.93, -90.89, -39.48, -39.30, .55, .92, bevel=.01)
F.box("Dark", -90.55, -90.05, -39.48, -39.30, 1.02, 1.03, bevel=.003), m.cyl("LampOrange", -90.8, -39.39, .035, 1.02, 1.10, n=14, cap=True)
# 红白防撞桶
for y in (-36.05, -35.55):
    for z0, z1, k in ((0, .10, "Dark"), (.10, .27, "Red"), (.27, .42, "Paper"), (.42, .59, "Red"), (.59, .74, "Paper"), (.74, .80, "Dark")):
        m.cyl(k, -90.75, y, .23 - z0 * .05, z0, z1, r1=.23 - z1 * .05, n=28, cap=True)
# 监控立杆
m.cyl("PaintWhite", -86.0, -35.2, .05, 0, 3.5, n=16), m.tube("PaintWhite", [(-86.0, -36.3, 3.2), (-86.0, -34.9, 3.2)], .025, 8)
F.box("PaintWhite", -86.32, -85.95, -35.05, -34.93, 3.26, 3.37, bevel=.02), F.box("Dark", -86.33, -86.31, -35.03, -34.95, 3.27, 3.36, bevel=.002)
m.cyl("PaintWhite", -86.0, -36.1, .07, 3.05, 3.17, n=18, cap=True), sphere("Dark", -86.0, -36.1, 3.05, .06, 16)

# 道闸：抬起来的橙色格栅臂和限速牌
by = -34.6
F.box("Orange", GX - .49, GX - .11, by - .17, by + .17, 0, 1.08, bevel=.03), F.box("Dark", GX - .52, GX - .485, by - .12, by + .12, .62, .98, bevel=.01), F.box("SlabDark", GX - .7, GX + .1, by - .35, by + .35, 0, .08)
A = Frame(m, (GX - .55, by - .22), (0, 1), (-1, 0))
for s in (0, .40):
    A.box("Orange", s, s + .05, 0, .05, .9, 5.3)
for i in range(16):
    z = 1.0 + i * .27
    m.tube("Orange", [A.pt(.03, .025, z), A.pt(.42, .025, z + .2)], .014, 5), m.tube("Orange", [A.pt(.42, .025, z), A.pt(.03, .025, z + .2)], .014, 5)
for mat, r, o in (("Red", .27, .07), ("Paper", .205, .075)):
    t = np.linspace(0, 2 * math.pi, 33)
    for p, q in zip(t, t[1:]):
        k = [A.pt(.22, o, 2.1), A.pt(.22 + r * math.cos(p), o, 2.1 + r * math.sin(p)), A.pt(.22 + r * math.cos(q), o, 2.1 + r * math.sin(q))]
        m.tris(mat, np.array([k]), np.tile(np.array(A.vec(0, 1, 0)), (1, 3, 1)), np.zeros((1, 3, 2)))
for s0, s1, z0, z1 in ((-.08, .08, .11, .145), (-.08, -.045, .01, .145), (-.08, .08, -.02, .015), (.045, .08, -.13, .015), (-.08, .08, -.145, -.11)):
    A.box("Dark", .22 + s0, .22 + s1, .076, .08, 2.1 + z0, 2.1 + z1, "b")
balls = [(-91.6 - i * 1.55, -32.6 - i * .28) for i in range(4)] + [(-91.7 - i * 1.7, -36.9 - i * .1) for i in range(3)]
balls += [(-92.4 - i * 1.35, -25.9 + i * .08) for i in range(3)] + [(-98.3, y) for y in (-30.6, -28.2, -41.8, -44.2, -46.6)]
for x, y in balls:  # 石球：花岗岩墩，腰上一圈黄漆
    for z0, z1, r0, r1 in ((0, .06, .215, .215), (.06, .09, .215, .175), (.09, .15, .175, .165), (.15, .19, .165, .20)):
        m.cyl("BallStone", x, y, r0, z0, z1, r1=r1, n=32)
    sphere("BallStone", x, y, .37, .28, 40)
    v = np.linspace(0, 2 * math.pi, 41)
    z = np.linspace(-.042, .042, 4)
    rr = np.sqrt(.2815 ** 2 - z ** 2)
    nr = np.dstack([np.outer(rr, np.cos(v)), np.outer(rr, np.sin(v)), np.repeat(z[:, None], 41, 1)])
    m.grid("LineYellow", nr + [x, y, .37], nr / .2815, nr[..., :2])


def barrier(x, y, L=3.8, h=.92):
    """黄黑相间的拒马：上下两根管，中间倒 V 形腿。"""
    G = Frame(m, (x, y), (0, 1), (-1, 0))

    def striped(a, b, r, step=.42):
        a, b = np.array(a, float), np.array(b, float)
        n = max(3, round(float(np.linalg.norm(b - a)) / step) | 1)
        for i in range(n):
            m.tube("Dark" if i % 2 else "PaintYellow", [a + (b - a) * i / n, a + (b - a) * (i + 1) / n], r, 12)
    for z in (.06, h):
        striped(G.pt(0, 0, z), G.pt(L, 0, z), .038)
    for s in (0, L):
        striped(G.pt(s, 0, .06), G.pt(s, 0, h), .038), m.tube("PaintYellow", [G.pt(s, -.38, .04), G.pt(s, .38, .04)], .032, 10)
    k = round(L / .95)
    for i in range(k):
        c_ = L * (i + .5) / k
        for sg in (-1, 1):
            striped(G.pt(c_ + sg * .12, 0, h), G.pt(c_ + sg * .40, 0, .06), .028)


barrier(-95.8, -39.6), barrier(-95.8, -45.0)  # 中间留 1.6 米，人能过

# ---------------------------------------------------------------- 校名墙：写字的一大段是平的，靠大柱子的一头往校里缓缓弯进去（用户说明＋P0005）
WL, HW, WB, WR = 16.6, 2.4, 6.2, 14.2  # 总长、高、弯段长、弯段半径


def wall_pt(s):
    """沿墙正面走 s 米的位置：s < WB 是弯的，后面是平的。"""
    f = max(WB - s, 0) / WR
    return -92.8 + WR * (1 - math.cos(f)), -19.9 + max(s, WB) - WR * math.sin(f)


CUT = [WB * i / 9 for i in range(9)] + [WB + (WL - WB) * i / 7 for i in range(8)]
SEG = []  # (这一段的坐标架, 长, 左右有没有石缝, 是不是弯段)
for i, (s0, s1) in enumerate(zip(CUT, CUT[1:])):
    p, q = np.array(wall_pt(s0)), np.array(wall_pt(s1))
    d = q - p
    SEG.append((Frame(m, p, d, (-d[1], d[0])), float(np.hypot(*d)), i >= 9 or i % 2 == 0, i >= 9 or i % 2 == 1 or i == 8))
for i, (W, L, jl, jr) in enumerate(SEG):
    end = ("" if i == 0 else "l") + ("" if i == len(SEG) - 1 else "r")
    for z0, z1 in ((.02, .82), (.825, 1.60), (1.605, HW)):
        W.box("WallStone", .003 * jl, L - .003 * jr, -.03, 0, z0, z1, "b" + ("" if jl else "l") + ("" if jr else "r"), .004)
    W.box("WallStone", 0, L, -.55, -.028, 0, HW, "u" + end)
    W.box("WallStone", -.05 * (i == 0), L + .05 * (i == len(SEG) - 1), -.60, .05, HW, HW + .09, end, .012)
    for z in (1.08, 1.42, 1.76):  # 三道不锈钢条从头贯到尾，字压在上面
        W.box("Steel", 0, L, 0, .010, z, z + .055, "blr")
    g0, g1 = .042 * (0 < i < 10), .042 * (i < 9)  # 弯段外侧弧更长，每段两头接出去一点才不露缝
    W.box("Curb", -g0, L + g1, 1.55, 1.70, 0, .28, "u" + end)
    m.quad("Ground", W.pt(0, 0, .24), W.pt(L, 0, .24), W.pt(L + g1, 1.56, .24), W.pt(-g0, 1.56, .24), (0, 0, 1))
for W, s_ in ((SEG[0][0], 0), (SEG[-1][0], SEG[-1][1] - .15)):
    W.box("Curb", s_, s_ + .15, 0, 1.55, 0, .28, "u")
WF = Frame(m, (-92.8, -19.9), (0, 1), (-1, 0))  # 平的那段，s 从弯段起点算
hs = 8.4 * 448 / 4096
for k in range(5):
    WF.face("SignGate", 6.35, 14.75, .95, .95 + hs, .02 + .012 * k, [(0, 1), (1, 1), (1, 0), (0, 0)])
n = int(WL)
for i in range(n):
    s_ = WL * (i + .5) / n
    W, L = next((w, l) for (w, l, *_), e in zip(SEG, CUT[1:]) if s_ <= e)
    x, y, _ = W.pt(L / 2 if s_ < WB else s_ - CUT[[k for k, e in enumerate(CUT[1:]) if s_ <= e][0]], 1.0, 0)
    put("HedgeA" if i % 2 else "HedgeB", x, y, -.02, 90 + math.degrees(max(WB - s_, 0) / WR), 1.12 if s_ < WB + 1 else 1.04)
# 校名墙和柱子之间的铭牌
B = Frame(m, (-91.0, -23.6), (0, 1), (-1, 0))
B.box("WallStone", 0, 3.5, -.25, .0, .55, 2.35), B.box("WallStone", -.1, 3.6, -.3, .1, 0, .55)
for j in range(3):  # 生源基地铜牌
    for i in range(4):
        s, z = .12 + i * .84, 1.78 - j * .56
        B.box("Alu", s, s + .72, 0, .018, z, z + .46, "b", .004)
        B.face("Plaques", s + .006, s + .714, z + .006, z + .454, .024, [(i / 4, (j + 1) / 3), ((i + 1) / 4, (j + 1) / 3), ((i + 1) / 4, j / 3), (i / 4, j / 3)])

# ---------------------------------------------------------------- 门里：红色宣传栏、路边绿地
for x in (-80.5, -76.2):
    N_ = Frame(m, (x, -20.2), (1, 0), (0, -1))
    for s in (.05, 1.28, 2.52, 3.75):
        N_.box("RedWood", s - .05, s + .05, -.05, .05, 0, 2.2)
    N_.box("RedWood", 0, 3.8, -.05, .05, .75, .85), N_.box("Paper", .1, 3.7, -.02, .02, .85, 2.0), N_.box("RedWood", 0, 3.8, -.05, .05, 2.0, 2.1)
    for i in range(6):
        N_.box(("PanelBlue", "PanelGreen", "Red")[i % 3], .18 + i * .6, .66 + i * .6, .02, .028, 1.0, 1.85, "b")
    for sg in (-1, 1):
        k = [N_.pt(-.2, 0, 2.5), N_.pt(4.0, 0, 2.5), N_.pt(4.0, .55 * sg, 2.18), N_.pt(-.2, .55 * sg, 2.18)]
        m.quad("RedWood", *k, N_.vec(0, .3 * sg, 0)[:2] + (.8,)), m.quad("RedWood", *[(p, q, z - .03) for p, q, z in k], N_.vec(0, -.3 * sg, 0)[:2] + (-.8,))
for y0, y1 in ((-45.5, -41.0), (-20.4, -3.5)):
    nt.lawn(m, put, rng, -82.4 if y0 < -30 else -92.2, -78, y0, y1, .11)
nt.lawn(m, put, rng, -96.9, -78, -3.5, 40, .10)  # 校名墙东边的草地
nt.curb(m, rng, -97.05, -96.9, -3.65, 40, 0, .16), nt.curb(m, rng, -96.9, -92.6, -3.65, -3.5, 0, .16)
nt.curb(m, rng, -82.4, -78, -39.7, -39.4, -.05, .17), nt.curb(m, rng, -88.5, -78, -20.7, -20.4, -.05, .17)

# ---------------------------------------------------------------- 门外：人行道、金海路
RN, RS = -107.0, -133.0
flat("Asphalt", RS, RN, -230, 190, .040)
flat("Asphalt", RN, -90.5, -47.5, -2.5, .055)
for y0, y1 in ((-180, -47.5), (-2.5, 108)):
    flat("PaverRed", RN + .3, -98.2 if y0 < -100 else -97.0, y0, y1, .11)
    nt.curb(m, rng, RN, RN + .3, y0, y1, -.05, .15), nt.silt(m, rng, [(RN + .01, y0), (RN + .01, y1)], .052, (-1, 0), .3)
nt.silt(m, rng, [(RS, -230), (RS, 190)], .052, (1, 0), .3)
F.box("Curb", RS - .3, RS, -230, 190, -.05, .15, "u"), flat("PaverRed", RS - 5, RS - .3, -230, 190, .11)
ym = (RN + RS) / 2
for x in (ym - .22, ym + .1):
    flat("LineYellow", x, x + .12, -230, -50, .056), flat("LineYellow", x, x + .12, -18, 190, .056)
for x in (ym - 6.6, ym + 6.6):
    for y in np.arange(-226, 186, 6.0):
        if not -52 < y < -17:
            flat("LineWhite", x - .06, x + .06, y, y + 2.6, .056)
for x in (RS + .5, RN - .6):
    flat("LineWhite", x, x + .12, -230, -50, .056), flat("LineWhite", x, x + .12, -18, 190, .056)


def hatch(x0, x1, y0, y1, z=.075, step=1.5, w=.13):
    """门口禁停的黄色网格线。"""
    for a0, a1, b0, b1 in ((x0, x0 + w, y0, y1), (x1 - w, x1, y0, y1), (x0, x1, y0, y0 + w), (x0, x1, y1 - w, y1)):
        flat("LineYellow", a0, a1, b0, b1, z)
    for sg in (1, -1):
        for k in np.arange(y0 - (x1 - x0) if sg > 0 else y0, y1 if sg > 0 else y1 + (x1 - x0), step):
            t0 = max(0, (y0 - k) if sg > 0 else (k - y1))
            t1 = min(x1 - x0, (y1 - k) if sg > 0 else (k - y0))
            if t1 - t0 > .3:
                p, q = (x0 + t0, k + sg * t0), (x0 + t1, k + sg * t1)
                m.quad("LineYellow", (p[0], p[1] - w * .7, z), (q[0], q[1] - w * .7, z), (q[0], q[1] + w * .7, z), (p[0], p[1] + w * .7, z), (0, 0, 1))


hatch(-117.0, -102.4, -46.5, -21.5)
for y in (-47.8, -2.8):  # 人行道靠门口的侧边
    F.box("Curb", RN, -97.0, y, y + .3, -.05, .15, "u")
for y in np.concatenate([np.arange(-176, -62, 8.0), np.arange(4, 104, 8.0)]):
    put("TreeB" if int(y) % 3 else "TreeA", -104.6 + rng.normal(0, .2), y + rng.uniform(-1.3, 1.3), .1, None, rng.uniform(.85, 1.15))
for y in np.arange(-176, 104, 9.0):
    put("TreeD", -136.0, y + rng.uniform(-1, 1), .1, None, rng.uniform(.85, 1.15))
# 校名墙后面的雪松：两三棵挨着，枝条压到墙头和雨棚边（2025-07 原图）
for k, x, y, yaw, s in (("CedarA", -84.0, -16.0, 75, 1.0), ("CedarB", -83.0, -8.8, 130, 1.0), ("CedarA", -83.0, -1.6, 250, .86), ("CedarB", -80.0, -65.0, 60, 1.1)):
    put(k, x, y, 0, yaw, s)

for x0, x1, y0, y1, n in ((-96, -78, -21.6, -20.9, 22), (-96, -78, -39.1, -38.4, 14), (-100, -90, -26, -20, 16), (-106, -97, -20, 30, 40), (-106, -97, -100, -48, 36), (-108.6, -107.4, -100, 40, 70), (-90, -78, -36, -23, 18)):
    for _ in range(n):  # 落叶
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        put(("LitterA", "LitterB")[int(rng.integers(2))], x, y, .118 if x > -106.7 and x < -97 and not -47.5 < y < -2.5 else .062, None, rng.uniform(.7, 1.2))

if __name__ == "__main__":
    nt.warp(m, tall=False)
    out = nt.dump(ROOT / "generated" / "instances_GateSouth.json", INST, 29, nt.relief)
    m.save(ROOT / "generated" / "meshes" / "SM_GateSouth.glb")
    print("南门", m.count(), sorted(m.d), {k: len(v) for k, v in out.items()})
