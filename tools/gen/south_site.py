"""南区地面：广场、主路、路缘石、标线、环岛、隔离绿带、宣传栏、彩旗、路灯，以及植物摆放位置。

本地坐标和 south_court.py 一样。用法：python tools/gen/south_site.py
输出 generated/meshes/SM_SouthSite.glb 和 generated/instances.json（全校的树也在里面）。
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "gen")]
import campus_layout as c  # noqa: E402
from meshkit import Frame, Mesh  # noqa: E402
import natural as nt  # noqa: E402

rng = np.random.default_rng(37)
m = Mesh()
F = Frame(m, (0, 0), (1, 0), (0, 1))


def uneven(a, b, step, wob=.16, miss=.06):
    """差不多等距：种的时候量过，长着长着就不齐了，偶尔死掉一棵。"""
    v = np.arange(a, b, step)
    return (v + rng.normal(0, wob * step, len(v)))[rng.random(len(v)) > miss]


INST, LAMPS = {}, []  # LAMPS：晚上要亮的灯 (x, y, z, 半径米, 亮度)
RW, RE, MID = -39.2, -20.8, -30.6  # 主路西边、东边、中线
PX0, PX1, PY1 = -22.3, 13.6, 23.0  # 广场
HALLS = (-40.0, 31.8)              # 两座门厅的中心


def flat(mat, x0, x1, y0, y1, z):
    m.quad(mat, (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), (0, 0, 1))


def put(kind, x, y, z=0.0, yaw=None, s=1.0):
    INST.setdefault(kind, []).append((x, y, z, rng.uniform(0, 360) if yaw is None else yaw, s))


def curb(x0, x1, y0, y1, h=.17):
    nt.curb(m, rng, x0, x1, y0, y1, -.1, h)


def curb_ring(x0, x1, y0, y1, w=.15, h=.17):
    curb(x0, x1, y0, y0 + w, h), curb(x0, x1, y1 - w, y1, h)
    curb(x0, x0 + w, y0 + w, y1 - w, h), curb(x1 - w, x1, y0 + w, y1 - w, h)


def hedge(x0, y0, x1, y1, z=.1, w=.8, h=.75, low=0.0):
    """绿篱。实拍里路边的只有 40 厘米高，用 low 把下半截埋进土里。"""
    nt.hedge(m, put, rng, x0, y0, x1, y1, z, w, h, low)


def lawn(x0, x1, y0, y1, z=.12, holes=()):
    nt.lawn(m, put, rng, x0, x1, y0, y1, z, holes)


def grate(x0, x1, y0, y1, z=.088):
    """路边一截截的铸铁箅子，每块半米，高低略有出入，框边露着（P0001）。"""
    n = round((x1 - x0) / .5)
    for i in range(n):
        a, b = x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + 1) / n
        dz, t = rng.normal(0, .0035), rng.normal(0, .003)
        m.quad("Drain", (a + .006, y0 + .02, z + dz - t), (b - .006, y0 + .02, z + dz + t), (b - .006, y1 - .02, z + dz + t), (a + .006, y1 - .02, z + dz - t), (0, 0, 1))
        F.box("Rust", b - .006, b + .006, y0, y1, 0, z + .003, "u")
    F.box("Rust", x0, x1, y0, y0 + .02, 0, z + .003, "u"), F.box("Rust", x0, x1, y1 - .02, y1, 0, z + .003, "u")


def patch_strip(x0, x1, y, w=.36, z=.104):
    """箅子和花砖之间后补的一条粉色水泥，靠砖那边参差不齐，压到砖上（P0001）。"""
    x = np.arange(x0, x1 + .01, .11)
    e = w * (1 + .30 * nt.noise(x, 0 * x, 1.3, 61) + .22 * nt.noise(x, 0 * x, .37, 62)) + rng.normal(0, .012, len(x))
    g = np.array([[(p, y - .01, z - .004) for p in x], [(p, y + q * .85, z) for p, q in zip(x, e)], [(p, y + q, z - .006) for p, q in zip(x, e)]])
    m.grid("PatchPink", g, np.broadcast_to([0., 0, 1], g.shape).copy(), g[..., [1, 0]] * [1, -1])


def spray(x, y, txt, h=.11, z=.1035):
    """施工时喷的黄数字，漆边发虚、断断续续（P0001：1 23 1）。"""
    S = {"1": [[(0, 0), (0, 1)]], "2": [[(0, .85), (.25, 1), (.5, .8), (.05, .05), (.55, 0)]], "3": [[(0, .95), (.45, .95), (.2, .55), (.5, .3), (.25, 0), (0, .1)]]}
    for ch in txt:
        for L in S.get(ch, []):
            for (a, b_), (c_, d) in zip(L, L[1:]):
                p, q = np.array([x + a * h, y + b_ * h]), np.array([x + c_ * h, y + d * h])
                o = np.array([-(q - p)[1], (q - p)[0]]) / (np.linalg.norm(q - p) + 1e-9) * rng.uniform(.007, .011)
                e = (q - p) * .08
                m.quad("PaintYellow", *[(*v_, z) for v_ in (p - e - o, q + e - o, q + e + o, p - e + o)], (0, 0, 1))
        x += h * (.85 if ch != "1" else .45) if ch != " " else h * 1.3


def footing(x, y, w=.34, r=.07, z=None):
    """立杆的脚：半埋在土里的水泥墩、铁法兰、四颗螺栓，墩子四周的土和草漫上来一点。"""
    z = (.10 if RW < y < RE + 4 and not PX0 < x < PX1 else .12) if z is None else z
    q = rng.uniform(-.12, .12)
    B = Frame(m, (x, y), (math.cos(q), math.sin(q)), (-math.sin(q), math.cos(q)))
    h = rng.uniform(.05, .10)
    B.box("Mortar", -w, w, -w, w, z - .25, z + h, "u", .025)
    B.box("Rust", -r - .09, r + .09, -r - .09, r + .09, z + h, z + h + .016, "u", .004)
    for i in (-1, 1):
        for j in (-1, 1):
            p_ = B.pt(i * (r + .055), j * (r + .055), 0)
            m.cyl("Rust", p_[0], p_[1], .013, z + h, z + h + .055, n=6, cap=True), m.cyl("Rust", p_[0], p_[1], .024, z + h + .014, z + h + .032, n=6, cap=True)
    nt.blob(m, rng, "SoilDry" if rng.random() < .5 else "Silt", x, y, w * 1.75, z + .012, 24)
    for _ in range(int(rng.integers(4, 8))):
        t = rng.uniform(0, 6.28)
        put("WeedA" if rng.random() < .7 else "WeedB", x + math.cos(t) * w * rng.uniform(1.25, 1.7), y + math.sin(t) * w * rng.uniform(1.25, 1.7), z, None, rng.uniform(.45, 1.0))
    return z + h + .016


def lamp(x, y, d):
    """高杆路灯：杆子下面六成是白的，上面和灯臂是蓝的，一长一短两道弧臂，灯头银白（V0001:44、589）。"""
    LAMPS.append((x, y + d * 2.6, 7.9, 19, 1.0))
    nt.high_lamp(m, rng, x, y, footing(x, y), d)


def globe(x, y):
    """多球庭院灯。"""
    LAMPS.append((x, y, 3.9, 11, .45))
    F.box("Mortar", x - .26, x + .26, y - .26, y + .26, 0, .16, "u", .02)
    m.cyl("Dark", x, y, .11, 0, .5, n=14, cap=True)
    m.cyl("Dark", x, y, .045, .5, 3.3, n=12)
    t = np.linspace(0, math.pi, 9)
    for i in range(9):
        a = i * 2 * math.pi / 8
        qx, qy, qz = (x, y, 3.6) if i == 8 else (x + .62 * math.cos(a), y + .62 * math.sin(a), 3.0 + .22 * (i % 2))
        if i < 8:
            m.tube("Dark", [(x, y, 2.6), (x + .4 * math.cos(a), y + .4 * math.sin(a), 2.62), (qx, qy, 2.85)], .018, 6)
        for a0, a1 in zip(t, t[1:]):
            m.cyl("Lamp", qx, qy, .16 * math.sin(a0) + 1e-4, qz - .16 * math.cos(a0), qz - .16 * math.cos(a1), r1=.16 * math.sin(a1) + 1e-4, n=16)


def cloth(G, s, mat, w, h, z, ph, droop=.55, stars=False):
    """一面旗：风不大，往下垂，褶子往外越来越大。"""
    U, V = np.meshgrid(np.linspace(0, 1, 33), np.linspace(0, 1, 13))

    def f(u, v):
        o = .13 * w * u * np.sin(u * 8.5 + ph + v * 1.6) + .05 * w * u * np.sin(u * 17 + ph * 2 - v * 2)
        return np.stack(G.pt(0, 0, 0), 0)[:2] + (s + w * (u * .82 - .06 * u * v))[..., None] * G.a + o[..., None] * G.o, z - h * v - droop * w * u * (.55 + .45 * u)
    xy, zz = f(U, V)
    pos = np.dstack([xy, zz])
    nr = np.cross(np.gradient(pos, axis=1), np.gradient(pos, axis=0))
    nr /= np.linalg.norm(nr, axis=2)[..., None] + 1e-9
    uv = np.dstack([U * w, V * h])
    m.grid(mat, pos, nr, uv), m.grid(mat, pos - nr * .004, -nr, uv)
    if stars:  # 国旗：一大四小，按标准网格的位置
        g = h / 20
        for cx_, cy_, r, tx in ((5, 5, 3, None), (10, 2, 1, 1), (12, 4, 1, 1), (12, 7, 1, 1), (10, 9, 1, 1)):
            rot = -math.pi / 2 if tx is None else math.atan2(5 - cy_, 5 - cx_)
            P = [(cx_ + (r if i % 2 == 0 else r * .382) * math.cos(rot + i * math.pi / 5), cy_ + (r if i % 2 == 0 else r * .382) * math.sin(rot + i * math.pi / 5)) for i in range(10)]
            for sg in (1, -1):
                for i in range(10):
                    q = [(cx_, cy_), P[i], P[(i + 1) % 10]]
                    pp, nn = [], []
                    for a_, b_ in q:
                        u, v = np.array(a_ * g / w), np.array(b_ * g / h)
                        e = 1e-3
                        p0, z0 = f(u, v)
                        pu, zu = f(u + e, v)
                        pv, zv = f(u, v + e)
                        A = np.array([*p0, z0])
                        k = np.cross(np.array([*pu, zu]) - A, np.array([*pv, zv]) - A)
                        k = k / np.linalg.norm(k) * sg
                        pp.append(A + k * (.006 if sg > 0 else .010)), nn.append(k)
                    m.tris("LineYellow", np.array([pp]), np.array([nn]), np.zeros((1, 3, 2)))


def road_sign(x, y):
    """路边宣传牌：红色圆弧边加浅绿色牌面。"""
    G = Frame(m, (x, y), (1, 0), (0, -1))
    G.box("Paper", -.1, 1.2, -.09, .09, 0, .3)
    G.box("Alu", -.05, 1.15, -.07, .07, .3, 2.35)
    G.box("Dark", .0, 1.10, -.075, .075, .40, 2.27)
    for o, sg in ((.083, 1), (-.083, -1)):
        q = [(.05, .45), (1.05, .45), (1.05, 2.22), (.05, 2.22)]
        u = [(1, 1), (0, 1), (0, 0), (1, 0)] if sg > 0 else [(0, 1), (1, 1), (1, 0), (0, 0)]
        m.quad("SignText", *[G.pt(s, o, z) for s, z in q], G.vec(0, sg, 0), u)
        for i in range(4):  # 圆弧上的四个字，从上往下
            t = math.radians(132 + i * 26)
            s, z, w = .35 + 1.09 * math.cos(t), 1.2 + 1.09 * math.sin(t), .115
            v = [(i + (1 if sg > 0 else 0)) / 4, (i + (0 if sg > 0 else 1)) / 4]
            m.quad("SignVirtue", *[G.pt(s + a, sg * .070, z + b) for a, b in ((-w, -w), (w, -w), (w, w), (-w, w))], G.vec(0, sg, 0), [(v[0], 1), (v[1], 1), (v[1], 0), (v[0], 0)])
    t = np.radians(np.linspace(100, 262, 22))
    for t0, t1 in zip(t, t[1:]):
        q = [(.35 + r * math.cos(k), 1.2 + r * math.sin(k)) for r, k in ((1.28, t0), (1.28, t1), (.86 + .1 * math.cos(t1), t1), (.86 + .1 * math.cos(t0), t0))]
        for o, sg in ((.06, 1), (-.06, -1)):
            m.quad("Red", *[G.pt(s, o, z) for s, z in q], G.vec(0, sg, 0))
        a_, b_ = q[0], q[1]
        m.quad("Red", G.pt(a_[0], -.06, a_[1]), G.pt(a_[0], .06, a_[1]), G.pt(b_[0], .06, b_[1]), G.pt(b_[0], -.06, b_[1]), G.vec(math.cos(t0), 0, 0)[:2] + (math.sin(t0),))


def map_board(x, y, d):
    """校园平面图牌：深绿框，朝 d 方向。"""
    G = Frame(m, (x, y), (d[1], -d[0]), d)
    G.box("Dark", -.78, .78, -.06, .06, .25, 2.35), G.box("PanelGreen", -.74, .74, -.064, .064, .29, 2.31)
    for s in (-.72, .64):
        G.box("Dark", s, s + .08, -.05, .05, 0, .3)
    for sg in (1, -1):
        u = [(0, 1), (1, 1), (1, 0), (0, 0)]
        m.quad("CampusMap", *[G.pt(s * sg, sg * .067, z) for s, z in ((-.68, .36), (.68, .36), (.68, 2.25), (-.68, 2.25))], G.vec(0, sg, 0), u)


def lamp_small(x, y):
    """小路边的矮路灯：细白杆，顶上一小段斜臂。"""
    LAMPS.append((x - 1.1, y, 4.3, 11, .45))
    footing(x, y, .20, .045, .12)
    m.cyl("PaintWhite", x, y, .07, 0, .55, n=14, cap=True), m.cyl("PaintWhite", x, y, .042, .55, 4.3, r1=.034, n=12)
    m.tube("PaintWhite", [(x, y, 4.2), (x - .45, y, 4.42), (x - .9, y, 4.52)], .024, 8)
    F.box("Alu", x - 1.35, x - .85, y - .09, y + .09, 4.50, 4.56), F.box("Lamp", x - 1.3, x - .9, y - .07, y + .07, 4.485, 4.50, "t")


def round_corner(x, y, sx, R=3.2):
    """路口的圆弧转角。(x, y) 是直角顶点，绿地在 x 的 sx 方向、y 的正方向。"""
    t, C = np.linspace(0, math.pi / 2, 13), (x + sx * R, y + R)
    P = lambda r, z: [(C[0] - sx * r * math.cos(k), C[1] - r * math.sin(k), z) for k in t]  # noqa: E731
    a, b, g = P(R, .17), P(R - .3, .17), P(R - .3, .12)
    lo = P(R, -.05)
    for i in range(12):
        n = (-sx * math.cos(t[i] + .065), -math.sin(t[i] + .065), 0)
        m.quad("Curb", a[i], a[i + 1], b[i + 1], b[i], (0, 0, 1)), m.quad("Curb", lo[i], lo[i + 1], a[i + 1], a[i], n)
        m.quad("Curb", b[i], b[i + 1], g[i + 1], g[i], (-n[0], -n[1], 0))
        m.tris("Ground", np.array([[g[i], g[i + 1], (*C, .12)]]), np.array([[(0, 0, 1)] * 3]), np.array([[p[:2] for p in (g[i], g[i + 1], C)]]))
        m.tris("Asphalt", np.array([[(x, y, .063), (a[i][0], a[i][1], .063), (a[i + 1][0], a[i + 1][1], .063)]]), np.array([[(0, 0, 1)] * 3]), np.array([[p[:2] for p in ((x, y), a[i], a[i + 1])]]))
    h = P(R - 1.0, .12)
    for i in (0, 4, 8):
        hedge(*h[i][:2], *h[i + 4][:2], .12, low=.33)


def flag_stage():
    """升旗台：汉白玉栏杆方台，四面台阶；旗杆 18 米；西边是蓝色主席台，字朝操场。"""
    x0, x1, y0, y1, h = -6.9, 1.5, -55.3, -46.9, 1.2
    px, py = (x0 + x1) / 2, (y0 + y1) / 2
    r, sw = 2.75, 1.05  # 台面半边长、台阶半宽
    F.box("Marble", px - r, px + r, py - r, py + r, 0, h, "u")
    F.box("GraniteDark", px - r + .3, px + r - .3, py - r + .3, py + r - .3, h, h + .006, "u")

    def post(x, y, z, k=1.0):
        F.box("Marble", x - .09, x + .09, y - .09, y + .09, z, z + 1.02 * k)
        m.cyl("Marble", x, y, .075, z + 1.02 * k, z + 1.24 * k, r1=.055, n=12, cap=True)

    def balus(a, b, za, zb):
        """一段栏板：上扶手、下栏板，中间留空；两端标高不同就是斜的（台阶边）。"""
        L = math.dist(a, b)
        G = Frame(m, a, (b[0] - a[0], b[1] - a[1]), (a[1] - b[1], b[0] - a[0]))
        for lo, hi, w in ((0, .50, .05), (.72, .86, .07)):
            P = [(s, o, (za if s == 0 else zb) + k) for s, o, k in ((0, -w, lo), (L, -w, lo), (L, w, lo), (0, w, lo), (0, -w, hi), (L, -w, hi), (L, w, hi), (0, w, hi))]
            v = [G.pt(*k) for k in P]
            for idx, n in (((0, 1, 5, 4), G.vec(0, -1, 0)), ((3, 2, 6, 7), G.vec(0, 1, 0)), ((4, 5, 6, 7), (0, 0, 1)), ((0, 1, 2, 3), (0, 0, -1))):
                m.quad("Marble", *[v[i] for i in idx], n)
        for t in np.linspace(0, 1, max(2, int(L / .45) + 1))[1:-1]:
            z = za + (zb - za) * t
            G.box("Marble", L * t - .05, L * t + .05, -.045, .045, z + .48, z + .74, "tu")
    for k in range(4):
        a = k * math.pi / 2
        ca, sa = round(math.cos(a)), round(math.sin(a))

        def W(s, o):
            return px + ca * o - sa * s, py + sa * o + ca * s
        for s in (-r + .1, -sw - .1, sw + .1):
            post(*W(s, r - .1), h)
        balus(W(-r + .1, r - .1), W(-sw - .1, r - .1), h, h), balus(W(sw + .1, r - .1), W(r - .1, r - .1), h, h)
        run = (y1 - y0) / 2 - r
        for i in range(7):
            q0, q1 = W(-sw, r + run * i / 7), W(sw, r + run * (i + 1) / 7)
            z = h * (1 - (i + 1) / 8)
            F.box("GraniteSteps", min(q0[0], q1[0]), max(q0[0], q1[0]), min(q0[1], q1[1]), max(q0[1], q1[1]), 0, z, "u")
        for s in (-sw - .1, sw + .1):
            q0, q1 = W(s - .13, r), W(s + .13, r + run)
            zs = [(W(s + d, r), W(s + d, r + run)) for d in (-.13, .13)]
            for (p, e), sg in zip(zs, (-1, 1)):
                m.quad("Marble", (*p, 0), (*e, 0), (*e, .18), (*p, h), (-sa * sg, ca * sg, 0))
            m.quad("Marble", (*zs[0][0], h), (*zs[1][0], h), (*zs[1][1], .18), (*zs[0][1], .18), (ca * .5, sa * .5, 1))
            m.quad("Marble", (*zs[0][1], 0), (*zs[1][1], 0), (*zs[1][1], .18), (*zs[0][1], .18), (ca, sa, 0))
            balus(W(s, r + .05), W(s, r + run - .1), h, .2), post(*W(s, r + run - .1), .15)
    m.cyl("Marble", px, py, .45, h, h + .35, n=28, cap=True)
    m.cyl("Alu", px, py, .11, h, 18.0, r1=.06, n=20)
    m.cyl("Gold", px, py, .12, 18.0, 18.2, r1=.02, n=16, cap=True)
    cloth(Frame(m, (px, py), (.55, .84), (-.84, .55)), .07, "FlagRed", 2.88, 1.92, 17.8, 1.0, .42, True)
    # 主席台
    a, e, f0, f1, t = -8.3, 2.0, -61.9, -58.3, 1.9
    F.box("PanelBlue", a, e, f0, f1, 0, t, "tub")
    F.face("Motto", a, e, 0, t, f0, [(1, 1), (0, 1), (0, 0), (1, 0)])
    m.quad("Motto", (a, f0, 0), (e, f0, 0), (e, f0, t), (a, f0, t), (0, -1, 0), [(1, 1), (0, 1), (0, 0), (1, 0)])
    F.box("StagePink", a - .04, e + .04, f0 - .04, f1 + .04, t, t + .05)
    for x in (a, e):
        m.cyl("Red", x, f0 - .06, .05, 0, 2.7, n=10, cap=True)
    # 地面：花砖和黑色分隔条
    nt.relief_yard(m, put, rng, -20.5, 11.6, -65.0, RW - .3, .075, lambda i, j: "PvGreen" if i % 5 == 4 and j % 5 == 4 else "PvYellow" if i % 5 > 2 or j % 5 > 2 else "PvRed", dirt=.7)  # 2023-09 图文第 7 张
    for q in ((-8.4, 3.0, -56.8, -56.4), (-8.4, 3.0, -45.8, -45.4), (-8.4, -8.0, -56.8, -45.4), (2.6, 3.0, -56.8, -45.4), (-20.5, -8.4, -51.3, -50.9), (3.0, 11.6, -51.3, -50.9)):
        flat("GraniteDark", *q, .090)
    curb(-20.5, 11.6, RW - .3, RW, .09)


def flags(x, y, along, n=4):
    """白色矮宣传栏，上面插彩旗。"""
    G = Frame(m, (x, y), along, (-along[1], along[0]))
    for s in (0, .96, 1.96, 2.92):
        G.box("PaintWhite", s, s + .08, -.04, .04, 0, 1.05)
    for z in (.22, .97):
        G.box("PaintWhite", 0, 3.0, -.035, .035, z, z + .06)
    for i in range(3):
        G.box("Paper", .1 + i * .98, .94 + i * .98, -.015, .015, .28, .97)
        for o in (.0155, -.0155):
            G.box("Blue" if (i + int(o > 0)) % 2 else "PanelBlue", .14 + i * .98, .90 + i * .98, min(o, o * 1.4), max(o, o * 1.4), .33, .92)
    cols = ("Red", "LineYellow", "Blue", "Red")
    for i in range(n):
        s = .35 + i * 2.3 / (n - 1)
        a = G.pt(s, 0, .9)
        m.cyl("Alu", a[0], a[1], .014, .9, 3.1, n=8)
        cloth(G, s, cols[i % 4], .85, .9, 3.05, rng.uniform(0, 6))


def board(x, y, along, L=4.8):
    """长条玻璃宣传栏，带弧形雨棚。"""
    G = Frame(m, (x, y), along, (-along[1], along[0]))
    for s in np.linspace(.1, L - .1, 4):
        G.box("Steel", s - .04, s + .04, -.05, .05, 0, 2.35)
    G.box("Steel", 0, L, -.06, .08, .8, .88), G.box("Steel", 0, L, -.06, .08, 2.12, 2.2)
    G.box("Paper", .05, L - .05, -.03, .0, .88, 2.12)
    for i in range(6):
        a = .2 + i * (L - .3) / 6
        G.box(("Red", "Blue", "Paper")[i % 3], a, a + .62, .0, .012, 1.0 + .1 * (i % 2), 1.95, "b")
    G.box("Steel", -.15, L + .15, -.25, .55, 2.35, 2.40)


# ---- 主路
X0, X1 = -78.0, 99.5
ISL = [(-48.0, -27.0), (26.5, 45.0)]
for y in (RW, RE - .5):  # 白模的路边是斜的，补齐到路缘石
    flat("Asphalt", X0, X1, y, y + .5, .0625)
for x in (RW + .35, RE - .5):
    flat("LineWhite", X0, X1, x, x + .15, .070)
for a in np.arange(X0, X1, 6.0):
    if not (-49.5 < a < -5 + 12 or 23 < a < 46):
        flat("LineYellow", a, a + 3.5, MID - .075, MID + .075, .064)
for a in np.arange(X0, X1, 6.0):
    for y in (MID - 4.6, MID + 4.6):
        pass  # 实拍（P0001、P0002、校庆片 34 秒）主路没有白色车道虚线，只有中间黄虚线和两条边线
def rounded(pts, r=16):
    """折线的拐角改成小圆弧。"""
    out = [pts[0]]
    for a_, b_, c_ in zip(pts, pts[1:], pts[2:]):
        u, v = np.subtract(a_, b_), np.subtract(c_, b_)
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        k = min(r, lu / 2, lv / 2)
        p, q = np.add(b_, u / lu * k), np.add(b_, v / lv * k)
        out += [tuple(p * (1 - t) ** 2 + np.array(b_, float) * 2 * t * (1 - t) + q * t * t) for t in (0, .33, .67, 1)]
    return out + [pts[-1]]


def stroke(E, face, side, pts, w, d0, d1):
    """石头上凸起的一笔：正面 face 色，侧面 side；转角和笔端是圆的。E 的 s 向右、z 向上。"""
    for (s0, z0), (s1, z1) in zip(pts, pts[1:]):
        L = math.hypot(s1 - s0, z1 - z0)
        if L < 1e-5:
            continue
        ns, nz = -(z1 - z0) / L * w / 2, (s1 - s0) / L * w / 2
        q = [(s0 + ns, z0 + nz), (s1 + ns, z1 + nz), (s1 - ns, z1 - nz), (s0 - ns, z0 - nz)]
        m.quad(face, *[E.pt(s, d1, z) for s, z in q], E.vec(0, 1, 0))
        for a_, b_, sg in ((q[0], q[1], 1), (q[3], q[2], -1)):
            m.quad(side, E.pt(a_[0], d0, a_[1]), E.pt(b_[0], d0, b_[1]), E.pt(b_[0], d1, b_[1]), E.pt(a_[0], d1, a_[1]), E.vec(ns * sg, 0, nz * sg))
    for s, z in pts:
        v = np.linspace(0, 2 * math.pi, 13)
        rim = [(s + w / 2 * math.cos(t), z + w / 2 * math.sin(t)) for t in v]
        for (a0, b0), (a1, b1), t in zip(rim, rim[1:], v):
            m.quad(face, E.pt(s, d1, z), E.pt(a0, d1, b0), E.pt(a1, d1, b1), E.pt(s, d1, z), E.vec(0, 1, 0))
            m.quad(side, E.pt(a0, d0, b0), E.pt(a1, d0, b1), E.pt(a1, d1, b1), E.pt(a0, d1, b0), E.vec(math.cos(t + .26), 0, math.sin(t + .26)))


def mirror(c_, *ps):
    return [p for p in ps] + [[(2 * c_ - x, y) for x, y in p] for p in ps]


# 校训「崇德尚學」：四块灰花岗石，正面凸起的篆字刷淡黄色。照 2022-08 正面近照描的笔画（照片像素），字距和 2025-07 南门原图对得上
# (左上角像素 x, 每原图像素多少屏幕像素, 笔画)，y 都从 370 起
MOTTO = (
    (30, 1.457, [[(133, 42), (124, 110), (135, 150), (172, 168), (495, 168), (538, 150), (553, 108), (562, 40)], [(142, 88), (548, 88)], [(340, 64), (340, 90)], [(323, 168), (323, 247)],
                 [(55, 588), (78, 480), (105, 320), (125, 265), (170, 247), (480, 245), (520, 262), (532, 320), (524, 450), (506, 578)], [(148, 312), (480, 308)], [(140, 390), (472, 384)], [(300, 390), (278, 582)],
                 [(130, 456), (205, 456), (238, 480), (236, 530), (200, 580), (112, 580)], [(465, 450), (385, 452), (345, 480), (340, 530), (370, 575), (455, 575)]]),
    (470, 2.5, [[(120, 80), (240, 80), (286, 110), (288, 180), (235, 250), (108, 254)], [(68, 868), (92, 480), (118, 405), (195, 385), (252, 410), (266, 500), (248, 850), (215, 960), (160, 990), (52, 992)],
                [(645, 58), (638, 292)], [(415, 148), (855, 142)], [(630, 292), (520, 292), (435, 312), (407, 360), (435, 410), (520, 430), (750, 428), (820, 408), (850, 360), (820, 312), (750, 290), (630, 292)],
                [(552, 292), (552, 428)], [(702, 292), (702, 428)], [(380, 562), (852, 555)], [(538, 565), (535, 650), (500, 703), (425, 706), (385, 745), (378, 900), (388, 966), (450, 966), (520, 945)],
                [(530, 800), (532, 925), (580, 985), (840, 985)], [(690, 565), (695, 640), (745, 703), (825, 703), (847, 760), (843, 855), (800, 880), (735, 868), (700, 845)], [(690, 800), (688, 985)]]),
    (880, 1.457, [[(248, 32), (244, 90), (212, 122), (82, 125)], [(335, 40), (340, 88), (378, 120), (498, 120)], [(60, 588), (66, 400), (72, 320), (95, 268), (150, 238), (290, 220), (420, 240), (480, 270), (510, 330), (515, 450), (515, 588)],
                  [(288, 180), (288, 222)], [(156, 320), (156, 490), (175, 555), (218, 585), (375, 585), (415, 550), (422, 480), (422, 325)], [(160, 393), (420, 392)]]),
    (880, 1.457, mirror(893, [(772, 33), (715, 33), (680, 65), (680, 165), (715, 197), (772, 197)], [(690, 118), (772, 118)], [(828, 34), (893, 90), (927, 125), (893, 160), (828, 217)],
                        [(680, 588), (680, 330), (698, 285), (735, 268), (893, 268)], [(735, 322), (740, 420), (760, 475), (805, 496), (893, 496)], [(893, 340), (860, 340), (815, 352), (805, 380), (820, 412), (860, 422), (893, 422)])
     + [[(905, 420), (905, 540), (880, 588), (738, 588)]]),
)
PX = .0029  # 照片一像素多少米：四块石头共宽约 4.7 米
E_ = Frame(m, (ISL[0][0] - .78, MID - 2.36), (0, 1), (-1, 0))
for i, (x0_, k_, g) in enumerate(MOTTO):
    P = [[((x0_ + x / k_ - 53) * PX, (516 - y / k_) * PX) for x, y in rounded(p, 26 * k_ / 1.457)] for p in g]
    for p in P:
        stroke(E_, "MottoPaint", "MottoStone", p, .088, -.06, 0)
    al = np.array([q for p in P for q in p])
    c_, hw = (al[:, 0].min() + al[:, 0].max()) / 2, (al[:, 0].max() - al[:, 0].min()) / 2 + .05
    zb, ztop = al[:, 1].min() - .044, al[:, 1].max()
    parts = [(0, ztop - .03, hw, hw - (.05 if i else .10))] if i != 2 else [(0, ztop - .24, hw, hw - .05), (ztop - .24, ztop - .06, .30, .10)]
    for z0_, z1_, h0, h1 in parts:  # 石身，上面略窄；厚 45 厘米
        q = [(c_ - h0, z0_), (c_ + h0, z0_), (c_ + h1, z1_), (c_ - h1, z1_)]
        for d_, sg in ((-.05, 1), (-.50, -1)):
            m.quad("MottoStone", *[E_.pt(s, d_, z) for s, z in q], E_.vec(0, sg, 0))
        for (sa, za), (sb, zb_) in zip(q, q[1:] + q[:1]):
            m.quad("MottoStone", E_.pt(sa, -.50, za), E_.pt(sb, -.50, zb_), E_.pt(sb, -.05, zb_), E_.pt(sa, -.05, za), E_.vec(zb_ - za, 0, sa - sb))
    cuts = np.array([0, .16, .52, .84, 1.0]) * 2 * hw + c_ - hw  # 字下面的石脚，竖着有几道凹缝
    for sa, sb in zip(cuts, cuts[1:]):
        E_.box("MottoStone", sa + .012, sb - .012, -.06, 0, -.02, zb, "b", bevel=.01)
# 字后面：矮绿篱、两团大灌木、一片平绿篱（同一张原图）
a, e = ISL[0]
curb_ring(a, e, MID - 2.6, MID + 2.6), lawn(a + .15, e - .15, MID - 2.45, MID + 2.45, .14)
for y in np.arange(MID - 2.1, MID + 2.2, .84):
    for x in (a + .75, a + 1.35):
        put("HedgeA" if int(y * 9) % 2 else "HedgeB", x, y, .12, 90, 1.0)


def mat(x0, x1, z=.12, skip=()):
    """整块修剪过的矮灌木垫子，嫩黄绿色，剪得不平，有稀的、踩塌的地方（V0001:44、589）。skip：大灌木占的圆 (x, y, 半径)。"""
    F.box("HedgeCore", x0 + .25, x1 - .25, MID - 2.1, MID + 2.1, z - .1, z + .14, "u")
    for x in np.arange(x0 + .45, x1 - .2, .88):
        for y in np.arange(MID - 2.02, MID + 2.05, .81):
            if any(math.hypot(x - a_, y - b_) < r_ for a_, b_, r_ in skip):
                continue
            h_ = float(nt.noise(x, y, 5.1, 71)) * .16 + float(nt.noise(x, y, 1.7, 72)) * .12
            put("Mat" + "ABC"[int(rng.integers(3))], x + rng.normal(0, .05), y + rng.normal(0, .04), z, 90 * int(rng.integers(4)) + rng.normal(0, 5), [rng.uniform(1.0, 1.14), rng.uniform(1.0, 1.14), 1 + h_ + rng.normal(0, .06)])


put("Mound", e - 3.6, MID, .06, 20, 1.02), mat(a + 1.9, e, skip=((e - 3.6, MID, 2.0),))
for a, e in ISL[1:]:  # 桥这头的一段：南头一团大圆灌木，后面整块矮垫子
    curb_ring(a, e, MID - 2.6, MID + 2.6), lawn(a + .15, e - .15, MID - 2.45, MID + 2.45, .14)
    put("Mound", a + 2.9, MID + .1, .04, 130, .88), mat(a + .4, e, skip=((a + 2.9, MID + .1, 1.7),))
    put("BallC", e - 5.2, MID + .9, .2, None, .8), put("BallA", e - 4.6, MID + 1.3, .2, None, .6)
th = np.linspace(0, 2 * math.pi, 65)  # 椭圆环岛：一圈斜坡绿篱，中间一个大圆灌木
cx, ea, eb = -1.6, 5.9, 4.0


def ell(k, z):
    return [(cx + (ea - k) * math.cos(t), MID + (eb - k) * math.sin(t), z) for t in th]


for (k0, z0), (k1, z1), mt in (((0, 0), (0, .16), "Curb"), ((0, .16), (.14, .16), "Curb"), ((.14, .1), (.45, .38), "HedgeCore"), ((.45, .38), (1.9, .52), "HedgeCore"), ((1.9, .52), (3.9, .54), "HedgeCore")):
    p0, p1 = ell(k0, z0), ell(k1, z1)
    for i in range(64):
        t = (th[i] + th[i + 1]) / 2
        up = 1 if k1 > k0 else 0
        m.quad(mt, p0[i], p0[i + 1], p1[i + 1], p1[i], (math.cos(t) * (1 - up * .7), math.sin(t) * (1 - up * .7), up))
for ring, (k, z, step) in enumerate(((.62, .02, .8), (1.3, .06, .8), (2.0, .08, .85))):
    n = int(2 * math.pi * math.sqrt(((ea - k) ** 2 + (eb - k) ** 2) / 2) / step)
    for i in range(n):
        t = i * 2 * math.pi / n
        x, y = (ea - k) * math.cos(t), (eb - k) * math.sin(t)
        put("HedgeA" if i % 2 else "HedgeB", cx + x, MID + y, z - .22, math.degrees(math.atan2((eb - k) * math.cos(t), -(ea - k) * math.sin(t))), 1.0)
put("Mound", cx, MID, .10, 75, .92)

# ---- 主路：中间拱起，边上积土，几块补丁、井盖、裂缝（P0001、P0004）
flat("Asphalt", -100, 100, MID - 9.5, MID + 9.5, .06)
for a, e in ((-76, -20.5), (13.8, 49.4)):  # 有路缘石的地方，路缘下面积土
    nt.silt(m, rng, [(a, RE - .02), (e, RE - .02)], .0635, (0, -1), .20)
nt.silt(m, rng, [(PX0, RE - .03), (PX1, RE - .03)], .0635, (0, -1), .13), nt.silt(m, rng, [(49.6, RE - .03), (79, RE - .03)], .0635, (0, -1), .13)
for a, e in ((-76, -20.5), (12.5, 98)):
    nt.silt(m, rng, [(a, RW + .02), (e, RW + .02)], .0635, (0, 1), .22)
for x, y, lx, ly in ((-58, -35.2, 3.4, 1.3), (-9.5, -24.6, 1.7, 2.6), (27, -36.0, 5.2, .9), (41.5, -26.3, 1.4, 1.5), (71, -33.7, 2.3, 1.8), (88, -25.5, 1.2, 3.4)):  # 挖开又补上的方块
    k = [(x + sx * lx / 2 + rng.normal(0, .05), y + sy * ly / 2 + rng.normal(0, .05)) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    m.quad("AsphaltPatch", *[(*q, .0638) for q in k], (0, 0, 1))
    for q0, q1 in zip(k, k[1:] + k[:1]):
        t = np.linspace(0, 1, 14)[:, None]
        L_ = np.array(q0) * (1 - t) + np.array(q1) * t + rng.normal(0, .010, (14, 2))
        m.tube("Tar", np.column_stack([L_, np.full(14, .058)]), .017, 6)
for x, y in ((-66, -27.0), (-31.5, -34.4), (4.8, -36.6), (33.5, -24.4), (62.0, -35.4), (82.5, -28.0)):  # 井盖，四周一圈新水泥
    nt.blob(m, rng, "Mortar", x, y, .62, .066, 26)
    m.cyl("Rust", x, y, .36, .03, .070, n=36, cap=True), m.cyl("Dark", x, y, .33, .03, .0725, n=36, cap=True)
    for k in range(-4, 5):
        L_ = math.sqrt(max(.30 ** 2 - (k * .065) ** 2, 0))
        F.box("Rust", x - L_, x + L_, y + k * .065 - .011, y + k * .065 + .011, .07, .0765, "u")
for x, y, a_, L_ in ((-49, -29, 1.5, 7), (-15, -32, .25, 9), (21, -28.6, 1.7, 6), (52, -31.5, .15, 12), (77, -34, 1.35, 6), (-70, -36, .4, 7)):  # 裂缝
    p = [np.array([x, y], float)]
    for _ in range(int(L_ / .16)):
        a_ += rng.normal(0, .30) - .05 * (a_ - .8)
        p.append(p[-1] + .16 * np.array([math.cos(a_), math.sin(a_)]))
    p = np.array([q for q in p if RW + .4 < q[1] < RE - .4])
    if len(p) > 4:
        w_ = np.clip(.007 + .005 * nt.noise(np.arange(len(p)) * .16, 0, .9, 71), .002, None)[:, None]
        t = np.gradient(p, axis=0)
        o_ = np.stack([-t[:, 1], t[:, 0]], 1) / (np.linalg.norm(t, axis=1)[:, None] + 1e-9)
        g = np.stack([np.column_stack([p + o_ * w_, np.full(len(p), .0632)]), np.column_stack([p - o_ * w_, np.full(len(p), .0632)])])
        m.grid("Tar", g, np.broadcast_to([0., 0, 1], g.shape).copy(), g[..., :2])

# ---- 广场：两米一个图案的花砖，靠路一侧是红砖带
PX = (PX0 + PX1) / 2
def yard_kind(i, j):
    """办公楼院（2023-09 图文第 6 张）：红底，黄绿线，交点白；两边各五米是大白块夹红条（P0012），南边花坛前一溜发黄的砖。"""
    x = (i + .5) * .5
    if PX0 + 5.0 < x < PX1 - 5.0:
        return PLAID(i, j)
    return "PvRed" if i % 4 == 3 or j % 4 == 3 else "PvYellow" if x < PX0 + 5.0 else "PvWhite"


PLAID = nt.plaid(4, 1, False)
nt.relief_yard(m, put, rng, PX0, PX1, RE + .4, PY1, .10, yard_kind)
grate(PX0, PX1, RE - .02, RE + .34), patch_strip(PX0, PX1, RE + .34)
nt.crumble(m, rng, [(PX0, RE - .03), (PX1, RE - .03)], (0, -1), .0625)
for x in np.arange(PX0 + 3.1, PX1 - 1, 6.3):
    spray(x + rng.uniform(-1, 1), RE + .42 + rng.uniform(0, .06), ("1 23 1", "1 2", "2 13", "3 1 2")[int(rng.integers(4))])
for _ in range(60):  # 洒在粉水泥上的灰浆
    nt.blob(m, rng, ("OldConcrete", "Silt", "OldConcreteD")[int(rng.integers(3))], rng.uniform(PX0 + .3, PX1 - .3), RE + .36 + rng.uniform(.03, .28), rng.uniform(.02, .10), .1062 + rng.uniform(0, .0006), 14, sq=rng.uniform(.3, .9))
for a, e in ((-76, -20.5), (13.8, 49.4)):
    nt.crumble(m, rng, [(a, RE - .02), (e, RE - .02)], (0, -1), .0625, .035)
nt.crumble(m, rng, [(49.6, RE - .03), (79, RE - .03)], (0, -1), .0625)
for x in (PX0, PX1 - .15):
    curb(x, x + .15, RE + .4, PY1 + 1, .16)

# ---- 楼前绿地和门厅前的红砖路
SR0, SR1, RC = -62.0, -56.2, 3.2  # 文晏楼南边东西向的小路，卫星图和实拍都有
for hall, x0, x1 in ((HALLS[0], -78.0, PX0), (HALLS[1], PX1, 49.3)):
    w = 6.2
    n0, n1 = hall - 13.4, hall + 13.4
    # 门厅前红砖，两边黄色收边
    flat("PaverRed", hall - w, hall + w, RE + .2, -14.9, .11)
    F.box("Curb", hall - w - .35, hall + w + .35, RE - .02, RE + .2, -.05, .112, "u")
    for e in (-w - .35, w):
        F.box("LineYellow", hall + e, hall + e + .35, RE + .2, -14.9, -.05, .135, "u")
    for a, e in ((((x0, SR0), (SR1, hall - w - .35)) if hall < 0 else ((x0, hall - w - .35),)) + ((hall + w + .35, x1),)):
        ca, ce = a + (RC if a == SR1 else 0), e - (RC if e == SR0 else 0)  # 小路口两边是圆弧转角
        lawn(ca, ce, RE + .3, -8.4, .12)
        for q, sx in ((SR1, 1), (SR0, -1)):
            if q in (a, e):
                round_corner(q, RE, sx, RC)
                q0, q1 = sorted((q + sx * .3, q + sx * RC))
                lawn(q0, q1, RE + RC, -8.4, .12)
        curb(ca, ce, RE, RE + .3)
        hedge(ca + .1, RE + 1.0, ce - .1, RE + 1.0, .12, low=.33)
        side = e if e < hall else a
        sg = -1 if e < hall else 1
        hedge(side + sg * .7, RE + 1.9, side + sg * .7, -15.2, .12, low=.33)
        for x in uneven(a + 3, e - 2, 4.6):
            put("BallA", x, -11.0 + rng.uniform(-.8, .8), .12, None, rng.uniform(.9, 1.35))
    # 楼南北两侧的草带
for x0, x1, y0, y1 in ((-27.0, PX0, -8.4, 26.0), (PX1, 18.8, -8.4, 23.5), (SR1 + .3, -53.0, -8.4, 92.0), (44.8, 48.9, -8.4, -5.8)):
    lawn(x0 + .1, x1, y0, y1, .12)
    y = (x0 + x1) / 2
    hedge((x1 - .5) if x0 in (-27.0,) else (x0 + .5) if x0 == PX1 else y, y0 + .4, (x1 - .5) if x0 in (-27.0,) else (x0 + .5) if x0 == PX1 else y, y1 - 3.5, .12)
# 路西侧
lawn(-78, -20.5, RW - 4.5, RW - .3, .12), lawn(12.5, 106.5, RW - 4.5, RW - .3, .12)
for a, e in ((-78, -20.5), (12.5, 106.5)):
    curb(a, e, RW - .3, RW)
    hedge(a + .5, RW - 1.0, e - .5, RW - 1.0, .12, low=.33)

# ---- 摆设
for x in np.arange(-72, 90, 24):
    if min(abs(x - h) for h in HALLS) > 7:
        lamp(x, RE + .75 if not PX0 < x < PX1 else RE + 1.2, -1)
    lamp(x + 12, RW - .6 if not -20 < x + 12 < 12 else RW - .9, 1)
for y in (-14.0, -9.6, -5.2, -.8, 3.6):
    flags(PX0 + 1.0, y, (0, 1)), flags(PX1 - 1.0, y, (0, 1))
for x, y in ((PX0 + 2.2, -17), (PX1 - 2.2, -17), (PX0 + 2.2, 10), (PX1 - 2.2, 10)):
    globe(x, y)
for y in (-21 + 27.5, ):
    board(PX0 + 1.0, y + 3.5, (0, 1)), board(PX1 - 1.0, y + 3.5, (0, 1))

for x in (PX0 - 2.0, PX1 + .8, -48.4, 47.5, 78.0):
    road_sign(x, RE + 1.9)
flag_stage()


# 跑道、看台、球场在 sports.py
m.quad("Curb", (-20.5, -67.05, .062), (11.6, -67.05, .062), (11.6, -65.0, .062), (-20.5, -65.0, .062), (0, 0, 1))
# 门厅和广场之间，楼角是成丛的大树
for p in ((-24.8, -17.6), (-28.6, -17.0), (-26.6, -13.6), (-31.4, -13.4), (16.4, -17.6), (20.2, -17.0), (18.2, -13.6), (22.8, -13.6)):
    put(("TreeA", "TreeC")[int(rng.integers(2))], *p, .1, None, rng.uniform(.72, .86))

# ---- 教学楼的两个内院：小方砖、排水沟、花坛
for mat, x0, x1, y0, y1 in (("FanPave", -21.4, 14.2, 34.3, 69.5), ("Court", 19.5, 58.7, 29.5, 69.5)):
    flat(mat, x0, x1, y0, y1, .09)


def planter(x0, x1, y0, y1, h=.5):
    F.box("PlanterTile", x0, x1, y0, y1, 0, h, "tu"), F.box("Concrete", x0 - .04, x1 + .04, y0 - .04, y1 + .04, h, h + .05, "u")


# 南天井（高一）：两边走廊下各两段花坛，院子中间空着（2022-08 实拍）
for x, y0, y1 in ((-20.0, 37.4, 41.8), (-18.3, 48.0, 52.4), (13.2, 37.4, 41.8), (11.9, 48.4, 52.8)):
    sg = 1 if x < 0 else -1
    xa, xb = sorted((x + sg * .5, x + sg * 1.7))
    planter(xa, xb, y0, y1)
    hedge((xa + xb) / 2, y0 + .4, (xa + xb) / 2, y1 - .3, .5, 1.05), put("TreeE", (xa + xb) / 2, (y0 + y1) / 2, .4, None, .62)
for q in ((-15.9, -15.5, 36.4, 67.0), (9.4, 9.8, 36.4, 67.0), (-15.5, 9.4, 66.6, 67.0)):
    flat("Drain", *q, .097)
for x0, x1, y0, y1 in ((25.5, 51.5, 33.15, 66.5),):  # 北天井（高二）
    for q in ((x0, x1, y0, y0 + .4), (x0, x1, y1 - .4, y1), (x0, x0 + .4, y0, y1), (x1 - .4, x1, y0, y1)):
        flat("Drain", *q, .097)
    # 花坛贴着三面楼：北排悬挑走廊前一排、东头厕所前一长条（门口断开）、南面中排教室墙根（2022-08 天井实拍）
    for X, Y, E, h in ((53.55, 33.1, 38.3, .95), (53.55, 42.9, 45.6, .95), (55.25, 47.2, 50.6, .5), (55.25, 52.6, 56.6, .5), (24.1, 26.6, 35.6, .4), (22.7, 37.0, 46.4, .4), (21.3, 48.0, 57.4, .4), (19.8, 59.0, 67.0, .4)):
        planter(X, X + 1.0, Y, E, h)
        if X > 40:
            for y in uneven(Y + .6, E - .3, 1.35, .15, 0):
                put("TreeE", X + .5 + rng.normal(0, .06), y, h - .28, None, rng.uniform(.40, .56))
            for y in uneven(Y + .3, E - .2, .8, .2, .3):
                put("BallA", X + .5 + rng.normal(0, .1), y, h - .16, None, rng.uniform(.35, .55))
        else:
            hedge(X + .5, Y + .15, X + .5, E - .15, h, .72, .55)
    for x_, y_ in ((31.4, 44.2), (43.6, 36.8), (47.2, 58.4)):  # 院子里的方井盖，周围补过水泥
        F.box("Mortar", x_ - .48, x_ + .48, y_ - .48, y_ + .48, 0, .0945, "u", .004), F.box("Rust", x_ - .40, x_ + .40, y_ - .40, y_ + .40, 0, .101, "u", .006)
        for k in range(9):
            F.box("Rust", x_ - .36, x_ + .36, y_ - .36 + k * .09 - .012, y_ - .36 + k * .09 + .012, .10, .107, "u", 0)
    for X0_, X1_ in ((34.4, 40.5), (44.0, 50.2)):
        planter(X0_, X1_, 65.0, 66.0, .4), hedge(X0_ + .15, 65.5, X1_ - .15, 65.5, .4, .72, .5)
    for xw, yc in ((55.1, 40.6), (58.5, 62.0)):  # 北排走廊下来的弧形台阶：院子 0.09 到走廊 0.9；外面一圈弧形箅子
        for k in range(5):
            m.cyl("GraniteSteps", xw + .02, yc, 1.25 + .32 * k, -.1, .9 - .162 * (k + .05), a0=90, a1=270, n=40, cap=True)
        t = np.radians(np.linspace(90, 270, 41))
        pos = np.array([[(xw + r * math.cos(v), yc + r * math.sin(v), .097) for v in t] for r in (2.75, 3.10)])
        m.grid("Drain", pos, np.full(pos.shape, [0, 0, 1.0]), np.array([[(r * v, r) for v in t] for r in (2.75, 3.10)]))

# ---- 树：全校按布局数据摆，南区避开门厅
a = math.radians(3.0)
ox, oy = c.to_world([(500, 1524)])[0]


def world(x, y):
    return ox + (x * math.cos(a) - y * math.sin(a)) * 100, oy + (x * math.sin(a) + y * math.cos(a)) * 100


def local(wx, wy):
    u, v = (wx - ox) / 100, (wy - oy) / 100
    return u * math.cos(a) + v * math.sin(a), -u * math.sin(a) + v * math.cos(a)


for p in ((-30.0, -17.5), (22.0, -17.8), (43.5, -17.2)):
    put("TreeE", *p, .1, None, rng.uniform(.85, 1.1))
for y in uneven(-6.5, 66, 4.6, .10, .05):  # 文晏楼南墙外一排棕榈，树下是大圆灌木（2023-09 实拍）
    put("Palm", SR1 + 2.0, y, .1, None, rng.uniform(.78, .98))
for p, s in (((-49.6, -16.9), 1.0), ((-52.6, -16.4), .92)):  # 路口两棵大广玉兰
    put("TreeM", *p, .1, None, s)
map_board(-54.0, -17.3, (-.45, -.89))
# 卫星图上文晏楼南边、教学楼四周、主路西侧是成片的树；间距至少 3.2 米
spots = []


def grove(x0, x1, y0, y1, n, low=.35):
    for _ in range(n * 6):
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        if n > 0 and all((x - a_) ** 2 + (y - b_) ** 2 > 3.2 ** 2 for a_, b_ in spots):
            spots.append((x, y))
            n -= 1
            k = rng.random()
            put("TreeE" if k < low else ("TreeA", "TreeB", "TreeC", "TreeD")[int(rng.integers(4))], x, y, 0, None, rng.uniform(.75, 1.15))


# 小路：路面、黄虚线、路缘石、地上的消防通道字，两边低绿篱和一排密树
flat("Asphalt", SR0, SR1, RE - .45, 97.0, .062)
for x in (SR0 + .12, SR1 - .27):
    flat("LineWhite", x, x + .15, RE + RC, 97.0, .068)
for y in np.arange(-10, 92, 17.0):
    lamp_small(SR1 + .55, y)
SM = (SR0 + SR1) / 2
for y in np.arange(-6.0, 95, 6.0):
    flat("LineYellow", SM - .06, SM + .06, y, y + 2.6, .068)
curb(SR0 - .3, SR0, RE + RC, 97.0), curb(SR1, SR1 + .3, RE + RC, 97.0)
for q in ((SR0 + .4, SR1 - .4, -19.2, -19.0), (SR0 + .4, SR1 - .4, -13.2, -13.0), (SR0 + .4, SR0 + .6, -19.2, -13.0), (SR1 - .6, SR1 - .4, -19.2, -13.0)):
    flat("LineYellow", *q, .069)
for t_, y in (("RoadFire", -18.7), ("RoadNoPark", -16.0)):  # 从主路往里看是正的
    m.quad(t_, (SR1 - .8, y, .070), (SR0 + .8, y, .070), (SR0 + .8, y + 2.3, .070), (SR1 - .8, y + 2.3, .070), (0, 0, 1), [(0, 1), (1, 1), (1, 0), (0, 0)])
hedge(SR0 - 1.0, RE + RC, SR0 - 1.0, 94, .12, low=.2), hedge(SR1 + 1.0, RE + RC, SR1 + 1.0, 92, .12, low=.2)
lawn(-78, SR0 - .3, -8.4, 30, .10)
for y in uneven(-17, 94, 4.4):
    put("TreeP", SR0 - 3.4 + rng.normal(0, .3), y, 0, None, rng.uniform(.85, 1.1))
for y in uneven(-4.2, 90, 4.6, .25, .12):
    put("BallA", SR1 + 2.1 + rng.normal(0, .15), y, .1, None, rng.uniform(1.0, 1.7))
for y in uneven(-15.6, 90, 1.25, .25, .10):  # 绿篱后面一溜红花
    put("BallB", SR1 + 1.75 + rng.normal(0, .10), y, .02, None, rng.uniform(.5, .68))
# 路口绿地里的景观石（2023-09 实拍）
for k_, x, y, s in (("RockA", -50.6, -15.2, 1.45), ("RockB", -48.9, -15.4, 1.1), ("RockA", -54.5, -15.4, .72)):
    put(k_, x, y, .08, None, s)
# 主路两侧成荫的香樟：实拍里树冠几乎连着，树下是绿篱、灌木球
for x in np.concatenate([uneven(-74, -23, 4.7), uneven(15, 103, 4.7)]):
    put("TreeA" if int(x) % 3 else "TreeC", x, RW - 3.4 + rng.normal(0, .35), .05, None, rng.uniform(.80, 1.16))
    put("BallA", x + 2.3, RW - 2.3, .08, None, rng.uniform(.8, 1.1))
for x in np.arange(88, 101, 4.7):
    put("TreeA" if int(x) % 3 else "TreeC", x, RE + 2.8, .05, None, rng.uniform(.88, 1.12))
curb(84.6, 106.5, RE, RE + .3), lawn(84.6, 106.5, RE + .3, RE + 6, .12), hedge(85, RE + 1.0, 106, RE + 1.0, .12, low=.33)
grove(-78, -66, -10, 94, 50), grove(-50, -37, 32, 94, 26), grove(-73, -14, -49, -46.5, 10, .1), grove(14, 64, -52, -47, 14, .2)
grove(-60, 60, 97, 104, 26, .1), grove(87, 104, -13, 40, 22)
for _ in range(60):
    x, y = rng.uniform(-78, -66), rng.uniform(-8, 94)
    put(("BallA", "BallB")[int(rng.random() < .25)], x, y, -.05, None, rng.uniform(.7, 1.3))
# 落叶：路缘石边上积得多，路中间零星
for x in np.arange(-77, 106, 1.15):
    for y, p in ((RW + .45, .75), (RE - .45, .75), (RW + 1.5, .30), (RE - 1.5, .30), (RW - 2.6, .55), (RW - 4.2, .55), (MID - 3.0, .35), (MID + 3.0, .35)):
        if rng.random() < p:
            put(("LitterA", "LitterB")[int(rng.integers(2))], x + rng.uniform(-.5, .5), y + rng.uniform(-.25, .25), .068 if RW < y < RE else .09, None, rng.uniform(.7, 1.2))
import river_garden as rg  # noqa: E402
INST = {k: [p for p in v if not (k.startswith("Tree") and p[0] > 68 and p[1] > -21 and (abs(p[0] - rg.path_x(p[1])) < 4.2 or 21 < p[1] < 30 or p[1] > 28))] for k, v in INST.items()}
out = {}
sizes = {"TreeA": 7.6, "TreeB": 8.2, "TreeC": 7.0, "TreeD": 7.8}
RIV = [(u0 + (u1 - u0) * t, v0 + (v1 - v0) * t) for (u0, v0), (u1, v1) in (lambda q: zip(q, q[1:]))([local(*c.to_world([p])[0]) for p in c.RIVER]) for t in np.arange(0, 1, .02)]
for x, y, r, h in c.trees():
    wx, wy = c.to_world([(x, y)])[0]
    u, v = local(wx, wy)
    if -20 < v < -8 and min(abs(u - q) for q in HALLS) < 9.5:
        continue
    if (SR0 - 5 < u < SR1 + 3.5 and v > -22) or (-46 < v < -39 and -80 < u < 108):  # 已经单独种了
        continue
    if (u - 184.9) ** 2 + (v + 29.15) ** 2 < 43.5 ** 2 or (100 < u < 150 and -45 < v < -14):  # 环路和桥头，见 river.py
        continue
    if 64 < u < 106 and 28 <= v < 106:  # 河边花园，见 river_garden.py
        continue
    if 49 < u < 87 and -20 < v < 28:  # 小报告厅和门前广场
        continue
    if -150 < v < -48 and np.interp(v, (-150, -115, -55), (179, 164, 138)) < u < 190:  # 体育馆前的草坪，照片里只有几棵，见 river.py 和 north_site.py
        continue
    if -60 < v < 105 and any(math.dist((u, v), q) < 7.5 for q in RIV):
        continue
    k = list(sizes)[rng.choice(4, p=[.3, .25, .2, .25])]
    out.setdefault(k, []).append([wx, wy, 0, rng.uniform(0, 360), float(np.clip(h / sizes[k], .75, 1.3))])
for x, y, z, r, k in ((-6.3, 33, 2.9, 11, .4), (28, 28.7, 3.5, 10, .3), (37, 28.7, 3.5, 10, .3), (47, 28.7, 3.5, 10, .3), (31, 68.6, 3.3, 9, .3), (42.2, 66.8, 3.3, 9, .3), (53.5, 8.0, 4.2, 11, .4), (62.5, 8.0, 4.2, 11, .4), (68, 25.45, 2.5, 7, .3), (74, 25.45, 2.5, 7, .3), (80, 25.45, 2.5, 7, .3), (95.2, 25.45, 3.0, 9, .4), (112, 26.7, 3.1, 8, .3), (120, 27.3, 3.1, 8, .3)):
    LAMPS.append((x, y, z, r, k))
for y in range(36, 104, 13):  # 石板路边的矮灯
    LAMPS.append((rg.path_x(y) + 2.6, y, 3.2, 11, .4))
for x in (107.6, 142.4):
    LAMPS += [(x, MID - 12.6, 5.6, 13, .5), (x, MID + 12.6, 5.6, 13, .5)]
(ROOT / "generated" / "lamps.json").write_text(json.dumps([[*map(float, world(x, y)), (z + float(nt.relief(x, y))) * 100, r * 100, k] for x, y, z, r, k in LAMPS]))
nt.warp(m)
out = nt.dump(ROOT / "generated" / "instances.json", INST, 371, nt.relief, out)
m.save(ROOT / "generated" / "meshes" / "SM_SouthSite.glb")
print(m.count(), sorted(m.d), {k: len(v) for k, v in out.items()})
