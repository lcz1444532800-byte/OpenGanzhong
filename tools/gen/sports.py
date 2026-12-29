"""南操场和球场：塑胶跑道、踩秃的草地、红色看台、主席台、球灯、篮球场和小球场的围网、健身器材。

照校庆片 V0001:196、208、220、283、287、300 和卫星图做。看台后面、球场里面没有近照，按同类学校的常见做法补。
用法：python tools/gen/sports.py → SM_Sports.glb、instances_Sports.json、lamps_Sports.json。坐标同 south_court.py（x 朝北、y 朝东）。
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
import natural as nt  # noqa: E402
from meshkit import Frame, Mesh  # noqa: E402

rng, m = np.random.default_rng(2718), Mesh()
F = Frame(m, (0, 0), (1, 0), (0, 1))
INST, LAMPS = {}, []
A0 = math.radians(3.0)


def loc(p):
    x, y = (1524 - p[1]) * .602, (p[0] - 500) * .602
    return x * math.cos(A0) + y * math.sin(A0), -x * math.sin(A0) + y * math.cos(A0)


def put(kind, x, y, z=0.0, yaw=None, s=1.0):
    INST.setdefault(kind, []).append((x, y, z, rng.uniform(0, 360) if yaw is None else yaw, s))


def flat(mat, x0, x1, y0, y1, z):
    m.quad(mat, (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), (0, 0, 1))


PIX = (311, 1508)                   # 跑道中心在卫星图上的位置；north.py 借来做北操场时会换
CX, CY = loc(PIX)
RT, FT = .060, .092                 # 塑胶面、草地的高度
HX, HY = 53.8, 36.4                 # 草地半长、半宽（卫星图上中间是长方形，两头半圆是塑胶）


def stad(r, n=48):
    return np.array([loc(k) for k in c.stadium(*PIX, r, n=n)])


def ring(mat, r0, r1, z, skip=0.0):
    p, q = stad(r0), stad(r1)
    for i in range(len(p)):
        j = (i + 1) % len(p)
        if skip:   # 磨掉一截一截的白线
            n = max(2, int(np.linalg.norm(p[j] - p[i]) / 1.7))
            t = np.linspace(0, 1, n + 1)
            for a, b in zip(t, t[1:]):
                if rng.random() > skip:
                    m.quad(mat, *[(*(u[i] * (1 - k) + u[j] * k), z) for u, k in ((p, a), (p, b), (q, b), (q, a))], (0, 0, 1))
            continue
        m.quad(mat, (*p[i], z), (*p[j], z), (*q[j], z), (*q[i], z), (0, 0, 1))


def on_track(x, y, pad=.2):
    """在塑胶上、不在草地里。"""
    u, v = abs(x - CX), abs(y - CY)
    r = math.hypot(max(u - 42.2, 0), v)
    return r < 46.3 - pad and not (u < HX + pad and v < HY + pad)


SEG = {1: "bc", 2: "abged", 3: "abgcd", 4: "fgbc", 5: "afgcd", 6: "afgedc", 7: "abc", 8: "abcdefg"}


def digit(n, x, y, z, h=1.1, w=.55, t=.09):
    """跑道道次号，笔画刷在地上，朝起跑的人。"""
    S = {"a": (h - t, h, 0, w), "d": (0, t, 0, w), "g": (h / 2 - t / 2, h / 2 + t / 2, 0, w), "f": (h / 2, h, 0, t), "b": (h / 2, h, w - t, w), "e": (0, h / 2, 0, t), "c": (0, h / 2, w - t, w)}
    for k in SEG[n]:
        a, b, p, q = S[k]
        flat("LineWhite", x + a, x + b, y + p - w / 2, y + q - w / 2, z)


def track():
    P = stad(46.3, 48)
    for a, b in zip(P, np.roll(P, -1, 0)):   # 整块塑胶，草地盖在上面
        k = np.array([[(CX, CY, RT), (*a, RT), (*b, RT)]])
        m.tris("Rubber", k, np.full((1, 3, 3), [0, 0, 1.]), k[..., [1, 0]])
    ring("TrackGreen", 46.3, 47.6, RT)
    for k in range(9):
        r = 36.6 + 1.2 * k
        ring("LineWorn", r, r + .055, RT + .0235, .10)
    # 内圈排水沟：一格格的黑洞
    p = stad(36.5, 48)
    for a, b in zip(p, np.roll(p, -1, 0)):
        n = max(1, int(np.linalg.norm(b - a) / .5))
        for t in (np.arange(n) + .5) / n:
            q = a * (1 - t) + b * t
            if abs(q[0] - CX) < 44:
                flat("Dark", q[0] - .16, q[0] + .16, q[1] - .05, q[1] + .05, RT + .0135)
    ring("Curb", 36.36, 36.60, RT + .007)
    e0, e1 = CY + 36.6, CY + 46.2
    for x in (CX + 42.2, CX + 32.2, CX - 42.2):
        flat("LineWhite", x - .04, x + .04, e0, e1, RT + .0235)
    for i in range(8):
        y = e0 + 1.2 * (i + .5)
        digit(i + 1, CX + 40.6, y, RT + .0235), digit(i + 1, CX - 44.0, y, RT + .0235)
        for x in (CX + 42.2 - 9.1 * k_ - 13.0 for k_ in range(8)):  # 栏架标记点
            flat("LineYellow" if i % 2 else "LineWhite", x - .04, x + .04, y - .09, y + .09, RT + .0235)
        flat("LineWhite", CX + 20 + i * 1.7, CX + 20.05 + i * 1.7, y - .55, y + .55, RT + .0235)
    # 磨损：里面两道最黑，起跑处发白，零星补过、裂开、积土
    side = lambda lane, s: (CX + s, CY + 36.6 + 1.2 * lane) if rng.random() < .5 else (CX + s, CY - 36.6 - 1.2 * lane)  # noqa: E731
    for _ in range(46):
        x, y = side(rng.uniform(.3, 2.2), rng.uniform(-44, 44))
        ag.stain(m, rng, "RubberD", x, y, rng.uniform(.4, .95), RT + .0065, rng.uniform(.25, .5), rng.normal(0, .05))
    for _ in range(40):
        a, r = rng.uniform(0, 2 * math.pi), rng.uniform(37.3, 45.5)
        s = 42.2 if math.cos(a) > 0 else -42.2
        ag.stain(m, rng, "RubberD" if rng.random() < .55 else "RubberN", CX + s + r * math.cos(a), CY + r * math.sin(a), rng.uniform(.3, 1.0), RT + .0065, rng.uniform(.3, .7), a + math.pi / 2)
    for _ in range(34):
        x, y = side(rng.uniform(.5, 7.6), rng.uniform(-46, 46))
        ag.stain(m, rng, "RubberN", x, y, rng.uniform(.25, .8), RT + .0100, rng.uniform(.3, .8), rng.uniform(0, 3))
    for x, y, lx, ly in ((CX - 18, CY - 40, 3.4, 1.15), (CX + 25, CY + 43, 1.5, 2.3), (CX - 33, CY + 38, 4.2, 1.1), (CX + 7, CY - 44, 2.2, 1.6)):
        flat("RubberN", x - lx / 2, x + lx / 2, y - ly / 2, y + ly / 2, RT + .0100)
        for a, b in (((x - lx / 2, y - ly / 2), (x + lx / 2, y - ly / 2)), ((x + lx / 2, y - ly / 2), (x + lx / 2, y + ly / 2)), ((x + lx / 2, y + ly / 2), (x - lx / 2, y + ly / 2)), ((x - lx / 2, y + ly / 2), (x - lx / 2, y - ly / 2))):
            t = np.linspace(0, 1, 9)[:, None]
            ag._ribbon(m, "Tar", np.array(a) * (1 - t) + np.array(b) * t + rng.normal(0, .008, (9, 2)), np.full(9, .010), RT + .0135)
    for _ in range(52):
        a, r, s = rng.uniform(0, 2 * math.pi), rng.uniform(37, 46), rng.choice((-1, 1))
        x, y = side(rng.uniform(0, 7.8), rng.uniform(-44, 44)) if rng.random() < .6 else (CX + s * (42.2 + abs(r * math.cos(a))), CY + r * math.sin(a))
        ag.crack(m, rng, x, y, rng.choice((0, math.pi / 2)) + rng.normal(0, .3), rng.uniform(.8, 4.2), RT + .0165, on_track, .5, .005)
    for _ in range(40):
        s = rng.choice((-1, 1))
        ag.stain(m, rng, "Silt", CX + rng.uniform(-44, 44), CY + s * rng.uniform(45.4, 46.2), rng.uniform(.2, .7), RT + .0200, .35, 0)
    # 半圆区：跳远沙坑、铅球圈
    for s in (-1, 1):
        x0 = CX + s * 60
        F.box("Curb", x0 - 1.5, x0 + 1.5, CY - 25, CY - 17, 0, RT + .05, "u"), flat("DirtPale", x0 - 1.38, x0 + 1.38, CY - 24.9, CY - 17.1, RT + .058)
        flat("RubberN", x0 - .61, x0 + .61, CY - 16.9, CY + 14, RT + .0065)
        for q in (-.61, .61):
            flat("LineWorn", x0 + q - .025, x0 + q + .025, CY - 16.9, CY + 14, RT + .0235)
        flat("LineWhite", x0 - .61, x0 + .61, CY - 15.0, CY - 14.8, RT + .0235)
        m.cyl("Mortar", x0 + s * 4, CY + 22, 1.07, 0, RT + .012, n=40, cap=True)


GRASS = "FieldGrass"                 # 北操场换成枯草


def field():
    X, Y = np.linspace(CX - HX, CX + HX, 121), np.linspace(CY - HY, CY + HY, 82)
    gx, gy = np.meshgrid(X, Y)
    ed = np.minimum(np.minimum(gx - X[0], X[-1] - gx), np.minimum(gy - Y[0], Y[-1] - gy))
    f = lambda x, y: (.045 * nt.noise(x, y, 6.5, 81) + .03 * nt.noise(x, y, 17, 82) + .012 * nt.noise(x, y, 1.9, 83))  # noqa: E731
    k = nt.fade(ed, 0, 2.5)
    z = FT + k * np.maximum(.045 + f(gx, gy), .004)
    e = .3
    n = np.dstack([-(f(gx + e, gy) - f(gx - e, gy)) / (2 * e), -(f(gx, gy + e) - f(gx, gy - e)) / (2 * e), np.ones_like(gx)])
    n /= np.linalg.norm(n, axis=2)[..., None]
    m.grid(GRASS, np.dstack([gx, gy, z]), n, np.dstack([gy, -gx]))
    h = lambda x, y: FT + float(nt.fade(min(x - X[0], X[-1] - x, y - Y[0], Y[-1] - y), 0, 2.5)) * max(.045 + float(f(x, y)), .004)  # noqa: E731
    # 草：两个球门前、中圈、场边跑步抄近路的地方踩秃了
    for _ in range(5200):
        x, y = rng.uniform(X[0] + .1, X[-1] - .1), rng.uniform(Y[0] + .1, Y[-1] - .1)
        u, v = x - CX, y - CY
        bare = max(math.exp(-((abs(u) - 48) / 7) ** 2 - (v / 9) ** 2), .8 * math.exp(-(u / 9) ** 2 - (v / 9) ** 2), .75 * math.exp(-((v + .55 * u) / 2.2) ** 2))
        lush = float(.5 + .5 * nt.noise(x, y, 7.5, 84) + .25 * nt.noise(x, y, 2.1, 85)) - bare
        if rng.random() > lush + (.22 if GRASS == "FieldGrass" else -.12):
            continue
        g = np.clip(.40 + .55 * lush + rng.normal(0, .12), .28, 1.1)
        put("GrassC" if lush < .35 else "GrassA" if rng.random() < .5 else "GrassB", x, y, h(x, y) - .01, None, [rng.uniform(.85, 1.3), rng.uniform(.85, 1.3), g])
        if rng.random() < .10:
            put("WeedA" if rng.random() < .6 else "WeedB", x, y, h(x, y), None, rng.uniform(.4, .9))
    for s in (-1, 1):   # 足球门：白漆管，网破了几处
        x = CX + s * 50.5
        R = lambda *p: [(x + s * a, CY + b, z_ + .1) for a, b, z_ in p]  # noqa: E731
        m.tube("SteelWhite", R((0, -3.66, 0), (0, -3.66, 2.44)), .055, 10), m.tube("SteelWhite", R((0, 3.66, 0), (0, 3.66, 2.44)), .055, 10), m.tube("SteelWhite", R((0, -3.71, 2.44), (0, 3.71, 2.44)), .055, 10)
        for q in (-3.66, 3.66):
            m.tube("Rust", R((0, q, 2.44), (.8, q, 2.4), (1.9, q, .02)), .024, 8), m.tube("Rust", R((0, q, .03), (1.9, q, .03)), .024, 8)
        m.tube("Rust", R((1.9, -3.66, .03), (1.9, 3.66, .03)), .024, 8)
    for a, b, p, q in ((-52, 52, -34.6, -34.52), (-52, 52, 34.52, 34.6)):   # 边线：石灰画的，快看不见了
        for x in np.arange(a, b, 1.3):
            if rng.random() < .55:
                y0 = CY + p
                m.quad("LimeLine", (CX + x, y0, h(CX + x, y0) + .012), (CX + x + 1.3, y0, h(CX + x + 1.3, y0) + .012), (CX + x + 1.3, y0 + .1, h(CX + x + 1.3, y0) + .012), (CX + x, y0 + .1, h(CX + x, y0) + .012), (0, 0, 1))


# ---------------------------------------------------------------- 看台
SX0, SX1, SY0, SY1 = -69.0, 80.0, -178.3, -169.6       # 看台范围
B0, B1 = -3.5, 10.5                                    # 中间主席台
NR, RISE, TREAD, H0 = 8, .36, .86, 1.45


def stand(x0, x1):
    """一侧看台：八级红台阶，前墙刷白，每隔十几米一道水泥楼梯，两边三角侧墙；后面女儿墙加栏杆。"""
    yf = SY1 - .2
    top = H0 + NR * RISE
    cell = [x for x in np.arange(x0 + .5, x1 - 2.6, 2.75)]
    H = [(q, q + 2.35, .22, 1.12) for q in cell]
    W = Frame(m, (0, yf), (1, 0), (0, 1))
    W.wall("BrickPink", x0, x1, 0, H0 + .02, H, .20)
    for q in H:   # 龛里是发灰的水泥，积着落叶和土
        W.face("OldConcreteD", q[0], q[1], q[2], q[3], -.20)
        if rng.random() < .5:
            put("LitterA" if rng.random() < .5 else "LitterB", rng.uniform(q[0] + .3, q[1] - .3), yf - .1, .24, None, .5)
    W.box("StandWhite", x0, x1, -.22, .03, H0 + .02, H0 + .32, "", .015)
    ag.weather(W, rng, x0, x1, .02, H0, H, 0, "BrickPinkD", None, "OldConcrete", 1.6)
    near = abs(x1 - B0) < 1
    mid = (x1 - 2.2 - np.arange(0, x1 - x0 - 6, 15.4)) if near else (x0 + 2.2 + np.arange(0, x1 - x0 - 6, 15.4))
    for r in range(NR):
        y1, z = yf - .22 - r * TREAD, H0 + r * RISE
        n = max(2, int((x1 - x0) / 7.3))
        for i in range(n):  # 分缝，一格一格沉降不一样
            a, b = x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + 1) / n
            d = rng.normal(0, .006)
            F.box("StandRed", a + .008, b - .008, y1 - TREAD - .02, y1, z - .5, z + d, "u", .014)
        for _ in range(int((x1 - x0) / 3.2)):   # 红漆掉了，露出水泥
            s, w = rng.uniform(x0 + .6, x1 - .6), rng.uniform(.12, .62)
            if rng.random() < .55:
                ag.stain(m, rng, "OldConcrete" if rng.random() < .7 else "StandRedD", s, y1 - rng.uniform(.18, .5), min(w, .34), z + .0085, .45, 0, 26, False)
            ag.damp(Frame(m, (0, y1), (1, 0), (0, 1)), rng, "StandRedD" if rng.random() < .6 else "OldConcrete", s, z - rng.uniform(.08, .2), w * .25, .004, .5)
        for _ in range(int((x1 - x0) / 9)):
            put("WeedA" if rng.random() < .7 else "GrassC", rng.uniform(x0, x1), y1 - TREAD + .04, z - .01, None, rng.uniform(.25, .6))
        for _ in range(int((x1 - x0) / 7)):
            put("LitterA" if rng.random() < .5 else "LitterB", rng.uniform(x0 + .5, x1 - .5), y1 - rng.uniform(.3, .7), z + .01, None, rng.uniform(.5, .9))
    yb = yf - .22 - NR * TREAD
    F.box("StandWhite", x0, x1, yb - .24, yb, 0, top + .55, "u", .015)
    F.box("OldConcrete", x0 - .04, x1 + .04, yb - .30, yb + .05, top + .55, top + .63, "", .012)
    B = Frame(m, (0, yb - .24), (1, 0), (0, -1))
    ag.weather(B, rng, x0, x1, .05, top + .5, (), 0, "DormGableD", "DormCreamN", "OldConcrete", 1.4)
    for s in np.arange(x0 + .1, x1 + .05, 1.85):
        m.cyl("Rust" if rng.random() < .3 else "SteelWhite", s, yb - .12, .024, top + .6, top + 1.55, n=8)
    for z in (top + 1.05, top + 1.55):
        m.tube("SteelWhite", [(x0 + .1, yb - .12, z), (x1 - .1, yb - .12, z)], .026, 8)
    for x in (x0, x1):   # 端墙
        P = [(x, yf, 0), (x, yf, H0 + .3), (x, yb, top + .55), (x, yb, 0)]
        for sg in (1, -1):
            m.quad("StandWhite", *[(p[0] + .11 * sg, p[1], p[2]) for p in P], (sg, 0, 0))
        m.quad("OldConcrete", (x - .13, yf, H0 + .31), (x + .13, yf, H0 + .31), (x + .13, yb, top + .56), (x - .13, yb, top + .56), (0, .4, 1))
    for j, q in enumerate(mid):   # 楼梯贴着前墙横着上（V0001:220），到顶拐进看台，再顺着台阶往上走
        d = -1 if near else 1
        n = 9
        for i in range(n):
            u = q + d * (.85 + (n - 1 - i) * .29)
            F.box("StepOld", min(u, u + d * .30), max(u, u + d * .30), yf, yf + 1.30, 0, H0 * (i + 1) / n, "b", .010)
        F.box("StepOld", q - .85, q + .85, yf - .3, yf + 1.30, 0, H0 + .012, "b", .012)
        e = q + d * (.85 + n * .29)
        P = [(q - d * .85, 0), (q - d * .85, H0 + .18), (q + d * .85, H0 + .18), (e, .20), (e, 0)]
        for t in (yf + 1.30, yf + 1.44):
            sg = 1 if t > yf + 1.35 else -1
            for k in range(1, len(P) - 1):
                m.tris("StandWhite", np.array([[(*(P[z][0], t), P[z][1]) for z in (0, k, k + 1)]]), np.full((1, 3, 3), [0, sg, 0.]), np.array([[P[z] for z in (0, k, k + 1)]], float))
        for (a, za), (b, zb) in zip(P[1:], P[2:]):
            m.quad("OldConcrete", (a, yf + 1.28, za), (b, yf + 1.28, zb), (b, yf + 1.46, zb), (a, yf + 1.46, za), (-d * .3 if za != zb else 0, 0, 1))
        G2 = Frame(m, (0, yf + 1.44), (1, 0), (0, 1))
        for _ in range(3):
            ag.run(G2, rng, "DormGableD", q + rng.uniform(-.7, .7), H0 + .15, rng.uniform(.05, .2), rng.uniform(.4, 1.1), .004)
        ag.damp(G2, rng, "DormGableD", q, .25, .24, .005, 1.8)
        for z in (.55, 1.0):
            m.tube("SteelWhite", [(e, yf + 1.37, .2 + z), (q + d * .85, yf + 1.37, H0 + .18 + z), (q - d * .85, yf + 1.37, H0 + .18 + z), (q - d * .85, yf, H0 + .18 + z)], .024, 8)
        for a, z in ((e, .2), ((e + q + d * .85) / 2, .2 + (H0 - .02) / 2), (q + d * .85, H0 + .18), (q - d * .85, H0 + .18)):
            m.cyl("SteelWhite", a, yf + 1.37, .024, z, z + 1.0, n=8)
        for r in range(1, NR):   # 过道：每级看台中间加半级
            y1 = yf - .22 - r * TREAD
            F.box("StepOld", q - .6, q + .6, y1, y1 + .34, H0 + (r - 1) * RISE, H0 + r * RISE - .18, "ub", .010)
            F.box("StepOld", q - .6, q + .6, y1 - TREAD + .34, y1 + .012, H0 + r * RISE - .02, H0 + r * RISE + .018, "ub", 0)


def podium():
    """中间主席台：米黄色小楼，两头红门、中间一扇大窗、砖红柱子，檐口刷红，屋顶立着大牌子（V0001:220）。"""
    import dorm
    dorm.m, dorm.rng = m, rng
    y1, zt, c_ = SY1 + 1.6, 4.55, (B0 + B1) / 2
    H = [(B0 + 1.0, B0 + 2.5, .10, 2.65), (c_ - 1.6, c_ + 1.6, 1.15, 3.0), (B1 - 2.5, B1 - 1.0, .10, 2.65)]
    G = Frame(m, (0, y1), (1, 0), (0, 1))
    G.wall("StandYellow", B0, B1, 0, zt, H, .16), ag.weather(G, rng, B0, B1, .35, 3.55, H, 0, "StandYellowD", None, "Mortar", 1.5)
    dorm.win(G, *H[1], -.09, True, 4, .68), dorm.casing(G, H[1])
    dorm.ac(G, c_ + 2.2, .75, True)
    for i, h in enumerate((H[0], H[2])):   # 双开红铁门，右边那副敞着一扇
        md = (h[0] + h[1]) / 2
        G.box("DoorIron", h[0], md, -.11, -.05, h[2], h[3], "b"), G.face("Dark", md, h[1], h[2], h[3], -.12)
        if i:
            G.box("DoorIron", h[1] - .06, h[1], -.05, .70, h[2], h[3], "", .006)
        else:
            G.box("DoorIron", md, h[1], -.11, -.05, h[2], h[3], "b")
        for a in (h[0], md)[:2 - i]:
            for z in (.5, 1.5):
                G.box("DoorIron", a + .10, a + .65, -.05, -.038, z, z + .8, "b", .004)
        G.box("Steel", md - .10, md - .07, -.05, -.01, 1.1, 1.3, "b")
        G.box("OldConcrete", h[0] - .3, h[1] + .3, 0, .7, 0, .10, "b", .01)
    for x in (B0 + .3, c_ - 2.6, c_ + 2.9, B1 - .3):   # 砖红的壁柱
        G.box("BrickPink", x - .28, x + .28, 0, .10, 0, 3.6, "b", .012), ag.weather(Frame(m, (0, y1 + .10), (1, 0), (0, 1)), rng, x - .27, x + .27, .05, 3.5, (), 0, "BrickPinkD", None, "OldConcrete", 1.4, cracks=False)
    G.box("BrickPink", B0, B1, 0, .05, 0, .32, "b", .01)
    for x0, x1 in ((c_ - 4.4, c_ - 1.2), (c_ - .8, c_ + 1.0), (c_ + 1.4, c_ + 3.4)):   # 门前三个水泥花槽，种着矮绿篱
        F.box("OldConcrete", x0, x1, y1 + 1.0, y1 + 1.55, 0, .38, "", .015), flat("Soil", x0 + .07, x1 - .07, y1 + 1.07, y1 + 1.48, .388)
        for x in np.arange(x0 + .25, x1 - .1, .36):
            put("Hedge" + "CDEF"[int(rng.integers(4))], x, y1 + 1.28, .30, None, [rng.uniform(.38, .5)] * 2 + [rng.uniform(.30, .42)])
    for x, sg in ((B0, -1), (B1, 1)):   # 侧墙：斜着的灰砖墙，挡住看台的台阶
        E = Frame(m, (x, y1) if sg > 0 else (x, SY0), (0, -sg), (sg, 0))
        L = y1 - SY0
        E.face("StandYellow", 0, L, 0, zt), ag.weather(E, rng, 0, L, .03, zt - .05, (), 0, "StandYellowD", None, "Mortar", 1.3)
    F.box("StandYellow", B0, B1, SY0 - .2, SY0, 0, zt, "u")
    B = Frame(m, (0, SY0 - .2), (1, 0), (0, -1))
    ag.weather(B, rng, B0, B1, .03, zt - .05, (), 0, "StandYellowD", None, "Mortar", 1.6)
    # 雨篷和檐口
    F.box("OldConcrete", B0 - .5, B1 + .5, SY0, y1 + 1.1, 3.72, 3.95, "", .015), F.box("BrickPink", B0 - .52, B1 + .52, SY0, y1 + 1.13, 3.95, zt + .02, "", .015)
    ag.weather(Frame(m, (0, y1 + 1.13), (1, 0), (0, 1)), rng, B0 - .5, B1 + .5, 3.97, zt, (), 0, "BrickPinkD", None, "OldConcrete", 2.2, foot=False, cracks=False)
    flat("Roof", B0 - .4, B1 + .4, SY0, y1 + 1.0, zt + .024)
    p = (c_ + .2, y1 + .55)
    m.cyl("SteelWhite", *p, .02, 3.3, 3.72, n=8), m.cyl("Lamp", *p, .10, 3.12, 3.30, n=14, cap=True)
    LAMPS.append((*p, 3.2, 8, .4))
    # 大牌子：角铁架子、喷绘布，布面有绷紧的皱，边上卷起一点
    z0, z1, y, w0, w1 = zt + .35, zt + 6.55, y1 - .2, B0 + .3, B1 - .3
    for x in np.linspace(w0 + .4, w1 - .4, 7):
        m.tube("Rust", [(x, y - .22, zt), (x, y - .22, z1)], .035, 8), m.tube("Rust", [(x, y - .22, z1 - .6), (x, y - 3.0, zt)], .03, 6), m.tube("Rust", [(x, y - .22, z0 + 2.2), (x, y - 1.7, zt)], .022, 6)
    for z in np.linspace(z0 + .1, z1 - .1, 6):
        m.tube("Rust", [(w0, y - .18, z), (w1, y - .18, z)], .024, 6)
    U, V = np.meshgrid(np.linspace(0, 1, 90), np.linspace(0, 1, 30))
    ed = np.exp(-np.minimum(U, 1 - U) * 26) + np.exp(-np.minimum(V, 1 - V) * 16)
    w = .010 * np.sin(U * 90 + 3 * V) * ed + .018 * np.sin(U * 9 + V * 5) + .012 * np.sin(V * 15.7 + U * 2)
    P = np.dstack([w0 + (w1 - w0) * U, y + w, z1 - (z1 - z0) * V])
    n = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    n *= np.sign(n[..., 1:2]) / (np.linalg.norm(n, axis=2)[..., None] + 1e-9)
    m.grid("StandBoard", P, n, np.dstack([U, V]))
    for a, b, p, q in ((w0 - .05, w1 + .05, z1, z1 + .07), (w0 - .05, w1 + .05, z0 - .07, z0), (w0 - .07, w0, z0, z1), (w1, w1 + .07, z0, z1)):
        F.box("SteelGrey", a, b, y - .26, y + .03, p, q, "", 0)


def globes(x, y):
    """看台前的球灯：四个球围一圈，中间高一个（V0001:283）。"""
    LAMPS.append((x, y, 4.6, 12, .4))
    F.box("Mortar", x - .3, x + .3, y - .3, y + .3, -.05, .2, "u", .02)
    m.cyl("SteelWhite", x, y, .085, .2, .9, n=14, cap=True), m.cyl("SteelWhite", x, y, .05, .9, 4.6, n=12)
    m.cyl("Rust", x, y, .087, .2, .32, n=14)
    t = np.linspace(0, math.pi, 9)
    for i in range(5):
        a = i * math.pi / 2 + .4
        q = (x, y, 4.85) if i == 4 else (x + .6 * math.cos(a), y + .6 * math.sin(a), 4.35)
        if i < 4:
            m.tube("SteelWhite", [(x, y, 3.9), (x + .35 * math.cos(a), y + .35 * math.sin(a), 3.95), (q[0], q[1], 4.18)], .022, 6)
        for u, v in zip(t, t[1:]):
            m.cyl("Lamp", q[0], q[1], .19 * math.sin(u) + 1e-4, q[2] - .19 * math.cos(u), q[2] - .19 * math.cos(v), r1=.19 * math.sin(v) + 1e-4, n=18)


def mast(x, y, h=15.0):
    """场边的高杆灯。"""
    LAMPS.append((x, y + 1.0, h - .5, 40, 1.2))
    F.box("OldConcrete", x - .5, x + .5, y - .5, y + .5, -.05, .35, "u", .02)
    for i in range(4):
        m.cyl("Rust", x + .22 * (-1) ** (i // 2), y + .22 * (-1) ** i, .02, .35, .43, n=8, cap=True)
    m.cyl("SteelGrey", x, y, .15, .35, h, r1=.08, n=16)
    F.box("SteelGrey", x - 1.1, x + 1.1, y - .04, y + .04, h - .1, h, "", 0)
    for s in (-.95, -.35, .35, .95):
        F.box("SteelWhite", x + s - .22, x + s + .22, y - .05, y + .22, h - .02, h + .30, "", .01), F.face("Lamp", x + s - .19, x + s + .19, h + .02, h + .27, y + .225)
    for z in np.arange(1.2, h - 1, .4):
        m.tube("SteelGrey", [(x - .12, y - .14, z), (x + .12, y - .14, z)], .008, 4)


def fence(pts, h=4.0, gate=()):
    """围网：立柱、上中下三道横杆、铁丝网；网子有几处鼓包、卷边，根上长草。"""
    for a, b in zip(pts, pts[1:]):
        L = math.dist(a, b)
        G = Frame(m, a, (b[0] - a[0], b[1] - a[1]), (a[1] - b[1], b[0] - a[0]))
        n = max(1, round(L / 3.0))
        for i in range(n):
            s0, s1 = L * i / n, L * (i + 1) / n
            p = G.pt(s0, 0, 0)
            m.cyl("FenceGreen", p[0], p[1], .038, 0, h, n=10, cap=True), nt.blob(m, rng, "Mortar", p[0], p[1], .16, .07, 12)
            if any(math.dist(G.pt((s0 + s1) / 2, 0, 0)[:2], g) < 1.6 for g in gate):
                m.tube("FenceGreen", [G.pt(s0, 0, 2.2), G.pt(s1, 0, 2.2)], .024, 8)
                G.face("ChainLink", s0, s1, 2.2, h)
                continue
            for z in (.12, h / 2, h):
                m.tube("FenceGreen", [G.pt(s0, 0, z), G.pt(s1, 0, z)], .024, 8)
            U, V = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 7))
            bulge = .10 * rng.uniform(-1, 1) * np.sin(math.pi * U) * np.sin(math.pi * V) ** .7
            lift = rng.uniform(0, .22) * (rng.random() < .3) * np.sin(math.pi * U) * (V < .01)
            P = np.array([[G.pt(s0 + (s1 - s0) * u, o, .10 + (h - .1) * v + k) for u, o, k, v in zip(*r)] for r in zip(U, bulge, lift, V)], float)
            m.grid("ChainLink", P, np.broadcast_to(G.vec(0, 1, 0), P.shape).copy(), np.dstack([s0 + (s1 - s0) * U, .1 + (h - .1) * V]))
            for _ in range(2):
                q = G.pt(rng.uniform(s0, s1), rng.uniform(-.12, .12), 0)
                put("WeedB" if rng.random() < .3 else "GrassC", q[0], q[1], .03, None, rng.uniform(.5, 1.1))
        p = G.pt(L, 0, 0)
        m.cyl("FenceGreen", p[0], p[1], .038, 0, h, n=10, cap=True)


def arc(cx, cy, r, a0, a1, z, w=.05, mat="LineWorn"):
    t = np.radians(np.linspace(a0, a1, 25))
    ag._ribbon(m, mat, np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1), np.full(25, w / 2), z)


def hoop(x, y, d, z):
    """篮球架：底座、弯臂、白板、红框，篮网剩半截。d 是朝场内的方向（y 方向 ±1）。"""
    b = y - d * 2.3
    F.box("PoleBlue", x - .5, x + .5, b - d * 1.0, b + d * .7, z, z + .42, "u", .02)
    m.tube("PoleBlue", [(x, b, z + .4), (x, b, z + 2.4), (x, b + d * .5, z + 3.1), (x, y + d * .95, z + 3.35)], .085, 12), m.tube("PoleBlue", [(x, b - d * .7, z + .4), (x, b, z + 2.2)], .045, 8)
    q = y + d * 1.0
    F.box("SteelWhite", x - .9, x + .9, min(q, q + d * .045), max(q, q + d * .045), z + 2.9, z + 3.95, "", .008)
    G = Frame(m, (0, q + d * .047), (1, 0), (0, d))
    for a, c_, e, f in ((-.9, .9, 2.9, 2.95), (-.9, .9, 3.90, 3.95), (-.9, -.85, 2.9, 3.95), (.85, .9, 2.9, 3.95), (-.295, .295, 3.05, 3.10), (-.295, .295, 3.45, 3.50), (-.295, -.245, 3.05, 3.5), (.245, .295, 3.05, 3.5)):
        G.face("StandRed", x + a, x + c_, z + e, z + f)
    t = np.linspace(0, 2 * math.pi, 25)
    m.tube("Orange", np.stack([x + .225 * np.cos(t), q + d * .38 + .225 * np.sin(t), np.full(25, z + 3.05)], 1), .010, 6)
    F.box("Orange", x - .06, x + .06, min(q, q + d * .16), max(q, q + d * .16), z + 3.0, z + 3.06, "", 0)
    n = 12 if rng.random() < .6 else 0
    for i in range(n):
        a, e = 2 * math.pi * i / n, rng.uniform(.16, .42)
        for k in (1, -1):
            m.tube("StandWhite", [(x + .225 * math.cos(a), q + d * .38 + .225 * math.sin(a), z + 3.04), (x + .15 * math.cos(a + k * .5), q + d * .38 + .15 * math.sin(a + k * .5), z + 3.04 - e)], .004, 3)


def court(x0, x1, y0, y1, z=.075):
    """一片篮球场（长边东西向）：蓝绿底、砖红罚球区（V0001:208）。"""
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, L, zl = min(15, x1 - x0 - 1.6) / 2, min(28, y1 - y0 - 3.2) / 2, z + .0145
    for a, b, p, q in ((cx - w, cx + w, cy - L, cy - L + .05), (cx - w, cx + w, cy + L - .05, cy + L), (cx - w, cx - w + .05, cy - L, cy + L), (cx + w - .05, cx + w, cy - L, cy + L), (cx - w, cx + w, cy - .025, cy + .025)):
        flat("LineWorn", a, b, p, q, zl)
    arc(cx, cy, 1.8, 0, 360, zl + .0035)
    for d in (-1, 1):
        e = cy + d * L
        flat("CourtRed", cx - 2.45, cx + 2.45, min(e, e - d * 5.8), max(e, e - d * 5.8), z + .0075)
        for a, b, p, q in ((cx - 2.45, cx - 2.40, 0, 5.8), (cx + 2.40, cx + 2.45, 0, 5.8), (cx - 2.45, cx + 2.45, 5.75, 5.8)):
            flat("LineWorn", a, b, min(e - d * p, e - d * q), max(e - d * p, e - d * q), zl)
        arc(cx, e - d * 5.8, 1.8, 180 if d > 0 else 0, 360 if d > 0 else 180, zl + .0035), arc(cx, e - d * 1.575, 6.7, 192 if d > 0 else 12, 348 if d > 0 else 168, zl + .0035)
        hoop(cx, e + d * .2, -d, z)
    for _ in range(7):
        ag.stain(m, rng, "AcrylicD", rng.uniform(x0 + 1.4, x1 - 1.4), rng.uniform(y0 + 1.4, y1 - 1.4), rng.uniform(.4, 1.2), z + .0110, rng.uniform(.4, .9), rng.uniform(0, 3))
    for _ in range(5):
        ag.crack(m, rng, rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(0, 6.3), rng.uniform(1.5, 6), z + .0215, lambda x, y: x0 < x < x1 and y0 < y < y1, .6, .006)
    for _ in range(3):
        ag.stain(m, rng, "Mortar", rng.uniform(x0 + 1, x1 - 1), rng.uniform(y0 + 1, y1 - 1), rng.uniform(.12, .4), z + .0245, .7, 0, 30, False)


def courts():
    # 西边：两片篮球场并排，外圈砖红色缓冲
    x0, x1, y0, y1 = 88.5, 128.5, -168.4, -139.5
    F.box("Acrylic", x0, x1, y0, y1, -.1, .075, "u", .01)
    k = (x1 - x0) / 2
    for i in range(2):
        court(x0 + i * k, x0 + (i + 1) * k, y0, y1)
    # 东边：两片小的羽毛球/排球场，绿心红边
    a0, a1, b0, b1 = 98.0, 128.5, -137.4, -115.2
    F.box("CourtRed", a0, a1, b0, b1, -.1, .075, "u", .01)
    for i in range(2):
        cx, cy = a0 + (a1 - a0) * (i + .5) / 2, (b0 + b1) / 2
        flat("Acrylic", cx - 5.6, cx + 5.6, cy - 9.2, cy + 9.2, .082)
        for p, q, r, s in ((-4.5, 4.5, -9, -8.95), (-4.5, 4.5, 8.95, 9), (-4.5, -4.45, -9, 9), (4.45, 4.5, -9, 9), (-4.5, 4.5, -3, -2.95), (-4.5, 4.5, 2.95, 3)):
            flat("LineWorn", cx + p, cx + q, cy + r, cy + s, .0905)
        for sg in (-1, 1):
            m.cyl("PoleBlue", cx + sg * 5.0, cy, .05, .07, 2.5, n=12, cap=True), F.box("Mortar", cx + sg * 5.0 - .25, cx + sg * 5.0 + .25, cy - .25, cy + .25, 0, .16, "u", .02)
        U, V = np.meshgrid(np.linspace(0, 1, 21), np.linspace(0, 1, 2))
        sag = .10 * np.sin(math.pi * U)
        P = np.dstack([cx - 5 + 10 * U, np.full(U.shape, cy), 1.45 + .95 * V - sag])
        m.grid("NetDark", P, np.full(P.shape, [0, 1., 0]), np.dstack([U * 10, V]))
        m.tube("StandWhite", np.stack([cx - 5 + 10 * U[0], np.full(21, cy), 2.40 - sag[0]], 1), .022, 6)
        for _ in range(5):
            ag.stain(m, rng, "AcrylicD", cx + rng.uniform(-4.5, 4.5), cy + rng.uniform(-8, 8), rng.uniform(.3, .9), .0865, .7, 1)
            ag.crack(m, rng, cx + rng.uniform(-5, 5), cy + rng.uniform(-9, 9), rng.uniform(0, 6), rng.uniform(1, 4), .0940, lambda x, y: a0 < x < a1 and b0 < y < b1, .5, .005)
    fence([(x0 - .8, y0 - .8), (x0 - .8, y1 + .9), (a0 - .8, y1 + .9), (a0 - .8, b1 + .8), (x1 + .8, b1 + .8), (x1 + .8, y0 - .8), (x0 - .8, y0 - .8)], gate=((x0 - .8, -152), (a0 - .8, -126)))
    for p in ((x0 - .3, y0 - .3), (x1 + .3, y0 - .3), (x1 + .3, b1 + .3), (x0 - .3, y1 + .4)):
        mast(*p, 9.0)


def fitness():
    """跑道东北角的健身场地：绿色塑胶上一片健身器材（V0001:301）。"""
    x0, x1, y0, y1 = 60.5, 84.5, -74.5, -61.5
    F.box("Curb", x0 - .12, x1 + .12, y0 - .12, y1 + .12, -.1, .080, "u", .01), flat("Acrylic", x0, x1, y0, y1, .088)
    for _ in range(12):
        ag.stain(m, rng, "AcrylicD", rng.uniform(x0 + 1, x1 - 1), rng.uniform(y0 + 1, y1 - 1), rng.uniform(.3, 1), .0945, .7, rng.uniform(0, 3))
    z, Y, B = .088, "PaintYellow", "PoleBlue"

    def post(x, y, h, mat=B, r=.057):
        m.cyl(mat, x, y, r, z, z + h, n=14, cap=True), m.cyl("Rust", x, y, .11, z, z + .015, n=14, cap=True)
    for k in range(2):   # 双杠
        a, b = 63 + k * 3.4, -72.5
        for dx in (0, .55):
            for dy in (0, 1.7):
                post(a + dx, b + dy, 1.45)
            m.tube(Y, [(a + dx, b - .35, z + 1.45), (a + dx, b + 2.05, z + 1.45)], .03, 10)
    for k in range(3):   # 单杠，高低三副
        a, h = 71 + k * 1.6, 1.7 + .28 * k
        post(a, -72.6, h), post(a + 1.6, -72.6, h) if k == 2 else post(a + 1.6, -72.6, h + .28)
        m.tube(Y, [(a, -72.6, z + h - .05), (a + 1.6, -72.6, z + h - .05)], .017, 10)
    for k in range(3):   # 太空漫步机
        a, b = 64 + k * 3.1, -67.2
        for dy in (0, 1.0):
            post(a, b + dy, 1.35)
        m.tube(Y, [(a, b, z + 1.3), (a, b + 1.0, z + 1.3)], .034, 10), m.tube(Y, [(a, b, z + .98), (a - .25, b, z + 1.12), (a - .25, b + 1.0, z + 1.12), (a, b + 1.0, z + .98)], .018, 8)
        for i, t in ((.32, rng.uniform(-.25, .25)), (.68, rng.uniform(-.25, .25))):
            m.tube(Y, [(a, b + i, z + 1.27), (a + 1.02 * math.sin(t), b + i, z + 1.27 - 1.02 * math.cos(t))], .024, 8), F.box("Dark", a + 1.02 * math.sin(t) - .19, a + 1.02 * math.sin(t) + .19, b + i - .07, b + i + .07, z + 1.23 - 1.02 * math.cos(t), z + 1.27 - 1.02 * math.cos(t), "", .008)
    for k in range(3):   # 扭腰盘
        a, b = 76 + k * 2.6, -67
        post(a, b, 1.25)
        for i in range(3):
            t = i * 2.094 + k
            m.tube(Y, [(a, b, z + .12), (a + .62 * math.cos(t), b + .62 * math.sin(t), z + .12)], .025, 6), m.cyl("Dark", a + .62 * math.cos(t), b + .62 * math.sin(t), .17, z + .12, z + .16, n=20, cap=True)
            m.tube(Y, [(a, b, z + 1.2), (a + .26 * math.cos(t), b + .26 * math.sin(t), z + 1.2)], .016, 6)
    for k in range(2):   # 肋木架
        a = 80.0 + k * 1.5
        post(a, -72.6, 2.4), post(a + 1.0, -72.6, 2.4)
        for h in np.arange(.4, 2.35, .3):
            m.tube(Y, [(a, -72.6, z + h), (a + 1.0, -72.6, z + h)], .016, 8)
    F.box("SteelWhite", 61.2, 62.6, -62.35, -62.3, z + 1.0, z + 1.9, "", .008), F.face("Notice", 61.25, 62.55, z + 1.05, z + 1.85, -62.29, [(1, 1), (0, 1), (0, 0), (1, 0)])
    for x in (61.3, 62.5):
        m.cyl("SteelWhite", x, -62.36, .03, 0, z + 1.9, n=8, cap=True)
    for x in (67.5, 73.5, 79.5):   # 树荫下的条凳
        F.box("OldConcrete", x - .55, x - .45, -62.8, -62.4, z, z + .40, "u"), F.box("OldConcrete", x + .45, x + .55, -62.8, -62.4, z, z + .40, "u")
        for j in range(4):
            F.box("BoardWood", x - .8, x + .8, -62.84 + j * .115, -62.74 + j * .115, z + .40, z + .435, "", .006)


def apron():
    """看台和跑道之间的水泥地，裂了、补过、缝里长草。"""
    y0, y1 = SY1 - .2, CY - 47.4
    F.box("ApronPink", SX0 - 4, SX1 + 4, y0, y1, -.1, .055, "ub", 0)
    for x in np.arange(SX0 - 4, SX1 + 4, 4.0):
        flat("Tar", x, x + .014, y0, y1, .0615)
        for _ in range(3):
            if rng.random() < .6:
                put("GrassC" if rng.random() < .6 else "WeedA", x, rng.uniform(y0 + .1, y1 - .1), .04, None, rng.uniform(.25, .6))
    for _ in range(36):
        x, y = rng.uniform(SX0, SX1), rng.uniform(y0 + .4, y1 - .4)
        ag.crack(m, rng, x, y, rng.uniform(0, 6.3), rng.uniform(1, 4), .0680, lambda a, b: y0 < b < y1, .5, .005)
        if rng.random() < .6:
            ag.stain(m, rng, "Silt" if rng.random() < .5 else "DormGableD", x, y, rng.uniform(.3, 1.0), .0645, .5, rng.uniform(0, 3))
    for _ in range(80):
        put("LitterA" if rng.random() < .5 else "LitterB", rng.uniform(SX0, SX1), y0 + rng.exponential(.5) + .1, .06, None, rng.uniform(.5, 1.1))


def around():
    """跑道外面到围墙、球场四周的草地和树。"""
    for x in np.arange(-86, 98, 7.5):   # 看台后面一排高树挡住外面（V0001:283、289）
        put(("TreeA", "TreeC", "TreeD", "TreeB")[int(rng.integers(4))], x + rng.uniform(-1.4, 1.4), -184.0 + rng.uniform(-1.2, 1.2), 0, None, rng.uniform(1.15, 1.6))
        if rng.random() < .6:
            put(("TreeB", "TreeD")[int(rng.integers(2))], x + 3.6, -189 + rng.uniform(-1, 1), 0, None, rng.uniform(1.0, 1.4))
    for x in np.arange(-88, -76, 4.6):
        for y in np.arange(-164, -72, 9):
            if rng.random() < .5:
                put(("TreeA", "TreeD")[int(rng.integers(2))], x + rng.uniform(-1, 1), y + rng.uniform(-2, 2), 0, None, rng.uniform(.8, 1.15))
    for x, y in ((94, -108), (99, -104), (106, -109), (113, -103), (120, -108), (127, -101), (97, -92), (108, -94), (118, -90)):
        put(("TreeG", "TreeH", "TreeA", "TreeC")[int(rng.integers(4))], x + rng.uniform(-1, 1), y + rng.uniform(-1, 1), 0, None, rng.uniform(.95, 1.3))
    for _ in range(1500):
        x, y = rng.uniform(-92, 131), rng.uniform(-181, -64)
        u, v = abs(x - CX), abs(y - CY)
        if math.hypot(max(u - 42.2, 0), v) < 47.9 or (SX0 - 5 < x < SX1 + 5 and y < CY - 46) or (87 < x < 130 and y < -113.8) or (59.8 < x < 85.2 and y > -75.2) or (x > 88 and y > -100 and x > 104 - .2 * (y + 100)):
            continue
        put("GrassA" if rng.random() < .5 else "GrassB", x, y, .0, None, [rng.uniform(.9, 1.4), rng.uniform(.9, 1.4), rng.uniform(.6, 1.3)])
        if rng.random() < .25:
            put("WeedA" if rng.random() < .6 else "WeedB", x + .4, y, 0, None, rng.uniform(.6, 1.4))


if __name__ == "__main__":
    track(), field(), stand(SX0, B0), stand(B1, SX1), podium(), apron(), courts(), fitness(), around()
    for x in (-60, -44, -28, -12, 19, 35, 51, 67):
        globes(x, SY1 + 2.6)
    for x, y in ((CX + 49, CY - 48.4), (CX - 49, CY - 48.4), (CX + 49, CY + 49.2), (CX - 49, CY + 49.2)):
        mast(x, y)
    out = nt.dump(ROOT / "generated" / "instances_Sports.json", INST, 811, None)
    ox, oy = c.to_world([(500, 1524)])[0]
    (ROOT / "generated" / "lamps_Sports.json").write_text(json.dumps([[float(ox + (x * math.cos(A0) - y * math.sin(A0)) * 100), float(oy + (x * math.sin(A0) + y * math.cos(A0)) * 100), z * 100, r * 100, k] for x, y, z, r, k in LAMPS]))
    m.save(ROOT / "generated" / "meshes" / "SM_Sports.glb")
    print("操场", m.count(), sorted(m.d), {k: len(v) for k, v in out.items()}, "中心", round(CX, 1), round(CY, 1))
