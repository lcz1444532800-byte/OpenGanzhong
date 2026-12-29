"""北半边：高三教学楼、扇形广场、西门、北操场和篮球场、文渊路。北门和怀仁北路在 north_gate.py。

高三楼和楼前广场在 g3.py，书店楼和外走廊房在 shops.py，这里只负责放进来。
用法：python tools/gen/north.py → SM_G3.glb、SM_NorthMisc.glb、SM_TrackN.glb、instances_CampusN.json、lamps_CampusN.json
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
import g3  # noqa: E402
import natural as nt  # noqa: E402
import south_court as sc  # noqa: E402
import sports  # noqa: E402
from meshkit import Frame, Mesh  # noqa: E402

rng, INST, LAMPS = np.random.default_rng(2003), {}, []
B0, FH, TC, WT, PW, CC = sc.B0, sc.FH, sc.TC, sc.WT, sc.PW, sc.CC
ZT = B0 + 4 * FH
UP, FLIP = [(0, 1), (1, 1), (1, 0), (0, 0)], [(1, 1), (0, 1), (0, 0), (1, 0)]    # 字的方向：墙朝外的方向在走向的左手边用 UP，右手边用 FLIP


def put(kind, x, y, z=0.0, yaw=None, s=1.0):
    INST.setdefault(kind, []).append((x, y, z, rng.uniform(0, 360) if yaw is None else yaw, s))


def flat(m, mat, x0, x1, y0, y1, z):
    m.quad(mat, (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), (0, 0, 1))


def rot(p):
    return [tuple(v) for v in p]


# ---------------------------------------------------------------- 校门
def gates(m):
    """西门：门房、电动门。北门在 north_gate.py。"""
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    hut(m, 350.4, 356.2, -151.6, -147.0, 3.5, "TechWhite")
    sports.m = m
    for y in (-150.2,):
        for i in range(17):                             # 伸缩门
            a = 341.0 + i * .52
            m.tube("Steel", [(a, y - .22, .12), (a + .26, y + .22, 1.25), (a + .52, y - .22, .12)], .016, 6), m.tube("Steel", [(a, y + .22, .12), (a + .26, y - .22, 1.25), (a + .52, y + .22, .12)], .016, 6)
            m.cyl("Dark", a, y - .22, .05, .03, .12, n=8), F.box("Red", a + .20, a + .32, y - .24, y + .24, 1.25, 1.31, "", .004)
        F.box("AluPanel", 349.6, 350.3, y - .4, y + .4, 0, 1.45, "u", .03), F.box("Orange", 349.59, 350.31, y - .41, y + .41, .9, 1.05, "", 0)


def hut(m, x0, x1, y0, y1, h, mat):
    """门房：四面玻璃窗，平顶挑檐，一台空调，牌子。"""
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    for k, (a, b) in enumerate((((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0)))):
        L = math.dist(a, b)
        G = Frame(m, a, np.subtract(b, a), (b[1] - a[1], a[0] - b[0]))
        H = [(.5, L - .5, 1.0, 2.75)] if k != 1 else [(.5, L - 1.8, 1.0, 2.75), (L - 1.4, L - .45, .12, 2.55)]
        G.wall(mat, 0, L, 0, h, H, .16), sc.window(G, *H[0], -.1, 4, .72), G.box("Concrete", .4, L - .4, -.02, .10, .88, 1.0, "b", .01)
        if k == 1:
            G.box("DoorGrey", H[1][0], H[1][1], -.13, -.07, H[1][2], H[1][3], "b", .006), G.box("Steel", H[1][0] + .1, H[1][0] + .16, -.07, -.02, 1.05, 1.25, "b", 0)
        if k == 2:
            sc.ac_unit(G, L / 2, .22)
        ag.weather(G, rng, .05, L - .05, .02, h, H, 0, "OldConcreteD" if mat == "RailStone" else "TechWhiteD", None, "Mortar", 1.6)
    F.box("AluPanel", x0 - .7, x1 + .7, y0 - .7, y1 + .7, h, h + .32, "", .02), F.box("RoofGrey", x0 - .5, x1 + .5, y0 - .5, y1 + .5, h + .32, h + .33, "u", 0), F.box("OldConcrete", x0 - .5, x1 + .5, y0 - .5, y1 + .5, -.1, .12, "u", .012)
    LAMPS.append(((x0 + x1) / 2, (y0 + y1) / 2, 2.8, 7, .5))


# ---------------------------------------------------------------- 路
RD = .064


def strip(m, p0, p1, w, ends=(True, True), gaps=(), up=0.0):
    """一条直的老沥青路：路面、路缘、边线、中线、补丁、裂缝、坑洼印、井盖、落叶。gaps 是 (哪一侧, 从几米, 到几米)，路口不砌路缘。"""
    RD = .064 + up  # noqa: N806
    p0, p1 = np.array(p0, float), np.array(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    d = (p1 - p0) / L
    n = np.array([-d[1], d[0]])
    G = Frame(m, p0, d, n)
    q = lambda s, t: tuple(p0 + d * s + n * t)  # noqa: E731
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    m.quad("Asphalt", (*q(0, -w / 2), RD), (*q(L, -w / 2), RD), (*q(L, w / 2), RD), (*q(0, w / 2), RD), (0, 0, 1))
    for s in (-1, 1):
        cut = [0] + [v for g in sorted(gaps, key=lambda g: g[1]) if g[0] == s for v in g[1:]] + [L]
        for a, b in zip(cut[::2], cut[1::2]):
            if b - a > .5:
                nt.curb_line(m, rng, [q(a, s * w / 2), q(b, s * w / 2)], n * s, .16, -.05, .17)
        gap = lambda a, s=s: any(g[0] == s and g[1] - 1 < a < g[2] + 1 for g in gaps)  # noqa: E731
        for a in np.arange(.5, L - 1, 7.0):              # 边线磨掉了一截截
            if rng.random() < .8 and not gap(a) and not gap(a + 6):
                e = min(a + rng.uniform(4, 7), L)
                m.quad("LineWhite" if rng.random() < .5 else "LineWorn", *[(*q(u, s * (w / 2 - .32) + v), RD + .021) for u, v in ((a, 0), (e, 0), (e, .10), (a, .10))], (0, 0, 1))
        for a in np.arange(3, L, 1.9):
            if rng.random() < .7:
                put(str(rng.choice(["LitterA", "LitterB", "GrassC", "WeedA"], p=[.4, .35, .15, .1])), *q(a + rng.uniform(-.8, .8), s * (w / 2 - abs(rng.normal(0, .22)) - .03)), RD, None, rng.uniform(.4, .9))
    for a in np.arange(2, L - 3, 6.4):
        m.quad("LineYellow", *[(*q(a + u, v), RD + .021) for u, v in ((0, -.05), (3, -.05), (3, .05), (0, .05))], (0, 0, 1))
    ang = math.atan2(d[1], d[0])
    ok = lambda x, y: abs(float((np.array([x, y]) - p0) @ n)) < w / 2 - .1 and .1 < float((np.array([x, y]) - p0) @ d) < L - .1  # noqa: E731
    for a in np.arange(8, L, 13.0):
        ag.crack(m, rng, *q(a + rng.normal(0, 2), -w / 2 + .3), ang + math.pi / 2 + rng.normal(0, .12), w * rng.uniform(.6, .95), RD + .0165, ok, .8)
    for _ in range(int(L * w / 34)):
        ag.crack(m, rng, *q(rng.uniform(1, L - 1), rng.uniform(-w / 2 + .4, w / 2 - .4)), rng.uniform(0, 6.3), rng.uniform(.8, 3.4), RD + .0165, ok, .6)
    for _ in range(int(L * w / 24)):
        k = rng.random() < .55
        ag.stain(m, rng, "AsphaltDark" if k else "AsphaltDust", *q(rng.uniform(1.5, L - 1.5), rng.uniform(-w / 2 + 1.2, w / 2 - 1.2)), rng.uniform(.4, 1.3), RD + (.0045 if k else .0085), rng.uniform(.3, .8), ang + rng.normal(0, .15))
    for _ in range(max(1, int(L / 26))):
        ag.patch(m, rng, *q(rng.uniform(4, L - 4), rng.uniform(-w / 2 + 1.4, w / 2 - 1.4)), rng.uniform(1.0, 4.0), rng.uniform(.8, 2.0), RD + .0125, ang + rng.normal(0, .03))
    for a in np.arange(15, L, 38.0):
        ag.manhole(m, rng, F, *q(a, w * .22 * rng.choice((-1, 1))), RD + .0250, rng.random() < .3)
        if a > 20:
            for sg in (-1, 1):
                x, y = q(a - 8, sg * (w / 2 + .9))
                if ends[0 if sg < 0 else 1] and not any(g[0] == sg and g[1] - 1 < a - 8 < g[2] + 1 for g in gaps):
                    F.box("Mortar", x - .22, x + .22, y - .22, y + .22, -.05, .10, "u", .02)
                    nt.high_lamp(m, rng, x, y, .10, -sg * (1 if n[1] > 0 else -1)) if abs(n[1]) > .5 else (m.cyl("PoleBlue", x, y, .06, .1, 3.6, r1=.045, n=12), m.cyl("Lamp", x, y, .15, 3.6, 3.95, r1=.19, n=16, cap=True), m.cyl("PoleBlue", x, y, .27, 3.95, 4.05, r1=.05, n=16, cap=True))
                    LAMPS.append((x, y, 7.6 if abs(n[1]) > .5 else 3.8, 14, .5))


def loc(p):
    a, x, y = math.radians(3.0), (1524 - p[1]) * .602, (p[0] - 500) * .602
    return x * math.cos(a) + y * math.sin(a), -x * math.sin(a) + y * math.cos(a)


def zhiyuan(m):
    """致远路：沿操场东边一路往北的窄沥青路，过沙旺河有一座石栏板小桥。"""
    P = [loc(p) for p in ((664, 1660), (686, 1400), (700, 1290), (718, 1115))]
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    for i, (a, b) in enumerate(zip(P, P[1:])):
        L = math.dist(a, b)
        gaps = []
        if i == 1:                                # 过桥的一段两边是栏板
            s0, s1 = [(v - a[0]) / (b[0] - a[0]) * L for v in (100.0, 126.0)]
            gaps = [(1, s0, s1), (-1, s0, s1)]
        strip(m, a, b, 6.0, (False, True), gaps, .004 * i)
        if i == 1:
            d = (np.array(b) - a) / L
            for sg in (-1, 1):
                G = Frame(m, np.array(a) + np.array([-d[1], d[0]]) * sg * 3.0, d, np.array([-d[1], d[0]]) * sg)
                G.box("Curb", s0 - .3, s1 + .3, 0, .55, -.62, .17, "", .02)
                n = max(2, round((s1 - s0) / 2.1))
                for k in range(n + 1):
                    s = s0 + (s1 - s0) * k / n
                    G.box("RailStone", s - .13, s + .13, .12, .38, .17, 1.22, "u", .02), G.box("RailStone", s - .16, s + .16, .09, .41, 1.22, 1.31, "", .02), G.box("RailStone", s - .11, s + .11, .14, .36, 1.31, 1.44, "u", .045)
                    if k < n:
                        e = s + (s1 - s0) / n
                        G.box("RailStone", s + .13, e - .13, .19, .31, .26, .90, "lr", .012), G.box("RailStone", s + .13, e - .13, .17, .33, 1.00, 1.12, "lr", .02)
                        G.box("BridgeSide", s + .34, e - .34, .175, .325, .40, .76, "", .02)
                        G.box("RailStone", (s + e) / 2 - .07, (s + e) / 2 + .07, .2, .3, .90, 1.0, "u", 0)
                ag.weather(Frame(m, G.pt(0, .55, 0)[:2], G.a, G.o), rng, s0, s1, -.6, .16, (), 0, "OldConcreteD", None, None, 1.6, foot=False, cracks=False)
            K = Frame(m, a, d, (-d[1], d[0]))
            K.box("BridgeSide", s0 - .3, s1 + .3, -3.5, 3.5, -.95, -.02, "u", 0)
            for s in np.linspace(s0, s1, 4)[1:-1]:
                K.box("BridgeSide", s - .45, s + .45, -3.3, 3.3, -4.2, -.95, "ut", .05), K.box("Concrete", s - .7, s + .7, -3.6, 3.6, -1.25, -.95, "", .03)


def groups(v):
    out = []
    for i in v:
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return [g for g in out if g[1] > g[0]]


def cv2_poly(P):
    """返回一个函数：点离多边形边多远，里面为正。"""
    import cv2
    q = np.asarray(P, np.float32).reshape(-1, 1, 2)
    return lambda x, y: cv2.pointPolygonTest(q, (float(x), float(y)), True)


def court(m):
    """北篮球场：旧水泥地，画着三片场子的线，铁篮架。"""
    x0, x1, y0, y1 = 439.6, 465.4, 53.6, 131.6
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    sports.m, sports.F, sports.rng = m, F, np.random.default_rng(66)
    F.box("OldConcrete", x0, x1, y0, y1, -.1, .075, "u", .012)
    for i in range(3):
        a, b = y0 + (y1 - y0) * i / 3, y0 + (y1 - y0) * (i + 1) / 3
        flat(m, "StandWhite", x0 + 5.0, x1 - 5.0, a + 1.5, a + 1.55, .0895), flat(m, "StandWhite", x0 + 5.0, x1 - 5.0, b - 1.55, b - 1.5, .0895)
        for x in (x0 + 5.0, x1 - 5.05):
            flat(m, "StandWhite", x, x + .05, a + 1.5, b - 1.5, .0895)
        cx, cy = (x0 + x1) / 2, (a + b) / 2
        sports.arc(cx, cy, 1.8, 0, 360, .093, mat="StandWhite"), flat(m, "StandWhite", x0 + 5, x1 - 5, cy - .025, cy + .025, .0895)
        for d in (-1, 1):
            e = cy + d * ((b - a) / 2 - 1.5)
            for p, q in ((-2.45, -2.40), (2.40, 2.45)):
                flat(m, "StandWhite", cx + p, cx + q, min(e, e - d * 5.8), max(e, e - d * 5.8), .0895)
            flat(m, "StandWhite", cx - 2.45, cx + 2.45, *sorted((e - d * 5.75, e - d * 5.8)), .0895), sports.arc(cx, e - d * 5.8, 1.8, 180 if d > 0 else 0, 360 if d > 0 else 180, .093, mat="StandWhite")
            sports.hoop(cx, e + d * .2, -d, .075)
    for x in np.arange(x0 + 4.3, x1, 4.3):
        flat(m, "Tar", x, x + .014, y0, y1, .0815)
    for y in np.arange(y0 + 4.3, y1, 4.3):
        flat(m, "Tar", x0, x1, y, y + .014, .0815)
    ok = lambda x, y: x0 < x < x1 and y0 < y < y1  # noqa: E731
    for _ in range(70):
        ag.crack(m, rng, rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(0, 6), rng.uniform(1, 5), .0965, ok, .6, .006)
    for _ in range(80):
        ag.stain(m, rng, str(rng.choice(["Silt", "OldConcreteD", "Mortar"])), rng.uniform(x0 + 1.2, x1 - 1.2), rng.uniform(y0 + 1.2, y1 - 1.2), rng.uniform(.3, 1.1), .0855, rng.uniform(.4, .9), rng.uniform(0, 3))
    for _ in range(160):
        x = x0 + 4.3 * int(rng.integers(1, 6)) if rng.random() < .5 else rng.uniform(x0, x1)
        y = rng.uniform(y0, y1) if (x - x0) % 4.3 < .01 else y0 + 4.3 * int(rng.integers(1, 18))
        put(str(rng.choice(["GrassC", "WeedA", "WeedB"])), x, y, .07, None, rng.uniform(.2, .6))


def track_n():
    """北操场：跑道和南操场一样大，草绿，一条条深浅不匀，踩秃了几处（抖音航拍）。"""
    m = Mesh()
    sports.m, sports.F, sports.rng, sports.INST = m, Frame(m, (0, 0), (1, 0), (0, 1)), np.random.default_rng(77), INST
    sports.PIX = (709, 606)
    sports.CX, sports.CY = loc(sports.PIX)
    sports.GRASS = "FieldGrass"
    sports.track()
    sports.field()
    X, Y = sports.CX, sports.CY
    x0, x1, y0, y1 = X - sports.HX, X + sports.HX, Y - sports.HY, Y + sports.HY
    f = lambda x, y: .045 * nt.noise(x, y, 6.5, 81) + .03 * nt.noise(x, y, 17, 82) + .012 * nt.noise(x, y, 1.9, 83)  # noqa: E731  和 sports.field 同一套起伏
    hz = lambda x, y: sports.FT + float(nt.fade(min(x - x0, x1 - x, y - y0, y1 - y), 0, 2.5)) * max(.045 + float(f(x, y)), .004)  # noqa: E731
    for i in range(74):                                 # 草色一片片深浅不匀，踩秃的只有零星几处
        big = i < 52
        x, y, r = X + rng.uniform(-50, 50), Y + rng.uniform(-32, 32), rng.uniform(1.6, 5.5) if big else rng.uniform(.3, .9)
        if min(x - x0, x1 - x, y - y0, y1 - y) > r + .3:
            nt.blob(m, rng, "FieldLime" if big else "DirtDry" if rng.random() < .6 else "SoilDry", x, y, r, hz(x, y) + (.010 + .0002 * i if big else .024), 60 if big else 30, h=lambda a, b, z=hz(x, y): hz(a, b) - z, sq=rng.uniform(.35, .8))
    for x, y in ((X + 49, Y - 48.6), (X - 49, Y - 48.6)):
        sports.mast(x, y)
    return m


if __name__ == "__main__":
    out = ROOT / "generated" / "meshes"
    a = g3.build(INST, LAMPS)
    a.save(out / "SM_G3.glb"), print("高三楼", a.count(), sorted(a.d))
    k = Mesh()
    g3.plaza(k, INST, LAMPS), gates(k), court(k)
    strip(k, (430.4, -143), (431.4, 132.9), 9.0, (True, False), [(1, 72.0, 84.0), (-1, 66.0, 91.0), (-1, 159.5, 170.8)]), zhiyuan(k)
    k.save(out / "SM_NorthMisc.glb"), print("北边杂项", k.count(), sorted(k.d))
    t = track_n()
    t.save(out / "SM_TrackN.glb"), print("北操场", t.count(), sorted(t.d))
    nt.dump(ROOT / "generated" / "instances_CampusN.json", INST, 909, None)
    ang, (ox, oy) = math.radians(3), c.to_world([(500, 1524)])[0]
    (ROOT / "generated" / "lamps_CampusN.json").write_text(json.dumps([[float(ox + (x * math.cos(ang) - y * math.sin(ang)) * 100), float(oy + (x * math.sin(ang) + y * math.cos(ang)) * 100), z * 100, r * 100, i] for x, y, z, r, i in LAMPS]))
    print({q: len(v) for q, v in INST.items()}, len(LAMPS))
