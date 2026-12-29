"""主桥、沙旺河（驳岸、栏杆、木栈道、水面）、廊桥、河边长廊、桥北环路和两岸绿化。

依据：卫星图（位置）、P0001～P0004（桥面、栏杆、圆柱灯）、V0006/V0007/P0024（两岸和廊桥）、P0017（环路）。
本地坐标和 south_site.py 一样。用法：python tools/gen/river.py
输出 SM_River.glb（桥、路、水、岸）、SM_RiverRails.glb（石栏杆、廊桥）和 instances_River.json。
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

rng = np.random.default_rng(71)
m, q_, wt = Mesh(), Mesh(), Mesh()
INST = {}
RW, RE, MID = -39.2, -20.8, -30.6            # 主路西边、东边、中线（同 south_site）
WATER, BED = c.RIVER_LEVEL_M, c.RIVER_LEVEL_M - c.RIVER_DEPTH_M + .04
HUMP, HX, HW = .95, 124.9, 17.0               # 桥拱起多高、中心、半长
YW, YE = MID - 11.1, MID + 11.1               # 两侧栏杆
WC, R0, R1 = (184.9, -29.15), 31.18, 40.4     # 文昌楼半圆广场圆心，环路内外半径
_a = math.radians(3.0)


def loc(p):
    x, y = (1524 - p[1]) * c.CM_PER_PX / 100, (p[0] - 500) * c.CM_PER_PX / 100
    return x * math.cos(_a) + y * math.sin(_a), -x * math.sin(_a) + y * math.cos(_a)


L_ = [loc(p) for p in c.RIVER]
NORTH, SOUTH = L_[:7], L_[7:][::-1]            # 北岸、南岸：都从西往东排


def put(kind, x, y, z=0.0, yaw=None, s=1.0):
    if kind.startswith(("Tree", "Willow", "Gink")) and any(math.dist((x, y), q) < 3.6 for q in EDGES):  # 别插进楼里
        return
    INST.setdefault(kind, []).append((x, y, z, rng.uniform(0, 360) if yaw is None else yaw, s))


EDGES = [(p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t) for b in c.BUILDINGS for k in [[loc(v) for v in b[2]]] for p, q in zip(k, k[1:] + k[:1]) for t in np.linspace(0, 1, 13)
         if 90 < k[0][0] < 260]


def bank_x(line, y):
    p = np.array(line)
    return float(np.interp(y, p[:, 1], p[:, 0]))


def deck(x):
    t = np.clip((np.asarray(x, float) - HX) / HW, -1, 1)
    return .0615 + .0105 * np.clip((np.asarray(x, float) - 99.5) / 2, 0, 1) + HUMP * .5 * (1 + np.cos(t * math.pi))


def strip(mat, a, b_, up=(0, 0, 1), M=None):
    """两条等长折线之间的面。"""
    M = M or m
    a, b_ = np.asarray(a, float), np.asarray(b_, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))])
    w = np.linalg.norm(b_ - a, axis=1)
    if abs(up[2]) > .7:
        uv = np.stack([a[:, [1, 0]] * [1, -1], b_[:, [1, 0]] * [1, -1]])
    else:
        uv = np.stack([np.stack([s, 0 * s], 1), np.stack([s, w], 1)])
    pos = np.stack([a, b_])
    M.grid(mat, pos, np.broadcast_to(np.asarray(up, float) / np.linalg.norm(up), pos.shape).copy(), uv)


def face_strip(mat, a, b_, side, M=None):
    """竖直或斜的面：法线逐点算，side 是大致朝向。"""
    M = M or m
    a, b_ = np.asarray(a, float), np.asarray(b_, float)
    t = np.gradient(a, axis=0)
    n = np.cross(t, b_ - a)
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-9
    n *= np.where((n * side).sum(1) < 0, -1, 1)[:, None]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))])
    M.grid(mat, np.stack([a, b_]), np.stack([n, n]), np.stack([np.stack([s, 0 * s], 1), np.stack([s, np.linalg.norm(b_ - a, axis=1)], 1)]))


def walk(line, step):
    """沿折线每隔 step 取点，返回 (点, 切线)。"""
    p = np.array(line, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    n = max(1, round(s[-1] / step))
    u = np.linspace(0, s[-1], n + 1)
    u = np.unique(np.concatenate([u[[min(abs(s[1:-1] - v), default=9) > .7 for v in u]], s]))  # 转角点一定要取到，不然墙和地面对不上
    return np.stack([np.interp(u, s, p[:, k]) for k in range(p.shape[1])], 1)


# ---------------------------------------------------------------- 石栏杆
def lathe(M, mat, x, y, prof, n=14):
    for (r0, z0), (r1, z1) in zip(prof, prof[1:]):
        M.cyl(mat, x, y, max(r0, 1e-4), z0, z1, r1=max(r1, 1e-4), n=n)


def post(x, y, z, yaw=0.0, rich=True, h=1.0):
    """望柱：方身、束腰、雕花圆柱头。"""
    G = Frame(q_, (x, y), (math.cos(yaw), math.sin(yaw)), (-math.sin(yaw), math.cos(yaw)))
    G.box("RailStone", -.10, .10, -.10, .10, z - .25, z + h, "u")
    if not rich:
        q_.cyl("RailStone", x, y, .085, z + h, z + h + .30, n=8, cap=True)
        return
    lathe(q_, "RailStone", x, y, [(.10, z + h), (.075, z + h + .025), (.075, z + h + .045), (.092, z + h + .065), (.086, z + h + .16), (.092, z + h + .265), (.10, z + h + .28), (.10, z + h + .31), (.085, z + h + .335), (0, z + h + .35)])
    for i in range(6):  # 柱头上的浮雕，一圈小凸起
        t = i * math.pi / 3
        for k, zz in enumerate((.12, .21)):
            u = t + k * .52
            q_.tube("RailStone", [(x + .088 * math.cos(u + d), y + .088 * math.sin(u + d), z + h + zz + .03 * math.sin(d * 9)) for d in np.linspace(-.35, .35, 6)], .012, 5)


def panel(p0, p1, rich=True):
    """两根望柱之间：扶手、卷云托、带云纹孔的栏板、地栿。随桥面倾斜。"""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    L = math.dist(p0[:2], p1[:2])
    if L < .3:
        return
    G = Frame(q_, p0[:2], p1[:2] - p0[:2], (-(p1 - p0)[1], (p1 - p0)[0]))
    sl = (p1[2] - p0[2]) / L

    def Z(s, z):
        return p0[2] + sl * s + z

    def bar(s0, s1, z0, z1, w):
        for o in (w, -w):
            q_.quad("RailStone", G.pt(s0, o, Z(s0, z0)), G.pt(s1, o, Z(s1, z0)), G.pt(s1, o, Z(s1, z1)), G.pt(s0, o, Z(s0, z1)), G.vec(0, o, 0))
        q_.quad("RailStone", G.pt(s0, -w, Z(s0, z1)), G.pt(s1, -w, Z(s1, z1)), G.pt(s1, w, Z(s1, z1)), G.pt(s0, w, Z(s0, z1)), (0, 0, 1))
        q_.quad("RailStone", G.pt(s0, -w, Z(s0, z0)), G.pt(s1, -w, Z(s1, z0)), G.pt(s1, w, Z(s1, z0)), G.pt(s0, w, Z(s0, z0)), (0, 0, -1))
    a, b_ = .09, L - .09
    bar(a, b_, -.2, .10, .095)
    bar(a, b_, .80, .92, .075)
    if not rich:
        bar(a, b_, .16, .56, .045)
        bar(L / 2 - .05, L / 2 + .05, .56, .80, .045)
        return
    # 栏板：中间一个横向的云纹孔，真的镂空
    z0, z1, w, cx, cz = .15, .58, .05, L / 2, .36
    t = np.linspace(0, 2 * math.pi, 29)
    lob = 1 + .22 * np.cos(4 * t)
    hs, hz = cx + min(.26, L * .2) * np.cos(t) * lob, cz + .085 * np.sin(t) * lob
    # 外框：从中心往外打到矩形边上
    k = np.minimum((b_ - a) / 2 / (abs(np.cos(t)) + 1e-9), (z1 - z0) / 2 / (abs(np.sin(t)) + 1e-9) * 1.0)
    es, ez = np.clip(cx + k * np.cos(t), a, b_), np.clip((z0 + z1) / 2 + k * np.sin(t), z0, z1)
    for i in np.where(np.diff(np.sign(np.abs(np.cos(t)) * (z1 - z0) - np.abs(np.sin(t)) * (b_ - a))) != 0)[0]:  # 补上四个角
        sc, zc = (b_ if math.cos(t[i]) > 0 else a), (z1 if math.sin((t[i] + t[i + 1]) / 2) > 0 else z0)
        for o in (w, -w):
            q_.quad("RailStone", G.pt(es[i], o, Z(es[i], ez[i])), G.pt(sc, o, Z(sc, zc)), G.pt(es[i + 1], o, Z(es[i + 1], ez[i + 1])), G.pt(es[i], o, Z(es[i], ez[i])), G.vec(0, o, 0))
    for o in (w, -w):
        P = np.array([[G.pt(s, o, Z(s, z)) for s, z in zip(A, B)] for A, B in ((hs, hz), (es, ez))])
        q_.grid("RailStone", P, np.broadcast_to(np.array(G.vec(0, o, 0)) / w, P.shape).copy(), np.array([np.stack([hs, -hz], 1), np.stack([es, -ez], 1)]))
    P = np.array([[G.pt(s, o, Z(s, z)) for s, z in zip(hs, hz)] for o in (w, -w)])
    nr = np.array([G.vec(-math.cos(v), 0, -math.sin(v)) for v in t])
    q_.grid("RailStone", P, np.stack([nr, nr]), np.stack([np.stack([t * .2, 0 * t], 1), np.stack([t * .2, 0 * t + .1], 1)]))
    for z, u in ((z0, -1), (z1, 1)):
        q_.quad("RailStone", G.pt(a, -w, Z(a, z)), G.pt(b_, -w, Z(b_, z)), G.pt(b_, w, Z(b_, z)), G.pt(a, w, Z(a, z)), (0, 0, u))
    # 卷云托：中间一个宝瓶，两头各半个
    for s, r in ((cx, 1.0), (a + .05, .62), (b_ - .05, .62)):
        x, y, _ = G.pt(s, 0, 0)
        lathe(q_, "RailStone", x, y, [(.03 * r, Z(s, .575)), (.075 * r, Z(s, .615)), (.045 * r, Z(s, .67)), (.05 * r, Z(s, .70)), (.11 * r, Z(s, .765)), (.12 * r, Z(s, .805))], 10)


def rail(P, rich=lambda x, y: True, gaps=()):
    """P：望柱落点 (x, y, z)。gaps 里的第几格不装栏板。"""
    P = np.array(P, float)
    for i, p in enumerate(P):
        if i in gaps and i - 1 in gaps:
            continue
        d = P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]
        post(*p, math.atan2(d[1], d[0]), rich(p[0], p[1]))
    for i, (p0, p1) in enumerate(zip(P, P[1:])):
        if i not in gaps:
            panel(p0, p1, rich(p0[0], p0[1]))


# ---------------------------------------------------------------- 主桥
def bridge():
    xs = np.linspace(99.0, 146.0, 95)
    ys = np.linspace(RW, RE, 9)
    z = deck(xs)
    sl = np.gradient(z, xs)
    for y0, y1 in zip(ys, ys[1:]):  # 路面，北头接到环路里
        x_ = np.minimum(xs, WC[0] - math.sqrt(R1 ** 2 - (max(abs(y0 - WC[1]), abs(y1 - WC[1]))) ** 2) + .5)
        pos = np.array([[(x, y, deck(x)) for x in x_] for y in (y0, y1)])
        nr = np.stack([-sl, 0 * sl, 1 + 0 * sl], 1)
        m.grid("Asphalt", pos, np.stack([nr, nr]), pos[..., [1, 0]] * [1, -1])

    def band(mat, x0, x1, y0, y1, dz):
        x = np.linspace(x0, x1, max(2, int((x1 - x0) / .5) + 1))
        strip(mat, np.stack([x, 0 * x + y0, deck(x) + dz], 1), np.stack([x, 0 * x + y1, deck(x) + dz], 1))
    for x0 in np.arange(100.0, 140, 7.0):
        band("LineYellow", x0, x0 + 3.5, MID - .075, MID + .075, .011)
    for y in (EDGE[0], EDGE[1]):
        band("LineWhite", 99.0, 139.6, y, y + .15, .011)
    # 人行边：路缘石、石板面、外沿挑出的一道边
    x = np.linspace(106.0, 143.0, 75)
    zt = deck(x) + .16
    for y0, y1, sg in ((RW, YW - .28, -1), (RE, YE + .28, 1)):
        k = y0 + sg * .22
        face_strip("Curb", np.stack([x, 0 * x + y0, deck(x) - .02], 1), np.stack([x, 0 * x + y0, zt], 1), np.array([0, -sg, 0.]))
        strip("Curb", np.stack([x, 0 * x + y0, zt], 1), np.stack([x, 0 * x + k, zt], 1))
        strip("SlabWalk", np.stack([x, 0 * x + k, zt], 1), np.stack([x, 0 * x + y1, zt], 1))
        for x_ in (x[0], x[-1]):
            zz = float(deck(x_))
            m.quad("Curb", (x_, y0, -.05), (x_, y1, -.05), (x_, y1, zz + .16), (x_, y0, zz + .16), (-1 if x_ < HX else 1, 0, 0))
        # 桥侧：上面一道挑出的石边，下面是扁拱
        face_strip("Concrete", np.stack([x, 0 * x + y1, zt], 1), np.stack([x, 0 * x + y1, zt - .34], 1), np.array([0, sg, 0.]))
        strip("Concrete", np.stack([x, 0 * x + y1, zt - .34], 1), np.stack([x, 0 * x + y1 - sg * .16, zt - .34], 1), (0, 0, -1))
        yf = y1 - sg * .16
        bot = np.array([soffit(v, yf) for v in x])
        face_strip("BridgeSide", np.stack([x, 0 * x + yf, zt - .34], 1), np.stack([x, 0 * x + yf, bot], 1), np.array([0, sg, 0.]))
        u = np.linspace(-1, 1, 41)  # 拱券边上一圈浅色石
        xc, h = arch(yf)
        ax, az = xc + h * u, CROWN - RISE * u ** 2
        face_strip("Concrete", np.stack([ax, 0 * ax + yf + sg * .05, az], 1), np.stack([ax, 0 * ax + yf + sg * .05, az + .30 + .12 * u ** 2], 1), np.array([0, sg, 0.]))
        strip("Concrete", np.stack([ax, 0 * ax + yf + sg * .05, az + .30 + .12 * u ** 2], 1), np.stack([ax, 0 * ax + yf, az + .30 + .12 * u ** 2], 1))
    u = np.linspace(-1, 1, 33)  # 拱腹
    rows = [[(arch(y)[0] + arch(y)[1] * v, y, CROWN - RISE * v ** 2) for v in u] for y in np.linspace(YW - .17, YE + .17, 6)]
    nr = [[(2 * RISE * v / 7.6 * -1, 0, -1) for v in u]] * 6
    m.grid("BridgeSide", rows, np.array(nr) / np.linalg.norm(nr, axis=2)[..., None], np.array(rows)[..., [1, 0]])
    # 栏杆：直段 1.5 米一格，两头往外撇
    for y0, sg in ((YW, -1), (YE, 1)):
        xs_ = np.linspace(111.4, 138.6, 19)
        P = [(x_, y0, float(deck(x_)) + .16) for x_ in xs_]
        for d, x_, g in ((-1, 111.4, 0), (1, 138.6, -1)):
            e = [(x_ + d * a_, y0 + sg * o, float(deck(x_ + d * a_)) + .16 * (1 - k / 2)) for k, (a_, o) in enumerate(((1.45, .22), (2.75, .85)))]
            P = e[::-1] + P if d < 0 else P + e
        rail(P)
        for x_, d in ((107.6, -1), (142.4, 1)):  # 桥头圆柱灯
            tall_lamp(x_, y0 + sg * 1.5)


CROWN, RISE = .30, 2.65


def arch(y):
    a, b_ = bank_x(SOUTH, y), bank_x(NORTH, y)
    return (a + b_) / 2, (b_ - a) / 2 + .1


def soffit(x, y):
    xc, h = arch(y)
    u = (x - xc) / h
    return CROWN - RISE * u * u if abs(u) < 1 else -.4


def tall_lamp(x, y):
    """桥头的白色圆柱灯：带竖槽的高圆柱，顶上倒锥形的圆盘灯罩（P0001、P0002）。"""
    m.cyl("PaintWhite", x, y, .42, -.1, .35, n=28, cap=True)
    m.cyl("PaintWhite", x, y, .34, .35, .5, r1=.28, n=28, cap=True)
    t = np.linspace(0, 2 * math.pi, 97)
    r = .235 + .014 * np.sign(np.sin(t * 16)) * np.minimum(1, abs(np.sin(t * 16)) * 2.5)
    pos = np.array([np.stack([x + r * np.cos(t), y + r * np.sin(t), 0 * t + z], 1) for z in (.5, 5.3)])
    d = np.gradient(pos[0], axis=0)
    nr = np.stack([d[:, 1], -d[:, 0], 0 * t], 1)
    nr /= np.linalg.norm(nr, axis=1)[:, None]
    m.grid("PaintWhite", pos, np.stack([nr, nr]), np.stack([np.stack([t * .24, 0 * t], 1), np.stack([t * .24, 0 * t + 4.8], 1)]))
    m.cyl("PaintWhite", x, y, .29, 5.3, 5.42, n=28, cap=True)
    m.cyl("Lamp", x, y, .16, 5.42, 5.86, n=20)
    m.cyl("PaintWhite", x, y, .30, 5.86, 6.06, r1=.98, n=40)
    m.cyl("PaintWhite", x, y, .28, 5.85, 6.0, r1=.96, n=40, inward=True)
    m.cyl("PaintWhite", x, y, .98, 6.06, 6.14, n=40, cap=True)
    for v in np.arange(8) * math.pi / 4:
        m.tube("PaintWhite", [(x + .24 * math.cos(v), y + .24 * math.sin(v), 5.4), (x + .60 * math.cos(v), y + .60 * math.sin(v), 5.97)], .018, 6)


# ---------------------------------------------------------------- 两岸
def banks():
    near = lambda x, y: -115 < y < 75
    for line, north in ((NORTH, True), (SOUTH, False)):
        P = walk(line, 2.1)
        t = np.gradient(P, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        n = np.stack([-t[:, 1], t[:, 0]], 1)
        n *= -np.sign(n[:, :1]) if north else np.sign(n[:, :1])  # 指向河里

        def off(o, z):
            return np.column_stack([P + n * o, np.full(len(P), z)])
        side = np.column_stack([n, 0 * n[:, 0]])
        face_strip("BankStone", off(.05, .02), off(.16, -1.80), side)
        # 压顶石
        strip("Curb", off(-.42, .15), off(.12, .15)), face_strip("Curb", off(.12, .15), off(.12, -.02), side), face_strip("Curb", off(-.42, .15), off(-.42, -.02), -side)
        strip("Curb", off(.05, -.02), off(.12, -.02), (0, 0, -1))
        face_strip("BankSlope", off(.14, -1.72), off(.75, -1.80), side + [0, 0, 5])
        face_strip("BankSlope", off(.75, -1.80), off(3.3, BED - .05), side + [0, 0, 2])
        if north:
            g = np.gradient(P, axis=0)
            for y0, y1 in ((-115, YW - 2), (YE + 2, 75)):  # 墙脚一溜淤土，上面长草；墙缝里挂着爬藤
                e = [i for i, p in enumerate(P) if y0 < p[1] < y1]
                nt.silt(m, rng, off(.72, 0)[e, :2], -1.762, -n[e].mean(0), .42)
                for i in e:
                    x_, y_ = P[i]
                    k = float(nt.noise(x_, y_, 9, 81))
                    ang = math.degrees(math.atan2(n[i][1], n[i][0]))
                    for _ in range(4):
                        if rng.random() < .22 + .55 * k:
                            q = P[i] + n[i] * rng.uniform(.18, .8) + t[i] * rng.uniform(-1, 1)
                            put(("WeedA", "WeedB", "GrassC")[int(rng.integers(3))], *q, -1.78, None, rng.uniform(.7, 2.0))
                    if rng.random() < .13 + .22 * k:
                        put("IvyA" if rng.random() < .6 else "IvyB", *(P[i] + n[i] * .125 + t[i] * rng.uniform(-.8, .8)), rng.choice([.02, .0, -.45, -.8]), ang, rng.uniform(.55, 1.25))
                    if rng.random() < .10:  # 从压顶石后面垂下来
                        put("IvyB", *(P[i] + n[i] * .135), .13, ang, rng.uniform(.6, 1.1))
            for i in range(6, len(P) - 4, 11):  # 排水口
                G = Frame(m, P[i], t[i], n[i])
                G.box("Concrete", -.34, .34, .02, .22, -1.42, -.80, "b")
                G.face("Dark", -.25, .25, -1.33, -.89, .225)
            strip("SlabWalk", off(-2.5, .045), off(-.42, .045))
            face_strip("Curb", off(-2.5, .045), off(-2.5, -.03), -side)
        ends = [i for i, p in enumerate(P) if YW - 1.4 < p[1] < YE + 1.4]
        parts = [P[:ends[0]], P[ends[-1] + 1:]]
        for part in parts:
            gaps = [i for i, (a, b_) in enumerate(zip(part, part[1:])) if any(abs((a[1] + b_[1]) / 2 - g) < 1.9 for g in (GY(a[0]),)) or (not north and abs((a[1] + b_[1]) / 2 - STAIR) < 1.05)]
            idx = part - np.array([(n[np.argmin(((P - p) ** 2).sum(1))]) * .16 for p in part])
            rail(np.column_stack([idx, np.full(len(part), .15)]), near, gaps)
        if not north:
            boardwalk(P, n, t)


STAIR = -9.0


def boardwalk(P, n, t):
    """南岸贴水的木栈道：横铺的旧木板、外侧木栏杆、混凝土桩（V0006、V0007）。"""
    z = -1.45
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])

    def at(u):
        return np.array([np.interp(u, s, P[:, 0]), np.interp(u, s, P[:, 1])]), np.array([np.interp(u, s, n[:, 0]), np.interp(u, s, n[:, 1])])
    prev = None
    for i, u in enumerate(np.arange(1.0, s[-1] - 1, .16)):
        p, d = at(u)
        if YW - 2 < p[1] < YE + 2:
            prev = None
            continue
        far = not -115 < p[1] < 75
        if far and i % 3:  # 远处用宽板
            continue
        w = .235 if far else .074
        G = Frame(q_, p, (d[1], -d[0]), d)
        G.box("BoardWood" if rng.random() < .7 else "BoardWoodB", -w, w, .17, 2.0 + rng.uniform(-.02, .02), z - .05, z + rng.uniform(-.004, .004), "" if not far else "u", bevel=.006)
        if i % 10 == 0:
            x, y, _ = G.pt(0, 1.90, 0)
            G.box("BoardWoodB", -.055, .055, 1.85, 1.96, z - .25, z + 1.06, "u")
            q_.cyl("Concrete", *G.pt(0, 1.62, 0)[:2], .11, BED, z - .22, n=8)
            G.box("Concrete", -.09, .09, .1, 1.95, z - .22, z - .05)
            here = np.array([x, y])
            if prev is not None:
                L = math.dist(prev, here)
                if L < 2.4:
                    H = Frame(q_, prev, here - prev, d)
                    H.box("BoardWood", 0, L, -.035, .035, z + .92, z + .99, "lr"), H.box("BoardWood", 0, L, -.03, .03, z + .16, z + .22, "lr")
                    if not far:
                        for e in np.arange(.16, L - .08, .155):
                            H.box("BoardWood" if rng.random() < .6 else "BoardWoodB", e - .022, e + .022, -.015, .015, z + .22, z + .92, "tu")
            prev = here
    # 从岸上下到栈道的石台阶
    p = np.array([bank_x(SOUTH, STAIR), STAIR])
    i = np.argmin(((P - p) ** 2).sum(1))
    G = Frame(q_, p, t[i], n[i])
    G.box("Curb", -1.0, .9, .12, 1.62, z, .15, "u")
    for k in range(9):
        G.box("Curb", .9 + k * .29, 1.19 + k * .29, .12, 1.62, z, .15 - (k + 1) * .16, "u")
    G.box("RailStone", -1.0, 3.5, 1.62, 1.70, z, z + .22)
    for a, e in ((-1.0, .15), (.9, .15), (2.2, -.55), (3.5, -1.28)):
        G.box("RailStone", a - .05, a + .05, 1.61, 1.71, z, e + .95)
    for a, b_, e, f in ((-1.0, .9, .15, .15), (.9, 2.2, .15, -.55), (2.2, 3.5, -.55, -1.28)):
        q_.tube("RailStone", [G.pt(a, 1.66, e + .88), G.pt(b_, 1.66, f + .88)], .045, 8), q_.tube("RailStone", [G.pt(a, 1.66, e + .45), G.pt(b_, 1.66, f + .45)], .03, 8)


def water():
    ys = np.linspace(NORTH[0][1], NORTH[-1][1], 90)
    a = np.array([(bank_x(SOUTH, y) + .0, y, WATER) for y in ys])
    b_ = np.array([(bank_x(NORTH, y), y, WATER) for y in ys])
    strip("Water", a, b_, M=wt)  # 水面单独一个模型，不带碰撞，人能掉进去游泳
    strip("Soil", a + [0, 0, BED - WATER], b_ + [0, 0, BED - WATER])
    # 廊桥以东贴着北坡的水草（V0007）
    for y in np.arange(34, 74, .42):
        for k in range(3):
            x = bank_x(NORTH, y) - rng.uniform(1.5, 1.9 + 1.7 * math.sin((y - 34) / 40 * math.pi) + .3)
            put("WaterWeed", x, y, WATER - .02, None, rng.uniform(.6, 1.3))
        for k in range(2):  # 外圈是贴着水面漂的
            put("WaterWeed", bank_x(NORTH, y) - rng.uniform(2.4, 2.8 + 2.4 * math.sin((y - 34) / 40 * math.pi)), y, WATER - .03, None, [rng.uniform(.7, 1.3), rng.uniform(.7, 1.3), .22])
    for y in np.concatenate([np.arange(-108, -42, 1.7), np.arange(-14, 33, 2.6)]):  # 别处零星几丛
        if nt.noise(0, y, 7, 82) > .25:
            put("WaterWeed", bank_x(NORTH, y) - rng.uniform(1.2, 1.7), y, WATER - .04, None, rng.uniform(.4, .9))


# ---------------------------------------------------------------- 廊桥、长廊
def GY(x):
    """廊桥中线在 x 处的 y。"""
    return 26.35 + (x - 107.4) * .0745


def gallery(F, L, roof, z0, bay=2.9, half=1.45, seat=True, back=True):
    """红柱长廊：矮白墙加坐凳、美人靠、挂落、白望板红椽的卷棚顶（V0007）。"""
    M, n = F.m, max(1, round(L / bay))
    B = L / n
    H = 2.95
    for i in range(n + 1):
        for o in (-half, half):
            x, y, _ = F.pt(i * B, o, 0)
            M.cyl("RailStone", x, y, .19, z0 - .02, z0 + .12, r1=.15, n=18, cap=True)
            M.cyl("RedLacquer", x, y, .115, z0 + .1, z0 + H, n=18)
        F.box("RedLacquer", i * B - .07, i * B + .07, -half, half, z0 + H - .30, z0 + H - .06)
        for o0, o1, z1 in ((-.75, .75, .52),):  # 上面一道月梁和短柱
            F.box("RedLacquer", i * B - .06, i * B + .06, o0, o1, z0 + H + z1 - .1, z0 + H + z1 + .06)
            for o in (o0 + .06, o1 - .06):
                F.box("RedLacquer", i * B - .05, i * B + .05, o - .05, o + .05, z0 + H - .06, z0 + H + z1 - .1)
    for sg in (-1, 1):
        F.box("RedLacquer", 0, L, sg * half - .06, sg * half + .06, z0 + H - .22, z0 + H)
        for i in range(n):
            a, b_ = i * B + .115, (i + 1) * B - .115
            # 挂落：横竖木条拼的格子
            F.box("RedLacquer", a, b_, sg * half - .02, sg * half + .02, z0 + H - .28, z0 + H - .24), F.box("RedLacquer", a, b_, sg * half - .02, sg * half + .02, z0 + H - .58, z0 + H - .54)
            for k, s in enumerate(np.arange(a + .02, b_, .185)):
                d = .32 + (.16 if min(s - a, b_ - s) < .22 else 0)
                F.box("RedLacquer", s - .012, s + .012, sg * half - .012, sg * half + .012, z0 + H - .24 - d, z0 + H - .24)
                if k % 2 and s + .185 < b_:
                    F.box("RedLacquer", s, s + .185, sg * half - .012, sg * half + .012, z0 + H - .42, z0 + H - .396)
            if not seat:
                continue
            F.box("PaintWhite", a, b_, sg * half - .09, sg * half + .09, z0, z0 + .43, "ub")
            F.box("RedLacquer", a, b_, sg * half - .20, sg * half + .16, z0 + .43, z0 + .49)
            if back:
                o0 = sg * (half + .12)
                for s in np.arange(a + .10, b_ - .04, .17):  # 往外弯的靠背条
                    M.tube("RedLacquer", [F.pt(s, o0 + sg * .30 * math.sin(v * 1.9) * v, z0 + .49 + .46 * v) for v in np.linspace(0, 1, 5)], .016, 5)
                e = o0 + sg * .285
                F.box("RedLacquer", a - .05, b_ + .05, e - .035, e + .035, z0 + .93, z0 + .99), F.box("RedLacquer", a, b_, o0 + sg * .10 - .02, o0 + sg * .10 + .02, z0 + .64, z0 + .68)
    # 屋面：卷棚，檐口微翘；下面白望板加红椽，上面一垄一垄的筒瓦
    ov = half + .80
    o = np.linspace(-ov, ov, 25)
    zr = z0 + H + .02 + 1.02 * (1 - (abs(o) / ov) ** 1.35) - .16 + .10 * np.clip((abs(o) / ov - .7) / .3, 0, 1) ** 2
    dz = np.gradient(zr, o)
    s0, s1 = -.62, L + .62
    for mat, k, sg in ((roof, .13, 1), ("PaintWhite", 0, -1)):
        pos = np.array([[F.pt(s, a, z + k) for a, z in zip(o, zr)] for s in (s0, s1)])
        nr = np.array([F.vec(0, -d * sg, sg) for d in dz])
        nr = nr / np.linalg.norm(nr, axis=1)[:, None]
        w = np.concatenate([[0], np.cumsum(np.hypot(np.diff(o), np.diff(zr)))])
        M.grid(mat, pos, np.stack([nr, nr]), np.stack([np.stack([w, 0 * w + s], 1) for s in (s0, s1)]))
    for s in np.arange(s0 + .10, s1, .21):  # 筒瓦
        M.tube(roof, [F.pt(s, a, z + .145) for a, z in zip(o[::2], zr[::2])], .052, 6)
        for sg in (-1, 1):
            x, y, zz = F.pt(s, sg * ov, zr[0] + .145)
            M.tube(roof, [F.pt(s, sg * ov, zr[0] + .145), F.pt(s, sg * (ov + .02), zr[0] + .145)], [.062, 1e-3], 8)
    for s in np.arange(s0 + .06, s1, .24):  # 椽子
        M.tube("RedLacquer", [F.pt(s, a, z - .03) for a, z in zip(o[::2], zr[::2])], .032, 4)
    for a in (-1.45, -.75, .75, 1.45):  # 檩条
        zz = float(np.interp(a, o, zr)) - .11
        M.tube("RedLacquer", [F.pt(s0 + .1, a, zz), F.pt(s1 - .1, a, zz)], .07, 8)
    for sg in (-1, 1):
        F.box("RedLacquer", s0, s1, sg * ov - .02, sg * ov + .02, zr[0] - .02, zr[0] + .11)
    for s, d in ((s0, -1), (s1, 1)):  # 两头山面
        for a0, a1, z_0, z_1 in zip(o, o[1:], zr, zr[1:]):
            M.quad("RedLacquer", F.pt(s, a0, z_0 - .10), F.pt(s, a1, z_1 - .10), F.pt(s, a1, z_1 + .16), F.pt(s, a0, z_0 + .16), F.vec(d, 0, 0))


def corridor_bridge():
    x0, x1 = 107.4, 126.2
    d = np.array([1, .0745]) / math.hypot(1, .0745)
    L = (x1 - x0) / d[0]
    F = Frame(q_, (x0, GY(x0)), d, (-d[1], d[0]))
    F.box("Concrete", 0, L, -2.75, 2.75, -.12, .26)
    for s in (0, L):  # 两头一步台阶
        F.box("Curb", *((s - .42, s) if s == 0 else (s, s + .42)), -2.0, 2.0, -.05, .13)
    for s in (6.4, 12.6):
        F.box("Concrete", s - .3, s + .3, -2.4, 2.4, BED, -.42), F.box("Concrete", s - .45, s + .45, -2.65, 2.65, -.42, -.12)
    F.box("SlabWalk", .02, L - .02, -1.34, 1.34, .26, .275, "u")
    for sg in (-1, 1):
        P = [(*F.pt(s, sg * 2.6, 0)[:2], .26) for s in np.linspace(.1, L - .1, 10)]
        rail(P)
    gallery(F, L, "RoofTileGrey", .27)


def green_gallery():
    """廊桥东边、北岸上的绿琉璃瓦长廊。"""
    y0, y1 = 31.5, 55.0
    a, b_ = np.array([bank_x(NORTH, y0) + 5.0, y0]), np.array([bank_x(NORTH, y1) + 5.0, y1])
    d = (b_ - a) / np.linalg.norm(b_ - a)
    L = float(np.linalg.norm(b_ - a))
    F = Frame(q_, a, d, (-d[1], d[0]))
    F.box("SlabWalk", -.8, L + .8, -2.0, 2.0, -.05, .16)
    gallery(F, L, "RoofTileGreen", .16, back=False)


# ---------------------------------------------------------------- 桥北环路
def ring_pts(r, w):
    return np.stack([WC[0] - r * np.cos(w), WC[1] + r * np.sin(w)], 1)


def ring_road():
    w = np.radians(np.linspace(-90, 90, 121))
    col = lambda p, z: np.column_stack([p, np.full(len(p), z)])
    strip("Asphalt", col(ring_pts(R0, w), .070), col(ring_pts(R1, w), .070))
    for sg in (-1, 1):
        ya, yb = WC[1] + sg * R0, WC[1] + sg * R1
        strip("Asphalt", [(WC[0], ya, .070), (246.5, ya, .070)], [(WC[0], yb, .070), (246.5, yb, .070)])
    # 和主路相接的两个圆角
    rf, fil = 7.0, []
    for ye, sg in ((RE, 1), (RW, -1)):
        cy = ye + sg * rf
        cx = WC[0] - math.sqrt((R1 + rf) ** 2 - (cy - WC[1]) ** 2)
        a0 = -sg * math.pi / 2
        a1 = math.atan2(WC[1] - cy, WC[0] - cx)
        t = np.linspace(a0, a1, 15)
        arc = np.stack([cx + rf * np.cos(t), cy + rf * np.sin(t)], 1)
        K = (WC[0] - math.sqrt(R1 ** 2 - (ye - WC[1]) ** 2) + 1.2, ye - sg * .6)
        for p, r in zip(arc, arc[1:]):
            m.tris("Asphalt", np.array([[(*K, .071), (*p, .071), (*r, .071)]]), np.full((1, 3, 3), [0, 0, 1.]), np.array([[(v[1], -v[0]) for v in (K, p, r)]]))
        fil.append((sg, arc, math.atan2(arc[-1][1] - WC[1], WC[0] - arc[-1][0])))
    for sg, arc, wa in fil:
        v = np.linspace(wa, sg * math.pi / 2 if sg > 0 else WEND, 70)  # 西边到体育馆南侧小路的路口为止，后面归 north_site.py
        line = np.vstack([arc, ring_pts(R1, v)[1:], *([[(236.5, WC[1] + R1)]] if sg > 0 else [])])
        t = np.gradient(line, axis=0)
        nn = np.stack([-t[:, 1], t[:, 0]], 1) / np.linalg.norm(t, axis=1)[:, None]
        out = line - np.array(WC)
        if sg > 0:
            out[-1] = (0, sg)
        nn *= np.sign((nn * out).sum(1))[:, None]
        for i in range(len(arc)):  # 圆角处的外侧背向路口
            g = arc[i] - np.array([MIDX, MID])
            nn[i] *= 1 if nn[i] @ g > 0 else -1
        S3 = np.column_stack([nn, 0 * nn[:, 0]])
        o = lambda k, z: np.column_stack([line + nn * k, np.full(len(line), z)])
        nt.curb_line(m, rng, line, nn, .18, -.03, .17)
        strip("LineWhite", o(-.42, .084), o(-.28, .084))
        P = walk(line + nn * .95, 1.0)  # 路外侧一圈低绿篱（P0017）
        for i, (a, b_) in enumerate(zip(P, P[1:])):
            c_ = (a + b_) / 2
            if c_[0] < 143.0 or c_[0] > 235 or sg < 0:  # 西边是草坪直接到路缘（V0001:302）
                continue
            yaw = math.degrees(math.atan2(*(b_ - a)[::-1]))
            put("HedgeA" if i % 2 else "HedgeB", *c_, -.18, yaw, 1.04)
    d = np.degrees(3.0 / 35.8)
    for a in np.arange(-88, 88, 9.0):  # 中间黄虚线、内侧白线
        k = np.radians(np.linspace(a, a + d, 5))
        strip("LineYellow", col(ring_pts(35.73, k), .084), col(ring_pts(35.87, k), .084))
    strip("LineWhite", col(ring_pts(R0 + .25, w), .084), col(ring_pts(R0 + .39, w), .084))
    for sg in (-1, 1):
        for x in np.arange(188, 243, 5.6):
            y = WC[1] + sg * 35.8
            strip("LineYellow", [(x, y - .07, .084), (x + 3, y - .07, .084)], [(x, y + .07, .084), (x + 3, y + .07, .084)])


MIDX, WEND = 135.0, math.radians(-74.3)


# ---------------------------------------------------------------- 绿化
def green():
    inb = lambda x, y: x > bank_x(NORTH, y) + 2.7
    for sg, ya, yb in ((1, -20, 30),):  # 环路和河之间的草地；桥以西的在 north_site.py
        yy = np.linspace(-90, 34, 200)
        bx = np.array([float(bank_x(NORTH, v)) for v in yy])
        aw = lambda x, y: np.minimum.reduce([x - np.interp(y, yy, bx) - 2.7, np.hypot(x - WC[0], y - WC[1]) - R1 - .5, np.maximum(np.maximum(YW - 3.2 - y, y - YE - 3.2), x - 146), WC[0] - x])
        nt.lawn(m, put, rng, 114, 186, ya, yb, .05, away=aw, cell=.6)
    for y in np.arange(-64, 24, 1.0):  # 南岸栏杆后面
        if not YW - 3 < y < YE + 3:
            for k in range(3):
                put("GrassA" if k else "GrassB", bank_x(SOUTH, y) - 1.2 - k * 1.05 - rng.uniform(0, .3), y, 0, None, 1.0)
    for y in np.arange(-13, 104, 6.2):  # 桥以东两岸垂柳
        for line, sg in ((NORTH, 1), (SOUTH, -1)):
            x = bank_x(line, y) + sg * rng.uniform(3.2, 3.9)
            if abs(y - GY(x)) > 4.2 and not (sg > 0 and 30 < y < 57):
                put("WillowA" if rng.random() < .5 else "WillowB", x, y + rng.uniform(-.8, .8), 0, None, rng.uniform(.85, 1.12))
    for y in np.arange(33, 58, 6.4):  # 长廊后面的柳树
        put("WillowA", bank_x(NORTH, y) + 9.8, y, 0, None, rng.uniform(.9, 1.1))
    for i, y in enumerate(np.arange(-55, -118, -8.5)):  # 桥以西北岸小路里侧：小乔木和圆球（V0006、V0001:296）
        x = bank_x(NORTH, y) + 6.9
        put(("TreeB", "TreeD", "TreeB")[i % 3], x, y + rng.uniform(-1.2, 1.2), 0, None, rng.uniform(.36, .52)), put("BallA", x + .8, y - 3.6, 0, None, rng.uniform(.8, 1.2)) if i % 3 == 0 else None
    # 环路东南外侧：大银杏和一片高大的广玉兰（P0017、校庆片 304 秒）
    put("GinkoB", *ring_pts(44.0, np.radians([39.0]))[0], .0, 40), put("GinkoB", *ring_pts(45.5, np.radians([-47.0]))[0], .0, 200)
    for w, r, s in ((34, 47.5, 1.1), (30, 51.5, 1.0), (43, 49.5, 1.12), (38, 53.0, 1.1), (52, 45.2, 1.12), (59, 47.0, 1.2), (66, 45.4, 1.15), (73, 47.2, 1.22), (80, 45.6, 1.1), (62, 51.0, 1.15), (46, 50.5, 1.05), (-58, 46.5, 1.0), (-70, 46.0, 1.08), (-80, 47.5, 1.0)):
        put("TreeA" if int(r * 10) % 3 else "TreeC", *ring_pts(r, np.radians([w]))[0], 0, None, s)
    for w in np.concatenate([np.arange(24, 40, 5.0), np.arange(-40, -23, 5.0)]):
        x, y = ring_pts(43.2, np.radians([w]))[0]
        put("BallA" if rng.random() < .6 else "BallB", x, y, 0, None, rng.uniform(1.0, 1.7))
    for x, y in ((148.0, -5.6), (147.0, -53.0), (139.0, -50.0), (136.0, -10.5)):
        put("TreeE", x, y, 0, None, rng.uniform(.8, 1.0)), put("BallB", x + 1.9, y + 1.0, 0, None, 1.2)
    for _ in range(170):  # 桥头和环路边的落叶
        w = rng.uniform(-1.5, 1.5)
        x, y = ring_pts(R1 - rng.exponential(.5) - .1, np.array([w]))[0]
        put(("LitterA", "LitterB")[int(rng.integers(2))], x, y, .074, None, rng.uniform(.7, 1.2))


EDGE = (RW + .6, RE - .75)

if __name__ == "__main__":
    bridge(), banks(), water(), corridor_bridge(), green_gallery(), ring_road(), green()
    nt.warp(m, tall=False)
    out = nt.dump(ROOT / "generated" / "instances_River.json", INST, 67, nt.relief)
    for M, n in ((m, "River"), (q_, "RiverRails"), (wt, "RiverWater")):
        M.save(ROOT / "generated" / "meshes" / f"SM_{n}.glb")
        print(n, M.count(), sorted(M.d))
    print({k: len(v) for k, v in out.items()})
