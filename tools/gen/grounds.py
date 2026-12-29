"""剩下的光地：先把已经做好的地面、楼、路、水面画成一张占用图，空着的地方铺有起伏的草皮，长草、杂草，有秃斑、踩出来的小路、落叶；
宿舍区的院子、小路、晾衣架、垃圾桶、条凳；全校围墙（砖垛、压顶、返碱、掉皮）和墙外一排树。

院子的样子照卫星图（两排楼中间铺过、楼南面一溜绿篱和树）；围墙没有近照，按常见学校围墙推的。
要在别的模型都生成之后跑。用法：python tools/gen/grounds.py → SM_Grounds.glb、instances_Grounds.json、lamps_Grounds.json
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "gen")]
import ageing as ag  # noqa: E402
import campus_layout as c  # noqa: E402
import natural as nt  # noqa: E402
from check_zfight import DIR, load  # noqa: E402
from meshkit import Frame, Mesh  # noqa: E402

rng, m, INST, LAMPS = np.random.default_rng(4242), Mesh(), {}, []
F = Frame(m, (0, 0), (1, 0), (0, 1))
A0, RES = math.radians(3.0), .5
GX0, GY0, NX, NY = -112, -214, 1660, 780       # 占用图：左下角和格数（半米一格）
from g3 import KEEP as KEEP_G3  # noqa: E402
from north_gate import KEEP as KEEP_N  # noqa: E402

KEEP = tuple(KEEP_G3) + tuple(KEEP_N)


def loc(p):
    x, y = (1524 - p[1]) * .602, (p[0] - 500) * .602
    return x * math.cos(A0) + y * math.sin(A0), -x * math.sin(A0) + y * math.cos(A0)


def put(kind, x, y, z=0.0, yaw=None, s=1.0):
    INST.setdefault(kind, []).append((x, y, z, rng.uniform(0, 360) if yaw is None else yaw, s))


def flat(mat, x0, x1, y0, y1, z):
    m.quad(mat, (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), (0, 0, 1))


BOUND = np.array([loc(p) for p in c.BOUNDARY])
px = lambda P: np.round((np.asarray(P, float) - [GX0, GY0]) / RES * 16).astype(np.int32)[..., ::-1]  # noqa: E731  (行=x, 列=y)


def fill(img, P):
    cv2.fillPoly(img, [px(P)], 255, shift=4)


def occupied():
    """已经有东西的地方。白模里还留着的楼、路、水面也算。"""
    img = np.zeros((NX, NY), np.uint8)
    for f in sorted(DIR.glob("SM_*.glb")):
        n = f.stem[3:]
        if n in ("Skyline", "Trunks", "Grounds") or n not in SITE:
            continue
        for mat, t in load(f):
            nz = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 2]
            k = (np.abs(nz) > 1e-4) & (t[:, :, 2].max(1) < 1.6)
            for q in px(t[k][:, :, :2]):
                cv2.fillConvexPoly(img, q, 255, shift=4)
    for t in c.ground_buildings():
        fill(img, [loc(p) for p in t[2]])
    for t in list(c.SURFACES) + [q for q in c.STRUCTURES if q[3] < 1]:
        if t[0] not in c.DETAILED or t[0].startswith("Water"):
            fill(img, [loc(p) for p in t[2]])
    for _, q in c.PONDS:
        fill(img, [loc(p) for p in q])
    fill(img, [loc(p) for p in c.RIVER])
    return img


SITE = {"Shops", "History", "G3", "NorthMisc", "NorthGate", "TrackN", "Ponds", "PondN", "DormS", "DormM", "DormN", "DormU", "Sports", "Tech", "Canteen", "Gym", "NorthSite", "SouthSite", "River", "RiverRails", "RiverGarden", "SmallHall", "Wenchang", "Wenyan", "Wensheng", "TeachRows", "TeachCentre", "GateSouth"}


# ---------------------------------------------------------------- 宿舍院子
ROWS = [(254.9, 265.8), (292.3, 303.2), (329.2, 340.1)]
COLS = [(-46.0, -12.3), (-.8, 32.9), (45.0, 78.7)]
HARD = []          # (x0, x1, y0, y1)


def slab(x0, x1, y0, y1, mat="OldConcrete", z=.055, joint=4.0):
    """一块水泥地：一格格切缝，裂了、补过、缝里长草。"""
    HARD.append((x0, x1, y0, y1))
    F.box(mat, x0, x1, y0, y1, -.12, z, "u", .008)
    ok = lambda x, y: x0 + .05 < x < x1 - .05 and y0 + .05 < y < y1 - .05  # noqa: E731
    for ax, a, b in ((0, x0, x1), (1, y0, y1)):
        for q in np.arange(a + joint * rng.uniform(.5, 1), b - .5, joint):
            flat("Tar", *((q, q + .012, y0, y1) if ax == 0 else (x0, x1, q, q + .012)), z + .0065)
            for _ in range(int((y1 - y0 if ax == 0 else x1 - x0) / 7)):
                if rng.random() < .55:
                    u = rng.uniform(0, 1)
                    put("WeedA" if rng.random() < .4 else "GrassC", *((q, y0 + (y1 - y0) * u) if ax == 0 else (x0 + (x1 - x0) * u, q)), z - .01, None, rng.uniform(.18, .5))
    A = (x1 - x0) * (y1 - y0)
    for _ in range(rng.poisson(A / 28)):
        ag.crack(m, rng, rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(0, 6.3), rng.uniform(.8, 3.6), z + .0130, ok, .5, .005)
    for _ in range(rng.poisson(A / 30)):
        r = min(rng.uniform(.2, .9), (x1 - x0) / 2.6, (y1 - y0) / 2.6)
        ag.stain(m, rng, str(rng.choice(["Silt", "OldConcreteD", "DormGableD"])), rng.uniform(x0 + r, x1 - r), rng.uniform(y0 + r, y1 - r), r * .7, z + .0100, rng.uniform(.4, .9), rng.uniform(0, 3))
    for _ in range(rng.poisson(A / 150)):
        x, y, lx, ly = rng.uniform(x0 + 1, x1 - 1), rng.uniform(y0 + 1, y1 - 1), rng.uniform(.6, 1.7), rng.uniform(.6, 1.7)
        if ok(x - lx, y - ly) and ok(x + lx, y + ly):
            flat("Mortar", x - lx / 2, x + lx / 2, y - ly / 2, y + ly / 2, z + .0165)
    for _ in range(int(A / 12)):
        if rng.random() < .5:
            put("LitterA" if rng.random() < .5 else "LitterB", rng.uniform(x0, x1), rng.uniform(y0, y1), z + .005, None, rng.uniform(.4, .9))


def dry_rack(x, y, L, along=1):
    """院子里的晾衣架：两根水泥立柱顶着角铁横担，拉几根铁丝，挂着被子床单。"""
    G = Frame(m, (x, y), (0, 1) if along else (1, 0), (1, 0) if along else (0, 1))
    n = max(1, round(L / 5))
    for i in range(n + 1):
        s = L * i / n
        p = G.pt(s, 0, 0)
        m.cyl("SteelGrey", p[0], p[1], .038, 0, 1.95, n=10), m.tube("Rust", [G.pt(s, -.7, 1.95), G.pt(s, .7, 1.95)], .024, 6), nt.blob(m, rng, "Mortar", p[0], p[1], .17, .075, 12)
    import dorm
    dorm.m, dorm.rng = m, rng
    for o in (-.6, -.2, .2, .6):
        for i in range(n):
            if rng.random() < .5:
                dorm.laundry(G, L * i / n + .3, L * (i + 1) / n - .3, 1.93, o, int(rng.integers(1, 5)))
            else:
                m.tube("Steel", [G.pt(L * i / n, o, 1.95), G.pt(L * (i + .5) / n, o, 1.90), G.pt(L * (i + 1) / n, o, 1.95)], .003, 3)


def bins(x, y, d):
    """一排带轮子的塑料垃圾桶。"""
    for i in range(int(rng.integers(3, 6))):
        a = y + i * .66 + rng.normal(0, .03)
        mat = str(rng.choice(["FlaskGreen", "PoleBlue", "ClothRed", "ClothGrey"], p=[.4, .3, .1, .2]))
        q = np.array([[-.24, -.26], [.24, -.26], [.24, .26], [-.24, .26]])
        k = rng.normal(0, .05)
        T = lambda s, z: [(x + s * (u * math.cos(k) - v * math.sin(k)), a + s * (u * math.sin(k) + v * math.cos(k)), z) for u, v in q]  # noqa: E731
        lo, hi, ld = T(.8, .14), T(1.0, .98), T(1.08, 1.04)
        for j in range(4):
            e = (j + 1) % 4
            nx, ny = (lo[j][0] + lo[e][0]) / 2 - x, (lo[j][1] + lo[e][1]) / 2 - a
            m.quad(mat, lo[j], lo[e], hi[e], hi[j], (nx, ny, -.1)), m.quad(mat, hi[j], hi[e], ld[e], ld[j], (nx, ny, 0))
        m.quad(mat, *ld, (0, 0, 1)), F.box("Dark", x - d * .2 - .03, x - d * .2 + .03, a - .24, a + .24, 0, .2, "", 0)


def bench(x, y, along):
    G = Frame(m, (x, y), (0, 1) if along else (1, 0), (1, 0) if along else (0, 1))
    for s in (-.6, .6):
        G.box("OldConcrete", s - .06, s + .06, -.2, .2, 0, .41, "b", .01)
    for j in range(4):
        G.box("BoardWood", -.85, .85, -.22 + j * .115, -.12 + j * .115, .41, .445, "", .006)


ZP = .11                                            # 花砖面，和食堂对面的广场一个高度
COURTS = [(275.0, 283.0, 81.2), (313.0, 321.0, 79.0)]       # 两排楼中间的花砖大路：x 从、到，东头到哪
LANES = [(-9.6, -3.4), (36.0, 42.2), (81.2, 87.4)]            # 南北向的小路（y 从、到），右边那栋的大门开在路上
GABLES = [(254.9, -46.0), (292.3, -44.8), (329.2, -44.9), (255.6, -.8), (292.7, -.2), (329.6, 0.0), (255.9, 45.0), (293.6, 44.8), (330.0, 45.1)]


def red_curb(x0, y0, x1, y1, w=.13, h=.17):
    """花坛的红砖边：一块块六十厘米的预制条，碰得缺角、褪色、高低差一点。"""
    L = math.hypot(x1 - x0, y1 - y0)
    if L < .2:
        return
    G = Frame(m, (x0, y0), ((x1 - x0) / L, (y1 - y0) / L), (-(y1 - y0) / L, (x1 - x0) / L))
    s = 0.0
    while s < L - .05:
        e = min(L, s + .60 + rng.normal(0, .01))
        d, o = rng.normal(0, .004), rng.normal(0, .004)
        if rng.random() > .012:
            G.box("BedRed" if rng.random() < .72 else "BedRedD", s + .003, e - .003, -w / 2 + o, w / 2 + o, -.05, ZP + h + d, "", .012)
        s = e


def bed(x0, x1, y0, y1):
    """一块花坛：四周红边，里面的土比路面高一点，草漫到红砖边上。"""
    HARD.append((x0, x1, y0, y1))
    nt.lawn(m, put, rng, x0 + .05, x1 - .05, y0 + .05, y1 - .05, ZP + .035, dens=1.35, weeds=.22, cell=.5)
    for a in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
        red_curb(*a)


def pave(x0, x1, y0, y1, off=(0, 0), skip=None):
    HARD.append((x0, x1, y0, y1))
    nt.relief_yard(m, put, rng, x0, x1, y0, y1, ZP, nt.plaid(4, 1, True, off), skip=skip)


def lamp2(x, y, a):
    """院子里的白杆双臂灯，杆子中间挂个黑盒子（2022 图文，宿舍院子）。a 是灯臂朝向。"""
    tx, ty = rng.normal(0, .008, 2)
    P = lambda h, d=0.0: (x + tx * h + d * math.cos(a), y + ty * h + d * math.sin(a), h)  # noqa: E731
    F.box("Mortar", x - .2, x + .2, y - .2, y + .2, -.05, .17, "u", .02), m.tube("PaintWhite", [P(.1), P(2.4), P(4.7)], [.055, .050, .038], 12)
    F.box("Dark", x - .07, x + .07, y - .07, y + .07, 2.95, 3.25, "", .01)
    for sg in (-1, 1):
        m.tube("PaintWhite", [P(4.15), P(4.55, sg * .6), P(4.72, sg * 1.25)], .022, 7)
        p, q = P(4.72, sg * 1.18), P(4.78, sg * 1.75)
        m.tube("SteelWhite", [p, q], .055, 8), m.tube("Lamp", [(p[0], p[1], p[2] - .03), (q[0], q[1], q[2] - .03)], .040, 8)
        LAMPS.append((q[0], q[1], 4.6, 11, .4))


def steel_bin(x, y, a):
    """不锈钢分类垃圾桶：弧形顶、两个投口、贴着白标签（6 号楼门前）。"""
    G = Frame(m, (x, y), (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a)))
    for s0, s1 in ((-.62, -.10), (.10, .62)):
        G.box("BinSteel", s0, s1, -.21, .21, ZP + .04, ZP + .80, "", .012), G.box("Dark", s0 + .08, s1 - .08, .205, .213, ZP + .62, ZP + .75, "b", 0), G.box("PaintWhite", s0 + .13, s1 - .13, .211, .214, ZP + .20, ZP + .44, "b", 0), G.box("FlaskGreen" if s0 < 0 else "Red", s0 + .18, s1 - .18, .2145, .2155, ZP + .25, ZP + .39, "b", 0)
    G.box("BinSteel", -.10, .10, -.15, .15, ZP + .04, ZP + .92, "", .01)
    for sg in (-1, 1):
        G.box("BinSteel", sg * .60 - .02, sg * .60 + .02, -.18, .18, ZP + .78, ZP + 1.0, "", .004)
    t = np.linspace(-1, 1, 9)
    g = np.array([[G.pt(s, .30 * u, ZP + 1.07 - .10 * u * u) for u in t] for s in (-.70, .70)])
    n_ = np.array([[G.vec(0, .5 * u, 1) for u in t]] * 2, float)
    n_ /= np.linalg.norm(n_, axis=2)[..., None]
    m.grid("BinSteel", g, n_, np.zeros((2, 9, 2))), m.grid("BinSteel", g - [0, 0, .015], -n_, np.zeros((2, 9, 2)))


def bike_shed(x0, x1, y0, y1):
    """大门北边的蓝铁皮弧顶车棚，停满电动车（2 号楼、6 号楼照片左边都有，俯拍也看得见）。"""
    import tech
    tech.m, tech.rng = m, rng
    HARD.append((x0 - .3, x1 + .3, y0 - .3, y1 + .3))
    F.box("OldConcrete", x0 - .3, x1 + .3, y0 - .3, y1 + .3, -.15, ZP - .02, "u", .02)
    f = lambda x: 2.25 + .85 * math.sin(math.pi * (x - x0 + .3) / (x1 - x0 + .6))  # noqa: E731
    xs = np.linspace(x0 - .3, x1 + .3, 17)
    for y in np.linspace(y0 + .1, y1 - .1, max(3, round((y1 - y0) / 3))):
        for x in (x0 + .1, x1 - .1):
            m.tube("PoleBlue", [(x + rng.normal(0, .02), y, ZP - .03), (x, y, f(x))], .042, 10)
        m.tube("PoleBlue", [(x, y, f(x) - .05) for x in xs], .026, 6), m.tube("PoleBlue", [(x0 + .1, y, f(x0) + .1), (x1 - .1, y, f(x1) + .1)], .018, 5)
        for x in np.linspace(x0 + 1.0, x1 - 1.0, 3):
            m.tube("PoleBlue", [(x, y, f(x0) + .1), (x, y, f(x) - .05)], .011, 5)
    y = y0 - .25
    while y < y1 + .2:
        ys = np.linspace(y, y + .92, 13)
        lift = rng.normal(0, .010)
        g = np.array([[(x, q, f(x) + lift * abs(x - xs[8]) + .011 * math.cos((q - y) * 2 * math.pi / .15)) for q in ys] for x in xs])
        k = np.gradient(np.array([f(x) for x in xs]), xs)
        N3 = np.array([[(-e, .45 * math.sin((q - y) * 2 * math.pi / .15), 1) for q in ys] for e in k])
        N3 /= np.linalg.norm(N3, axis=2)[..., None]
        m.grid(str(rng.choice(["RoofBlueSheet", "RoofBlueSheetB"], p=[.7, .3])), g, N3, g[..., :2]), m.grid("RoofUnder", g - [0, 0, .008], -N3, g[..., :2])
        y += .90
    for x, a in ((x0 + .95, 0.0), (x1 - .95, math.pi)):
        y = y0 + .6
        while y < y1 - .4:
            if rng.random() < .82:
                tech.bike(x + rng.normal(0, .10), y, a + rng.normal(0, .10), str(rng.choice(["ClothRed", "UniBlue", "PaintWhite", "Dark", "ClothGrey", "FlaskGreen", "ClothPink"])), rng.random() < .75)
            y += rng.uniform(.55, .85)


def yards():
    """宿舍院子（2022-08 图文 E4、A5，全校俯拍 4y8qta、bjgdd6）：两排楼中间一条八米宽的花砖路，两边红边花坛，绿篱、垂枝槐、合欢、香樟；楼与楼之间花砖小路。"""
    for x0, x1, ye in COURTS:
        pave(x0, x1, -46.6 if x0 < 300 else -60.0, ye)
    cx = [(a, b) for a, b, _ in COURTS]
    inside = lambda x, y: any(a < x < b for a, b in cx)  # noqa: E731
    for k, (y0, y1) in enumerate(LANES):
        segs = ((251.4, cx[0][0]), (cx[0][1], cx[1][0]), (cx[1][1], 343.0)) if k < 2 else ((257.0, cx[0][0]), (cx[0][1], 306.5))
        for a, b in segs:
            pave(a, b, y0, y1)
    doors = []
    for xa, ya in GABLES:                                # 大门前接到路上的一块
        w = 0 if ya < -40 else 1
        if w:
            y0 = LANES[0][1] if ya < 20 else LANES[1][1]
            pave(xa + 2.55, xa + 6.55, y0, ya - 1.3)
        doors.append((xa, ya, w))
    xb = [(265.8, 275.0, 283.0, 292.3), (303.2, 313.0, 321.0, 329.2)]
    cols = [(-46.6, LANES[0][0]), (LANES[0][1], LANES[1][0]), (LANES[1][1], LANES[2][0])]
    for s0, p0, p1, n0 in xb:
        for y0, y1 in cols:
            for side in (0, 1):                          # 路南、路北各一块花坛
                a, b, e, sg = (s0 + .85, p0, p0, -1) if side == 0 else (p1, n0 - .85, p1, 1)
                bed(a + .07, b - .07, y0 + .07, y1 - .07)
                y = y0 + rng.uniform(2.2, 3.4)
                last = None
                while y < y1 - 2.0:                      # 沿路一排：垂枝槐和一截截绿篱、花灌木
                    k = rng.random()
                    if k < .62 or last == "H":
                        put(str(rng.choice(["UmbA", "UmbB", "UmbC"])), e + sg * rng.uniform(1.5, 2.2), y, .12, None, rng.uniform(.85, 1.15))
                        last, y = "U", y + rng.uniform(4.4, 6.4)
                    else:
                        L = min(rng.uniform(4.5, 8.0), y1 - 1.2 - y)
                        if L > 1.6:
                            nt.hedge(m, put, rng, e + sg * 1.3, y, e + sg * 1.3, y + L, .13, rng.uniform(.9, 1.3), rng.uniform(.70, .95), red=rng.random() < .18)
                        last, y = "H", y + L + rng.uniform(1.8, 2.6)
                y = y0 + rng.uniform(2.5, 4.5)
                while y < y1 - 2.5:                      # 靠楼一排大树
                    put(str(rng.choice(["FeatherB", "CampA", "CampB", "TreeB", "RoundB"], p=[.30, .22, .16, .16, .16])), e + sg * rng.uniform(5.0, 6.6), y, .10, None, rng.uniform(.72, .98))
                    y += rng.uniform(6.0, 9.0)
                for _ in range(int((y1 - y0) / 4)):      # 球、矮灌木、零星杂树
                    put(str(rng.choice(["BallA", "BallC", "BallG", "OsmanthusB", "BallB"], p=[.3, .2, .2, .2, .1])), e + sg * rng.uniform(2.9, 5.0), rng.uniform(y0 + 1.2, y1 - 1.2), .11, None, rng.uniform(.6, 1.05))
    for xa, ya in GABLES:                                # 山墙根的小花坛：大门两边
        if ya < -40:
            continue                                     # 西头一排在广场边上，north_site.py 里做
        y0 = LANES[0][1] if ya < 20 else LANES[1][1]
        for a, b in ((xa + .1, xa + 2.42), (xa + 6.68, xa + 10.8)):
            bed(a, b, y0 + .07, ya - .15)
            if a > xa + 5:
                nt.hedge(m, put, rng, a + .5, y0 + .75, b - .4, y0 + .75, .13, 1.0, 1.05)
            else:
                put(str(rng.choice(["TreeE", "RoundB", "OsmanthusB"])), (a + b) / 2, (y0 + ya) / 2 - .1, .10, None, rng.uniform(.5, .7))
    bike_shed(304.4, 308.6, -45.5, -30.5), bike_shed(304.6, 308.8, 1.5, 15.0)
    for y in (-38, -20, 8, 26, 52, 70):                   # 路灯，靠路边隔着站
        for k, (a, b) in enumerate(cx):
            lamp2(a - .55 if (y // 10 + k) % 2 else b + .55, y + rng.uniform(-1, 1), rng.uniform(1.2, 1.9))
    for a, b in cx:
        for y in (-10.6, -2.3, 35.0, 43.3):
            for x, r in ((a - .55, 0), (b + .55, math.pi)):
                if rng.random() < .62:
                    steel_bin(x, y, r)
    for k in range(4):                                   # 井盖
        a, b = cx[k % 2]
        ag.manhole(m, rng, F, rng.uniform(a + 1.5, b - 1.5), (-30, -15, 20, 60)[k], ZP + .010)
    dry_rack(287.5, -41.0, 5)                            # 树底下拉的晾衣绳（石牛那张照片左边）
    for ya, yb in COLS:                                  # 最南一排楼的南面：绿篱、球、树
        xa = ROWS[0][0]
        for y in np.arange(ya + 1.0, yb - 1, 8.4):
            nt.hedge(m, put, rng, xa - 4.6, y, xa - 4.6, y + 7.4, .02, .7, .62)
        for y in np.arange(ya + 1.6, yb, 3.1):
            if rng.random() < .75:
                put("BallA" if rng.random() < .7 else "BallB", xa - 2.5 + rng.uniform(-.4, .4), y + rng.uniform(-.5, .5), 0, None, rng.uniform(.6, 1.1))
        for y in np.arange(ya + 2.2, yb - 1, 5.6):
            if rng.random() < .8:
                put(str(rng.choice(["TreeA", "TreeB", "CampB", "TreeE", "TreeP"])), xa - 3.4 + rng.uniform(-.6, .6), y + rng.uniform(-.8, .8), 0, None, rng.uniform(.62, .95))


# ---------------------------------------------------------------- 围墙
GAPS = [((-114, -30), 40), ((353, -150), 13)]      # 南门、西门
NG = (9.9, 31.0)                                    # 北门占住的一段，墙从两边门卫室接出去


def wall():
    """白墙带砖垛、灰压顶，根上一截灰；隔一段换成铁栅栏。旧得起皮、淌水、爬藤。"""
    P = np.vstack([BOUND, BOUND[:1]])
    cen = BOUND.mean(0)
    k = 0
    E = list(zip(P, P[1:]))
    a, b = E[0]                                      # 第一条边是北墙，在门口断开
    at = lambda y: a + (b - a) * (y - a[1]) / (b[1] - a[1])  # noqa: E731
    for a, b in [(a, at(NG[0])), (at(NG[1]), b)] + E[1:]:
        L = math.dist(a, b)
        o = np.array([-(b - a)[1], (b - a)[0]]) / L
        if o @ (cen - a) < 0:
            o = -o
        n = max(1, round(L / 3.9))
        for i in range(n):
            q0, q1 = a + (b - a) * i / n, a + (b - a) * (i + 1) / n
            md, w = (q0 + q1) / 2, L / n
            if any(math.dist(md, g) < r for g, r in GAPS):
                continue
            k += 1
            I, O = Frame(m, q0, q1 - q0, o), Frame(m, q1, q0 - q1, -o)
            rail = (k // 9) % 3 == 1
            h = .62 if rail else 2.35 + .02 * math.sin(k)
            for G in (I, O):
                G.box("StandWhite", 0, w, 0, .12, -.3, h, "bu", .006)
                if G is I:
                    ag.weather(Frame(m, G.pt(0, .12, 0)[:2], G.a, G.o), rng, .25, w - .25, .0, h - .01, (), 0, "DormGableD", "DormCreamN", "GreyBrick" if rng.random() < .3 else "Mortar", 1.7)
                    G.box("DormGableD", .2, w - .2, .12, .135, -.1, .28 + .03 * math.sin(k * 1.7), "b", .004)
            I.box("OldConcrete", -.02, w + .02, -.19, .19, h, h + .09, "", .012)
            I.box("BrickPink", -.21, .21, -.21, .21, -.3, 2.62, "u", .012), I.box("OldConcrete", -.27, .27, -.27, .27, 2.62, 2.72, "", .015)
            ag.weather(Frame(m, I.pt(0, .21, 0)[:2], I.a, I.o), rng, -.2, .2, 0, 2.6, (), 0, "BrickPinkD", None, "Mortar", 1.5, cracks=False)
            if rail:
                for z in (.85, 2.25):
                    I.box("DoorIron" if k % 2 else "Dark", .2, w - .2, -.02, .02, z, z + .04, "", 0)
                for s in np.arange(.32, w - .25, .135):
                    I.box("Dark", s - .009, s + .009, -.009, .009, h + .08, 2.42, "bu", 0)
                    p = I.pt(s, 0, 0)
                    m.cyl("Dark", p[0], p[1], .017, 2.42, 2.52, r1=.001, n=5)
            for _ in range(5):     # 墙根的草
                p = I.pt(rng.uniform(.2, w - .2), .12 + abs(rng.normal(.1, .12)), 0)
                put(str(rng.choice(["GrassA", "GrassC", "WeedA", "WeedB"], p=[.3, .3, .25, .15])), p[0], p[1], 0, None, rng.uniform(.6, 1.3))
            if not rail and rng.random() < .10:
                p = I.pt(w / 2, .15, 0)
                put("IvyA" if rng.random() < .5 else "IvyB", p[0], p[1], .0, math.degrees(math.atan2(I.o[1], I.o[0])) - 90, rng.uniform(.8, 1.1))
            if (k % 2 == 0 or rng.random() < .3) and md[0] < 660:       # 墙外的树；北墙外是人行道，树在 north_gate.py
                p = O.pt(w / 2 + rng.uniform(-1, 1), rng.uniform(3, 8), 0)
                put(str(rng.choice(["TreeA", "TreeB", "TreeC", "TreeD"])), p[0], p[1], -.05, None, rng.uniform(.95, 1.5))


# ---------------------------------------------------------------- 草地
def lawns():
    HARD.extend([(664, 702, 8, 33), (338, 357, -156, -146)])      # 校门口不长草不种树
    occ = occupied()
    for x0, x1, y0, y1 in HARD:
        fill(occ, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    ins = np.zeros_like(occ)
    fill(ins, BOUND)
    free = ((ins > 0) & (occ == 0)).astype(np.uint8)
    free = cv2.morphologyEx(free, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    D = cv2.distanceTransform(free, cv2.DIST_L2, 5) * RES
    cv2.imwrite(str(ROOT / "generated" / "cmp" / "free.png"), np.flipud(np.minimum(D * 25, 255).astype(np.uint8)))
    print("空地", int(free.sum() * RES ** 2), "平方米")
    # 草皮：两格（1 米）一个点，只要四角都空着
    s = 2
    f, d = free[::s, ::s], D[::s, ::s]
    gx, gy = np.meshgrid(GX0 + np.arange(f.shape[0]) * RES * s + RES / 2, GY0 + np.arange(f.shape[1]) * RES * s + RES / 2, indexing="ij")
    g = lambda x, y: .06 * nt.noise(x, y, 7, 91) + .05 * nt.noise(x, y, 19, 92) + .015 * nt.noise(x, y, 2.4, 93)  # noqa: E731
    H = np.where(f > 0, .012 + nt.fade(d, .5, 3.0) * np.maximum(.05 + g(gx, gy), .004), .004)
    H = np.where(d < .8, -.014, H)                         # 边缘埋进底下的大地面，不留两三厘米的台阶（近看是一条黑线）
    nx, ny = -np.gradient(H, axis=0) / (RES * s), -np.gradient(H, axis=1) / (RES * s)
    N = np.dstack([nx, ny, np.ones_like(nx)])
    N /= np.linalg.norm(N, axis=2)[..., None]
    P = np.dstack([gx, gy, H])
    ok = (f[:-1, :-1] > 0) & (f[1:, :-1] > 0) & (f[1:, 1:] > 0) & (f[:-1, 1:] > 0)
    t = lambda a: np.stack([a[:-1, :-1], a[1:, :-1], a[1:, 1:], a[:-1, 1:]], 2)[ok][:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3, a.shape[-1])  # noqa: E731
    pad = np.pad(ok, 1)
    rim = ~(pad[:-1, :-1] & pad[1:, :-1] & pad[1:, 1:] & pad[:-1, 1:])      # 最外一圈一定要埋下去，不然边上翘着一条黑线
    P[..., 2] = np.where(rim, -.03, P[..., 2])
    m.tris("Ground", t(P), t(N), t(np.dstack([gy, -gx])))

    def at(x, y):
        i, j = int((x - GX0) / RES), int((y - GY0) / RES)
        return (D[i, j], bool(free[i, j])) if 0 <= i < NX and 0 <= j < NY else (0, False)
    hz = lambda x, y, d_: .012 + float(nt.fade(d_, .5, 3.0)) * max(.05 + float(g(x, y)), .004)  # noqa: E731
    ii, jj = np.nonzero(free)
    A = len(ii) * RES ** 2
    n = int(A * .42)
    pick = rng.integers(0, len(ii), n)
    X, Y, DD = GX0 + (ii[pick] + rng.random(n)) * RES, GY0 + (jj[pick] + rng.random(n)) * RES, D[ii[pick], jj[pick]]
    lush = .5 + .42 * nt.noise(X, Y, 5.5, 31) + .25 * nt.noise(X, Y, 1.7, 32)
    for x, y, q, l in zip(X, Y, DD, lush):
        if rng.random() > .45 + .7 * l + (.35 if q < 1.0 else 0):       # 贴着墙根、路边剪不到，草反而密
            continue
        z, tall = hz(x, y, q), 1.25 if q < .8 else 1.0
        put("GrassC" if l < .33 or rng.random() < .1 else "GrassA" if rng.random() < .5 else "GrassB", x, y, z, None, [rng.uniform(.9, 1.45), rng.uniform(.9, 1.45), float(np.clip((.55 + .7 * l + rng.normal(0, .13)) * tall, .4, 1.6))])
        if rng.random() < (.16 if l > .6 else .06):
            put("WeedA" if rng.random() < .6 else "WeedB", x + .3, y, z, None, rng.uniform(.5, 1.3))
    for _ in range(int(A / 55)):        # 秃斑、一堆落叶
        i = rng.integers(0, len(ii))
        x, y, q = GX0 + ii[i] * RES, GY0 + jj[i] * RES, D[ii[i], jj[i]]
        if q > 1.0:
            r = min(rng.uniform(.3, 1.2), q - .5)
            if rng.random() < .55:
                nt.blob(m, rng, "SoilDry", x, y, r, hz(x, y, q) + .026, h=lambda a, b, x=x, y=y: hz(a, b, at(a, b)[0]) - hz(x, y, at(x, y)[0]))
            for _ in range(3):
                put("LitterA" if rng.random() < .5 else "LitterB", x + rng.normal(0, .6), y + rng.normal(0, .6), hz(x, y, q) + .02, None, rng.uniform(.5, 1.0))
    # 空旷的地方补树和灌木：离已经种下的树远一点
    old = [(q[0], q[1]) for f_ in (ROOT / "generated").glob("instances*.json") if f_.stem not in ("instances_Grounds", "instances_Roots") for k, v in json.loads(f_.read_text()).items() if k.startswith(("Tree", "Cherry", "Willow", "Cedar", "Ginkgo", "Deodar", "Palm")) for q in v]
    ox, oy = c.to_world([(500, 1524)])[0]
    W2 = np.array(old, float) / 100 - np.array([ox, oy]) / 100
    T = [((x * math.cos(A0) + y * math.sin(A0)), (-x * math.sin(A0) + y * math.cos(A0))) for x, y in W2] + [(p[0], p[1]) for k, v in INST.items() if k.startswith("Tree") for p in v]
    grid = {}
    for x, y in T:
        grid.setdefault((int(x // 6), int(y // 6)), []).append((x, y))
    n = 0
    for _ in range(16000):
        i = rng.integers(0, len(ii))
        x, y, q = GX0 + ii[i] * RES, GY0 + jj[i] * RES, D[ii[i], jj[i]]
        if any(a <= x <= b and c_ <= y <= d for a, b, c_, d in KEEP):    # 高三楼广场两边的树已经照航拍摆好
            continue
        if q < 2.2 or x > 700 or nt.noise(np.array(x), np.array(y), 24, 95) < -.25:
            continue
        if any(math.hypot(x - a, y - b) < 5.6 for u in (-1, 0, 1) for v in (-1, 0, 1) for a, b in grid.get((int(x // 6) + u, int(y // 6) + v), ())):
            continue
        grid.setdefault((int(x // 6), int(y // 6)), []).append((x, y))
        put(str(rng.choice(["TreeA", "TreeB", "TreeC", "TreeD", "TreeP", "TreeE"], p=[.24, .24, .16, .22, .08, .06])), x, y, 0, None, rng.uniform(.75, 1.25))
        n += 1
        if n >= 1000:
            break
    print("补树", n)


if __name__ == "__main__":
    yards(), wall(), lawns()
    out = nt.dump(ROOT / "generated" / "instances_Grounds.json", INST, 977, None)
    ox, oy = c.to_world([(500, 1524)])[0]
    (ROOT / "generated" / "lamps_Grounds.json").write_text(json.dumps([[float(ox + (x * math.cos(A0) - y * math.sin(A0)) * 100), float(oy + (x * math.sin(A0) + y * math.cos(A0)) * 100), z * 100, r * 100, k] for x, y, z, r, k in LAMPS]))
    m.save(ROOT / "generated" / "meshes" / "SM_Grounds.glb")
    print("地面", m.count(), sorted(m.d), {k: len(v) for k, v in sorted(out.items())})
