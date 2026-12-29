"""校外的一圈：近处的住宅楼、沿街铺面、树林、红瓦村子、远处的高楼，还有大地。只看不进，没有碰撞。

北边徐福路对面的沿街铺面和一排排红瓦房照抖音航拍量的位置；别处照校庆片 V0001:196（东）、221 和 283（西）、584（东南）的大致分布摆，具体哪栋在哪是随机的。
用法：python tools/gen/skyline.py → SM_Skyline.glb。本地坐标（米）：x 北、y 东。
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "gen")]
import natural as nt  # noqa: E402
from meshkit import Frame, Mesh  # noqa: E402

rng, m = np.random.default_rng(1907), Mesh()
X0, X1, Y0, Y1 = -128, 716, -216, 178      # 校园地面的范围，外面才放东西
taken = []


def free(x, y, r):
    if in_town(x, y, r + 2) or 680 - r < x < 712 + r and abs(y) < 640 or X0 - r < x < X1 + r and Y0 - r < y < Y1 + r or any(math.hypot(x - a, y - b) < r + q for a, b, q in taken):
        return False
    taken.append((x, y, r))
    return True


def flats(x, y, L, fl, mat, gable=False, a=0.0, D=12.5, detail=True):
    """一栋板楼：长边东西向，南面一列列阳台，北面楼梯间，平顶或者带老虎窗的坡顶。"""
    h, c, s = fl * 2.95 + .6, math.cos(a), math.sin(a)
    # 正面朝南（-x）：along 沿 +y
    S = Frame(m, (x - D / 2 * c + L / 2 * s, y - D / 2 * s - L / 2 * c), (-s, c), (-c, -s))
    S.box(mat, 0, L, -D, 0, -1, h, "tu", 0)
    n = max(2, round(L / 6.6))
    if detail:
        for i in range(n):
            u = L * (i + .5) / n
            for f in range(fl):   # 阳台：栏板，一半封了玻璃
                z = f * 2.95 + .6
                S.box("CityTrim", u - 1.55, u + 1.55, 0, 1.25, z - .1, z + 1.0, "b", 0)
                if rng.random() < .62:
                    S.box("SkyGlass", u - 1.5, u + 1.5, 0, 1.2, z + 1.0, z + 2.7, "btu", 0)
            if fl < 12:
                S.box("CityTrim", u - 1.6, u + 1.6, 0, 1.3, h - .5, h - .3, "", 0)
        N = Frame(m, (x + D / 2 * c - L / 2 * s, y + D / 2 * s + L / 2 * c), (s, -c), (c, s))
        for i in range(max(1, n // 2)):
            u = L * (i + .5) / max(1, n // 2)
            N.box(mat, u - 1.5, u + 1.5, 0, 1.0, 0, h + 1.6, "b", 0)
    if gable:
        r = 3.1
        for k in (0, 1):
            m.quad("CityRoof", S.pt(-.6, .8 if k == 0 else -D - .8, h - .1), S.pt(L + .6, .8 if k == 0 else -D - .8, h - .1), S.pt(L + .6, -D / 2, h + r), S.pt(-.6, -D / 2, h + r), S.vec(0, .45 if k == 0 else -.45, 1))
        for u, g in ((0, -1), (L, 1)):
            t = np.array([[S.pt(u, 0, h - .1), S.pt(u, -D, h - .1), S.pt(u, -D / 2, h + r - .1)]])
            m.tris("CityTrim", t, np.full((1, 3, 3), S.vec(g, 0, 0)), t[..., :2])
        for i in range(n):   # 白色三角老虎窗（V0001:196）
            u = L * (i + .5) / n
            S.box("CityTrim", u - 1.5, u + 1.5, -D / 2 + 1, .3, h, h + 1.5, "bu", 0)
            for g in (0, 1):
                m.quad("CityRoof", S.pt(u + (-1.8 if g == 0 else 1.8), .5, h + 1.4), S.pt(u + (-1.8 if g == 0 else 1.8), -D / 2, h + 1.4), S.pt(u, -D / 2, h + 2.5), S.pt(u, .5, h + 2.5), S.vec(-.5 if g == 0 else .5, 0, 1))
            t = np.array([[S.pt(u - 1.5, .3, h + 1.5), S.pt(u + 1.5, .3, h + 1.5), S.pt(u, .3, h + 2.4)]])
            m.tris("CityTrim", t, np.full((1, 3, 3), S.vec(0, 1, 0)), t[..., :2])
    else:
        S.box("CityRoof", -.3, L + .3, -D - .3, .3, h, h + .9, "u", 0)
        for u in np.arange(L * .2, L - 3, L * .42):
            S.box(mat, u, u + 4.5, -D * .75, -D * .3, h + .9, h + 3.8, "u", 0)
            if rng.random() < .5:
                p = S.pt(u + 7, -D / 2, 0)
                m.cyl("SteelGrey", p[0], p[1], 1.0, h + 1, h + 2.8, n=10, cap=True)


def tower(x, y, fl, mat):
    L, D, h = rng.uniform(26, 32), rng.uniform(14, 17), fl * 2.95
    S = Frame(m, (x, y - L / 2), (0, 1), (-1, 0))
    for a, b, p, q in ((0, L * .3, -D, 0), (L * .3, L * .7, -D + 2, -1.6), (L * .7, L, -D, 0)):
        S.box(mat, a, b, p, q, -1, h, "tu", 0)
    S.box("CityRoof", -.3, L + .3, -D - .3, .3, h, h + 1.2, "u", 0), S.box(mat, L * .35, L * .65, -D * .8, -D * .3, h + 1.2, h + 7, "u", 0), S.box("CityTrim", L * .33, L * .67, -D * .82, -D * .28, h + 7, h + 7.6, "", 0)


def village(x, y):
    """一户红瓦平房或两层小楼。"""
    L, D, h, a = rng.uniform(9, 15), rng.uniform(6, 8), rng.choice((3.3, 3.3, 6.2)), rng.normal(0, .06)
    S = Frame(m, (x, y), (-math.sin(a), math.cos(a)), (-math.cos(a), -math.sin(a)))
    S.box("CityTrim", 0, L, -D, 0, -.5, h, "tu", 0)
    for u in np.arange(1.2, L - 1.4, 3.0):
        S.face("SkyGlass", u, u + 1.4, h - 2.2, h - .8, .03)
    for k in (0, 1):
        m.quad("RoofRedFar", S.pt(-.4, .5 if k == 0 else -D - .5, h - .1), S.pt(L + .4, .5 if k == 0 else -D - .5, h - .1), S.pt(L + .4, -D / 2, h + 1.9), S.pt(-.4, -D / 2, h + 1.9), S.vec(0, .5 if k == 0 else -.5, 1))
    for u, g in ((0, -1), (L, 1)):
        t = np.array([[S.pt(u, 0, h - .1), S.pt(u, -D, h - .1), S.pt(u, -D / 2, h + 1.8)]])
        m.tris("CityTrim", t, np.full((1, 3, 3), S.vec(g, 0, 0)), t[..., :2])


ICO = None


def crown(x, y, r, h, mat):
    """远处的一丛树：凹凸不平的球冠，贴细碎的叶子纹理。"""
    U, V = np.meshgrid(np.linspace(0, 2 * math.pi, 11), np.linspace(-.35, math.pi / 2, 6))
    k = rng.uniform(0, 9, 3)
    q = 1 + .20 * np.sin(3 * U + k[0]) * np.cos(V) + .13 * np.sin(5 * U + 4 * V + k[1]) + .09 * np.sin(7 * V + k[2])
    q[:, -1] = q[:, 0]
    P = np.dstack([x + r * q * np.cos(V) * np.cos(U), y + r * q * np.cos(V) * np.sin(U), h * .45 + h * .55 * q * np.sin(V)])
    n = np.dstack([np.cos(V) * np.cos(U), np.cos(V) * np.sin(U), .3 + np.sin(V)])
    n /= np.linalg.norm(n, axis=2)[..., None]
    m.grid(mat, P, n, np.dstack([U * r * 1.1, V * h * .8]))
    m.cyl("Bark", x, y, .22, -.5, h * .5, n=5)


def ground():
    """校园外的大地：越远格子越大，田、村、树混在一起的颜色，略有起伏。"""
    g = np.unique(np.r_[-3600, -2600, -1900, -1400, np.arange(-1000, 1500, 90), 1700, 2200, 2900, 3800]).astype(float)
    gx, gy = np.meshgrid(np.unique(np.r_[g, X0, X1]), np.unique(np.r_[g, Y0, Y1]))
    z = -.9 + .5 * nt.noise(gx, gy, 160, 5)
    out = ~((gx[:-1, :-1] >= X0 + 8) & (gx[1:, 1:] <= X1 - 8) & (gy[:-1, :-1] >= Y0 + 8) & (gy[1:, 1:] <= Y1 - 8))
    P = np.dstack([gx, gy, z])
    q = np.stack([P[:-1, :-1], P[:-1, 1:], P[1:, 1:], P[1:, :-1]], 2)[out]
    kind = nt.noise(q[:, 0, 0], q[:, 0, 1], 260, 6)
    for mat, k in (("FarField", kind < .2), ("FarField2", kind >= .2)):
        t = q[k][:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3, 3)
        m.tris(mat, t, np.full(t.shape, [0, 0, 1.0]), t[..., [1, 0]])


# 北边（抖音航拍 2025-06）：徐福路对面一溜两层铺面，后面一排排东西向的红瓦房，南北向的小街隔开
LANES = [-92.0, -46.0, 0.0, 44.5, 94.0, 140.0, 186.0, 232.0]
lane = lambda i, x: LANES[i] - .046 * (x - 735)  # noqa: E731
west = lambda x: -154.5 + .15 * (x - 732)  # noqa: E731


def in_town(x, y, r=0.0):
    return 716 - r < x < 1330 + r and west(x) - r < y < 330 + r


def roof(S, L, D, h, r, mat, dz=0.0):
    for k in (0, 1):
        o = .45 if k == 0 else -D - .45
        m.quad(mat, S.pt(-.05, o, h - .12), S.pt(L + .05, o, h - .12), S.pt(L + .05, -D / 2, h + r), S.pt(-.05, -D / 2, h + r), S.vec(0, .45 if k == 0 else -.45, 1), [(0, 0), (L, 0), (L, 4.6), (0, 4.6)])
        m.quad("CityTrim", S.pt(-.05, o, h - .30), S.pt(L + .05, o, h - .30), S.pt(L + .05, o, h - .12), S.pt(-.05, o, h - .12), S.vec(0, 1 if k == 0 else -1, 0))
    for u, g in ((0, -1), (L, 1)):
        t = np.array([[S.pt(u, 0, h - .1), S.pt(u, -D, h - .1), S.pt(u, -D / 2, h + r - .05)]])
        m.tris("TownWallB", t, np.full((1, 3, 3), S.vec(g, 0, 0)), t[..., :2])


def shopfront(x, y0, y1):
    """沿街一段：一间约 3.6 米，楼下铺面带蓝的、红的招牌，楼上一排窗，隔几间屋顶上冒出一个圆拱小山花。"""
    S = Frame(m, (x, y1), (0, -1), (-1, 0))
    u, L = 0.0, y1 - y0
    while u < L - 2.4:
        n = int(rng.integers(2, 5))
        w = min(3.6 * n, L - u)
        h, D = rng.uniform(6.3, 7.0), rng.uniform(9, 11)
        G = Frame(m, S.pt(u, 0, 0)[:2], S.a, S.o)
        wall = str(rng.choice(["TownWall", "TownWall", "TownWallB", "TownWallC"]))
        G.box(wall, .02, w - .02, -D, 0, -1, h, "tu", 0), roof(G, w, D, h, rng.uniform(1.9, 2.3), str(rng.choice(["TownRoof", "TownRoofB", "TownRoofC"])))
        if rng.random() < .55:                       # 一整块蓝的或红的门头，挑出来
            G.box(str(rng.choice(["TownBlue", "TownBlue", "ShedRed", "TownBlueB"])), .1, w - .1, 0, rng.uniform(.3, 1.5), 3.0, 4.15, "b", .02)
        for i in range(max(1, round(w / 3.6))):
            a = i * 3.6
            if a + 3.4 > w:
                break
            G.box(str(rng.choice(["Alu", "GlassDark", "GlassDarkB", "AcOld", "MullDark"])), a + .3, a + 3.3, -.02, .05, 0, 2.75, "b", 0), G.box("Dark", a + 1.76, a + 1.84, .05, .08, 0, 2.75, "b", 0)
            G.box(str(rng.choice(["Red", "PanelBlue", "ShedRed", "PaintWhite", "TownBlue", "Orange", "SignOrange", "BoardNavy"])), a + .15, a + 3.45, 0, .22, 2.95, 3.9, "b", .01)
            G.box("PaintWhite", a + .7, a + 2.9, .22, .235, 3.2, 3.62, "b", 0) if rng.random() < .7 else None
            for b in (a + .55, a + 1.95):
                G.box("RailWhite", b - .06, b + 1.16, 0, .05, 4.55, 5.95, "b", 0), G.box("GlassDark" if rng.random() < .7 else "GlassDarkB", b, b + 1.1, .05, .06, 4.62, 5.88, "b", 0), G.box("RailWhite", b + .52, b + .58, .06, .08, 4.62, 5.88, "b", 0)
            if rng.random() < .3:
                G.box("AcOld", a + 1.2, a + 2.0, .05, .40, 4.0, 4.5, "b", .02)
        if rng.random() < .62:                       # 小山花
            c_, k = w / 2, 1.5
            G.box(wall, c_ - k, c_ + k, -D / 2, .12, h - .2, h + 1.25, "bu", 0), G.box("GlassDark", c_ - .5, c_ + .5, .12, .14, h + .05, h + 1.05, "b", 0)
            q = np.linspace(0, math.pi, 13)
            arc = [(c_ - k * math.cos(v), h + 1.25 + .95 * math.sin(v)) for v in q]
            m.tris(wall, np.array([[G.pt(c_, .12, h + 1.25), G.pt(p[0], .12, p[1]), G.pt(r_[0], .12, r_[1])] for p, r_ in zip(arc, arc[1:])]), np.full((12, 3, 3), G.vec(0, 1, 0)), np.zeros((12, 3, 2)))
            P = np.array([[G.pt(p[0] * 1.0, o, p[1]) for p in arc] for o in (.35, -D / 2)])
            m.grid("TownRoof", P, np.array([[G.vec(-math.cos(v), 0, math.sin(v)) for v in q]] * 2), np.array([[(v, o) for v in q] for o in (0., 4.)]))
        u += w


def town():
    P = [(716, west(716)), (1330, west(1330)), (1330, 330), (716, 330)]
    m.quad("TownGround", *[(*p, .02) for p in P], (0, 0, 1), P)
    m.quad("OutAsphalt", (682, -620, .02), (708, -620, .02), (708, -190, .064), (682, -190, .064), (0, 0, 1)), m.quad("OutAsphalt", (682, 185, .064), (708, 185, .064), (708, 520, .02), (682, 520, .02), (0, 0, 1))
    x = 719.8
    edge = [lambda x: west(x)] + [lambda x, i=i: lane(i, x) for i in range(len(LANES))] + [lambda x: 330.0]
    r = 0
    while x < 1318:
        for lo, hi in zip(edge, edge[1:]):
            a, b = lo(x) + 3.0, hi(x) - 3.0
            if b - a < 9:
                continue
            if r == 0:
                shopfront(x, a, b)
                continue
            y = a
            while y < b - 5:                         # 一户挨一户，屋脊有高有低，瓦有新有旧，偶尔盖了蓝铁皮
                w = min(rng.uniform(9.5, 14.5), b - y)
                w = b - y if b - y - w < 6 else w
                D, h = rng.uniform(7.4, 8.8), float(rng.choice((3.5, 3.7, 6.3, 6.6), p=[.32, .28, .22, .18]))
                S = Frame(m, (x + rng.uniform(-.25, .25), y + w), (0, -1), (-1, 0))
                S.box(str(rng.choice(["TownWall", "TownWallB", "TownWallC"])), .03, w - .03, -D, 0, -.3, h, "tu", 0)
                roof(S, w, D, h, rng.uniform(1.6, 2.1), str(rng.choice(["TownRoof", "TownRoofB", "TownRoofC", "TownBlueB"], p=[.44, .30, .21, .05])))
                if x < 960:
                    for f in range(1 if h < 5 else 2):
                        for u in np.arange(.9, w - 1.6, 2.9):
                            S.box("RailWhite", u - .06, u + 1.36, 0, .04, f * 3 + .85, f * 3 + 2.45, "b", 0), S.box("GlassDark", u, u + 1.3, .04, .05, f * 3 + .92, f * 3 + 2.38, "b", 0)
                    if rng.random() < .45:           # 院墙、朝南搭出来的小屋
                        S.box("TownWallC", .3, .3 + rng.uniform(2.6, 4.2), .02, 3.4, -.3, 2.6, "bu", 0), S.box(str(rng.choice(["TownBlueB", "TownRoofC", "OldConcrete"])), .2, 4.0, .02, 3.6, 2.6, 2.75, "bu", 0)
                y += w
        r += 1
        x += 15.5 if r == 1 else rng.uniform(12.9, 13.9)
    for i in range(len(LANES)):                      # 小街上的树和电线杆
        for x in np.arange(738, 1100, 17.0):
            if rng.random() < .5:
                crown(x, lane(i, x) + rng.choice((-2.4, 2.4)), rng.uniform(1.3, 2.2), rng.uniform(4, 6.5), str(rng.choice(["WoodsA", "WoodsB"])))


def farm():
    """西北边：绿田，几座白厂房、蓝顶棚，一栋六层楼（同一张航拍）。"""
    for x, y, L, D, h, a in ((632, -500, 70, 26, 9, .05), (785, -452, 60, 30, 10, .08), (850, -420, 46, 24, 9, .08), (745, -300, 34, 16, 6, .1)):
        S = Frame(m, (x, y), (-math.sin(a), math.cos(a)), (-math.cos(a), -math.sin(a)))
        S.box("TownWallB", 0, L, -D, 0, -1, h, "tu", 0), roof(S, L, D, h, 2.6, "TownBlueB")
        taken.append((x + D / 2, y + L / 2, L / 2 + 4))
        for u in np.arange(2, L - 3, 6):
            S.face("SkyGlass", u, u + 3, h * .5, h * .5 + 1.6, .03)
    for x, y in ((594, -292), (640, -290)):
        if free(x, y, 20):
            flats(x, y, 40, 6, "City", False, 0, detail=True)


ground(), town(), farm()
MATS = ("City", "City", "CityRed", "CityGrey")
# 东边：一排排带坡顶的白色住宅，紧挨着围墙（V0001:196 右边）
for y0, y1 in ((190, 250), (262, 322), (336, 396), (420, 480)):
    for x in np.arange(-110, 560, 31):
        if rng.random() < .9 and free(x + rng.uniform(-1, 1), (y0 + y1) / 2, 13):
            flats(x, (y0 + y1) / 2 + rng.uniform(-2, 2), rng.uniform(46, 57), int(rng.integers(5, 7)), "City", x > 40 or rng.random() < .4, rng.normal(0, .01), detail=y0 < 330)
# 西边：看台后面的小高层和六层楼（V0001:221、283）
for y0 in (-262, -330, -400):
    for x in np.arange(-120, 150, 38):
        if rng.random() < (.62 if y0 == -262 else .85) and free(x, y0, 15):
            flats(x, y0, rng.uniform(38, 50), int(rng.choice((6, 6, 11, 14))), str(rng.choice(["City", "CityGrey", "City"])), False, rng.normal(0, .01), detail=y0 > -350)
# 南边：金海路对面一排铺面，后面是小区
for y in np.arange(-330, 420, 27):
    if rng.random() < .9:
        L, h = rng.uniform(20, 26), rng.choice((7.2, 10.4, 13.6))
        S = Frame(m, (-172, y + L / 2), (0, -1), (1, 0))
        S.box(str(rng.choice(["City", "CityGrey", "CityRed"])), 0, L, -14, 0, 3.6, h, "tu", 0), S.box("CityTrim", 0, L, -14, 0, -1, 3.6, "tu", 0), S.box("CityRoof", -.2, L + .2, -14.2, .3, h, h + .8, "u", 0)
        u = .3
        while u < L - 4:   # 一间间门面：玻璃门、卷帘门、招牌
            w = rng.uniform(3.4, 5.2)
            S.box(str(rng.choice(["GlassTeal", "Alu", "SkyGlass"])), u + .15, u + w - .15, 0, .05, 0, 2.7, "b", 0), S.box(str(rng.choice(["Red", "Blue", "PanelBlue", "PaintWhite", "PanelGreen", "Orange", "ClothRed"])), u + .05, u + w - .05, 0, .32, 2.8, 3.8, "b", 0)
            u += w
for x in np.arange(-215, -640, -36):
    for y in np.arange(-420, 520, 66):
        if rng.random() < .82 and free(x, y + rng.uniform(-5, 5), 15):
            flats(x, y, rng.uniform(40, 56), int(rng.choice((5, 6, 6, 7, 11))), str(rng.choice(MATS)), rng.random() < .25, rng.normal(0, .012), detail=x > -330)
# 高楼：东北五六栋红褐色一排，东南一簇，南边零星（V0001:196、584）
for x, y, fl in [(560 + 34 * i, 330 + 62 * i, 28) for i in range(6)] + [(-60, 640, 30), (-20, 700, 28), (-110, 690, 26), (60, 660, 24)]:
    if free(x, y, 20):
        tower(x, y, fl, "CityRed")
for _ in range(120):
    a, d = rng.uniform(0, 2 * math.pi), rng.uniform(650, 1900)
    x, y = 200 + d * math.cos(a), d * math.sin(a)
    if (x > 150 and y < 0 and rng.random() < .85) or not free(x, y, 22):
        continue
    tower(x, y, int(rng.integers(17, 31)), str(rng.choice(["CityGrey", "City", "CityRed"], p=[.5, .3, .2])))
# 红瓦村子：北边、西北，东边远处
n = 0
while n < 520:
    a = rng.uniform(-2.2, 1.7)
    d = rng.uniform(330, 1400)
    x, y = 420 + d * math.cos(a), -40 + d * math.sin(a)
    if nt.noise(np.array(x), np.array(y), 190, 9) < .05 or not free(round(x / 13) * 13.0, y, 6.5):
        if rng.random() < .02:
            n += 1
        continue
    village(round(x / 13) * 13.0, y)
    n += 1
# 树林：西北一大片（V0001:196 左边），围墙外一圈杂树，楼间零星
n, tries = 0, 0
while n < 2600 and tries < 90000:
    tries += 1
    if rng.random() < .62:
        x, y = rng.uniform(150, 1500), rng.uniform(-1000, -222)
        if rng.random() < .25 + .0004 * (x - 150):
            continue
    else:
        x, y = rng.uniform(-420, 1300), rng.uniform(-520, 640)
    d = max(X0 - x, x - X1, Y0 - y, y - Y1)
    if d < 5 or (-172 - 14 < x < -128 and abs(y) < 420):
        continue
    if any(math.hypot(x - a, y - b) < q * .9 for a, b, q in taken) or in_town(x, y, 3) or 676 < x < 714 or (560 < x < 1050 and -440 < y < -160 and rng.random() < .93):
        continue
    k = 1 + max(0, d - 200) / 500
    crown(x, y, rng.uniform(2.6, 4.6) * k, rng.uniform(7, 13) * min(k, 1.4), "WoodsA" if rng.random() < .55 else "WoodsB" if rng.random() < .75 else "WoodsC")
    n += 1
# 紧贴围墙外一条树带，挡住地面的接缝
for x0, y0, x1, y1 in ((X0 + 20, Y0 - 2, X1, Y0 - 2), (X0 + 20, Y1 + 2, X1, Y1 + 2)):
    L = math.dist((x0, y0), (x1, y1))
    for s in np.arange(0, L, 4.6):
        if rng.random() < .85:
            x, y = x0 + (x1 - x0) * s / L + rng.uniform(-2, 2), y0 + (y1 - y0) * s / L + rng.uniform(-3, 3)
            crown(x, y, rng.uniform(2.2, 3.8), rng.uniform(5.5, 10), str(rng.choice(["WoodsA", "WoodsB", "WoodsC"])))
m.save(ROOT / "generated" / "meshes" / "SM_Skyline.glb")
print("天边", m.count(), sorted(m.d))
