"""食堂外观：两跨天蓝拱顶、白方砖墙、四角圆柱玻璃塔、外圈方柱和空心梁架、底层柱廊和台阶。

楼自己的坐标：u 朝东、v 朝北，原点是东大厅拱顶东南檐角的地面投影；全校本地坐标 x = X0 + v、y = Y0 + u。
东南角、南面、东面按校庆片 V0001:511～513 反求相机量的；北面照南面镜像，西厅没有照片，只有卫星图。
用法：python tools/gen/canteen.py，输出 SM_Canteen.glb。
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "gen")]
import letters as lt  # noqa: E402
import ageing as ag  # noqa: E402
import natural as nt  # noqa: E402
from meshkit import Frame, Mesh  # noqa: E402
from south_court import pipe, window  # noqa: E402

rng = np.random.default_rng(1511)
wr = np.random.default_rng(907)     # 做旧单独一套随机数，不影响楼本身
m = Mesh()
X0, Y0 = 263.5, -81.3
TL, PK, ST = "SquareTile", "SquareTileP", "TowerStucco"
FL, CE = 1.0, 5.45                 # 台基、廊下吊顶
WT, CP = 12.85, 13.0               # 二层墙顶、压顶
BANDS = ((3.52, 3.76), (6.15, 6.5), (9.3, 9.55), (11.4, 11.65))   # 米粉色砖带（2023-09 图文第 14 张按窗高量的）
BT, BB = 16.4, 15.4                # 梁架顶、底
MU, MV = -16.6, 18.0               # 东半边的对称中心
HALLS = ((-28.6, 0.0, 0.0, 36.0, 17.0, 24.0), (-56.6, -28.6, 3.0, 31.0, 17.0, 22.8))  # u0 u1 v0 v1 檐高 顶高


def P(u, v, z):
    return (X0 + v, Y0 + u, z)


def fr(a, b):
    """从 a 走到 b 的立面（(u, v) 点），外侧在右手边。返回立面和长度。"""
    d = np.subtract(b, a).astype(float)
    L = np.hypot(*d)
    d /= L
    return Frame(m, P(*a, 0)[:2], (d[1], d[0]), (-d[0], d[1])), L


def flat(mat, pts, z, up=True):
    m.poly(mat, [P(u, v, 0)[:2] for u, v in pts], z, up)


def aged(F, s0, s1, z0, z1, holes, o):
    ag.square_wall(F, wr, s0, s1, z0, z1, holes, o, k=.40)


def soffit(F, a, b, d0, d1, z, k=5.0):
    """廊子吊顶、挑檐底：渗水印，中间剥了皮露出灰底（V0001:511 食堂挑檐）。"""
    for _ in range(wr.poisson((b - a) * abs(d1 - d0) / k)):
        r = min(wr.uniform(.16, .52), abs(d1 - d0) * .32, (b - a) * .32)
        s, d = wr.uniform(a + r * 1.5, b - r * 1.5), wr.uniform(min(d0, d1) + r * 1.5, max(d0, d1) - r * 1.5)
        ag.damp(F, wr, "TowerStuccoD", s, d, r, z - .006, wr.uniform(.5, 1), down=True)
        for _ in range(int(wr.integers(0, 3))):
            ag.damp(F, wr, "Mortar", s + wr.normal(0, r * .3), d + wr.normal(0, r * .2), r * wr.uniform(.12, .38), z - .010, wr.uniform(.6, 1), 18, True)


def tiled(F, s0, s1, z0, z1, holes=(), depth=.16, o=0.0):
    """方砖墙，三道粉色砖带。"""
    cut = sorted({z0, z1, *[z for b in BANDS for z in b if z0 < z < z1]})
    for a, b in zip(cut, cut[1:]):
        pink = any(q[0] - 1e-6 < a and b < q[1] + 1e-6 for q in BANDS)
        h = [(q[0], q[1], max(q[2], a), min(q[3], b)) for q in holes if q[2] < b and q[3] > a]
        mat = PK if pink else TL
        S = sorted({s0, s1, *[v for q in h for v in q[:2]]})
        for i, j in zip(S, S[1:]):
            c = [q for q in h if q[0] < (i + j) / 2 < q[1]]
            Z = [a, *[v for q in sorted(c, key=lambda q: q[2]) for v in q[2:]], b]
            for k in range(0, len(Z), 2):
                if Z[k + 1] - Z[k] > 1e-6:
                    F.face(mat, i, j, Z[k], Z[k + 1], o)
    aged(F, s0, s1, z0, z1, holes, o)
    for a, b, c, d in holes:
        q, p = m.quad, F.pt
        q(TL, p(a, o, c), p(a, o - depth, c), p(a, o - depth, d), p(a, o, d), F.vec(1, 0, 0)), q(TL, p(b, o, c), p(b, o - depth, c), p(b, o - depth, d), p(b, o, d), F.vec(-1, 0, 0))
        q(TL, p(a, o, d), p(b, o, d), p(b, o - depth, d), p(a, o - depth, d), (0, 0, -1)), q(TL, p(a, o, c), p(b, o, c), p(b, o - depth, c), p(a, o - depth, c), (0, 0, 1))


def upper(F, L, bays, lo=CE):
    """二层墙：每开间上下两排窗。bays 是 (中心, 窗宽)。"""
    h = [(s - w / 2, s + w / 2, z0, z1) for s, w in bays for z0, z1 in ((7.35, 9.2), (9.75, 10.75))]
    tiled(F, 0, L, lo, WT, h)
    for q in h:
        n = max(3, round((q[1] - q[0]) / .82))
        window(F, *q, -.11, n + n % 2, .67 if q[3] < 9.5 else 0, "Alu")
    F.box(PK, 0, L, -.24, .05, WT - .10, CP, "", .012)
    m.quad(ST, F.pt(0, -.23, WT - .75), F.pt(L, -.23, WT - .75), F.pt(L, -.23, WT - .1), F.pt(0, -.23, WT - .1), F.vec(0, -1, 0))


def ground(F, L, bays, o, door=(), cut=(0, 0)):
    """廊下的内墙：上面一排高窗，下面窗和玻璃门。cut 是转角处两头各短多少。"""
    h, t0, t1 = [], cut[0], L - cut[1]
    for i, (s, w) in enumerate(bays):
        a, b = max(s - w / 2, t0 + .3), min(s + w / 2, t1 - .3)
        s, w = (a + b) / 2, b - a
        h.append((s - w / 2, s + w / 2, 3.95, 5.0))
        h.append((s - w / 2, s + w / 2, FL + (.02 if i in door else .95), 3.45))
    tiled(F, t0, t1, FL, CE, h, .14, o)
    for q in h:
        n = max(2, round((q[1] - q[0]) / .85))
        if q[2] < FL + .1:
            window(F, *q, o - .10, n, .80, "Alu")
            for s in np.linspace(q[0], q[1], n + 1)[1:-1:2]:
                for g in (-.09, .09):
                    F.box("Steel", s + g - .012, s + g + .012, o - .07, o - .02, 1.9, 2.6, "")
            F.box("SignBlue", q[0] + .2, q[0] + .5, o - .085, o - .080, 2.05, 2.35, "b", 0), F.box("Red", q[1] - .55, q[1] - .3, o - .085, o - .080, 2.1, 2.35, "b", 0)
        else:
            window(F, *q, o - .10, n, 0, "Alu")
    F.box("GraniteDark", t0, t1, o, o + .03, FL - .02, FL + .16, "b", 0) if not door else None


def ledge(F, s0, s1, o, w=.46):
    """靠墙一长条水泥台子，底下一个个梯形腿，学生放碗放书包的（2023-09 图文第 14 张、2022 图文第 20 张）。"""
    F.box("LedgeWhite", s0, s1, o + .02, o + w, FL + .70, FL + .80, "", .012)
    F.box("LedgeWhite", s0, s1, o + w - .09, o + w - .03, FL + .60, FL + .70, "t", .008)
    for s in np.linspace(s0 + .25, s1 - .25, max(2, round((s1 - s0) / 1.5))):
        P4 = [(o + .04, FL), (o + w * .62, FL), (o + w - .10, FL + .70), (o + .04, FL + .70)]
        for e, sg in ((-.08, -1), (.08, 1)):
            F.m.quad("LedgeWhite", *[F.pt(s + e, a, z) for a, z in P4], F.vec(sg, 0, 0))
        F.m.quad("LedgeWhite", F.pt(s - .08, *P4[1]), F.pt(s + .08, *P4[1]), F.pt(s + .08, *P4[2]), F.pt(s - .08, *P4[2]), F.vec(0, 1, -.4))


def plates(F, s, o):
    """门边墙上两排小牌子：铜的、白的、蓝的，挂得不太齐。"""
    for i in range(4):
        a, z = s - .29 + .58 * (i % 2) + rng.normal(0, .012), 4.02 + .46 * (i // 2) + rng.normal(0, .012)
        k = str(rng.choice(["Gold", "AluPanel", "SignBlue", "Gold"]))
        F.box(k, a - .25, a + .25, o + .004, o + .030, z - .17, z + .17, "b", .004), F.box("PaintWhite" if k != "AluPanel" else "Red", a - .17, a + .17, o + .030, o + .031, z + .02, z + .045, "b", 0)
        for t in range(2):
            F.box("PaintWhite" if k == "SignBlue" else "Tar", a - .13, a + .13 - .05 * t, o + .030, o + .031, z - .05 - .05 * t, z - .036 - .05 * t, "b", 0)


def lobby(F, c, o, w=4.4, d=1.75, h=2.95):
    """铝合金玻璃门斗：前面六扇一排，中间两扇推开，上面一排亮窗（2022 图文第 20 张）。"""
    z0, z1, zt = FL, FL + h, FL + 2.2
    s0, s1, b = c - w / 2, c + w / 2, .032
    G = Frame(F.m, F.pt(0, o + d, 0)[:2], F.a, F.o)
    X = np.linspace(s0, s1, 7)
    for s in X:
        G.box("Alu", s - b, s + b, -b, b, z0, z1, "", .005)
    for z in (z0 + .05, zt, z1 - .03):
        G.box("Alu", s0, s1, -b * .8, b * .8, z - .035, z + .035, "", .005)
    for i in range(6):
        a, e = X[i] + b, X[i + 1] - b
        G.face("GlassTeal", a, e, zt + .035, z1 - .06, -.004)
        if i in (2, 3):
            t = 1.25 if i == 2 else -1.05
            hx = a if i == 2 else e                      # 推开的两扇
            q = (hx + math.cos(t) * (e - a) * (1 if i == 2 else -1), -abs(math.sin(t)) * (e - a))
            H = Frame(F.m, G.pt(hx, 0, 0)[:2], np.subtract(G.pt(*q, 0)[:2], G.pt(hx, 0, 0)[:2]) / (e - a), G.o)
            H = Frame(F.m, H.p0, H.a, (-H.a[1], H.a[0]))
            L = e - a
            for sg in (-1, 1):
                H.m.quad("GlassTeal", H.pt(.05, sg * .004, z0 + .1), H.pt(L - .05, sg * .004, z0 + .1), H.pt(L - .05, sg * .004, zt - .08), H.pt(.05, sg * .004, zt - .08), H.vec(0, sg, 0))
            for u0, u1, v0, v1 in ((0, .055, z0 + .03, zt - .05), (L - .055, L, z0 + .03, zt - .05), (0, L, z0 + .03, z0 + .12), (0, L, zt - .10, zt - .05), (0, L, z0 + .98, z0 + 1.04)):
                H.box("Alu", u0, u1, -.02, .02, v0, v1, "", .004)
        else:
            G.face("GlassTeal", a, e, z0 + .10, zt - .04, -.004), G.box("Alu", a, e, -.02, .02, z0 + .98, z0 + 1.04, "", .004)
            G.box("Alu", a, a + .05, -.02, .02, z0 + .08, zt - .03, "", .004), G.box("Alu", e - .05, e, -.02, .02, z0 + .08, zt - .03, "", .004)
            if rng.random() < .7:
                G.box("Paper", (a + e) / 2 - .11, (a + e) / 2 + .11, .0, .003, z0 + 1.25, z0 + 1.55, "b", 0)
    for s, sg in ((s0, -1), (s1, 1)):                    # 两侧
        p, q = F.pt(s, o, 0)[:2], F.pt(s, o + d, 0)[:2]
        S = Frame(F.m, p, np.subtract(q, p) / d, np.array(F.a) * sg)
        S.face("GlassTeal", 0, d, z0 + .1, z1 - .06, 0)
        for t in (d / 2,):
            S.box("Alu", t - b, t + b, -b, b, z0, z1, "", .005)
        for z in (z0 + .05, z0 + 1.0, zt, z1 - .03):
            S.box("Alu", 0, d, -b * .8, b * .8, z - .03, z + .03, "", .005)
    F.box("AluPanel", s0 - .05, s1 + .05, o + .02, o + d + .06, z1, z1 + .05, "b", .006)


def clutter(F, s, o, k):
    if k == "vend":                                       # 自动售货机
        F.box("PaintWhite", s - .45, s + .45, o + .06, o + .86, FL + .05, FL + 1.88, "", .02), F.box("Dark", s - .40, s + .40, o + .1, o + .8, FL, FL + .05, "", 0)
        F.box("GlassDark", s - .38, s + .14, o + .86, o + .867, FL + .75, FL + 1.75, "b", 0), F.box("Dark", s + .20, s + .38, o + .86, o + .866, FL + 1.05, FL + 1.45, "b", 0)
        F.box("Dark", s - .30, s + .10, o + .86, o + .866, FL + .28, FL + .48, "b", 0), F.box("Red", s - .38, s + .38, o + .86, o + .864, FL + .56, FL + .66, "b", 0)
        for i in range(4):
            for j in range(5):
                q = F.pt(s - .32 + .10 * j, o + .869, 0)
                m.cyl(str(rng.choice(["Red", "UniBlue", "FlaskGreen", "PaintYellow", "ClothPink"])), q[0], q[1], .028, FL + .82 + .23 * i, FL + .97 + .23 * i, n=8)
    elif k == "bluebox":
        F.box("Blue", s - .36, s + .36, o + .05, o + .55, FL + .02, FL + .62, "", .015), F.box("SteelGrey", s - .38, s + .38, o + .03, o + .57, FL + .62, FL + .66, "", .008)
    elif k == "phone":                                    # 橙色话机、灰配电箱、贴着的彩纸
        F.box("SignOrange", s - .13, s + .13, o + .005, o + .16, FL + 1.35, FL + 1.75, "b", .03), F.box("SteelWhite", s + .28, s + .62, o + .005, o + .10, FL + 1.2, FL + 1.68, "b", .008)
        F.box("ClothPink", s - .62, s - .26, o + .004, o + .006, FL + 1.25, FL + 1.76, "b", 0)


def poster(u, v, su):
    """柱子朝外一面挂的字画框：民以食为天。"""
    x, y, _ = P(u, v, 0)
    fc = {"e": ((1, 0), (0, 1)), "s": ((0, -1), (-1, 0)), "n": ((0, 1), (1, 0))}[su]
    G = Frame(m, (x, y), (-fc[1][1], fc[1][0]) if su == "e" else ((0, 1) if su == "s" else (0, -1)), fc[1])
    G.box("BoardWood", -.24, .24, .33, .355, FL + 1.35, FL + 2.55, "b", .008), G.box("Paper", -.205, .205, .355, .361, FL + 1.39, FL + 2.51, "b", 0)
    for i, ch in enumerate("民以食为天"):
        lt.put(G, "Tar", ch, .08, FL + 2.38 - .15 * i, .13, .3625, .0015, "STKAITI.TTF")
    a = np.linspace(0, 2 * math.pi, 15)
    for r, k, dz in ((.085, "ClothRed", .002), (.05, "PaintYellow", .006)):
        q = [G.pt(-.07 + r * math.cos(t), .3625 + dz, FL + 1.65 + r * 1.2 * math.sin(t)) for t in a]
        for e, f in zip(q, q[1:]):
            m.tris(k, np.array([[G.pt(-.07, .3625 + dz, FL + 1.65), e, f]]), np.tile(G.vec(0, 1, 0), (1, 3, 1)), np.zeros((1, 3, 2)))
    if rng.random() < .6:
        G.box("Paper", -.10, .10, .333, .335, FL + .95, FL + 1.18, "b", 0)


def column(u, v, z0=0.0, z1=BT + .06):
    """方柱：.66 见方，柱脚一圈黑石头。"""
    F = Frame(m, P(u, v, 0)[:2], (0, 1), (-1, 0))
    F.box(TL, -.33, .33, -.33, .33, z0, z1, "u", .012)
    F.box("GraniteDark", -.35, .35, -.35, .35, FL - .02, FL + .28, "u", .012)
    for _ in range(3):                                    # 黑石头上沾的白灰
        q = F.pt(wr.uniform(-.3, .3), .352, 0)
        ag.damp(F, wr, "LedgeWhite", wr.uniform(-.26, .26), FL + wr.uniform(.18, .26), wr.uniform(.02, .07), .3525, .5, 14)


def beam(a, b, z0=BB, z1=BT, w=.44):
    F, L = fr(a, b)
    F.box(TL, 0, L, -w / 2, w / 2, z0, z1, "lr", .012)


def steps(F, s0, s1, wrap=True, top=FL, n=6):
    """通长的台阶。每级 34 × 16.7 厘米。"""
    r = top / n
    for i in range(n):
        d = .42 + .34 * (n - i)
        F.box("StepTaupe", s0 - .414 * d, s1 + (.414 * d if wrap else 0), .42, d, i * r if i else -.15, (i + 1) * r, "bu", .012)


def side(cols, line, inner, hall, flip, sign=None, door=(1, 2, 3)):
    """一面：cols 是柱子沿墙的位置，line 柱线，inner 廊下内墙退进多少，hall 大厅墙线。flip(s, d) 把 (沿墙, 离中心) 换成 (u, v)。"""
    q = [flip(s, line) for s in cols]
    F, L = fr(q[0], q[-1])
    s = [math.dist(q[0], p) for p in q]
    bays = [((a + b) / 2, 4.1 if b - a > 5 else 2.05) for a, b in zip(s, s[1:])]
    upper(F, L, bays), ground(F, L, bays, -inner, door, (.414 * inner,) * 2)
    m.quad("SoffitDark", F.pt(-2.4, 0, CE), F.pt(L + 2.4, 0, CE), F.pt(L + 2.4, -inner, CE), F.pt(-2.4, -inner, CE), (0, 0, -1))
    for c in np.arange(-2.2, L + 2.3, .30):               # 一条条扣板的缝
        m.quad("Dark", F.pt(c, -.02, CE - .002), F.pt(c + .008, -.02, CE - .002), F.pt(c + .008, -inner, CE - .002), F.pt(c, -inner, CE - .002), (0, 0, -1))
    for c in s[1:-1]:
        F.box(ST, c - .2, c + .2, -inner, -.3, CE - .45, CE, "bt")
    q0 = -inner
    for i, (c, w) in enumerate(bays):
        if w < 3:
            continue
        if i not in door:
            ledge(F, c - 2.6, c + 2.6, q0)
        elif sign:
            plates(F, c - w / 2 - .72, q0), plates(F, c + w / 2 + .72, q0)
    if sign:
        if len(bays) == 4:                                # 东面，照片拍到的一面：门斗在「廳」字底下
            lobby(F, bays[2][0], q0), clutter(F, bays[1][0] - 2.75, q0, "vend"), clutter(F, bays[2][0] + 2.65, q0, "bluebox"), clutter(F, bays[3][0] - 2.75, q0, "phone")
        else:
            lobby(F, bays[2][0], q0)
    for a, b in bays:
        for g in (-1.6, 1.6) if b > 3 else (0,):
            p = F.pt(a + g, -inner / 2, 0)
            m.cyl("Lamp", p[0], p[1], .16, CE - .07, CE + .01, n=14, cap=True)
    for c in cols:
        column(*flip(c, line)), beam(flip(c, line), flip(c, hall))
    for i, c in enumerate(cols[1:-1]):
        if sign or i % 2:
            poster(*flip(c, line), "e" if len(cols) == 5 else "s" if line < 0 else "n")
    for a, b in zip(cols, cols[1:]):
        beam(flip(a + .33 * np.sign(b - a), line), flip(b - .33 * np.sign(b - a), line))
    steps(F, 0, L)
    if sign:
        for k, (i, _) in enumerate(sign):
            c = bays[i][0]
            lt.put(F, "Gold", "餐廳"[k], c, 6.10, 1.05, .07, .06, "STKAITI.TTF")
            for g in (-.3, .3):
                m.tube("SteelGrey", [F.pt(c + g, 0, 6.1), F.pt(c + g, .08, 6.1)], .010, 5)
            ag.run(F, wr, "SquareTileD", c, 5.72, .5, .22, .004, .5)
    return F, L


LEVELS = ((0, 2.95), (4.0, 5.9), (6.95, 8.6), (9.6, 11.4), (12.4, 14.3), (15.3, 17.5))


def tower(su, sv):
    """圆柱玻璃塔：su、sv = ±1 指这个角朝东/西、朝北/南。"""
    cu, cv, r = MU + su * 20.15, MV + sv * 20.85, 2.94
    x, y, _ = P(cu, cv, 0)
    face = math.degrees(math.atan2(su, sv))
    a0, a1 = face - 90, face + 90
    D, T = np.array([su, sv]) / 2 ** .5, np.array([-sv, su]) / 2 ** .5
    at = lambda d, t: tuple(np.array([cu, cv]) + D * d + T * t)
    n = 40
    # 灰白的凿毛石块座，五皮，微微往外放
    for c in range(5):
        z0, r0 = -.02 + .19 * c, r + .24 - .022 * c
        k = 23
        for i in range(k):
            t0, t1 = a0 + 180 / k * (i + (.5 if c % 2 else 0)), a0 + 180 / k * (i + 1 + (.5 if c % 2 else 0))
            t0, t1 = max(t0, a0), min(t1, a1)
            if t1 - t0 < .8:
                continue
            tm = math.radians((t0 + t1) / 2)
            G = Frame(m, (x + r0 * math.cos(tm), y + r0 * math.sin(tm)), (-math.sin(tm), math.cos(tm)), (math.cos(tm), math.sin(tm)))
            hw = r0 * math.radians(t1 - t0) / 2 - .005
            G.box("TowerBlock", -hw, hw, -.12, wr.normal(0, .005), z0 + .005, z0 + .185, "b", .014)
        m.cyl("Mortar", x, y, r0 - .012, z0 - .01, z0 + .2, a0, a1, n)
    m.cyl("LedgeWhite", x, y, r + .17, .92, .99, a0, a1, n), ring(x, y, r - .1, r + .17, .99, a0, a1, n)
    # 首层玻璃后面拉着白布帘子，褶子疏密不匀，中间有一道没拉拢（2023-09 图文第 14 张）
    K = 900
    t = np.linspace(0, 1, K)
    ang = np.radians(a0 + 180 * t)
    fr_ = np.cumsum(np.interp(t, np.linspace(0, 1, 40), np.random.default_rng(int(abs(cu * 7 + cv))).uniform(.45, 1.7, 40)))
    fr_ = fr_ / fr_[-1] * 105
    gap = np.exp(-((t - .47) / .012) ** 2)
    zs = np.linspace(.95, 2.98, 9)
    pos = []
    for z in zs:
        f = (z - .95) / 2.03
        rr = r - .10 + (.024 - .010 * f) * np.sin(fr_ * 2 * math.pi + .5 * math.sin(z * 2)) + .008 * np.sin(fr_ * 4.3 + z) - .10 * gap * (1 - f)
        pos.append(np.stack([x + rr * np.cos(ang + .012 * (1 - f) * np.sin(fr_ * .7)), y + rr * np.sin(ang + .012 * (1 - f) * np.sin(fr_ * .7)), np.full(K, z)], 1))
    pos = np.array(pos)
    dt, dz = np.gradient(pos, axis=1), np.gradient(pos, axis=0)
    nr = np.cross(dt, dz)
    nr /= np.linalg.norm(nr, axis=2)[..., None] + 1e-9
    m.grid("CurtainWhite", pos, nr, np.stack([np.stack([ang * r, np.full(K, -z)], 1) for z in zs]))
    for i, (z0, z1) in enumerate(LEVELS):
        z0 = z0 or .99
        if i:
            k = 4
            for j in range(k):  # 四块弧形玻璃，各抽一种室内
                b0, b1 = a0 + 180 / k * j, a0 + 180 / k * (j + 1)
                t = np.radians(np.linspace(b0, b1, 11))
                p = np.stack([np.stack([x + r * np.cos(t), y + r * np.sin(t), np.full(11, z)], 1) for z in (z0, z1)])
                g = np.stack([np.cos(t), np.sin(t), 0 * t], 1)
                c0, c1 = rng.integers(4) * 1.4 + .02, rng.integers(4) * 1.4 + .02
                uv = np.stack([np.stack([c0 + np.linspace(0, 1.36, 11), np.full(11, q)], 1) for q in (c1 + 1.36, c1)])
                m.grid("GlassTower", p, np.stack([g, g]), uv)
        for j in range(5):  # 细竖缝
            t = math.radians(a0 + 45 * j)
            G = Frame(m, (x + r * math.cos(t), y + r * math.sin(t)), (-math.sin(t), math.cos(t)), (math.cos(t), math.sin(t)))
            G.box("Alu", -.02, .02, -.05, .018, z0, z1, "btu", 0)
        if i in (1, 3):  # 玻璃里面的栏杆
            for h in (.12, .95):
                m.tube("SteelGrey", [(x + (r + .02) * math.cos(t), y + (r + .02) * math.sin(t), z0 + h) for t in np.radians(np.linspace(a0 + 2, a1 - 2, 41))], .018, 5)
            for t in np.radians(np.linspace(a0 + 2, a1 - 2, 58)):
                m.cyl("SteelGrey", x + (r + .015) * math.cos(t), y + (r + .015) * math.sin(t), .009, z0 + .12, z0 + .95, n=4)
        if i < len(LEVELS) - 1:  # 两道环：下面一道挑得远，上面一道是下一层的窗台
            zt = LEVELS[i + 1][0]
            for q0, q1, e in ((z1, zt - .72, .34), (zt - .60, zt, .22)):
                m.cyl(ST, x, y, r + e, q0 + .03, q1 - .03, a0, a1, n)
                m.cyl(ST, x, y, r + e - .03, q0, q0 + .03, a0, a1, n, r1=r + e), m.cyl(ST, x, y, r + e, q1 - .03, q1, a0, a1, n, r1=r + e - .03)
                ring(x, y, r - .05, r + e - .03, q1, a0, a1, n), ring(x, y, r - .05, r + e - .03, q0, a0, a1, n, False)
                for t, sg in ((a0, -1), (a1, 1)):  # 环的两个端头
                    t = math.radians(t)
                    p = [(x + q * math.cos(t), y + q * math.sin(t), z) for q, z in ((r - .1, q0), (r + e, q0), (r + e, q1), (r - .1, q1))]
                    m.quad(ST, *p, (-math.sin(t) * sg, math.cos(t) * sg, 0))
            m.cyl(ST, x, y, r + .05, zt - .74, zt - .58, a0, a1, n)
            for q0, q1, e in ((z1, zt - .72, .34), (zt - .60, zt, .22)):  # 环上往下淌的黑印
                for t in np.radians(np.arange(a0 + 4, a1 - 3, 5.5) + wr.uniform(-2, 2, len(np.arange(a0 + 4, a1 - 3, 5.5)))):
                    if wr.random() < .55:
                        G = Frame(m, (x + (r + e) * math.cos(t), y + (r + e) * math.sin(t)), (-math.sin(t), math.cos(t)), (math.cos(t), math.sin(t)))
                        ag.run(G, wr, "TowerStuccoD", 0, q1 - .034, wr.uniform(.03, .13), (q1 - q0 - .08) * wr.uniform(.35, 1), .004, .55)
    # 塔背后的墙身：贴塔一窄条方砖，再往里是抹灰墙
    top, back = 17.65, -7.3
    for t, a, b in ((r + .02, back, 0), (-r - .02, 0, back)):
        p, q = at(a, t), at(b, t)
        F, L = fr(p, q)
        if np.dot(F.o, np.array([T[1], T[0]]) * np.sign(t)) < 0:
            F, L = fr(q, p)
        near = 0 if math.dist(F.p0, P(*at(0, t), 0)[:2]) < 1e-6 else L
        s0, s1 = (0, .55) if near == 0 else (L - .55, L)
        w0, w1 = (.55, L) if near == 0 else (0, L - .55)
        tiled(F, s0, s1, 0, top)
        tiled(F, w0, w1, 0, WT), F.face(ST, w0, w1, WT, top)
        c = 4.2 if near == 0 else L - 4.2
        pipe(F, c, .3, 17.6, .10, .06)
        for _ in range(4):  # 落水管接头漏水，旁边一大片发黄（V0001:511）
            zz, ww = wr.uniform(3.5, 12.3), wr.uniform(.12, .34)
            ag.run(F, wr, "SquareTileD", c + wr.choice((-1, 1)) * wr.uniform(.14, .26), zz, ww, min(zz - .2, wr.uniform(1.2, 4.0)), .0028, .6)
        for _ in range(3):
            ag.run(F, wr, "TowerStuccoD", c + wr.uniform(-1.6, 1.6), top - .02, wr.uniform(.08, .3), wr.uniform(.8, 3.4), .0035, .4)
    F, L = fr(at(back, r), at(back, -r))
    if np.dot(F.o, np.array([D[1], D[0]])) > 0:
        F, L = fr(at(back, -r), at(back, r))
    F.face(ST, 0, L, 12, top)
    # 斜转 45° 的方形大挑檐
    h, d0, d1, z0, z1 = 4.03, 4.03, -7.93, 17.62, 18.6
    c = [at(d0, -h), at(d0, h), at(d1, h), at(d1, -h)]
    flat(ST, c, z0, False), flat("RoofPale", c, z1 - .12)
    H, HL = fr(c[0], c[1])
    if np.dot(H.o, F.p0 * 0 + np.array(P(*at(d0, 0), 0)[:2]) - np.array(P(cu, cv, 0)[:2])) < 0:
        H, HL = fr(c[1], c[0])
    soffit(H, .3, HL - .3, -.95, -.1, z0, 1.6)
    mid = np.mean([P(*q, 0)[:2] for q in c], 0)
    for a, b in zip(c, c[1:] + c[:1]):
        F, L = fr(a, b)
        if np.dot(F.o, F.p0 + F.a * L / 2 - mid) < 0:
            F, L = fr(b, a)
        F.box(TL, 0, L, -.25, 0, z0, z1, "ulr", .012)


def ring(x, y, r0, r1, z, a0, a1, n, up=True):
    t = np.radians(np.linspace(a0, a1, n + 1))
    p = np.stack([np.stack([x + q * np.cos(t), y + q * np.sin(t), np.full(n + 1, z)], 1) for q in (r0, r1)])
    m.grid(ST, p, np.full(p.shape, [0, 0, 1 if up else -1], float), p[..., [1, 0]])


def vault(u0, u1, v0, v1, ze, zt, ends):
    """压型钢板拱顶，肋一道道跨过去；两头山墙是蓝灰竖条板。"""
    e, over = .55, .35
    a, h, mid = (v1 - v0) / 2 + e, zt - ze, (v0 + v1) / 2
    R = (a * a + h * h) / (2 * h)
    f = lambda v: zt - R + math.sqrt(max(R * R - (v - mid) ** 2, 0))
    U0, U1 = u0 - (over if ends[0] else 0), u1 + (over if ends[1] else 0)
    vs = mid + a * np.linspace(-1, 1, 41)
    nrm = lambda v: np.array([v - mid, 0, f(v) - zt + R]) / R  # (x, y, z)
    arc = lambda dz: [(X0 + v + nrm(v)[0] * dz, f(v) + nrm(v)[2] * dz) for v in vs]
    A, N = arc(0), [nrm(v) for v in vs]
    S = np.concatenate([[0], np.cumsum([math.dist(p, q) for p, q in zip(A, A[1:])])])

    def strip(mat, pts, y0, y1, sg=1):
        pos = np.array([[(x, y, z) for x, z in pts] for y in (y0, y1)])
        m.grid(mat, pos, np.stack([np.array(N) * sg] * 2), np.array([[(y, s) for s in S] for y in (y0, y1)]))
    strip("RoofSky", A, Y0 + U0, Y0 + U1)
    strip("RoofSky", arc(-.10), Y0 + U0, Y0 + U1, -1)
    B = arc(.07)
    for y in np.arange(Y0 + U0 + .1, Y0 + U1 - .05, .62):
        strip("RoofSky", B, y, y + .09)
        for q, g in ((y, -1), (y + .09, 1)):
            pos = np.array([[(x, q, z) for x, z in k] for k in (A, B)])
            m.grid("RoofSky", pos, np.full(pos.shape, [0, g, 0], float), np.array([[(o, s) for s in S] for o in (0, .07)]))
    for on, u, sg in ((ends[0], u0, -1), (ends[1], u1, 1)):
        U = u + sg * over
        if on:
            C = arc(-.32)
            pos = np.array([[(x, Y0 + U, z) for x, z in k] for k in (C, B)])
            m.grid("PaintWhite", pos, np.full(pos.shape, [0, sg, 0], float), np.array([[(s, o) for s in S] for o in (0, .4)]))
        w = np.linspace(v0, v1, 73)
        zb = (12.0 if sg > 0 else CP) if on else ze - .2
        for p, q in zip(w, w[1:]):
            y = Y0 + u
            m.quad("BluePanel", (X0 + p, y, zb), (X0 + q, y, zb), (X0 + q, y, f(q) - .1), (X0 + p, y, f(p) - .1), (0, sg, 0))
            if on:
                x = X0 + p
                m.quad("BluePanel", (x, y + sg * .11, zb), (x + .14, y + sg * .11, zb), (x + .14, y + sg * .11, f(p + .14) - .1), (x, y + sg * .11, f(p) - .1), (0, sg, 0))
                for xx, g in ((x, -1), (x + .14, 1)):
                    m.quad("BluePanel", (xx, y, zb), (xx, y + sg * .11, zb), (xx, y + sg * .11, f(p) - .1), (xx, y, f(p) - .1), (g, 0, 0))
    # 天沟檐口
    for v, sg in ((v0, -1), (v1, 1)):
        F = Frame(m, P(u0, v, 0)[:2], (0, 1), (sg, 0))
        F.box(ST, .02, u1 - u0 - .02, -.2, .62, ze - .62, ze + .06, "b")


def hall_walls():
    """大厅高出二层平台的墙：方砖，檐口下面一排条窗。"""
    u0, u1, v0, v1 = HALLS[0][:4]
    for v, a, b in ((v0, u0, u1), (v1, u1, u0)):
        F, L = fr((a, v), (b, v))
        h = [(s - 1.5, s + 1.5, 14.5, 15.9) for s in (3.9, 10.9, 17.9, 24.8)]
        F.wall(TL, 0, L, 12, 16.4, h, .16)
        for q in h:
            window(F, *q, -.11, 4, 0, "Alu")
    # 西厅：没有照片，按同样的砖墙和窗推
    u0, u1, v0, v1 = HALLS[1][:4]
    for v, a, b in ((v0, u0, u1), (v1, u1, u0)):
        F, L = fr((a, v), (b, v))
        mir = lambda s: s if a < b else L - s
        c = [(mir(2.6 + 5.2 * i), 3.2) for i in range(3)]
        h = [(s - w / 2, s + w / 2, z0, z1) for s, w in c for z0, z1 in ((7.35, 9.2), (9.75, 10.75), (3.9, 5.0), (1.5, 3.4))]
        tiled(F, 0, L, 0, 16.4, h)
        for q in h:
            window(F, *q, -.11, 4, .67 if q[2] == 7.35 else 0, "Alu")
        F.box("GraniteDark", 0, L, 0, .05, -.1, .4, "bu")
        for s in (.33, *[mir(5.2 * i) for i in range(1, 4)]):
            F.box(TL, s - .3, s + .3, 0, .33, 0, 16.4, "bu", .012)
    F, L = fr((u0, v1), (u0, v0))
    c = [(L / 8 * (2 * i + 1), 3.6) for i in range(4)]
    h = [(s - w / 2, s + w / 2, z0, z1) for s, w in c for z0, z1 in ((7.35, 9.2), (9.75, 10.75))] + [(L * 3 / 8 - 1.3, L * 3 / 8 + 1.3, .05, 2.9)]
    tiled(F, 0, L, 0, WT, h)
    for q in h:
        window(F, *q, -.11, 4, .67 if q[2] < 8 else 0, "DoorRed" if q[2] < 1 else "Alu")
    F.box(ST, 0, L, 0, .10, WT - .85, WT, "b")


def corner(su, sv):
    """柱子和塔之间的 45° 斜墙，南北侧一段、东西侧一段；底下还是退进去的廊子。"""
    k = lambda u, v: (MU + su * (u - MU), MV - sv * (v - MV))  # 都从东南角的坐标镜像过来
    for a, b in ((k(-2.8, -8.0), k(.864, -4.336)), (k(4.466, .406), k(7.5, 3.34))):   # 顶到塔的侧墙，不留缝
        F, L = fr(a, b)
        c = P(MU, MV, 0)[:2]
        if np.dot(F.o, F.p0 - c) < 0:
            F, L = fr(b, a)
        upper(F, L, [(L / 2, 2.3)])
        if su < 0 and abs(a[1] - MV) < 17.4:  # 朝西厅的那段没有廊子
            ground(F, L, [(L / 2, 1.7)], 0), F.box("GraniteDark", 0, L, 0, .05, -.1, FL, "bu")
            continue
        q = 3.0
        near = min(math.dist(F.p0, P(*k(*e), 0)[:2]) for e in ((-2.8, -8.0), (7.5, 3.34))) < .01  # s=0 这头是柱子还是塔
        ground(F, L, [(L / 2, 2.6)], -q, (), (1.24, 0) if near else (0, 1.24))
        m.quad("SoffitDark", F.pt(-1.6, 0, CE), F.pt(L + 1.6, 0, CE), F.pt(L + 1.6, -q, CE), F.pt(-1.6, -q, CE), (0, 0, -1))
        steps(F, 0, L), ledge(F, .4 if near else 1.5, L - 1.5 if near else L - .4, -q)


# 四面、四角、屋顶
SO = [-30.4, -27.1, -20.1, -13.1, -6.1, -2.8]
EA = [3.34, 10.67, 18.0, 25.33, 32.66]             # 两头正好接上斜墙
side(SO, -8.0, 3.0, 0.0, lambda s, d: (s, d), [(2, 0), (3, 1)])
side(EA, 7.5, 3.0, 0.0, lambda s, d: (d, s), [(1, 0), (2, 1)], (1, 2))
side(SO[::-1], 44.0, 3.0, 36.0, lambda s, d: (s, d))
for su in (-1, 1):
    for sv in (-1, 1):
        tower(su, sv)
for su, sv in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
    corner(su, sv)
# 西边两座塔和西厅之间：短墙封口
for a, b in (((-40.7, 3.05), (-40.7, 3.34)), ((-40.7, 32.6), (-40.7, 30.95))):
    F, L = fr(b, a) if a[1] < b[1] else fr(a, b)
    tiled(F, 0, L, 0, WT)
hall_walls()
for h, e in zip(HALLS, ((0, 1), (1, 0))):
    vault(*h, e)
# 二层平台（梁架底下的屋面）、廊下地面
octo = [(-2.8, -7.9), (.55, -4.55), (4.8, .8), (7.4, 3.34), (7.4, 32.66), (4.8, 35.2), (.55, 40.55), (-2.8, 43.9), (-30.4, 43.9), (-33.75, 40.55), (-38, 35.2), (-40.6, 32.66), (-40.6, 3.34), (-38, .8), (-33.75, -4.55), (-30.4, -7.9)]
flat("RoofPale", octo, 12.2)
base = [(-2.63, -8.42), (.92, -4.88), (5.08, .42), (7.92, 3.17), (7.92, 32.83), (5.08, 35.58), (.92, 40.88), (-2.63, 44.42), (-30.57, 44.42), (-34.12, 40.88), (-38, 35.5), (-41, 32.9), (-41, 3.1), (-38, .5), (-34.12, -4.88), (-30.57, -8.42)]
flat("StepTaupe", base, FL - .004)

if __name__ == "__main__":
    nt.warp(m, tall=False)
    m.save(ROOT / "generated" / "meshes" / "SM_Canteen.glb")
    print("食堂", m.count(), sorted(m.d))
