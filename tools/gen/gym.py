"""体育馆外观（2023 年 9 月新楼）：白板大楼、灰板大厅、南面和东面的翼柱前廊。

楼自己的坐标：u 朝东、v 朝北，原点是白楼西南角的地面；换到全校本地坐标是 x = X0 + v、y = Y0 + u。
南、东两面按校庆片 V0001:296、302 两帧反求相机后量的；北、西两面没有照片，照南面的规律推的。
用法：python tools/gen/gym.py，输出 SM_Gym.glb。
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "gen")]
import ageing as ag  # noqa: E402
import letters as lt  # noqa: E402
import natural as nt  # noqa: E402
from meshkit import Frame, Mesh  # noqa: E402
from south_court import window  # noqa: E402

rng = np.random.default_rng(2309)
m = Mesh()
X0, Y0 = 195.1, -149.03
W, D = 65.83, 41.0              # 白楼东西、南北
ZW, ZR = 17.4, 16.7             # 白楼女儿墙顶、屋面
HU, HV0, HV1, HZ = 54.2, 4.9, 37.1, 23.3   # 灰板大厅：东边、南边、北边、顶
PU0, PU1, PV0, PV1 = 17.2, 68.5, -8.4, 36.4  # 前廊外皮
PZ, PB, PH = 12.0, 10.8, 8.9     # 前廊顶、檐板底、二层窗顶
DS, DE = 1.4, 2.1               # 前廊墙面退进多少：南、东（按 302 秒帧里翼柱挡住窗的多少算的）
FL = .15                         # 室内地面
WP, GP, GD = "GymWhite", "GymGrey", "GymGreyD"
SLIT = ((.97, 4.85), (6.45, 10.4), (12.0, 14.4), (15.95, 17.22))  # 竖缝里四扇窗


def frame(side):
    """四个朝向的立面坐标；s 就是 u 或 v，o=0 在白楼外皮。"""
    o, a, n = {"S": ((X0, Y0), (0, 1), (-1, 0)), "N": ((X0 + D, Y0), (0, 1), (1, 0)),
               "W": ((X0, Y0), (1, 0), (0, -1)), "E": ((X0, Y0 + W), (1, 0), (0, 1))}[side]
    return Frame(m, o, a, n)


def P(u, v, z):
    return (X0 + v, Y0 + u, z)


def slab(mat, u0, u1, v0, v1, z, up=True):
    m.quad(mat, P(u0, v0, z), P(u1, v0, z), P(u1, v1, z), P(u0, v1, z), (0, 0, 1 if up else -1))


def slits(F, L, first, pitch, n, low=lambda s: 0.0, extra=()):
    """白板墙和一排竖缝：缝里窗、灰板交替；low(s) 是这条缝从多高开始露出来。"""
    c = [first + pitch * i for i in range(n)]
    w = .575
    cut = sorted({0, L, *extra, *[q for s in c for q in (s - w, s + w)]})
    for a, b in zip(cut, cut[1:]):
        mid = (a + b) / 2
        k = next((s for s in c if abs(s - mid) < w), None)
        z0 = low(mid)
        if k is None:
            F.face(WP, a, b, z0, ZW)
            continue
        d = .28
        F.face(WP, a, b, SLIT[-1][1] + .03, ZW)
        for s, sg in ((a, 1), (b, -1)):
            m.quad(WP, F.pt(s, 0, z0), F.pt(s, -d, z0), F.pt(s, -d, ZW - .15), F.pt(s, 0, ZW - .15), F.vec(sg, 0, 0))
        m.quad(WP, F.pt(a, 0, ZW - .15), F.pt(b, 0, ZW - .15), F.pt(b, -d, ZW - .15), F.pt(a, -d, ZW - .15), (0, 0, -1))
        z = z0
        for q0, q1 in (*SLIT, (ZW - .15, 99)):
            if q1 <= z0:
                continue
            if q0 > z:
                F.face(GD, a, b, z, min(q0, ZW - .15), -d + .06)
                if q0 < 99 and q0 < ZW - .2:  # 灰板上沿就是窗台
                    m.quad(GD, F.pt(a, -d + .06, q0), F.pt(b, -d + .06, q0), F.pt(b, -d, q0), F.pt(a, -d, q0), (0, 0, 1))
            if q1 < 99:
                window(F, a, b, max(q0, z0), q1, -d, 1, .30 if q1 - q0 > 2 else 0, "Dark")
            z = q1


def cap(u0, u1, v0, v1, z, roof, mat, w=.42, top="AluPanel"):
    """女儿墙：压顶和里面那一侧。"""
    for F, a, b in ((Frame(m, (X0 + v0, Y0), (0, 1), (-1, 0)), u0, u1), (Frame(m, (X0 + v1, Y0), (0, 1), (1, 0)), u0, u1),
                    (Frame(m, (X0, Y0 + u0), (1, 0), (0, -1)), v0 + w, v1 - w), (Frame(m, (X0, Y0 + u1), (1, 0), (0, 1)), v0 + w, v1 - w)):
        F.box(top, a, b, -w, .03, z, z + .07, "b" if b - a > 1 else "")
        m.quad(mat, F.pt(a, -w, roof), F.pt(b, -w, roof), F.pt(b, -w, z), F.pt(a, -w, z), F.vec(0, -1, 0))


def unit(u, v, z, su, sv, h, fans=1):
    """屋面空调外机：白箱子，侧面是蓝黑的散热片，顶上圆风口。"""
    F = Frame(m, P(u, v, 0)[:2], (0, 1), (-1, 0))
    F.box("Steel", -su / 2 + .05, su / 2 - .05, -sv / 2 + .05, sv / 2 - .05, z, z + .14, "b")
    F.box("PaintWhite", -su / 2, su / 2, -sv / 2, sv / 2, z + .14, z + h, "")
    for k, L, T in ((F, su, sv), (Frame(m, P(u, v, 0)[:2], (0, 1), (1, 0)), su, sv), (Frame(m, P(u, v, 0)[:2], (1, 0), (0, -1)), sv, su)):
        a = -L / 2 + .09 if L < 2.5 else L * .12  # 大机组只有半边是散热片
        k.face("AcFin", a, L / 2 - .09, z + .34, z + h - .34, T / 2 + .006)
    for i in range(fans):
        c = P(u - su / 2 + su * (i + .5) / fans, v, 0)
        r = min(su / fans, sv) * .38
        m.cyl("PaintWhite", c[0], c[1], r, z + h, z + h + .16, n=20)
        m.cyl("Dark", c[0], c[1], r - .03, z + h + .02, z + h + .10, n=20, cap=True)


def hall():
    """灰板大厅，高出白楼屋面的那一块。南、西、北是素板，东面整面往里斜收，里面一排竖窗。"""
    u0, z0 = -.05, ZR - .1
    S, N = (Frame(m, (X0 + v, Y0), (0, 1), (s, 0)) for v, s in ((HV0, -1), (HV1, 1)))
    Wt = Frame(m, (X0, Y0 + u0), (1, 0), (0, -1))
    S.face(GP, u0, HU, z0, HZ), N.face(GP, u0, HU, z0, HZ), Wt.face(GP, HV0, HV1, ZW, HZ)
    E = Frame(m, (X0, Y0 + HU), (1, 0), (0, 1))
    a, b, t, e = HV0, HV1, HZ, .62  # 门框式的边：先一圈平边，再往里斜
    E.face(GP, a, a + e, z0, t), E.face(GP, b - e, b, z0, t), E.face(GP, a + e, b - e, t - .75, t)
    i0, i1, d, top = a + 2.1, b - 2.1, 2.3, 21.1
    bk = [(a + e, 0, z0), (i0, -d, z0), (i0, -d, top), (a + e, 0, t - .75)]
    m.quad(GD, *[E.pt(*q) for q in bk], E.vec(d, i0 - a - e, 0))
    m.quad(GD, *[E.pt(b + a - s, o, z) for s, o, z in bk], E.vec(-d, i0 - a - e, 0))
    m.quad(GD, E.pt(a + e, 0, t - .75), E.pt(b - e, 0, t - .75), E.pt(i1, -d, top), E.pt(i0, -d, top), (0, t - .75 - top, -d))
    n, p = 7, (i1 - i0) / 7
    holes = [(i0 + p * (i + .5) - .75, i0 + p * (i + .5) + .75, 17.6, top - .25) for i in range(n)]
    E.wall(GD, i0, i1, z0, top, holes, .22, -d)
    for h in holes:
        window(E, *h, -d - .17, 2, .72, "Dark")
        for s in (h[0] - .32, h[1] + .08):  # 窗两边的浅色墙垛
            E.box(GP, s, s + .24, -d, -d + .30, z0, top, "bu")
    # 屋面：很平的四坡，四条天窗骑在脊上
    r, zr, mid = HZ - .65, HZ + .15, (HV0 + HV1) / 2
    q0, q1, y0, y1 = u0 + .42, HU - .42, HV0 + .42, HV1 - .42
    run = 9.0
    A, B = P(q0 + run, mid, zr), P(q1 - run, mid, zr)
    c = [P(q0, y0, r), P(q1, y0, r), P(q1, y1, r), P(q0, y1, r)]
    m.quad("RoofMetal", c[0], c[1], B, A, (-(zr - r), 0, mid - y0)), m.quad("RoofMetal", c[3], c[2], B, A, (zr - r, 0, mid - y0))
    for i, j, K, s in ((1, 2, B, 1), (3, 0, A, -1)):
        T = np.array([[c[i], c[j], K]], float)
        nn = np.array([0, s * (zr - r), run]) / math.hypot(zr - r, run)
        m.tris("RoofMetal", T, np.broadcast_to(nn, (1, 3, 3)).copy(), T[..., [1, 0]] * [1, -1])
    cap(u0, HU, HV0, HV1, HZ, r - .02, GP)
    k = (zr - r) / (mid - y0)
    for u in (12.0, 20.4, 28.8, 37.2):
        for s in (-1, 1):
            L, w, h = 8.75, .85, .34
            f = lambda q, uu, dz: P(uu, mid + s * q, zr - k * q + dz)
            m.quad("SkyGlass", f(0, u - w + .12, h), f(0, u + w - .12, h), f(L - .1, u + w - .12, h), f(L - .1, u - w + .12, h), (s * k, 0, 1))
            for uu, g in ((u - w, -1), (u + w, 1)):
                m.quad("Alu", f(0, uu, -.02), f(L, uu, -.02), f(L, uu, h + .05), f(0, uu, h + .05), (0, g, 0))
                m.quad("Alu", f(0, uu, h + .05), f(L, uu, h + .05), f(L, uu - g * .13, h + .05), f(0, uu - g * .13, h + .05), (s * k, 0, 1))
            m.quad("Alu", f(L, u - w, -.02), f(L, u + w, -.02), f(L, u + w, h + .05), f(L, u - w, h + .05), (s, 0, 0))
            for q in np.arange(1.45, L, 1.45):
                m.quad("Alu", f(q - .035, u - w, h + .012), f(q + .035, u - w, h + .012), f(q + .035, u + w, h + .012), f(q - .035, u + w, h + .012), (s * k, 0, 1))


def body():
    under = lambda a, b: (lambda s: PZ - .35 if a < s < b else 0.0)
    slits(frame("S"), W, 2.67, 4.2, 15, under(PU0, 99), (PU0,))
    slits(frame("E"), D, 2.4, 4.17, 9, under(-9, PV1), (36.38,))
    slits(frame("N"), W, 3.4, 4.2, 15)
    slits(frame("W"), D, 3.5, 4.25, 9)
    slab("RoofPale", .3, W - .3, .3, D - .3, ZR)
    cap(0, W, 0, D, ZW, ZR, WP)
    # 北面两道后门（没有照片，猜的）
    F = frame("N")
    for s in (16.0, 45.4):
        F.box(GD, s - 1.7, s + 1.7, 0, .16, 0, 3.3, "bu")
        F.face("DoorGrey", s - 1.3, s + 1.3, .02, 2.7, .17)
        F.box("Dark", s - .02, s + .02, .16, .185, .02, 2.7, "bu")
        F.box(GP, s - 2.1, s + 2.1, 0, 1.5, 3.3, 3.52, "b")
    for F, L in ((frame("S"), PU0), (frame("W"), D), (frame("N"), W)):
        F.box("GraniteDark", 0, L, 0, .05, -.1, .22, "bu")
    # 屋面设备：东南、东北角各一台大机组，北边一排外机，南边两台小的
    for v in (7.0, 34.6):
        unit(58.0, v, ZR, 3.6, 2.2, 2.3, 2), unit(61.9, v + (.5 if v < 20 else -.5), ZR, 2.0, 1.7, 1.7)
        s = 1 if v < 20 else -1
        m.tube("PaintWhite", [P(59.9, v + s * .4, ZR + 1.2), P(60.7, v + s * 1.7, ZR + 1.6), P(60.2, v + s * 2.9, ZR + 1.0), P(60.0, v + s * 3.2, ZR + .1)], .52, 14)
    for i in range(5):
        unit(56.6 + i * 1.25, 39.2, ZR, 1.0, .95, 1.75)
    unit(28.0, 2.6, ZR, 1.3, .9, 1.55), unit(29.6, 2.6, ZR, 1.5, .9, 1.8)
    unit(61.0, 20.5, ZR, 1.0, .9, 1.2)


def bays(F, s0, s1, first, pitch, n, glass, deep, q0=0.0, q1=0.0):
    """前廊一面：翼柱、檐板下的斜吊顶、退进去的两层窗。o=0 是前廊外皮。glass 是整片大玻璃那几段，deep 退进多少，q0/q1 是两头墙面比外皮短多少（转角底下是空的）。"""
    DEEP = deep
    o, z1, z2, z3 = -DEEP, 4.0, 5.7, PH
    zb, fins = FL + .01, [first + pitch * i for i in range(n)]
    spans = [(a + .30, b) for a, b in zip(fins, fins[1:])] + glass
    holes = []
    for a, b in spans:
        holes += [(a + .12, b - .12, FL + .02, z1), (a + .12, b - .12, z2, z3)]
    F.wall(GD, s0 + q0, s1 - q1, 0, z3, holes, .16, o)
    for h in holes:
        w = h[1] - h[0]
        window(F, *h, o - .10, max(2, round(w / .95)), .74 if h[2] > 1 else .70, "Dark")
    # 斜吊顶：从窗顶斜上去接檐板底边
    m.quad(GD, F.pt(s0 + q0, o, z3), F.pt(s1 - q1, o, z3), F.pt(s1, -.02, PB), F.pt(s0, -.02, PB), F.vec(0, PB - z3, 0)[:2] + (-DEEP,))
    for s in fins:
        F.box(GP, s, s + .30, o - .02, 0, FL - .01, PB + .02, "but", .012)
        F.box("Alu", s + .12, s + .18, 0, .015, zb, PB, "bu", 0)
    # 檐板
    F.face(GP, s0, s1, PB, PZ)
    F.box("Alu", s0, s1, 0, .03, PB - .03, PB + .03, "")
    return fins


def portico():
    """南面和东面连着的前廊。"""
    S, E = Frame(m, (X0 + PV0, Y0), (0, 1), (-1, 0)), Frame(m, (X0, Y0 + PU1), (1, 0), (0, 1))
    u_in, v_in = PU1 - DE, PV0 + DS          # 退进去的墙面
    bays(S, PU0, PU1, 17.4, 4.16, 11, [(59.3, 65.2)], DS, 0, DE)
    bays(E, PV0, PV1, 2.0, 4.25, 9, [(-4.8, 2.0)], DE, DS, 0)
    # 两头实墙、转角方柱
    for F, s, DEEP, sg in ((S, PU0, DS, -1), (E, PV1, DE, 1)):
        q = [F.pt(s, 0, 0), F.pt(s, -abs(PV0) if F is S else -(PU1 - W), 0)]
        m.quad(GP, *q, (*q[1][:2], PZ), (*q[0][:2], PZ), F.vec(sg, 0, 0))
        F.box(GP, s, s - sg * .22, -DEEP, .0, 0, PB + .02, "bu" + ("l" if sg < 0 else "r"))
    S.box(GP, PU1 - 1.42, PU1, -1.42, 0, FL - .01, PB + .02, "ut", .03)
    # 屋面、矮女儿墙
    slab("RoofPale", PU0 + .1, PU1 - .1, PV0 + .1, -.0, PZ - .35), slab("RoofPale", W, PU1 - .1, 0, PV1 - .1, PZ - .35)
    w = .34
    for F, a, b in ((S, PU0, PU1), (E, PV0 + w, PV1)):
        F.box("AluPanel", a, b, -w, .03, PZ, PZ + .06, "b")
        m.quad(GP, F.pt(a, -w, PZ - .35), F.pt(b, -w, PZ - .35), F.pt(b, -w, PZ), F.pt(a, -w, PZ), F.vec(0, -1, 0))
    for s in np.arange(20, 66, 6.2):  # 屋面上一根根矮透气管
        q = P(s, PV0 + 1.6, 0)
        m.cyl("PaintWhite", q[0], q[1], .05, PZ - .35, PZ + .22, n=8, cap=True)
    F = Frame(m, P(33, -1.4, 0)[:2], (0, 1), (-1, 0))
    F.box("Concrete", -.6, .6, -.4, .4, PZ - .35, PZ + .15, "b")
    # 廊下地面：深灰石材，比外面高一步
    zf = FL
    slab("Slab", PU0 + .2, PU1 - .2, PV0 + .2, v_in + .02, zf), slab("Slab", u_in - .02, PU1 - .2, v_in + .02, PV1 - .2, zf)
    S.box("Curb", PU0, PU1, -.2, .02, -.1, zf, "bu"), E.box("Curb", PV0 + .2, PV1, -.2, .02, -.1, zf, "bu")
    # 东门两扇玻璃门的拉手和门上横档
    for v in np.arange(-3.6, 1.2, 1.2):
        E.box("Steel", v - .015, v + .015, -DE - .06, -DE + .02, 1.0, 1.6, "")


def wear():
    """2023 年的新楼，旧得轻：压顶板缝和窗台往下的淡水印、墙根溅的泥、几块换过的石板。做重了就不像了。"""
    wr = np.random.default_rng(77)
    for side, L, first, pitch, n, lo in (("S", W, 2.67, 4.2, 15, PU0), ("E", D, 2.4, 4.17, 9, 0), ("N", W, 3.4, 4.2, 15, 99), ("W", D, 3.5, 4.25, 9, 99)):
        F = frame(side)
        gaps = [(0, first - .58), *[(first + pitch * i + .58, first + pitch * (i + 1) - .58) for i in range(n - 1)]]
        for a, b in gaps:
            for _ in range(wr.poisson((b - a) * .75)):
                w = wr.uniform(.04, .16)
                s, low = wr.uniform(a + w, b - w), (PZ + .1 if a > lo - 3.2 and lo < 99 else .3)
                ag.run(F, wr, "GymWhiteD", s, ZW - .004, w, min(ZW - low, wr.gamma(1.5, 1.1) + .2), .0035, .3)
            if not (a > lo - 3.2 and lo < 99):  # 落到地的墙：墙根泥点子、窗缝两边的水印
                for _ in range(wr.poisson((b - a) * .5)):
                    r = wr.uniform(.12, .38)
                    if b - a > 3 * r:
                        ag.damp(F, wr, "GymWhiteD", wr.uniform(a + 1.5 * r, b - 1.5 * r), .24 + .62 * r, r, .0030, .45)
                for z in (4.9, 10.45, 14.45):
                    if wr.random() < .45:
                        ag.run(F, wr, "GymWhiteD", a + wr.uniform(.05, .12), z + wr.uniform(0, 1), wr.uniform(.04, .09), wr.uniform(.5, 2.6), .0035, .3)
    # 前廊檐板、大厅灰板上的水印
    S, E = Frame(m, (X0 + PV0, Y0), (0, 1), (-1, 0)), Frame(m, (X0, Y0 + PU1), (1, 0), (0, 1))
    HS = Frame(m, (X0 + HV0, Y0), (0, 1), (-1, 0))
    for F, a, b, z, zmin, k in ((S, PU0, PU1, PZ, PB + .06, .7), (E, PV0, PV1, PZ, PB + .06, .7), (HS, 0, HU, HZ, ZR + .2, .45)):
        for _ in range(int((b - a) * k)):
            w = wr.uniform(.04, .18)
            ag.run(F, wr, "GymGreyS", wr.uniform(a + .2, b - .2), z - .004, w, min(z - zmin, wr.gamma(1.6, .5 if z < 13 else 1.2) + .12), .0035, .35)
    # 廊下斜吊顶不动；廊子地面几块颜色不一样的石板
    for _ in range(26):
        u, v = wr.uniform(PU0 + .5, PU1 - 1.4), wr.uniform(PV0 + .3, PV0 + DS - .75)
        if wr.random() < .4:
            u, v = wr.uniform(PU1 - DE + .1, PU1 - .9), wr.uniform(PV0 + 2, PV1 - 1)
        slab("SlabWalkB", u, u + .6, v, v + .6, FL + .0025)


def sign():
    """东面白楼女儿墙上立着的「體育館」三个大字和落款，后面一片三角铁架（2023 图文第 10 张）。"""
    F = frame("E")
    for ch, s in zip("體育館", (10.8, 18.0, 24.6)):
        z = ZW + 1.75
        lt.put(F, "SignGrey", ch, s, z, 2.15, -.22, .14, "STKAITI.TTF")
        for q in (-.55, 0, .55):
            m.tube("Steel", [F.pt(s + q, -.25, ZW + .05), F.pt(s + q, -.25, ZW + 2.7)], .022, 6), m.tube("Steel", [F.pt(s + q, -.25, ZW + 1.9), F.pt(s + q, -1.25, ZW + .05)], .022, 6), m.tube("Steel", [F.pt(s + q, -.25, ZW + .9), F.pt(s + q, -.75, ZW + .95)], .016, 5)
        for z_ in (ZW + .35, ZW + 1.5, ZW + 2.6):
            m.tube("Steel", [F.pt(s - .75, -.25, z_), F.pt(s + .75, -.25, z_)], .02, 6)
    for i in range(9):
        F.box("SignGrey", 28.0, 28.0 + rng.uniform(.13, .22), -.22, -.14, ZW + 1.95 - .19 * i, ZW + 2.08 - .19 * i, "", 0)
    m.tube("Steel", [F.pt(28.1, -.25, ZW), F.pt(28.1, -.25, ZW + 2.1)], .02, 6), m.tube("Steel", [F.pt(28.1, -.25, ZW + 1.4), F.pt(28.1, -1.0, ZW + .05)], .02, 6)


hall(), body(), portico(), wear(), sign()

if __name__ == "__main__":
    nt.warp(m, tall=False)
    m.d["GlassTeal"] = m.d.pop("Glass")
    m.save(ROOT / "generated" / "meshes" / "SM_Gym.glb")
    print("体育馆", m.count(), sorted(m.d))
