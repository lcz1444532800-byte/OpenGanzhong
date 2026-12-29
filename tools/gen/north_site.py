"""桥北地面：康馨路、怀仁中路、体育馆南侧小路和入口石板、食堂转角、宿舍前广场、草坪和树。

坐标同 south_court.py（x 朝北、y 朝东）。位置按校庆片 V0001:296、302、511～513 的画面投到地面量的，看不到的地方照卫星图。
要在 river、gym、canteen 之后跑。用法：python tools/gen/north_site.py → SM_NorthSite.glb、instances_North.json、lamps_North.json。
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "gen")]
import campus_layout as c  # noqa: E402
import ageing as ag  # noqa: E402
import natural as nt  # noqa: E402
import river as rv  # noqa: E402
from check_zfight import load  # noqa: E402
from meshkit import Frame, Mesh  # noqa: E402

rng = np.random.default_rng(4242)
m = Mesh()
F = Frame(m, (0, 0), (1, 0), (0, 1))
INST, LAMPS = {}, []
RD, LN, SL = .070, .085, .12                      # 路面、标线、石板的高度
RYW, RYE = rv.WC[1] - rv.R1, rv.WC[1] - rv.R0     # 环路西段外边、里边（-69.6、-60.3）
KX0, KX1 = 242.5, 251.0                           # 康馨路南边、北边
HW, HE = -70.0, -60.3                             # 怀仁中路西边、东边
LS, LNN = 180.2, 184.9                            # 体育馆南侧小路


def put(kind, x, y, z=0.0, yaw=None, s=1.0):
    INST.setdefault(kind, []).append((x, y, z, rng.uniform(0, 360) if yaw is None else yaw, s))


def flat(mat, x0, x1, y0, y1, z):
    m.quad(mat, (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), (0, 0, 1))


def fan(mat, o, pts, z):
    """从 o 点扇形铺到一条折线。"""
    for a, b in zip(pts, pts[1:]):
        t = np.array([[(*o, z), (*a, z), (*b, z)]])
        m.tris(mat, t, np.full((1, 3, 3), [0, 0, 1.]), t[..., [1, 0]] * [1, -1])


def bez(a, k, b, n=16):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * np.array(a) + 2 * t * (1 - t) * np.array(k) + t ** 2 * np.array(b)


def curb(line, side, h=.17, w=.18):
    line = np.asarray(line, float)
    nt.curb_line(m, rng, line, np.broadcast_to(np.asarray(side, float), line.shape), w, -.03, h)


def ribbon(mat, line, half, z):
    """沿折线铺一条等宽的带子，返回两边的线。"""
    P = np.asarray(line, float)
    t = np.gradient(P, axis=0)
    n = np.stack([-t[:, 1], t[:, 0]], 1) / np.linalg.norm(t, axis=1)[:, None]
    a, b = P + n * half, P - n * half
    if mat:
        rv.strip(mat, np.column_stack([a, np.full(len(a), z)]), np.column_stack([b, np.full(len(b), z)]), M=m)
    return a, b


def smooth(pts, step=1.0, r=14):
    """折线加密再磨圆。"""
    P = np.asarray(pts, float)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    s = np.linspace(0, d[-1], max(3, int(d[-1] / step) + 1))
    q = np.stack([np.interp(s, d, P[:, i]) for i in (0, 1)], 1)
    for _ in range(r):
        q[1:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4
    return q


def dashes(line, z=LN, on=3.0, off=2.6, w=.07, mat="LineYellow"):
    P = smooth(line, .5, 0)
    for i in range(0, len(P) - int(on * 2), int((on + off) * 2)):
        ribbon(mat, P[i:i + int(on * 2) + 1], w, z)


def lamp(x, y, d):
    LAMPS.append((x, y + d * 2.6, 7.9, 19, 1.0))
    m.cyl("Mortar", x, y, .24, 0, .19, n=16, cap=True), m.cyl("Rust", x, y, .16, .19, .206, n=16, cap=True)
    nt.high_lamp(m, rng, x, y, .206, d)


# ---------------------------------------------------------------- 路
def roads():
    flat("Asphalt", KX0, KX1, -157.5, 134, RD), flat("Asphalt", KX1, 433, HW, HE, RD)
    # 路口圆角：先铺三角补沥青，再砌路缘
    for a, k, b, side in (((236.5, RYW), (KX0, RYW), (KX0, RYW - 6), (-1, -1)), ((KX1, HW - 8), (KX1, HW), (KX1 + 8, HW), (1, -1)),
                          ((236.5, 11.25), (KX0, 11.25), (KX0, 17.25), (-1, 1))):
        q = bez(a, k, b)
        fan("Asphalt", k, q, RD), curb(q, side)
        ribbon("LineWhite", q - np.array(side) * .25, .06, LN)
    curb([(200, RYW), (236.5, RYW)], (0, -1))
    curb([(KX0, RYW - 6), (KX0, -151.3)], (-1, 0)), curb([(KX0, 17.25), (KX0, 134)], (-1, 0)), curb([(KX0, RYE + .2), (KX0, 1.9)], (-1, 0), .2)
    curb([(KX1, -157), (KX1, HW - 8)], (1, 0)), curb([(KX1, -46.6), (KX1, 134)], (1, 0))
    for a, b in ((KX1 + 8, 328.0), (332.0, 370.7), (377.5, 391.5), (399.3, 433)):   # 书店楼门前两处石板直接接到路上
        curb([(a, HW), (b, HW)], (0, -1))
    curb([(313, HE), (433, HE)], (0, 1))
    curb([(KX1, HE), (313, HE)], (0, 1), .10), curb([(KX1, HE), (KX1, -46.6)], (1, 0), .10)  # 宿舍前广场和路几乎平
    # 标线
    for x in (KX0 + .3, KX1 - .42):
        for y0, y1 in ((-156, HW - 9), (HE + 2, 10 if x < 245 else 133), *(((18, 133),) if x < 245 else ())):
            if x < 245 and y0 > 0 or x > 245 or y1 < 0 or y0 < 0:
                flat("LineWhite", x, x + .12, y0, y1, LN)
    for y in (-68.4, -62.4):                              # 怀仁中路：两条白边线离路缘还有一段，中间白短虚线（2023 年初航拍）
        x = KX1 + (9 if y < -65 else 3)
        while x < 431:                                    # 新旧不匀，有几截快磨没了
            e = min(x + rng.uniform(2, 9), 431.5)
            if rng.random() > .05:
                flat("LineWhite" if rng.random() < .55 else "LineWorn", x, e, y, y + .12, LN)
            x = e
    X, Y = (421.1, 425.7), (-68.0, -63.7)                 # 广场口的黄网格
    for x in np.linspace(*X, 5):
        flat("LineYellow", x - .06, x + .06, *Y, LN + .003)
    for y in np.linspace(*Y, 3):
        flat("LineYellow", *X, y - .06, y + .06, LN)
    dashes([(246.75, -155), (246.75, -73)]), dashes([(246.75, -57), (246.75, 8)]), dashes([(246.75, 16), (246.75, 132)])
    dashes([(KX1 + 4, -65.35), (419, -65.35)], on=2.0, off=4.0, w=.06, mat="LineWorn")
    flat("LineWhite", 200, 236, RYW + .28, RYW + .42, LN + .004)


LANE = smooth([(182.55, -73.5), (182.55, -126), (186.5, -146), (194.0, -153.6), (KX0 + .3, -153.6)], 1.0, 20)


def lane():
    """体育馆南面绕到西面的小路，黄虚线，接环路和康馨路。"""
    a, b = ribbon("Asphalt", LANE, 2.35, RD + .003)
    n, s = (a, b) if a[5][0] > b[5][0] else (b, a)
    k0 = rv.ring_pts(rv.R1, np.radians(np.linspace(-74.3, -77.5, 5)))
    q = bez(tuple(k0[-1]), (LS, -69.0), (LS, -74.5))
    fan("Asphalt", (LS + .4, -68.6), q, RD)
    curb(np.vstack([k0, q[1:], s[2:]]), (-1, -.4))
    flat("Asphalt", LS, 189.6, -74.6, RYW + .5, RD - .002)
    e = bez((LNN, -76), (LNN, RYW), (189.5, RYW))
    fan("SlabWalk", (189.5, -76), e, SL)
    flat("SlabWalk", LNN, 189.5, -80.6, -76, SL), flat("SlabWalk", 189.5, 200, -80.6, RYW, SL)
    curb(np.vstack([[(LNN, -80)], e, [(200, RYW)]]), (1, -.3), SL + .006, .16)  # 入口这段路缘放平
    flat("SlabWalk", LNN + .05, 186.72, -131.9, -80.6, SL)      # 前廊外一条石板散水
    m.poly("SlabWalk", [(193.2, -148.6), (LNN + .05, -131.9), (195.2, -131.9), (195.2, -148.6)], SL - .004)
    i = int(np.argmin(np.hypot(n[:, 0] - LNN, n[:, 1] + 80)))
    curb(n[i:], (1, 0.0) if False else np.sign(n[i:] - LANE[i:]), SL + .02)
    P = LANE[4:]
    for i in range(0, len(P) - 4, 7):
        ribbon("LineYellow", P[i:i + 4], .06, LN + .003)


DENT = ag.Dents()


def road_wear():
    """路面做旧。康馨路、怀仁中路老，坑、补丁、裂缝多；体育馆小路是新铺的，主要是施工留下的黄泥。"""
    K = lambda x, y: KX0 + .3 < x < KX1 - .3 and -157 < y < 133  # noqa: E731
    H = lambda x, y: KX1 < x < 432 and HW + .3 < y < HE - .3  # noqa: E731
    any_ = lambda x, y: K(x, y) or H(x, y)  # noqa: E731
    # 大片深浅：轮子常走的地方发亮发黑，边上发灰发黄
    for _ in range(70):
        y = rng.uniform(-155, 130)
        x = rng.uniform(KX0 + 2, KX1 - 2)
        ag.stain(m, rng, *(("AsphaltDark", x, y, rng.uniform(.5, 1.5), RD + .0022) if rng.random() < .6 else ("AsphaltDust", x, y, rng.uniform(.5, 1.5), RD + .0036)), rng.uniform(.35, .9), rng.uniform(-.2, .2) + math.pi / 2)
    for _ in range(50):
        ag.stain(m, rng, *(("AsphaltDark", rng.uniform(KX1 + 2, 425), rng.uniform(HW + 2, HE - 2), rng.uniform(.5, 1.5), RD + .0022) if rng.random() < .6 else ("AsphaltDust", rng.uniform(KX1 + 2, 425), rng.uniform(HW + 2, HE - 2), rng.uniform(.5, 1.5), RD + .0036)), rng.uniform(.35, .9), rng.uniform(-.2, .2))
    # 补丁、横穿马路的开挖带
    for x, y, lx, ly in ((244.6, -128, 2.6, 1.5), (249.2, -96.5, 1.6, 4.2), (246.2, -82.4, 1.3, 1.7), (247.4, -40, 2.2, 3.0), (244.3, 24, 1.2, 5.5), (249, 71, 2.1, 1.8), (245.5, 108, 1.8, 2.4),
                         (262.5, -67.4, 3.6, 1.6), (281.0, -62.6, 1.7, 1.9), (303.2, -66.2, 5.0, 1.2), (338, -63, 2.6, 2.2), (371, -67.5, 1.5, 2.0), (402, -64, 4.2, 1.4)):
        ag.patch(m, rng, x, y, lx, ly, RD + .0050, rng.normal(0, .03))
    ag.patch(m, rng, 246.75, -108.0, 8.2, .85, RD + .0050, .02), ag.patch(m, rng, 291.4, -65.1, .9, 9.0, RD + .0050, .03)
    # 坑和塌陷
    for x, y, r in ((248.6, -118.4, .42), (243.9, -90.7, .30), (247.8, -76.2, .24), (245.1, -139.5, .55), (249.6, -31, .33), (244.4, 47, .46), (248.9, 92, .30),
                    (258.4, -62.4, .27), (270.6, -68.7, .40), (311.6, -63.1, .36), (325, -68.4, .5), (352, -62.6, .33), (388, -66, .45)):
        DENT.hole(m, rng, x, y, r, RD, any_)
    for x, y, r, d in ((245.2, -118, 2.4, .016), (249.0, -66.0, 2.0, .014), (247, -20, 2.6, .014), (246, 60, 2.8, .017), (267, -67.5, 2.2, .015), (299, -62.6, 2.5, .016), (345, -66, 2.8, .018)):
        DENT.sink(rng, x, y, r, d)
    # 裂缝：横向的温度缝隔一段一条，加上零散的
    for y in (-147, -133.5, -121, -101, -87.4, -52, -36, -14, 8, 31, 55, 78, 101, 124):
        ag.crack(m, rng, KX0 + rng.uniform(.4, 1.5), y + rng.normal(0, 1), rng.normal(0, .15), rng.uniform(5, 8.2), RD + .0066, K, .8)
    for x in (256, 266.5, 277, 288, 300.5, 316, 331, 349, 366, 384, 405):
        ag.crack(m, rng, x + rng.normal(0, 1), HW + rng.uniform(.4, 1.5), math.pi / 2 + rng.normal(0, .15), rng.uniform(5, 8.6), RD + .0066, H, .8)
    for _ in range(60):
        k = rng.random() < .6
        ag.crack(m, rng, rng.uniform(KX0 + 1, KX1 - 1) if k else rng.uniform(KX1 + 2, 425), rng.uniform(-150, 125) if k else rng.uniform(HW + 1, HE - 1), rng.uniform(0, 6.28), rng.uniform(1.0, 5.0), RD + .0066, any_)
    for x, y, q in ((244.0, -103, 0), (249.4, -57.8, 1), (246.1, 3.0, 0), (244.2, 64, 0), (255.2, -63.4, 0), (276.4, -66.9, 0), (296.0, -61.6, 1), (330, -65, 0), (376, -62, 0)):
        ag.manhole(m, rng, F, x, y, RD + .0048, bool(q))
    # 路缘下的积土、落叶
    for a, b, side in (((KX1 - .02, -156), (KX1 - .02, HW - 8.5), (-1, 0)), ((KX0 + .02, -150), (KX0 + .02, RYW - 6.5), (1, 0)), ((KX0 + .02, RYE + .5), (KX0 + .02, 1.5), (1, 0)),
                       ((KX0 + .02, 18), (KX0 + .02, 133), (1, 0)), ((KX1 - .02, -46), (KX1 - .02, 133), (-1, 0)), ((KX1 + 8.5, HW + .02), (432, HW + .02), (0, 1)), ((KX1 + .5, HE - .02), (432, HE - .02), (0, -1))):
        nt.silt(m, rng, [a, b], RD + .0105, side, rng.uniform(.16, .30))
    for _ in range(190):
        k = rng.random() < .6
        e = rng.exponential(.35) + .1
        x, y = ((KX1 - e if rng.random() < .5 else KX0 + e), rng.uniform(-150, 20)) if k else (rng.uniform(KX1 + 6, 330), HW + e if rng.random() < .6 else HE - e)
        put(("LitterA", "LitterB")[int(rng.integers(2))], x, y, RD + .004, None, rng.uniform(.6, 1.2))
    # 小路上的黄泥印（V0001:296、302）：路边最浓，路口一大片
    for i in range(3, len(LANE) - 1, 2):
        for sg in (-1, 1):
            if rng.random() < .55:
                t = LANE[i + 1] - LANE[i - 1]
                o = np.array([-t[1], t[0]]) / np.linalg.norm(t) * sg * rng.uniform(1.35, 1.75)
                ag.stain(m, rng, "AsphaltDust", *(LANE[i] + o + rng.normal(0, .12, 2)), rng.uniform(.35, .95), RD + .0058, rng.uniform(.22, .5), math.atan2(t[1], t[0]) + rng.normal(0, .12))
    for x, y, r in ((182.6, -72.4, 1.7), (185.2, -71.8, 1.5), (181.6, -76.5, 1.2), (187.6, -70.6, 1.0)):
        ag.stain(m, rng, "AsphaltDust", x, y, r, RD + .0076, .7, rng.uniform(0, 3))


def ring_wear():
    """环路和体育馆前的一段：旧沥青，靠路口补得多（路面本身在 river.py，这里只加薄层）。"""
    z, (cx, cy) = .0725, rv.WC

    def ok(x, y):
        r = math.hypot(x - cx, y - cy)
        return rv.R0 + .5 < r < rv.R1 - .5 if x < cx else x < KX0 - .3 and (RYW + .5 < y < RYE - .5 or 2.6 < y < 10.7)

    def spot():
        while True:
            x, y = rng.uniform(146, 242), rng.uniform(-69, 11)
            if ok(x, y):
                return x, y, math.atan2(y - cy, x - cx) + math.pi / 2 if x < cx else 0.0
    for i in range(42):
        x, y, a = spot()
        r, q = rng.uniform(.4, 1.3), rng.uniform(.35, .8)
        if ok(x + r, y + r) and ok(x - r, y - r) and ok(x + r, y - r) and ok(x - r, y + r):
            ag.stain(m, rng, "AsphaltDark" if i % 5 < 3 else "AsphaltDust", x, y, r, z if i % 5 < 3 else z + .0014, q, a)
    for x, y, lx, ly, a in ((208, -66.8, 3.2, 1.4, 0), (226.5, -62.6, 1.6, 2.0, 0), (238.6, -65.4, 2.8, 5.2, 0), (152.5, -45.8, 1.3, 2.6, .5), (149.6, -18.5, 2.1, 1.2, -.3), (214, 7.6, 1.5, 3.6, 0)):
        ag.patch(m, rng, x, y, lx, ly, z + .0028, a)
    for _ in range(34):
        x, y, a = spot()
        ag.crack(m, rng, x, y, a + (math.pi / 2 if rng.random() < .55 else 0) + rng.normal(0, .25), rng.uniform(1.2, 6.5), z + .0042, ok, .7)
    for x, y in ((198.4, -64.8), (232.2, -67.0), (150.9, -34.0), (222.0, 5.2)):
        ag.manhole(m, rng, F, x, y, z + .0030)
    for x, y, r in ((236.0, -62.4, .30), (203.0, -62.1, .24), (156.2, -50.6, .28)):  # 坑：这段路面压不下去，用补过又碎开的黑印表示
        ag.stain(m, rng, "AsphaltDark", x, y, r * 1.7, z + .0030), ag.stain(m, rng, "Silt", x, y, r, z + .0056)
        for i in range(5):
            ag.crack(m, rng, x + r * math.cos(i * 1.3), y + r * math.sin(i * 1.3), i * 1.3, rng.uniform(.6, 1.7), z + .0044, ok, .4)


def slab_wear():
    """石板和花砖：换过的、裂的、压沉的、泛污的，缝里长草。"""
    for x0, x1, y0, y1, n in ((185.2, 199.6, -80, -70, 16), (185.1, 186.6, -131, -81, 12), (253.8, 259, -83, -78, 9), (259, 311, -71.3, -70.2, 16)):
        for _ in range(n):
            x, y = rng.uniform(x0 + .2, max(x0 + .3, x1 - .9)), rng.uniform(y0 + .2, max(y0 + .3, y1 - .7))
            k = rng.random()
            if k < .5:
                w, l = .3 * rng.integers(1, 3), .6
                m.quad("SlabWalkB" if rng.random() < .6 else "PavingWhite", (x, y, SL + .0026), (min(x + l, x1), y, SL + .0026 + rng.normal(0, .001)), (min(x + l, x1), min(y + w, y1), SL + .0026), (x, min(y + w, y1), SL + .0026), (0, 0, 1))
            elif k < .75:
                ag.crack(m, rng, x, y, rng.uniform(0, 6.28), rng.uniform(.7, 1.8), SL + .0032, lambda a, b: x0 < a < x1 and y0 < b < y1, .3, .003)
            else:
                ag.stain(m, rng, "SlabWalkB", x + .3, y + .3, rng.uniform(.18, .5 if x1 - x0 > 2 and y1 - y0 > 2 else .25), SL + .0020, rng.uniform(.5, 1), rng.uniform(0, 3))
    for _ in range(46):
        a = rng.random()
        x, y = (rng.uniform(260, 311), HW - .22) if a < .4 else (KX1 + .3, rng.uniform(-112, -80)) if a < .7 else (LNN + .2, rng.uniform(-130, -78))
        put("WeedA" if rng.random() < .7 else "WeedB", x, y, SL - .03, None, rng.uniform(.3, .75))


# ---------------------------------------------------------------- 食堂周围、宿舍前
def canteen_side():
    cx0, cy0 = KX1 + 8, HW - 8                          # 路口是圆角，花砖铺到路沿（2023-09 图文第 14 张）
    out = lambda x, y: x < cx0 and y > cy0 and math.hypot(x - cx0, y - cy0) > 8.0  # noqa: E731
    F.box("Mortar", KX1, KX1 + 8, -84, HW - 8, 0, SL - .014, "b", 0), F.box("Mortar", KX1 + 8, 312, -73.2, HW, 0, SL - .014, "b", 0), fan("JointDirt", (cx0, cy0), bez((KX1, HW - 8), (KX1, HW), (KX1 + 8, HW)), SL - .014)
    PL = nt.plaid(4, 1, True)
    for q in ((KX1, KX1 + 8, HW - 8, HW), (KX1 + 2.6, KX1 + 8, -84, HW - 8), (KX1 + 8, 312, -73.2, HW)):
        nt.relief_paving(m, rng, *q, SL, PL, skip=out)
    flat("PaverRed", KX1, KX1 + 2.6, -113.5, HW - 8, SL)
    flat("SlabWalk", 309.2, 312, -113.5, -73.2, SL)
    curb([(KX1 + .2, -113.6), (266.4, -113.6)], (0, -1), .2)
    # 塔前一排圆石球，刷着黄带
    cx, cy, t = 260.65, -77.75, np.linspace(0, math.pi, 13)
    for a, d in ((96, 4.75), (108, 5.0), (131, 5.9), (139, 5.2), (148, 6.0), (156, 5.15), (170, 4.8)):      # 灰石球坐在圆石墩上，腰里刷一道黄漆，刷得不齐
        a = math.radians(a)
        x, y, r = cx + d * math.cos(a), cy + d * math.sin(a), .29
        m.cyl("BallStone", x, y, .27, SL - .02, SL + .05, n=26, cap=True, r1=.25), m.cyl("BallStone", x, y, .20, SL + .05, SL + .11, n=26, r1=.17)
        th, ph = np.linspace(0, math.pi, 29), np.linspace(0, 2 * math.pi, 49)
        w = r * (1 + .006 * np.sin(5 * ph + a * 7))
        g = np.array([[(x + q * math.sin(u) * math.cos(v), y + q * math.sin(u) * math.sin(v), SL + .09 + r - q * math.cos(u)) for v, q in zip(ph, w)] for u in th])
        n_ = np.array([[(math.sin(u) * math.cos(v), math.sin(u) * math.sin(v), -math.cos(u)) for v in ph] for u in th])
        uv = np.dstack(np.meshgrid(ph * r, th * r))
        m.grid("BallStone", g, n_, uv)
        e0, e1 = 1.50 + .05 * np.sin(3 * ph + a) + rng.normal(0, .012, 49), 1.86 + .05 * np.sin(2 * ph + 2 * a) + rng.normal(0, .018, 49)
        e0[-1], e1[-1] = e0[0], e1[0]
        U = np.linspace(e0, e1, 5)
        q = r + .0022
        g = np.stack([x + q * np.sin(U) * np.cos(ph), y + q * np.sin(U) * np.sin(ph), SL + .09 + r - q * np.cos(U)], 2)
        m.grid("LineYellow", g, np.stack([np.sin(U) * np.cos(ph), np.sin(U) * np.sin(ph), -np.cos(U)], 2), np.dstack([np.broadcast_to(ph * r, U.shape), U * r]))
    for y, k, s in ((-88.7, "GinkoA", 1.0), (-81.2, "TreeA", .88), (-96.4, "TreeD", .8), (-104.0, "TreeB", .85), (-110.8, "TreeA", .8)):  # 台阶前的行道树
        x = KX1 + 1.15
        F.box("Curb", x - .62, x + .62, y - .62, y + .62, 0, SL + .03, "u"), F.box("Soil", x - .5, x + .5, y - .5, y + .5, .05, SL + .034, "u")
        put(k, x, y, SL, None, s)
        for _ in range(3):
            put("WeedA", x + rng.uniform(-.4, .4), y + rng.uniform(-.4, .4), SL, None, rng.uniform(.5, .9))
    for y in (-80.0, -79.1):  # 两个地上消火栓（V0001:512）
        x = KX1 + 1.9
        m.cyl("HydrantPink", x, y, .10, SL - .02, SL + .05, n=16, cap=True), m.cyl("HydrantPink", x, y, .062, SL + .05, SL + .62, n=16), m.cyl("HydrantPink", x, y, .09, SL + .60, SL + .72, n=16, cap=True, r1=.05)
        m.tube("HydrantPink", [(x, y - .19, SL + .46), (x, y + .19, SL + .46)], .048, 10), m.tube("HydrantPink", [(x, y, SL + .40), (x - .17, y, SL + .40)], .055, 10)
        for e in (-.2, .2):
            m.cyl("HydrantPink", x, y + e, .035, SL + .41, SL + .51, n=8, cap=True)
    dorm_plaza()


OX = (279.0, -54.2)
OXB = (OX[0] - 4.6, OX[0] + 4.6, OX[1] - 3.3, OX[1] + 3.3)         # 石牛外面一圈不锈钢栏杆围的草地
FRONT = [(255.0, 257.3, -48.9, -46.75), (261.7, 265.8, -48.9, -46.75), (292.4, 294.7, -48.9, -45.6), (299.1, 303.2, -48.9, -45.6)]    # 山墙根的花坛


def dorm_plaza():
    """食堂对面、宿舍西头的花砖广场：红底黄绿格，山墙根有花坛和树，中间围着石牛（2022-08、2023-09 图文，V0001:512）。"""
    beds = FRONT + [OXB]
    out = lambda x, y: any(a < x < b and e < y < g for a, b, e, g in beds)  # noqa: E731
    x0, x1, y0, y1 = KX1 + .18, 313.0, HE + .18, -46.6
    for a, b, e, g in nt.relief_paving(m, rng, x0, x1, y0, y1, .11, nt.plaid(4, 1, True), skip=out):
        for _ in range(3):
            put("GrassC" if rng.random() < .6 else "WeedA", rng.uniform(a, b), rng.uniform(e, g), .08, None, rng.uniform(.2, .5))
    ys = sorted({y0, y1, *[v for q in beds for v in q[2:] if y0 < v < y1]})
    for e, g in zip(ys, ys[1:]):                       # 缝底：绕开花坛一条条铺
        s = x0
        for a, b, _, _ in sorted(q for q in beds if q[2] < (e + g) / 2 < q[3]):
            flat("JointDirt", s, a, e, g, .096)
            s = b
        flat("JointDirt", s, x1, e, g, .096)
    for _ in range(70):
        x, y, r = rng.uniform(x0 + .3, x1 - .3), rng.uniform(y0 + .3, y1 - .3), rng.uniform(.012, .06)
        if not out(x, y):
            nt.blob(m, rng, ("Silt", "OldConcrete", "Tar")[int(rng.integers(3))], x, y, r, .1178, 13, sq=rng.uniform(.4, 1))
            put("LitterA" if rng.random() < .5 else "LitterB", rng.uniform(x0, x1), rng.uniform(y0, y1), .12, None, rng.uniform(.4, .9))
    for a, b, e, g in beds:
        nt.lawn(m, put, rng, a + .05, b - .05, e + .05, g - .02, .13, dens=1.5, weeds=.22, away=lambda x, y: np.maximum(np.abs(x - OX[0]) - 1.72, np.abs(y - OX[1]) - 1.15), cell=.35)
    for k, (a, b, e, g) in enumerate(FRONT):           # 红边花坛
        for p, q in (((a, g), (a, e)), ((a, e), (b, e)), ((b, e), (b, g))):
            L = math.dist(p, q)
            G, s = Frame(m, p, (q[0] - p[0], q[1] - p[1]), (p[1] - q[1], q[0] - p[0])), 0.0
            while s < L - .05:
                t = min(L, s + .60 + rng.normal(0, .01))
                G.box("BedRed" if rng.random() < .72 else "BedRedD", s + .003, t - .003, -.065 + rng.normal(0, .004), .065, -.05, .28 + rng.normal(0, .004), "", .012)
                s = t
        if k % 2:
            put(("CampB", "RoundB")[k // 2], (a + b) / 2 + .3, e + 1.0, .11, None, .74)
        else:
            nt.hedge(m, put, rng, a + .2, e + .75, b - .2, e + .75, .13, 1.0, 1.0)
    # 石牛
    x, y = OX
    F.box("GraniteBlack", x - 1.72, x + 1.72, y - 1.15, y + 1.15, -.05, .56, "u", .008)
    for i in range(4):                                 # 台面一块块黑花岗石，缝里灰浆发白
        F.box("GraniteBlack", x - 1.76 + .88 * i + .003, x - 1.76 + .88 * (i + 1) - .003, y - 1.19, y + 1.19, .56, .60 + rng.normal(0, .001), "", .004)
        F.box("Mortar", x - 1.76 + .88 * i - .003, x - 1.76 + .88 * i + .003, y - 1.18, y + 1.18, .55, .5985, "", 0) if i else None
    F.box("Mortar", x - .006, x + .006, y - 1.1545, y - 1.14, .0, .55, "b", 0)
    import letters as lt
    import sculpt as sc
    import worn
    for (T, N), z in ((sc.slab_rock(1.98, .80, .34, 31, .075, plain=.42), .59), (sc.slab_rock(1.78, .66, .25, 47, .070), .905), (sc.ox(), 1.125)):
        e = np.clip(.42 + .22 * sc.wob(T, .5, 9) + .30 * N[..., 2], .0, .95)      # 朝上的地方磨得发黄
        sc.add(m, "OxStone", T, worn.code(N, e, np.full(e.shape, .5)), (x, y, z), math.pi)
    W_ = Frame(m, (x, y - .405), (-1, 0), (0, -1))     # 朝路（西）的一面，字从左（北）往右（南）
    F.box("OxStone", x - .43, x + .43, y - .418, y - .36, .655, .885, "", .01)
    lt.line(W_, "Gold", "牛气冲天", -.27, .27, .77, .15, o=.024, thick=.003, font="STXINGKA.TTF")
    a, b, e, g = OXB
    n = 0
    for p, q in (((a, e), (b, e)), ((b, e), (b, g)), ((b, g), (a, g)), ((a, g), (a, e))):    # 不锈钢栏杆
        L = math.dist(p, q)
        G = Frame(m, p, (q[0] - p[0], q[1] - p[1]), (p[1] - q[1], q[0] - p[0]))
        k = max(2, round(L / 1.7))
        G.box("Curb", 0, L, -.07, .07, -.05, .17, "", .012)
        for i in range(k):
            s = L * i / k
            c0 = G.pt(s, 0, 0)
            lean = rng.normal(0, .008)
            m.tube("Steel", [(c0[0], c0[1], .15), (c0[0] + lean, c0[1], 1.10)], .026, 10), m.cyl("Steel", c0[0] + lean, c0[1], .040, 1.10, 1.145, r1=.028, n=10, cap=True)
            for j in range(1, 14):
                c1 = G.pt(s + L / k * j / 14, 0, 0)
                if rng.random() > .012:
                    m.cyl("Steel", c1[0], c1[1], .0085, .24, .97, n=6)
        for z in (.24, .97):
            m.tube("Steel", [G.pt(0, 0, z), G.pt(L * .5, rng.normal(0, .01), z + rng.normal(0, .006)), G.pt(L, 0, z)], .017, 8)

# ---------------------------------------------------------------- 草坪
PATH = smooth([(148.6, -45.5), (145.0, -55), *[(float(rv.bank_x(rv.NORTH, y)) + 4.3, y) for y in range(-62, -106, -6)], (170.5, -116), (180.4, -126.5)], 1.0, 16)
ISLES = (((173.6, -112.0), 4.0, 6.6, .30), ((172.3, -92.5), 5.6, 8.6, .35))   # 造型松小岛：中心、半宽、半长、朝向


def isle(q, a, b, w):
    """路边的造型花岛：弯弯的一圈，里面地被、卧石、小松。"""
    t = np.linspace(0, 2 * math.pi, 73)
    k = 1 + .10 * np.sin(2 * t + 1.1) + .07 * np.sin(3 * t + .4)
    u, v = a * k * np.cos(t), b * k * np.sin(t)
    P = np.stack([q[0] + u * math.cos(w) - v * math.sin(w), q[1] + u * math.sin(w) + v * math.cos(w)], 1)
    C = np.array(q)
    hz = lambda r: .09 + .42 * (1 - r ** 2)
    for r0, r1 in zip((0, .25, .5, .75), (.25, .5, .75, 1.0)):
        A, B = C + (P - C) * r0, C + (P - C) * r1
        pos = np.stack([np.column_stack([A, np.full(73, hz(r0))]), np.column_stack([B, np.full(73, hz(r1) if r1 < 1 else .03)])])
        m.grid("SoilDry", pos, np.full(pos.shape, [0, 0, 1.]), pos[..., [1, 0]])
    for r, n, s in ((.93, 62, (.42, .6)), (.74, 40, (.5, .75)), (.52, 22, (.5, .8))):  # 外圈地被（麦冬、小叶灌木）
        for i in range(n):
            j = int(i / n * 72)
            if r < .9 and rng.random() < .35 or r > .9 and 20 < j < 27:
                continue
            x, y = C + (P[j] - C) * (r + rng.normal(0, .035))
            put(("HedgeC", "HedgeD", "BallD", "BallC")[int(rng.integers(4))], x, y, hz(r) - .12, None, rng.uniform(*s))
    for i in range(7):
        j = int(rng.integers(72))
        r = rng.uniform(.35, .9)
        x, y = C + (P[j] - C) * r
        put("RockA" if i % 3 else "RockB", x, y, hz(r) - .05, None, rng.uniform(.45, .95))
    for dx, dy, s in ((.2, -2.2, .42), (-1.0, 1.6, .36)):
        put("TreeP", q[0] + dx, q[1] + dy, hz(.4) - .05, None, s)
    put("BallA", q[0] + 1.4, q[1] + .4, hz(.3), None, 1.3), put("TreeE", q[0] - .6, q[1] - .2, hz(.1), None, .62)
    return P


BX0, BX1, BY0, BY1, S = 112.0, 320.0, -159.0, 20.0, .2


def used(polys):
    """已经占掉的地方：路、石板、楼、河。返回离它们多远。"""
    im = np.zeros((int((BX1 - BX0) / S), int((BY1 - BY0) / S)), np.uint8)
    px = lambda q: np.round((np.asarray(q, float)[..., ::-1] - [BY0, BX0]) / S * 16).astype(np.int32)

    def fill(T, hi):
        T = T[(T[..., 2].min(1) < hi) & (T[..., 2].max(1) > -.05)]
        for q in px(T[..., :2]):
            cv2.fillConvexPoly(im, q, 1, shift=4)
    for parts in m.d.values():
        fill(np.concatenate([p[0] for p in parts]).reshape(-1, 3, 3), 1.2)
    for n in ("River", "Gym", "Canteen", "Wenchang"):
        for _, t in load(ROOT / "generated" / "meshes" / f"SM_{n}.glb"):
            fill(t, 99 if n != "River" else 1.2)
    for p in polys + [[rv.loc(q) for q in c.RIVER]] + [[rv.loc(q) for q in c.to_ground(b[2], b[4])] for b in c.BUILDINGS if b[0] in ("SmallCanteen", "Canteen_Link") or b[0].startswith("Dorm")]:
        cv2.fillPoly(im, [px(p)], 1, shift=4)
    return cv2.distanceTransform(1 - im, cv2.DIST_L2, 5) * S


def lawns(D):
    def away(x, y):
        i, j = ((np.asarray(x, float) - BX0) / S).astype(int).clip(0, D.shape[0] - 1), ((np.asarray(y, float) - BY0) / S).astype(int).clip(0, D.shape[1] - 1)
        return np.where(D[i, j] > 0, D[i, j] - .06, -1.0)
    edge = np.array([rv.loc(p) for p in c.BOUNDARY])
    bank = lambda x, y: np.minimum(away(x, y), np.asarray(x, float) - np.interp(y, np.linspace(-160, 0, 80), [float(rv.bank_x(rv.NORTH, v)) for v in np.linspace(-160, 0, 80)]) - 2.7)
    W = lambda f: (lambda x, y: np.minimum(f(x, y), np.asarray(y, float) + 157.8))
    for x0, x1, y0, y1, d, f in ((124, 185, -112, -38, .95, bank), (150, 194, -157.5, -112, .8, W(bank)), (199.5, 237.5, -81, -69, 1.1, away), (235.8, 242.6, -151.5, -70, 1.0, away),
                                 (194, 242.6, -152, -148.5, .9, away), (194, 242.6, -158, -155, .8, W(away)), (251, 306, -157.8, -113.5, .8, W(away))):
        nt.lawn(m, put, rng, x0, x1, y0, y1, .06, dens=d, away=f, cell=.6)
    return away


def staked(k, x, y, s):
    """刚栽几年的小树：三根木撑，土面一圈没长草。"""
    put(k, x, y, .05, None, s)
    a0, h = rng.uniform(0, 6), rng.uniform(1.25, 1.6)
    for a in a0 + np.arange(3) * 2.094 + rng.normal(0, .12, 3):
        r = rng.uniform(.75, .95)
        m.tube("BoardWood", [(x + r * math.cos(a), y + r * math.sin(a), .0), (x + .04 * math.cos(a), y + .04 * math.sin(a), h)], .026, 6)
    nt.blob(m, rng, "SoilDry", x, y, rng.uniform(.5, .8), .125, 24)


def planting():
    # 体育馆东墙根的圆球、草地上的小树（V0001:302）
    for x in np.arange(201.5, 231.5, 2.1):
        put("BallA" if rng.random() < .6 else "BallB", x + rng.uniform(-.2, .2), -79.6 + rng.uniform(-.15, .15), .05, None, rng.uniform(.75, 1.0))
    for x in (204, 211.5, 219, 226.5, 234):
        staked(("TreeB", "TreeD")[int(x) % 2], x + rng.normal(0, .4), -74.6 + rng.uniform(-.5, .5), rng.uniform(.58, .8))
    for y in np.arange(-146, -80, 7.2):   # 体育馆北面一排
        staked("TreeD" if rng.random() < .5 else "TreeB", 239.4 + rng.normal(0, .15), y + rng.normal(0, .5), rng.uniform(.6, .85))
    for x, y, k, s in ((177.6, -106.2, "DeodarB", .62), (177.4, -122.5, "TreeB", .62), (178.0, -133.5, "TreeD", .62), (179.5, -141.5, "TreeB", .66), (176.8, -71.0, "TreeH", 1.35), (171.6, -66.2, "TreeG", 1.42), (174.6, -76.4, "CedarB", .72)):
        staked(k, x, y, s) if s < .7 and k != "DeodarB" else put(k, x, y, .05, None, s)
    for x, y, s in ((176.0, -100.5, 1.1), (178.3, -118.0, 1.2), (176.4, -128.0, 1.2), (166.8, -104.4, 1.2), (160.0, -88.5, 1.3), (164.5, -79.0, 1.4), (154.5, -67.0, 1.3)):
        put("BallA", x, y, .04, None, s)
    for y in np.arange(-152, -116, 6.5):  # 食堂西厅前后
        put(("TreeA", "TreeC", "TreeB")[int(rng.integers(3))], 257.5 + rng.uniform(-1, 1), y, .05, None, rng.uniform(.85, 1.05))
    for x in np.arange(268, 304, 7.5):
        put(("TreeA", "TreeC")[int(rng.integers(2))], x, -147 + rng.uniform(-2, 2), .05, None, rng.uniform(.9, 1.1))


if __name__ == "__main__":
    roads(), lane(), canteen_side()
    ribbon("SlabWalk", PATH, .72, .10), ribbon("Ground", PATH, 1.55, .02)
    for x, y, d in ((178.0, -72.6, 1), (212, -71.2, 1), (240.6, -88.5, 1), (268, -59.4, -1), (293, -59.4, -1), (240.6, -108, 1), (240.6, -135, 1)):
        lamp(x, y, d)
    road_wear(), ring_wear(), slab_wear()
    polys = [np.array(q[0]) + (isle(*q) - np.array(q[0])) * .92 for q in ISLES]
    lawns(used(polys)), planting()
    DENT.press(m)
    nt.warp(m)
    out = nt.dump(ROOT / "generated" / "instances_North.json", INST, 451, nt.relief)
    al, (ox, oy) = math.radians(3.0), c.to_world([(500, 1524)])[0]
    (ROOT / "generated" / "lamps_North.json").write_text(json.dumps([[float(ox + (x * math.cos(al) - y * math.sin(al)) * 100), float(oy + (x * math.sin(al) + y * math.cos(al)) * 100), (z + float(nt.relief(x, y))) * 100, r * 100, k] for x, y, z, r, k in LAMPS]))
    m.save(ROOT / "generated" / "meshes" / "SM_NorthSite.glb")
    print("桥北地面", m.count(), sorted(m.d), {k: len(v) for k, v in out.items()})
