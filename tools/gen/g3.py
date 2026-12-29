"""高三教学楼：照 2025 年 4K 俯拍、2023～2024 年图文逐格做（docs/校园资料.md「高三楼」）。

南楼 3 层、北楼 4 层，中间中连廊和东连廊；楼脚位置由卫星图屋顶边按斜拍修正（每高 1 米往北 0.3 米、往东 0.15 米）反推。
一格 3.25 米、层高 3.7 米：由俯拍里柱距和楼板的比例加卫星图量出来的长度算的，登记在 reference/measurements.csv。
由 north.py 调用。
"""
import math

import numpy as np

import ageing as ag
import letters as lt
import natural as nt
import south_court as sc
from meshkit import Frame, Mesh

FH, B0, BAY, PA = 3.7, .9, 3.25, .96                      # 层高、一层地面、一格宽、栏板连压顶高
BR, BRD, BRN, PW, WS, CC, PD = "G3Brick", "G3BrickD", "G3BrickN", "PaintWhite", "WhiteStrip", "CapStone", "PaintDirty"
ZS, ZN = B0 + 3 * FH, B0 + 4 * FH                         # 南北楼最上一层的顶
RISE = .95                                               # 最上层楼板到屋面（砖带加挑檐）
YC = -65.2                                               # 门厅正中
rng, INST, LAMPS = np.random.default_rng(2025), None, None


def put(kind, x, y, z=0.0, yaw=None, s=1.0):
    if kind in ("Osmanthus", "PineBush") and rng.random() < .5:
        kind += "B"
    INST.setdefault(kind, []).append((x, y, z, rng.uniform(0, 360) if yaw is None else yaw, s))


def fr(m, x, y, ox, oy):
    """立面坐标：朝外 (ox, oy)，走向是站在外面看的右手边，字不会反。"""
    return Frame(m, (x, y), (oy, -ox), (ox, oy))


def flat(m, mat, x0, x1, y0, y1, z, up=1):
    m.quad(mat, (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), (0, 0, up))


PIC = {"信": (320, 0, 480, 2048), "灵气": (480, 0, 640, 2048), "灵活": (0, 0, 160, 2048), "百日": (160, 0, 320, 2048), "红1": (1820, 0, 1884, 576), "红2": (1892, 0, 1956, 576), "红3": (1964, 0, 2028, 576), "潜心": (660, 0, 980, 600), "主动": (1000, 0, 1320, 600), "画1": (1340, 0, 1560, 640), "画2": (1580, 0, 1800, 640),
       **{"版%d" % i: (x, y, x + 660, y + 390) for i, (x, y) in enumerate(((660, 680), (1340, 680), (660, 1090), (1340, 1090)))}, "栏头": (660, 1500, 2000, 1600)}


def pic(F, key, s0, s1, z0, z1, o):
    """贴图拼图里的一张画贴在立面上。"""
    a, b, c, d = (v / 2048 for v in PIC[key])
    F.face("G3Posters", s0, s1, z0, z1, o, [(a + 1e-3, d - 1e-3), (c - 1e-3, d - 1e-3), (c - 1e-3, b + 1e-3), (a + 1e-3, b + 1e-3)])


def banner(F, key, s, z0, z1, o, w=.78):
    """竖挂的红布条幅：有一点兜风的起伏，上下各一根杆。"""
    a, b, c, d = (v / 2048 for v in PIC[key])
    S, Z, f = np.linspace(-w / 2, w / 2, 5), np.linspace(z0, z1, 34), rng.uniform(0, 6)
    d = b + (d - b) * min(1, (z1 - z0) / w * (PIC[key][2] - PIC[key][0]) / (PIC[key][3] - PIC[key][1]))
    W = lambda x, z: o + .05 + .028 * math.sin(z * 1.9 + f) + .016 * math.sin(z * 4.3 + x * 3 + f)  # noqa: E731
    P = np.array([[F.pt(s + x, W(x, z), z) for x in S] for z in Z])
    N = np.array([[F.vec(-.05 * math.cos(z * 4.3 + x * 3 + f), 1, -.053 * math.cos(z * 1.9 + f) - .07 * math.cos(z * 4.3 + x * 3 + f)) for x in S] for z in Z])
    U = np.array([[(a + 2e-3 + (c - a - 4e-3) * (x / w + .5), d - (d - b) * (z - z0) / (z1 - z0)) for x in S] for z in Z])
    F.m.grid("G3Posters", P, N, U), F.m.grid("ClothRed", P - np.array(F.vec(0, .006, 0)), -N, U)
    for z in (z0, z1):
        F.m.tube("SteelGrey", [F.pt(s - w / 2 - .04, W(0, z), z), F.pt(s + w / 2 + .04, W(0, z), z)], .014, 6)


def clip_line(m, P, z, w=.8, h=.75):
    """推平的绿篱：沿折线一米一段接起来，里面有实心。"""
    P = np.asarray(P, float)
    L = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    n = max(1, round(L[-1] / .96))
    q = np.linspace(0, L[-1], n + 1)
    X = np.column_stack([np.interp(q, L, P[:, i]) for i in (0, 1)])
    for a, b in zip(X, X[1:]):
        l_ = math.dist(a, b)
        put("ClipH" if rng.random() < .5 else "ClipI", *((a + b) / 2), z, math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) + 180 * int(rng.integers(2)) + rng.normal(0, .5), [l_ * 1.03, w / .8, h / .75 * rng.uniform(.985, 1.015)])


def lamp(m, x, y, z, r=.14):
    m.cyl("Lamp", x, y, r, z - .06, z, n=16, cap=True)


# ---------------------------------------------------------------- 敞廊立面
def pipe(F, s, z0, z1, o=.10):
    """白落水管：顶上带方漏斗，管箍，底下拐出来。"""
    p = F.pt(s, o, 0)
    F.m.cyl(PW, p[0], p[1], .055, z0 + .15, z1 - .25, n=10)
    F.box(PW, s - .13, s + .13, o - .10, o + .12, z1 - .28, z1, "", .02)
    F.box("Tar", s - .10, s + .10, o - .07, o + .09, z1 + .001, z1 + .003, "u", 0)
    for z in np.arange(z0 + .9 + rng.uniform(0, .5), z1 - .5, 1.85):
        F.m.cyl(PW, p[0], p[1], .068, z, z + .05, n=10, cap=True)
    F.m.tube(PW, [F.pt(s, o, z0 + .2), F.pt(s, o + .02, z0 + .1), F.pt(s, o + .16, z0 + .04)], .055, 8)


def ac(F, s, z, o):
    sc.rng = rng
    sc.ac_unit(F, s, z, o)


def clutter(F, s0, s1, z, o):
    """栏板压顶上堆的书、衣服、盒子（俯拍里几乎每格都有）。"""
    s = s0 + rng.uniform(.1, .8)
    while s < s1 - .5:
        w, d, h = rng.uniform(.22, .5), rng.uniform(.18, .26), rng.uniform(.05, .22)
        F.box(str(rng.choice(["Paper", "ClothGrey", "ClothKhaki", "UniNavy", "UniBlue", "PanelBlue", "DormCurtain", "ClothRed"], p=[.26, .18, .16, .14, .10, .06, .06, .04])),
              s, min(s + w, s1 - .05), o - d / 2, o + d / 2, z, z + h, "u", .03)
        s += w + rng.gamma(1.4, .55)


def band(F, s0, s1, z, o, ends="", brick=.80, beam=.68, thin=True, cap=True):
    """一条楼板边：从上到下 压顶、砖栏板、白梁、细砖线、白线。z 是楼面高度。"""
    k = {"l": "l" not in ends, "r": "r" not in ends}
    sk = "".join(q for q in "lr" if k[q])
    if cap:
        F.box(BR, s0, s1, o - .16, o - .05, z - .01, z + brick, "ut" + sk, .004)
        F.box(CC, s0, s1, o - .24, o + .02, z + brick, z + brick + .16, sk, .018)
        F.face(PW, s0, s1, z, z + brick, o - .161) if False else F.box(PW, s0, s1, o - .175, o - .16, z, z + brick, "futlr", 0)
    F.box(PW, s0, s1, o - .30, o, z - beam, z - .007, sk, .012)
    if thin:
        F.box(BR, s0, s1, o - .28, o - .045, z - beam - .11, z - beam, "t" + sk, 0)
        F.box(PW, s0, s1, o - .29, o - .01, z - beam - .20, z - beam - .11, sk, .008)
    for s in np.arange(s0 + .3, s1 - .1, .55):            # 压顶两头和梁底淌下来的脏水
        if rng.random() < .22:
            ag.run(F, rng, PD, s + rng.uniform(-.2, .2), z - .003, rng.uniform(.03, .11), rng.uniform(.3, .9) * beam, o + .004)
        if cap and rng.random() < .16:
            ag.run(F, rng, BRD, s + rng.uniform(-.2, .2), z + brick - .003, rng.uniform(.04, .15), rng.uniform(.3, .95) * brick, o - .046)


def inside(F, s0, s1, z, o, kind, bw, floor):
    """敞廊里面那道墙。kind：L 左门右小窗，R 反过来，M 三联大窗，W 两扇窗，- 白墙。"""
    H, D, zt = [], [], z + FH - .30
    sill, head = z + .95, z + 2.72
    if kind in "LR":
        d, w = (s0 + .30, s0 + 1.26), (s1 - 1.40, s1 - .10)
        if kind == "R":
            d, w = (s1 - 1.26, s1 - .30), (s0 + .10, s0 + 1.40)
        D.append((*d, z + .02, z + 2.72)), H.append((*w, sill, head, 2))
    elif kind == "M":
        H.append((s0 + .34, s1 - .34, sill, head, 4))
    elif kind == "W":
        H.append((s0 + .70, s1 - .55, sill, head, 3))
    F.wall(PW, s0, s1, z, zt, [h[:4] for h in H] + D, .14, o)
    F.box("WhiteStrip" if floor == 0 else PW, s0, s1, o, o + .02, z, z + .10, "blru", 0)      # 踢脚
    sc.rng = rng
    for h in H:
        sc.window(F, h[0], h[1], h[2], h[3], o - .07, h[4], .70)
        F.box(CC, h[0] - .05, h[1] + .05, o - .05, o + .06, h[2] - .07, h[2] + .009, "b", .01)
    for d in D:
        sc.door(F, *d, o)
        c = d[1] + .22 if kind == "L" else d[0] - .22      # 班牌、开关盒
        F.box("PanelBlue", c - .13, c + .13, o, o + .02, z + 1.75, z + 1.95, "b", .003), F.box("Paper", c - .09, c + .09, o, o + .012, z + 1.25, z + 1.52, "b", 0)
        if rng.random() < .8:
            ac(F, (d[0] + d[1]) / 2 + (-.35 if kind == "L" else .35) * 0, z + 2.05 if False else z + 2.76, o) if zt - z > 3.5 else None
    if kind in "LR" and rng.random() < .75:               # 外机挂在柱子内侧，俯拍里每间教室门边都有一台
        s = s0 + .24 if kind == "L" else s1 - .24
        G = Frame(F.m, F.pt(s, o + .75, 0)[:2], F.vec(0, 1, 0)[:2], F.vec(1 if kind == "L" else -1, 0, 0)[:2])
        ac(G, 0, z + 1.55 + rng.normal(0, .12), -.08)


def loggia(F, bays, bw, floors, deep=2.1, text=None, doors=(), pipes=(), side=PW, eave=.8, ends=(0, 0), wide=.38, clut=.5, cols=True, ground=True):
    """一段敞廊立面，s 从 0 到 len(bays)*bw。柱子正面是 o=0。ends 是两头檐口多挑出去多少。"""
    m, n, L = F.m, len(bays), len(bays) * bw
    zt, ob = B0 + floors * FH, -.32
    for i in range(n + 1 if cols else 0):
        s = i * bw
        F.box(PW, s - wide / 2, s + wide / 2, -.07, 0, 0, zt + .72, "ub", .014)
        F.box(side, s - wide / 2 + .02, s + wide / 2 - .02, -.62, -.07, 0, zt + .72, "ubf", .01)
        for f in range(floors):
            if rng.random() < .5:
                ag.run(F, rng, PD, s + rng.uniform(-.1, .1), B0 + f * FH + rng.uniform(.5, 3.2), rng.uniform(.03, .09), rng.uniform(.3, 1.6), .004)
        F.box(PD, s - wide / 2 - .006, s + wide / 2 + .006, -.05, .006, 0, .16 + rng.uniform(0, .12), "ub", 0)
    a, b = wide / 2 - .02, bw - wide / 2 + .02
    for f in range(floors):
        z = B0 + f * FH
        for i, k in enumerate(bays):
            s = i * bw
            if k == "B":                                  # 砖墙带窗
                h = (s + bw * .5 - .82, s + bw * .5 + .82, z + .95, z + 2.75)
                F.wall(BR, s + a, s + b, z, z + FH - .86, [h], .16, ob + .1)
                sc.rng = rng
                sc.window(F, *h, ob - .02, 2, .68), F.box(CC, h[0] - .07, h[1] + .07, ob, ob + .17, h[2] - .10, h[2] + .009, "b", .01)
                band(F, s + a, s + b, z, ob + .15, cap=False, thin=False, beam=.68)
                F.box(PW, s + a, s + b, ob - .02, ob + .115, z + FH - .86, z + FH - .68, "lr", 0)
                continue
            if k == "G" and f == floors - 1:              # 中连廊顶上那格：灰玻璃
                for j in range(4):
                    u, v = s + a + (b - a) * j / 4, s + a + (b - a) * (j + 1) / 4
                    F.face("Frosted", u, v, z + .1, z + FH - .86, ob), F.box("Alu", u - .03, u + .03, ob - .03, ob + .05, z, z + FH - .86, "but", 0)
                F.box("Alu", s + a, s + b, ob - .03, ob + .05, z + 1.6, z + 1.66, "blr", 0)
                band(F, s + a, s + b, z, ob + .22, cap=False)
                continue
            if k == "G":
                continue
            inside(F, s, s + bw, z, -deep, k, bw, f)
            flat_ = lambda mat, zz, up, s=s: m.quad(mat, F.pt(s, ob, zz), F.pt(s + bw, ob, zz), F.pt(s + bw, -deep, zz), F.pt(s, -deep, zz), (0, 0, up))  # noqa: E731
            flat_("G3Floor", z + .007, 1), flat_(PW, z + FH - .32, -1)
            if i:
                F.box(PW, s - .11, s + .11, -deep, ob - .28, z + FH - .72, z + FH - .32, "tbf", .01)
            if i % 2 == 0:
                q = F.pt(s + bw / 2, -1.1, 0)
                lamp(m, q[0], q[1], z + FH - .32)
            dr = f == 0 and i in doors
            if f or not dr:
                band(F, s + a, s + b, z, ob + .22, cap=True) if f else (band(F, s + a, s + b, z, ob + .22, beam=.12, thin=False), F.box(BR, s + a, s + b, ob - .1, ob + .17, -.2, z - .12, 'uttlrb', 0))
                if rng.random() < clut:
                    clutter(F, s + a + .1, s + b - .1, z + PA, ob + .10)
            else:                                         # 一层门洞：半格栏板、半格台阶
                g = (s + a, s + 1.62) if k == "L" else (s + bw - 1.62, s + b)
                p = (s + 1.62, s + b) if k == "L" else (s + a, s + bw - 1.62)
                band(F, *p, z, ob + .22, beam=.12, thin=False, ends="l" if k == "L" else "r"), F.box(BR, *p, ob - .1, ob + .17, -.2, z - .12, 'utb', 0)
                for j in range(5):
                    F.box("StepMaroon", g[0], g[1], ob - .1 if j == 4 else 0, .30 * (5 - j) + ob + .1, B0 * j / 5, B0 * (j + 1) / 5 - (0 if j < 4 else .009), "bu", .012)
        if f == floors - 1:
            break
    for i in range(n):                                    # 顶上一道：梁、砖带、檐下小白块
        s = i * bw
        F.box(PW, s + a, s + b, ob - .1, ob + .22, zt - .68, zt, "lrt", .012), F.box(BR, s + a, s + b, ob, ob + .175, zt - .79, zt - .68, "tlr", 0), F.box(PW, s + a, s + b, ob - .1, ob + .21, zt - .88, zt - .79, "lr", .008)
        F.box(BR, s + a, s + b, ob - .1, ob + .17, zt, zt + .72, "utlrb", 0)
        for j in range(4):
            c = s + bw * (j + .5) / 4
            F.box(PW, c - .07, c + .07, ob + .1, eave * .55, zt + .54, zt + .72, "tb", .01)
        for q in np.arange(s + .4, s + bw - .2, .7):
            if rng.random() < .35:
                ag.run(F, rng, PD, q, zt - .003, rng.uniform(.03, .12), rng.uniform(.15, .6), ob + .224)
    for s, e in ((0, 1), (L, -1)):
        F.box(PW, s - .12, s + .12, -deep, ob - .05, B0, zt, "utb", 0)
    eaves(F, -ends[0], L + ends[1], zt + .72, eave)
    for s in pipes:
        pipe(F, s * bw + wide / 2 + .10, .0, zt - .10)
    if text:
        for i, t in enumerate(text):                      # 三层栏板上的金字，一格一字或两字
            for j, ch in enumerate(t):
                s = bw * (i + (j + 1) / (len(t) + 1)) if len(t) > 1 else bw * (i + .5)
                lt.put(F, "GoldG3", ch, s, B0 + 2 * FH + .11, 1.36 if len(t) == 1 else 1.20, ob + .225, .09, side="GoldG3D", font="STXINWEI.TTF+10", wide=1.06)


def eaves(F, s0, s1, z, out, back=.5):
    """挑檐板：白边，板边有水渍；上面是卷材。"""
    F.box(PW, s0, s1, -back, out, z, z + .24, "tb", .016)
    n = max(2, round((s1 - s0) / 1.1))
    for s in np.linspace(s0, s1, n):
        s += rng.uniform(-.3, .3)
        if rng.random() < .55 and s0 + .1 < s < s1 - .1:
            ag.run(F, rng, PD, s, z + .236, rng.uniform(.03, .22), rng.uniform(.06, .19), out + .004)
    F.box("SteelGrey", s0 + .1, s1 - .1, out - .10, out - .085, z + .33, z + .345, "lr", 0)   # 避雷带
    for s in np.arange(s0 + .3, s1, 1.05):
        F.box("SteelGrey", s - .008, s + .008, out - .10, out - .085, z + .24, z + .335, "u", 0)


def roof(m, x0, x1, y0, y1, z, black=(), vents=0, stripes=True):
    """黑卷材屋面：搭接缝、补过的深色块、一道道灰白旧痕、通气管。"""
    flat(m, "RoofBlack", x0, x1, y0, y1, z)
    for x in np.arange(x0 + 1.0, x1, 1.0):
        flat(m, "Tar", x, x + .035, y0, y1, z + .006)
    A = (x1 - x0) * (y1 - y0)
    for _ in range(int(A / 14)):
        ag.stain(m, rng, "RoofBlackL", rng.uniform(x0 + .6, x1 - .6), rng.uniform(y0 + 1.6, y1 - 1.6), rng.uniform(.35, 1.2), z + .012, rng.uniform(.12, .4), math.pi / 2 + rng.normal(0, .15), 26, False) if stripes else None
    for _ in range(int(A / 90)):
        a, b = rng.uniform(x0 + 1, x1 - 2.2), rng.uniform(y0 + 1, y1 - 3)
        flat(m, "Tar", a, a + rng.uniform(.7, 1.1), b, b + rng.uniform(1, 2.6), z + .018)
    for y in np.linspace(y0 + 3.5, y1 - 3.5, vents) if vents else ():
        x = (x0 + x1) / 2 + rng.normal(0, .3)
        m.cyl("SteelGrey", x, y, .06, z, z + rng.uniform(.6, .8), n=10, cap=True), m.cyl("Tar", x, y, .11, z, z + .10, r1=.065, n=10)


def upstand(m, pts, z, h=.55, t=.24, mat="RoofBlack", cap="Tar"):
    """女儿墙：里面外面都包卷材。pts 是一段段 (x0, y0, x1, y1)。"""
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    for x0, y0, x1, y1 in pts:
        a, b, c, d = min(x0, x1) - (t / 2 if x0 == x1 else 0), max(x0, x1) + (t / 2 if x0 == x1 else 0), min(y0, y1) - (t / 2 if y0 == y1 else 0), max(y0, y1) + (t / 2 if y0 == y1 else 0)
        F.box(mat, a, b, c, d, z - .05, z + h, "ut", 0), F.box(cap, a - .04, b + .04, c - .04, d + .04, z + h, z + h + .06, "", .01)


def roof_pipe(m, pts, z, r=.09):
    """屋面上那根白色粗管，隔两米多一个支墩。"""
    P = [(x, y, z) for x, y in pts]
    m.tube(PW, P, r, 10)
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    for a, b in zip(P, P[1:]):
        L = math.dist(a, b)
        for q in np.arange(1.0, L, 2.4):
            x, y = a[0] + (b[0] - a[0]) * q / L, a[1] + (b[1] - a[1]) * q / L
            F.box("CapStone", x - .13, x + .13, y - .13, y + .13, z - .30, z - r + .01, "u", .01)


# ---------------------------------------------------------------- 楼梯间
def brick_wall(F, L, z0, z1, lines, holes=(), s0=0.0):
    F.wall(BR, s0, L, z0, z1, list(holes), .16)
    for z in lines:
        cut = sorted([(h[0], h[1]) for h in holes if h[2] - .3 < z < h[3]])
        a = s0
        for u, v in cut + [(L, L)]:
            if u - a > .05:
                F.box(WS, a, u, 0, .018, z - .15, z + .15, "blr", 0)
            a = v
    ag.weather(F, rng, s0 + .1, L - .1, z0 + .05, z1, [h[:4] for h in holes], .0, BRD, BRN, None, .55, cracks=False)


def glazing(F, s0, s1, z0, z1, cols, rows, mat="ClearGlass", frame="MullDark", w=.05, vent=.0, o=0.0):
    """幕墙：细竖梃、横档，零星几扇上悬窗推开着。"""
    S, Z = np.linspace(s0, s1, cols + 1), rows if hasattr(rows, "__len__") else np.linspace(z0, z1, rows + 1)
    for i, (a, b) in enumerate(zip(S, S[1:])):
        for c, d in zip(Z, Z[1:]):
            if rng.random() < vent and d - c < 1.5:
                t = rng.uniform(.10, .28)
                p = [F.pt(a + .04, o + t, c), F.pt(b - .04, o + t, c), F.pt(b - .04, o + .03, d), F.pt(a + .04, o + .03, d)]
                F.m.quad(mat, *p, F.vec(0, 1, .2)), F.m.quad(mat, *[tuple(np.subtract(q, F.vec(0, .012, 0))) for q in p], F.vec(0, -1, -.2))
                F.m.tube(frame, p + p[:1], .02, 5)
                continue
            n = np.array(F.vec(0, 1, 0), float) + rng.normal(0, .005, 3)
            F.m.quad(mat, F.pt(a, o, c), F.pt(b, o, c), F.pt(b, o, d), F.pt(a, o, d), n)
    for i, s in enumerate(S):
        F.box(frame, s - w / 2, s + w / 2, o - .07, o + .03, z0, z1, "ut", .006)
    for z in Z:
        F.box(frame, s0, s1, o - .06, o + .025, z - w / 2, z + w / 2, "lr", .006)


def tower(m, x0, x1, y0, y1, zt, side, floors, z_in, glass_e=3.0):
    """楼梯间：朝南整面玻璃，外侧靠南一条玻璃（灰蓝框），里面真的有楼梯板、休息平台和栏杆；其余是带白线的砖墙。side：1 外侧朝东，-1 朝西。"""
    TG, half = "TowerGrey", [B0 + FH / 2 * k for k in range(1, 2 * floors + 3)]
    G = Frame(m, (0, 0), (1, 0), (0, 1))
    S, O = fr(m, x0, y0, -1, 0), fr(m, x0 if side > 0 else x0 + glass_e, y1 if side > 0 else y0, 0, side)
    W = y1 - y0
    # 南面
    S.box(TG, .012 if side > 0 else 0, .30, -.30, .06, 0, zt - .004, "u", .02), S.box(TG, W - .30, W if side > 0 else W - .012, -.30, .06, 0, zt - .004, "u", .02), S.box(TG, .30, W - .30, -.30, .06, zt - .55, zt, "lr", .02)
    rows = [.35] + [B0 + FH * k / 3 for k in range(0, int((zt - .55 - B0) / FH * 3) + 1)]
    rows = [r for r in rows if r < zt - .8] + [zt - .55]
    glazing(S, .30, W - .30, .35, zt - .55, 4, rows, vent=.05, o=-.06)
    S.box(TG, .30, W - .30, -.30, .05, 0, .35, "ulr", .01)
    # 外侧面：玻璃条加砖墙
    a, b = (0, glass_e) if side < 0 else (0, glass_e)
    if side > 0:                                          # 朝东：右手边是北，玻璃在左（南）
        glazing(O, .06, glass_e - .22, .35, zt - .55, 3, rows, vent=.05, o=-.06), O.box(TG, 0, .10, -.2, .05, 0, zt, "u", .01), O.box(TG, glass_e - .26, glass_e, -.25, .06, 0, zt, "u", .02)
        O.box(TG, .10, glass_e - .26, -.25, .05, zt - .55, zt, "lr", .01), O.box(TG, .10, glass_e - .26, -.25, .04, 0, .35, "ulr", .01)
        K = fr(m, x0 + glass_e, y1, 0, 1)
        brick_wall(K, x1 - x0 - glass_e, 0, zt, [z for z in half if z < zt - .4])
    else:                                                # 朝西：右手边是南，玻璃在右
        glazing(O, .22, glass_e - .06, .35, zt - .55, 3, rows, vent=.05, o=-.06), O.box(TG, glass_e - .10, glass_e, -.2, .05, 0, zt, "u", .01), O.box(TG, 0, .26, -.25, .06, 0, zt, "u", .02)
        O.box(TG, .26, glass_e - .10, -.25, .05, zt - .55, zt, "lr", .01), O.box(TG, .26, glass_e - .10, -.25, .04, 0, .35, "ulr", .01)
        K = fr(m, x1, y0, 0, -1)
        brick_wall(K, x1 - x0 - glass_e, 0, zt, [z for z in half if z < zt - .4])
    K = fr(m, x1, y1, 1, 0)
    brick_wall(K, W, 0, zt, [z for z in half if z < zt - .4], [(W / 2 - .5, W / 2 + .5, B0 + FH * f + 1.0, B0 + FH * f + 2.2) for f in range(floors)])
    sc.rng = rng
    for f in range(floors):
        sc.window(K, W / 2 - .5, W / 2 + .5, B0 + FH * f + 1.0, B0 + FH * f + 2.2, -.09, 2, 0)
    yi = y0 if side > 0 else y1                           # 朝里的一面：屋面以上露出来的那截
    K = fr(m, x1 if side > 0 else x0, yi, 0, -side)
    brick_wall(K, x1 - x0, z_in, zt, [z_in + 1.5])
    pipe(K, 1.0, z_in, zt - .3), pipe(K, 1.0, z_in, zt - .3) if False else None
    for r in np.arange(z_in + .5, zt, .32):               # 爬梯
        K.box("SteelGrey", 2.2, 2.62, .12, .14, r, r + .02, "", 0)
    for s in (2.2, 2.62):
        K.m.tube("SteelGrey", [K.pt(s, .13, z_in + .1), K.pt(s, .13, zt + .5)], .02, 6)
    G.box(CC, x0 - .10, x1 + .10, y0 - .10, y1 + .10, zt, zt + .16, "u", .02), flat(m, "RoofBlack", x0 + .1, x1 - .1, y0 + .1, y1 - .1, zt + .172)
    # 里面
    yo = y1 - .3 if side > 0 else y0 + .3
    for x, d in ((x1 - .2, -1),):
        m.quad(PW, (x, y0 + .1, 0), (x, y1 - .1, 0), (x, y1 - .1, zt - .1), (x, y0 + .1, zt - .1), (d, 0, 0))
    for y, d in ((y0 + .08, 1), (y1 - .08, -1)):
        a = x0 + .3 if (d < 0) != (side > 0) else x0 + glass_e
        m.quad(PW, (a, y, 0), (x1 - .2, y, 0), (x1 - .2, y, zt - .1), (a, y, zt - .1), (0, d, 0))
    flat(m, "G3Floor", x0 + .2, x1 - .2, y0 + .1, y1 - .1, B0 * .5), flat(m, PW, x0 + .2, x1 - .2, y0 + .1, y1 - .1, zt - .1, -1)
    m.cyl(PW, x0 + .75, (y0 + .75) if side > 0 else (y0 + .75), .22, 0, zt - .1, n=20)
    ym, n = (y0 + y1) / 2, 11
    for f in range(floors + (0 if z_in > zt - 3 else 1)):
        z = B0 + f * FH
        if z + .3 > zt - .5:
            break
        G.box(PW, x0 + .28, x0 + 1.55, y0 + .1, y1 - .1, z + FH / 2 - .16, z + FH / 2, "", .01) if z + FH / 2 < zt - 1 else None       # 靠窗的休息平台
        G.box(PW, x1 - 2.2, x1 - .2, y0 + .1, y1 - .1, z - .16, z, "", .01) if f else None
        for k, (ya, yb) in enumerate(((y0 + .15, ym - .08), (ym + .08, y1 - .15))):
            za, zb = (z, z + FH / 2) if k == 0 else (z + FH / 2, z + FH)
            if zb > zt - .9 or f >= floors - (0 if z_in < zt - 3 else 0) and k:
                continue
            xa, xb = (x1 - 2.2, x0 + 1.55) if k == 0 else (x0 + 1.55, x1 - 2.2)
            for j in range(n):
                p, q = xa + (xb - xa) * j / n, xa + (xb - xa) * (j + 1) / n
                G.box("CapStone", min(p, q), max(p, q), ya, yb, za + (zb - za) * j / n - .02, za + (zb - za) * (j + 1) / n, "u", 0)
            m.quad(PW, (xa, ya, za - .18), (xa, yb, za - .18), (xb, yb, zb - .18), (xb, ya, zb - .18), (0, 0, -1))
            r = yb - .05 if k == 0 else ya + .05
            m.tube("Steel", [(xa, r, za + 1.0), (xb, r, zb + 1.0)], .025, 6)
            for j in range(0, n, 2):
                t = (j + .5) / n
                m.tube("Steel", [(xa + (xb - xa) * t, r, za + (zb - za) * t + .1), (xa + (xb - xa) * t, r, za + (zb - za) * t + 1.0)], .010, 5)
        if z + FH / 2 < zt - 1.4:                          # 平台临窗的栏杆
            bars(m, (x0 + .40, y0 + .35), (x0 + .40, y1 - .35), z + FH / 2, "Steel", 1.0, .13)


def bars(m, a, b, z, mat, h=1.0, step=.12, r=.010):
    """竖条栏杆。"""
    a, b = np.array(a, float), np.array(b, float)
    L = np.linalg.norm(b - a)
    for zz, q in ((h, .024), (.10, .016)):
        m.tube(mat, [(*a, z + zz), (*b, z + zz)], q, 6)
    for t in np.arange(0, L + .01, step) / L:
        p = a + (b - a) * min(t, 1)
        m.cyl(mat, p[0], p[1], r if round(t * L / step) % 10 else .02, z, z + h, n=5)


def hbars(m, a, b, z, mat, h=1.0, n=5):
    """横条栏杆（两条连廊上的），隔 1.2 米一根立柱。"""
    a, b = np.array(a, float), np.array(b, float)
    L, t = np.linalg.norm(b - a), None
    F = Frame(m, a, b - a, (-(b - a)[1], (b - a)[0]))
    F.box(mat, 0, L, -.03, .03, z + h - .05, z + h, "lr", .008)
    for k in range(n):
        F.box(mat, 0, L, -.014, .014, z + .10 + (h - .22) * k / (n - 1) - .014, z + .10 + (h - .22) * k / (n - 1) + .014, "lrb", 0)
    for t in np.linspace(.04, L - .04, max(2, round(L / 1.2) + 1)):
        F.box(mat, t - .025, t + .025, -.025, .025, z, z + h - .05, "ut", 0)


# ---------------------------------------------------------------- 南楼
XW, XM, XSN, XMN = 502.3, 503.9, 513.9, 515.6             # 两翼柱面、中段立面、两翼和中段北边
WY, EY = (-108.8, -89.3), (-41.3, -21.8)                  # 两翼第一根和最后一根柱
M0, M1 = -88.35, -42.25                                   # 中段两头


def wing(m, y0, y1, out, bays):
    """南楼一翼的正面、尽头阳台和砖山墙。out=-1 尽头在西。"""
    F = fr(m, XW, y0, -1, 0)
    L = y1 - y0
    loggia(F, bays, BAY, 3, 2.1, pipes=(2, 4) if out < 0 else (0, 3, 5.72), side=BR, eave=1.0, ends=(.95, 2.9) if out > 0 else (2.9, .95), ground=False)
    s, e = (L, 1) if out > 0 else (0, -1)
    zt = ZS
    x = XW + 1.35                                         # 阳台后面的砖墙
    a, b = sorted((s + e * .15, s + e * 2.9))
    G = Frame(m, (x, y0), (0, 1), (-1, 0))
    H = [(s + e * 1.35 - .75, s + e * 1.35 + .75, B0 + f * FH + 1.0, B0 + f * FH + 2.45) for f in range(3)]
    brick_wall(G, b, 0, zt + RISE - .1, [B0 + FH * f + 1.25 - 1.5 for f in range(1, 4)] + [B0 + FH * f - .15 for f in range(1, 4)], H, a)
    sc.rng = rng
    for f, h in enumerate(H):
        sc.window(G, *h, -.09, 3, .66), G.box(CC, h[0] - .06, h[1] + .06, -.05, .08, h[2] - .08, h[2] + .009, "b", .01)
        z = B0 + f * FH
        p, q = sorted((s + e * .17, s + e * 1.95))
        band(F, p, q, z, -.10, ends="r" if e > 0 else "l") if f else band(F, p, q, z, -.10, ends="r" if e > 0 else "l", beam=.9, thin=False)
        E = Frame(m, F.pt(s + e * 1.95, -.10, 0)[:2], (1, 0), (0, e))       # 阳台侧边
        E.box(PW, 0, 1.25, -.26, 0, z - (.68 if f else .9), z, "br", .012), E.box(BR, 0, 1.25, -.16, -.05, z, z + .8, "btu", 0), E.box(CC, 0, 1.25, -.24, .02, z + .8, z + .96, "", .015)
        m.quad("G3Floor", F.pt(p, -.2, z), F.pt(q, -.2, z), F.pt(q, -1.35, z), F.pt(p, -1.35, z), (0, 0, 1)), m.quad(PW, F.pt(p, -.2, z - .3), F.pt(q, -.2, z - .3), F.pt(q, -1.35, z - .3), F.pt(p, -1.35, z - .3), (0, 0, -1)) if f else None
        if f != 1 or out < 0:
            ac(G, s + e * 2.42, z + 1.7 + rng.normal(0, .1), 0)
    pr = Frame(m, (XW + .1, y0), (0, 1), (-1, 0))         # 屋面上那段砖女儿墙
    p, q = sorted((s + e * -1.2, s + e * 2.9))
    pr.box(BR, p, q, -1.45, -1.2, zt + RISE - .05, zt + RISE + .85, "ut", 0), pr.box(CC, p - .05, q + .05, -1.52, -1.13, zt + RISE + .85, zt + RISE + 1.0, "", .015)
    # 靠门厅一头的侧墙：砖、白线、落水管
    s, e = (0, -1) if out > 0 else (L, 1)
    K = fr(m, XW + .62 if e < 0 else XM + .1, y0 + s + e * .17, 0, e) if e > 0 else fr(m, XM + .1, y0 + s - .17, 0, -1)
    if e > 0:
        K = fr(m, XW + .5, y0 + s + .17, 0, 1)
    brick_wall(K, XM - XW - .4, 0, zt + .72, [B0 + FH * f + d for f in range(4) for d in (.5, 2.3)])


def mid_front(m):
    """中段立面：两头各一格过渡、两格敞廊，中间接门厅。"""
    F = fr(m, XM, M0, -1, 0)
    o = lambda y: y - M0  # noqa: E731
    cut = [M0] + [YC + d for d in (-19.4, -16.05, -12.7, -9.35, -6, 6, 9.35, 12.7, 16.05, 19.4)] + [M1]
    kinds = "RWWRMMMLWWL"
    zt = ZS
    for i, (a, b) in enumerate(zip(cut, cut[1:])):
        a, b = o(a), o(b)
        parts = [(a, b, kinds[i])] if i != 5 else [(a + (b - a) * j / 4, a + (b - a) * (j + 1) / 4, "LMMR"[j]) for j in range(4)]
        for p, q, k in parts:
            for f in range(3):
                z = B0 + f * FH
                if f == 0 and i == 5:
                    continue
                inside(F, p, q, z, -2.0, k, q - p, f)
        for f in range(3):
            z = B0 + f * FH
            m.quad("G3Floor", F.pt(a, 0, z), F.pt(b, 0, z), F.pt(b, -2.0, z), F.pt(a, -2.0, z), (0, 0, 1)), m.quad(PW, F.pt(a, 0, z + FH - .32), F.pt(b, 0, z + FH - .32), F.pt(b, -2.0, z + FH - .32), F.pt(a, -2.0, z + FH - .32), (0, 0, -1))
            if i in (0, 1, 2, 8, 9, 10):
                band(F, a + .15, b - .15, z, -.02) if f else band(F, a + .15, b - .15, z, -.02, beam=.9, thin=False)
                if rng.random() < .6:
                    clutter(F, a + .3, b - .3, z + PA, -.14)
            elif f:
                F.box(PW, a, b, -.3, 0, z - .55, z - .007, "lr", .01)
            q = F.pt((a + b) / 2, -1.0, 0)
            lamp(m, q[0], q[1], z + FH - .32)
            if i in (0, 10) and f:
                ac(F, b - .55 if i == 0 else a + .55, z + 1.2, -2.0)
        if i in (0, 1, 2, 3, 7, 8, 9, 10):                 # 顶上：白梁、砖带
            F.box(PW, a + .15, b - .15, -.4, -.02, zt - .68, zt, "lrt", .01), F.box(BR, a + .15, b - .15, -.35, -.06, zt - .79, zt - .68, "tlr", 0), F.box(PW, a + .15, b - .15, -.4, -.03, zt - .88, zt - .79, "lr", .006)
            F.box(BR, a + .15, b - .15, -.4, -.06, zt, zt + .72, "utlrb", 0)
            for j in range(4):
                c = a + (b - a) * (j + .5) / 4
                F.box(PW, c - .07, c + .07, -.1, .35, zt + .54, zt + .72, "tb", .01)
    for y in cut[1:4] + cut[7:10] + [M0 + .15, M1 - .15]:
        F.box(PW, o(y) - .17, o(y) + .17, -.55, .03, 0, zt + .72, "ub", .014)
    for s in (.12, M1 - M0 - .12):
        F.box(PW, s - .12, s + .12, -2.0, -.05, B0, zt, "utb", 0)
    for y in (YC - 3.2, YC + 3.2):                        # 大玻璃后面两根白柱
        m.cyl(PW, XM + .35, y, .24, B0, ZS + .4, n=24)
    eaves(F, 0, o(YC - 6), zt + .72, .55), eaves(F, o(YC + 6), M1 - M0, zt + .72, .55)
    pipe(F, .62, 0, zt - .1), pipe(F, M1 - M0 - .62, 0, zt - .1)


def hall(m):
    """一层门厅：往里能看到楼梯，穿过去到院子。"""
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    y0, y1, x1 = YC - 6, YC + 6, XMN - 2.2
    zc = B0 + FH - .32
    flat(m, "G3Floor", XM - .2, x1, y0, y1, B0 + .002), flat(m, PW, XM - .2, x1, y0, y1, zc, -1)
    for y, d in ((y0, 1), (y1, -1)):
        K = fr(m, XM if d > 0 else x1, y, 0, d)
        K.wall(PW, 0, x1 - XM, B0, zc, [(3.2, 4.2, B0 + .02, B0 + 2.72)], .14), sc.door(K, 3.2, 4.2, B0 + .02, B0 + 2.72, 0)
        K.box("WhiteStrip", 0, 3.1, 0, .02, B0, B0 + 1.0, "b", 0), K.box("WhiteStrip", 4.3, x1 - XM, 0, .02, B0, B0 + 1.0, "b", 0)
        K.box("Notice", 5.3, 7.0, .02, .05, B0 + 1.25, B0 + 2.35, "b", 0)
    x1 -= .25
    B = fr(m, x1, y0, -1, 0)                              # 后墙：左边楼梯口，右边通院子的门洞
    B.wall(PW, 0, 12, B0, zc, [(8.25, 10.40, B0, B0 + 2.9)], .1), B.box("WhiteStrip", 0, 8.2, 0, .02, B0, B0 + 1.0, "bl", 0), B.box("WhiteStrip", 10.45, 12, 0, .02, B0, B0 + 1.0, "br", 0)
    n = 13
    for k in range(n):                                    # 往上的楼梯
        F.box("StepMaroon", x1 - 4.4 + .30 * k, x1 - .05, y0 + 1.2, y0 + 4.0, B0 + .15 * k, B0 + .15 * (k + 1), "u" if k else "u", .01)
    for y in (y0 + 1.25, y0 + 3.95):
        m.tube("Steel", [(x1 - 4.5, y, B0 + 1.0), (x1 - .5, y, B0 + 1.0 + .15 * n)], .03, 8)
        for k in range(0, n, 2):
            m.cyl("Steel", x1 - 4.25 + .30 * k, y, .014, B0 + .15 * (k + 1), B0 + 1.09 + .15 * k, n=6)
    for x in (XM + 1.6, XM + 4.6):
        for y in (YC - 3, YC + 3):
            lamp(m, x, y, zc, .18)
    LAMPS.append((XM + 2.4, YC, B0 + 2.9, 11, .6))
    for y in (YC - 3.2, YC + 3.2):
        F.box(PW, XM + 3.0, XM + 3.5, y - .25, y + .25, B0, zc, "ut", .02), F.box("WhiteStrip", XM + 2.985, XM + 3.515, y - .265, y + .265, B0, B0 + 1.1, "ut", .01)


def ax(t):
    return 503.2 - 4.6 * (np.asarray(t, float) / 19.4) ** 2


def bow(t0, t1, n, off=0.0):
    """门厅弧线上的点，t 是离正中多远；off 往南推多少（按法线）。"""
    t = np.linspace(t0, t1, n)
    d = 2 * 4.6 * t / 19.4 ** 2                           # -dx/dt
    k = np.sqrt(1 + d ** 2)
    return np.column_stack([ax(t) - off / k, YC + t - off * d / k])


def beam(m, mat, A, B, z0, z1, top=None, ends=True):
    """弧形梁：A 南边线、B 北边线，两排点一一对应；顶面可以另用一种料（积灰发黄）。"""
    n = len(A)
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))]
    for P, sg in ((A, -1), (B, 1)):
        t = np.gradient(P, axis=0)
        k = np.column_stack([t[:, 1], -t[:, 0], 0 * u])
        k *= np.where((k[:, 0] * sg) < 0, -1, 1)[:, None] / np.linalg.norm(k, axis=1)[:, None]
        m.grid(mat, np.stack([np.c_[P, np.full(n, z)] for z in (z0, z1)]), np.stack([k, k]), np.stack([np.c_[u, np.full(n, -z)] for z in (z0, z1)]))
    for z, s in ((z1, 1), (z0, -1)):
        k = np.zeros((2, n, 3))
        k[..., 2] = s
        m.grid((top or mat) if s > 0 else mat, np.stack([np.c_[A, np.full(n, z)], np.c_[B, np.full(n, z)]]), k, np.stack([A[:, ::-1], B[:, ::-1]]))
    if ends:
        for i, s in ((0, -1), (-1, 1)):
            m.quad(mat, (*A[i], z0), (*B[i], z0), (*B[i], z1), (*A[i], z1), (0, s, 0))


def at(m, t, off=0.0):
    """门厅弧线上某处的立面坐标，朝外。"""
    p, q = bow(t - .01, t + .01, 2, off)
    d = q - p
    return Frame(m, (p + q) / 2, d, (-d[1], d[0]))


POST = (-19.4, -16.05, -12.7, -9.35, -6.0, 6.0, 9.35, 12.7, 16.05, 19.4)
ZBB, ZBT, ZCAP, ZP = B0 + 2 * FH + 3.0, B0 + 2 * FH + 4.35, B0 + 2 * FH + 4.8, B0 + 2 * FH + 6.9


def sash(G, a, b, c, d, o):
    """上悬扇：浅色铝框，推开几厘米。"""
    t = rng.choice([.03, .05, .10, .20], p=[.35, .3, .25, .10])
    p = [G.pt(a + .035, o + t, c + .02), G.pt(b - .035, o + t, c + .02), G.pt(b - .035, o + .035, d - .03), G.pt(a + .035, o + .035, d - .03)]
    G.m.quad("HallGlass", *p, G.vec(0, 1, t))
    for u, v in zip(p, p[1:] + p[:1]):
        G.m.tube("Alu", [u, v], .024, 5)


def lobby(m):
    """弧形门厅：十根红砖方柱、砖弧梁金字、玻璃幕墙、阳台、雨篷、台阶。"""
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    for t in POST:
        G = at(m, t)
        G.box(BR, -.48, .48, -1.0, 0, 0, ZBB, "ut", .01)
        for z in (ZBB - 1.35 - FH * k for k in range(3)):
            G.box(PW, -.492, .492, -1.012, .012, z - .11, z + .11, "", .006)
        G.box(PD, -.485, .485, -1.004, .004, 0, .25, "ut", 0)
        sd = Frame(m, G.p0, G.a, G.o)
        ag.weather(sd, rng, -.46, .46, .3, ZBB, [], .0, BRD, BRN, None, 1.2, cracks=False)
    beam(m, BR, bow(-19.9, 19.9, 61), bow(-19.9, 19.9, 61, -1.0), ZBB, ZBT)
    beam(m, CC, bow(-20.0, 20.0, 61, .09), bow(-20.0, 20.0, 61, -1.1), ZBT, ZCAP, "CapDirty")
    for t in np.arange(-19.6, 19.6, .5):                  # 压顶淌到砖上的水痕、压顶自己的脏
        G = at(m, t + rng.uniform(-.2, .2))
        if rng.random() < .4:
            ag.run(G, rng, BRD, 0, ZBT - .003, rng.uniform(.05, .2), rng.uniform(.2, 1.1), .004)
        if rng.random() < .5:
            ag.run(G, rng, PD, .1, ZCAP - .004, rng.uniform(.04, .16), rng.uniform(.1, .38), .094)
    for text, t0, t1 in (("踏进来潜心一年", -15.4, -3.55), ("跨出去精彩一生", 3.6, 15.4)):
        for ch, t in zip(text, np.linspace(t0, t1, 7)):
            lt.put(at(m, float(t)), "GoldG3", ch, 0, (ZBB + ZBT) / 2 + .02, .90, .03, .10, side="GoldG3D", font="STXINWEI.TTF+17", wide=1.26)
    for t, k in ((-12.7, "灵活"), (12.7, "百日")):           # 两条竖幅挂在第三根柱子前（2023 年正面照、航拍）
        banner(at(m, t), k, 0, ZBT - 9.4, ZBT - .02, .10)
    G = at(m, -.1)                                        # 两句中间的金属横杆架
    for k in range(4):
        G.box("MullDark" if k == 3 else "GoldG3D", -.42, .42, .10, .14, ZBB + .30 + k * .22, ZBB + .34 + k * .22, "", 0)
    for s in (-.30, .30):
        G.box("MullDark", s - .02, s + .02, .02, .11, ZBB + .25, ZBB + 1.02, "", 0)
    m.tube("SteelGrey", [G.pt(0, .12, ZBB + .9), G.pt(0, .16, ZCAP + .2), G.pt(0, .16, ZCAP + 1.7)], .03, 6)
    # 柱间白梁、阳台、玻璃
    for i, (t0, t1) in enumerate(zip(POST, POST[1:])):
        a, b = t0 + .47, t1 - .47
        c, half = (a + b) / 2, (b - a) / 2
        if i == 4:
            continue
        G = at(m, c, -.25)
        w = half + .02
        for f in (1, 2):
            z = B0 + f * FH
            G.box(PW, -w, w, -.40, .10, z - .66, z, "lr", .014), G.box(CC, -w, w, -.36, .14, z, z + .09, "lr", .01)
            for s in np.arange(-w + .2, w, .5):
                if rng.random() < .5:
                    ag.run(G, rng, PD, s, z - .004, rng.uniform(.03, .12), rng.uniform(.15, .6), .104)
        if i in (2, 6):                                    # 阳台：楼板伸到弧线上，铁栏杆
            for f in (1, 2):
                z = B0 + f * FH
                P, Q = bow(a - .4, b + .4, 5, -.3), None
                Q = np.column_stack([np.full(5, XM + .02), P[:, 1]])
                beam(m, "G3Floor", P, Q, z - .30, z - .002, None, False)
                p, q = G.pt(-w, -.02, 0), G.pt(w, -.02, 0)
                bars(m, p[:2], q[:2], z + .08, "RailWhite", 1.0, .115, .011)
                for _ in range(3):                        # 晾的衣服被子
                    s = rng.uniform(-w + .3, w - .5)
                    G.box(str(rng.choice(["ClothGrey", "UniNavy", "ClothKhaki", "ClothPink"])), s, s + rng.uniform(.3, .55), -.07, .05, z + .72 + rng.uniform(0, .1), z + 1.12, "u", .03)
        if i in (3, 5):                                    # 窄玻璃格
            for f, (z0, z1) in enumerate(((B0 + FH + .09, B0 + 2 * FH - .66), (B0 + 2 * FH + .09, ZBB))):
                rows = [z0, z1 - 1.77, z1 - 1.15, z1]
                glazing(G, -w, w, z0, z1, 3, rows, mat="HallGlass", o=-.08)
                for j in (0, 2):
                    sash(G, -w + j * w * 2 / 3, -w + (j + 1) * w * 2 / 3, z1 - 1.77, z1 - 1.15, -.05)
                bars(m, G.pt(-w, -.35, 0)[:2], G.pt(w, -.35, 0)[:2], z0 - .05, "RailWhite", .95, .13)
            for f in (1, 2):
                P = bow(a - .4, b + .4, 5, -.3)
                beam(m, "G3Floor", P, np.column_stack([np.full(5, XM + .02), P[:, 1]]), B0 + f * FH - .30, B0 + f * FH - .002, None, False)
    # 正中大玻璃：弧线分成 13 格；每层三道横档，中间一道的上半截是浅色框的上悬扇，两扇一组（2023 年正面照近看）
    T, z0 = np.linspace(-5.53, 5.53, 14), ZBB - 7.15
    rows = [z0, ZBB - 6.1, ZBB - 5.47, ZBB - 4.85, ZBB - 3.7, ZBB - 2.4, ZBB - 1.77, ZBB - 1.15, ZBB]
    for j, (a, b) in enumerate(zip(T, T[1:])):
        G = at(m, (a + b) / 2, -.30)
        w = (b - a) / 2 + .003
        for k, (c, d) in enumerate(zip(rows, rows[1:])):
            if k in (2, 6) and j in (0, 1, 4, 5, 7, 8, 11, 12):
                sash(G, -w, w, c, d, 0)
            else:
                G.m.quad("HallGlass", G.pt(-w, 0, c), G.pt(w, 0, c), G.pt(w, 0, d), G.pt(-w, 0, d), np.array(G.vec(0, 1, 0)) + rng.normal(0, .004, 3))
        for k, z in enumerate(rows):
            if k not in (2, 6):
                G.box("MullDark", -w, w, -.05, .03, z - .028, z + .028, "lr", 0)
    for t in T:
        at(m, t, -.30).box("MullDark", -.028, .028, -.09, .05, z0, ZBB, "ut", .005)
    for f in (1, 2):                                      # 玻璃后面的楼板边、白栏杆
        z = B0 + f * FH
        P = bow(-5.6, 5.6, 17, -.42)
        beam(m, PW, P, np.column_stack([np.full(17, XM + .02), P[:, 1]]), z - .55, z - .002, "G3Floor", False)
        R = bow(-5.5, 5.5, 9, -.55)
        for p, q in zip(R, R[1:]):
            bars(m, p, q, z, "RailWhite", 1.05, .13)
    canopy(m), steps(m)
    flat(m, "RoofBlack", ax(0) + .9, XM - .48, YC - 6, YC + 6, ZS + RISE - .02)
    beam(m, "RoofBlack", bow(-6.4, 6.4, 17, -.9), np.column_stack([np.full(17, XM - .45), np.linspace(YC - 6.4, YC + 6.4, 17)]), ZBT - .3, ZBT + .27, None, True)


def canopy(m):
    """玻璃雨篷：前沿是直的，白钢肋，前面一条红字屏，四组斜拉杆。"""
    x0, z, w = 499.7, B0 + FH - .62, 9.95
    T = np.linspace(-w, w, 15)
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    back = lambda t: float(ax(t)) - .02 if abs(t) < 9.9 else float(ax(9.9))  # noqa: E731
    for a, b in zip(T, T[1:]):
        for s, zz in ((1, z + .16), (-1, z + .148)):
            m.quad("CanopyGlass", (x0, YC + a, zz - .06), (x0, YC + b, zz - .06), (back(b), YC + b, zz + .06), (back(a), YC + a, zz + .06), (0, 0, s))
    for t in T:
        L = back(t)
        for s in (-1, 1):                                  # 前薄后厚的肋
            m.quad("SteelWhite", (x0 + .05, YC + t + s * .03, z + .10), (L, YC + t + s * .03, z + .20), (L, YC + t + s * .03, z - .10), (x0 + .05, YC + t + s * .03, z + .02), (0, s, 0))
        m.quad("SteelWhite", (x0 + .05, YC + t - .03, z + .02), (x0 + .05, YC + t + .03, z + .02), (L, YC + t + .03, z - .10), (L, YC + t - .03, z - .10), (0, 0, -1))
    F.box("SteelWhite", x0 - .05, x0 + .07, YC - w, YC + w, z - .02, z + .12, "", .01)
    F.box("SteelWhite", x0 + 1.0, x0 + 1.08, YC - w, YC + w, z + .02, z + .10, "", .01)
    F.box("ScreenBlack", x0 - .16, x0 + .08, YC - 8.2, YC + 8.2, z + .20, z + .82, "", .015)
    S = fr(m, x0 - .161, YC - 8.1, -1, 0)
    S.face("ScreenBlack", 0, 16.2, z + .23, z + .79, .007), S.face("SignLed", 4.05, 12.3, z + .27, z + .75, .014, [(0, 1), (1, 1), (1, 0), (0, 0)])
    for s in (-1, 1):
        for t, e, up in ((6.0, 6.7, 7.4), (6.0, 2.9, 7.4), (9.35, 8.6, 7.35)):
            G = at(m, s * t)
            p = G.pt(0, .03, up + (.0 if e > 3 else .06))
            q = (x0 + .25, YC + s * e, z + .20)
            m.tube("SteelWhite", [p, q], .032, 8)
            G.box("SteelWhite", -.10, .10, 0, .04, up - .13, up + .16, "b", .01), m.cyl("SteelWhite", q[0], q[1], .07, z + .1, z + .28, n=10, cap=True)
    for t in (-6.6, -2.2, 2.2, 6.6):
        lamp(m, 501.0, YC + t, z + .02, .09)
    LAMPS.append((501.2, YC, z - .3, 9, .45))


def steps(m):
    """深红褐弧形台阶 8 级，西头一条坡道夹在两道不锈钢扶手中间。"""
    n, w, p0 = 8, .38, 2.0
    for k in range(n):
        off = p0 + w * (n - 1 - k)
        z0, z1 = B0 * k / n, B0 * (k + 1) / n - (.004 if k == n - 1 else 0)
        for a, b in ((-9.85, -8.75), (-7.35, 9.85)):
            j = max(5, int((b - a) / .7))
            A = bow(a, b, j, off)
            beam(m, "StepMaroon", A, bow(a, b, j, off - w - .02) if k < n - 1 else np.column_stack([np.full(j, XM), np.linspace(YC + a, YC + b, j)]), z0 - (.1 if k == 0 else 0), z1)
    j = 5                                                # 坡道
    A, B = bow(-8.75, -7.35, j, p0 + w * (n - .2)), bow(-8.75, -7.35, j, p0 - .3)
    m.grid("StepMaroon", np.stack([np.c_[A, np.full(j, .02)], np.c_[B, np.full(j, B0 - .01)]]), np.full((2, j, 3), [0, 0, 1.]), np.stack([A[:, ::-1], B[:, ::-1]]))
    C = np.column_stack([np.full(j, XM), np.linspace(YC - 8.75, YC - 7.35, j)])
    m.grid("StepMaroon", np.stack([np.c_[B, np.full(j, B0 - .006)], np.c_[C, np.full(j, B0 - .006)]]), np.full((2, j, 3), [0, 0, 1.]), np.stack([B[:, ::-1], C[:, ::-1]]))
    for t in (-8.75, -7.35, -9.8, 9.8):
        P = [bow(t - .01, t + .01, 2, o).mean(0) for o in (p0 + w * n + .1, p0 + w * n - .1, p0 + .1, p0 - 1.0)]
        Z = [.02, .02, B0, B0]
        for h, r in ((.95, .028), (.55, .018)):
            m.tube("Steel", [(P[0][0], P[0][1], Z[0] + h - .25), *[(p[0], p[1], z + h) for p, z in zip(P[1:], Z[1:])]], r, 8)
        for p, z in [(P[1], .02), ((P[1] + P[2]) / 2, B0 / 2), (P[2], B0), (P[3], B0)]:
            m.cyl("Steel", p[0], p[1], .022, z - .05, z + .95, n=8)
        for s in np.linspace(0, 1, 8)[1:-1]:
            p = P[1] + (P[2] - P[1]) * s
            m.cyl("Steel", p[0], p[1], .009, B0 * s, B0 * s + .92, n=5)
    # 柱子上的牌子：外侧两根是淡绿底字画，里侧两根是蓝天黄字的招贴（2023 年正面照）
    for t, k, hw, z0_, z1_ in ((-9.35, "画1", .31, 1.75, 3.27), (9.35, "画2", .31, 1.75, 3.27), (-6.0, "潜心", .375, 1.76, 3.22), (6.0, "主动", .375, 1.76, 3.22)):
        G = at(m, t)
        G.box("Alu", -hw - .02, hw + .02, .0, .025, z0_ - .02, z1_ + .02, "b", .005), pic(G, k, -hw, hw, z0_, z1_, .030)


def crown(m):
    """屋顶弧形白格架：前沿宽板、中弧梁、后直梁、13 根横肋、两端实板尖挑，下面三排方柱。顶面积灰发黄。"""
    T = [-19.4, -16.05, -12.7, -9.35, -6.0, -3.0, 0.0, 3.0, 6.0, 9.35, 12.7, 16.05, 19.4]
    z0, z1, xb = ZP, ZP + .42, 506.7
    e = 21.3
    A, B = bow(-e, e, 81, .85), bow(-e, e, 81, -.42)
    beam(m, "PaintWhite", A, B, z0 + .02, z1 + .06, "CapDirty")
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    ym = lambda t, k: float(ax(t)) + .42 + (xb - .42 - float(ax(t))) * k  # noqa: E731
    t_ = np.linspace(-19.4, 19.4, 61)
    C = np.column_stack([[ym(t, .5) - .16 for t in t_], YC + t_])
    beam(m, "PaintWhite", C, C + [.32, 0], z0 + .06, z1, "CapDirty")
    F.box("PaintWhite", xb - .34, xb, YC - e, YC + e, z0, z1 - .012, "t", .012), flat(m, "CapDirty", xb - .33, xb - .01, YC - e + .01, YC + e - .01, z1 - .010)
    for i, t in enumerate(T):
        x = float(ax(t)) + .30
        F.box("PaintWhite", x, xb - .33, YC + t - .15, YC + t + .15, z0 + .04, z1 - .025, "tlr", .01), flat(m, "CapDirty", x, xb - .33, YC + t - .145, YC + t + .145, z1 - .022)
        G = at(m, t, -.12)
        G.box("PaintWhite", -.19, .19, -.42, 0, ZCAP - .01, z0 + .03, "ut", .016)
        zr = ZS + RISE
        for k, w in ((.5, .16), (.965, .17)):
            xx = ym(t, k)
            if k < .9 and abs(t) < 5:
                continue
            F.box("PaintWhite", xx - w, xx + w, YC + t - w, YC + t + w, zr - .1, z0 + .07, "ut", .014), F.box("Tar", xx - w - .05, xx + w + .05, YC + t - w - .05, YC + t + w + .05, zr, zr + .16, "u", .02)
        for s in (-.19, .19):
            if rng.random() < .7:
                ag.run(G, rng, PD, s * .5, z0 - .02, rng.uniform(.04, .12), rng.uniform(.3, 1.6), .004)
    for s in (-1, 1):                                     # 两端实板，外角斜着尖出去
        P = [(float(ax(19.4)) + .1, s * 19.5), (float(ax(e)) - .4, s * e), (xb - .1, s * (e + .0)), (xb - .1, s * 19.5)]
        P = [(x, YC + y) for x, y in P]
        m.poly("CapDirty", P, z1 - .03), m.poly("PaintWhite", P, z0 + .10, False)
        F.box("PaintWhite", float(ax(e)) - .3, xb, *sorted((YC + s * e, YC + s * (e - .28))), z0 + .03, z1 + .02, "", .014)
        for k in (.33, .66):
            x = P[0][0] + (P[3][0] - P[0][0]) * k
            F.box("PaintWhite", x - .12, x + .12, *sorted((YC + s * 19.5, YC + s * e)), z1 - .03, z1 + .02, "ulr", .008)
    for t in np.arange(-e + .3, e, .42):                  # 前沿板边的水渍
        if rng.random() < .55:
            ag.run(at(m, t, .85), rng, PD, 0, z1 + .055, rng.uniform(.03, .2), rng.uniform(.12, .42), .004)
    for _ in range(46):                                   # 顶面黑水渍
        t, k = rng.uniform(-e + .5, e - .5), rng.uniform(-.3, .7)
        p = bow(t - .01, t + .01, 2, k).mean(0)
        ag.stain(m, rng, "OldConcreteD", p[0], p[1], rng.uniform(.10, .30), z1 + .0675, rng.uniform(.4, .9), rng.uniform(0, 3), 22, False)


def south(m):
    """南楼：两翼、中段、北面走廊、屋面。"""
    wing(m, *WY, -1, "LWWLWM"), wing(m, *EY, 1, "WMRWMR")
    mid_front(m), hall(m), lobby(m), crown(m)
    # 北面：挑出去的走廊（2022 年图文第 26 张）
    ends = (WY[0] - 2.9, M0, M1, EY[1] + 2.9 - 2.2)
    for i, (a, b, x) in enumerate(((ends[0], ends[1], XSN), (ends[1], ends[2], XMN), (ends[2], ends[3], XSN))):
        Q = fr(m, x, b, 1, 0)
        L = b - a
        k = {"hole": (b + 60.80, b + 62.95), "link": (b - LY1, b + 69.2), "gaps": [(6, 8.6), (L - 8.6, L - 6)]} if i == 1 else {"gaps": [(2.0, 4.6), (L - 5.0, L - 2.4)]}
        rear(Q, L, **k)
        roof(m, (XM - .50 if i == 1 else XW - .85), x - .1, a, b if i < 2 else EY[1] + 2.9, ZS + RISE + .0 if i != 1 else ZS + RISE - .012, vents=3 if i != 1 else 6)
        upstand(m, [(x - .17, a, x - .17, b)], ZS + RISE, .42)
    for y, sg in ((M0, -1), (M1, 1)):                     # 中段比两翼多挑出去的侧边
        K = Frame(m, (XSN, y), (1, 0), (0, sg))
        for f in range(1, 4):
            edge(K, 0, XMN - XSN, f)
        upstand(m, [(XSN - .1, y - sg * .13, XMN, y - sg * .13)], ZS + RISE, .42)
        W = fr(m, XM + .1, *((EY[0] - .15, -1, 0) if False else ()), ) if False else Frame(m, (XM + .1, (M1 if sg > 0 else WY[1] + .1)), (0, 1), (-1, 0))      # 两翼和中段之间的窄缝：砖墙
        g = (EY[0] - .1 - M1) if sg > 0 else (M0 - WY[1] - .1)
        W.box(BR, 0, g, -.3, 0, 0, ZS + .71, "blr", 0)
        for f in range(4):
            W.box(WS, 0, g, 0, .018, B0 + FH * f - .15, B0 + FH * f + .15, "blr", 0)
        G = Frame(m, (0, 0), (1, 0), (0, 1))
        G.box("RoofBlack", XW - .8, XSN, y - .16, y + .16, ZS + RISE - .1, ZS + RISE + .40, "u", .02)     # 屋面分段的矮墙
    for y0, sg in ((WY[0] - 2.9, -1), (EY[1] + 2.9, 1)):    # 山墙
        K = fr(m, XW + 1.35 if sg > 0 else XSN, y0, 0, sg)
        brick_wall(K, XSN - XW - 1.35, 0, ZS + RISE + .1, [B0 + FH / 2 * k for k in range(1, 7)])
    roof_pipe(m, [(XW + 3.5, WY[1] + .2), (XSN - .75, WY[1] + .2), (XSN - .75, M0 + .5), (XMN - .75, M0 + 1.6), (XMN - .75, M1 - 1.6), (XSN - .75, M1 - .5), (XSN - .75, EY[1] - 2), (XSN - 3, EY[1] - 1.4), (XSN - 3, EY[1] + 1.8)], ZS + RISE + .32)
    G = Frame(m, (0, 0), (1, 0), (0, 1))                   # 东翼水箱台：四条矮腿一块板，上面一圈圆印
    x, y, z = 508.6, EY[1] + .6, ZS + RISE
    for i in (-1, 1):
        for j in (-1, 1):
            G.box("CapStone", x + i * 1.0 - .13, x + i * 1.0 + .13, y + j * 1.15 - .13, y + j * 1.15 + .13, z, z + .62, "ut", .01)
    G.box("CapDirty", x - 1.3, x + 1.3, y - 1.5, y + 1.5, z + .62, z + .80, "", .02), ag.stain(m, rng, "CapStone", x, y, 1.02, z + .806, 1, 0, 40, False)
    for y, sg, a, b in ((EY[1] + 2.94, 1, 505.3, 512.9), (WY[0] - 2.94, -1, 505.3, 512.9)):
        tower(m, a, b, *sorted((y, y + sg * 3.66)), ZS + RISE + 3.3, sg, 3, ZS + RISE)
    for i in range(3):                                    # 屋面零碎：射灯、小机箱、线
        y = (M0 - 1.0, M1 + .8, M1 + 1.4)[i]
        G.box("MullDark", XW - .5, XW - .2, y, y + .4, z + .02, z + .35, "", .02)


def edge(F, s0, s1, f):
    """北面走廊外沿：f=3 是屋顶那一道。"""
    z = B0 + f * FH
    if f < 3:
        return band(F, s0, s1, z, 0, beam=.42, thin=False)
    F.box(PW, s0, s1, -.3, 0, z - .42, z, "lrt", .012), F.box(BR, s0, s1, -.3, -.05, z, z + .72, "lrtu", 0), F.box(PW, s0, s1, -.075, .18, z + .72, z + .95, "lr", .014)
    for s in np.arange(s0 + .4, s1 - .2, .8):
        if rng.random() < .4:
            ag.run(F, rng, PD, s, z + .945, rng.uniform(.04, .2), rng.uniform(.08, .2), .184)
        if rng.random() < .2:
            ag.run(F, rng, BRD, s, z + .718, rng.uniform(.04, .16), rng.uniform(.2, .65), -.046)


def rear(F, L, gaps=(), hole=None, link=None):
    """南楼朝院子的外走廊：白墙、棕红门、推拉窗，挑梁一根根露着；一层下半截贴白瓷砖挂宣传画，顶上吊一根银色大管和一捆黑电缆，
    外沿是贴瓷砖的矮墙。hole 是一层通门厅的口子，link 是接中连廊的一段。"""
    D, n = 2.2, max(3, round(L / 3.25))
    bw, m = L / n, F.m
    out = [(0, L)] if not link else [(0, link[0]), (link[1], L)]
    hit = lambda a, b: hole and a < hole[1] + .1 and b > hole[0] - .1  # noqa: E731
    sc.rng = rng
    for f in range(3):
        z = B0 + f * FH
        zc, H, P = z + FH - .42, [], []
        for i in range(n):
            a, k = bw * i, i % 3
            d = (a + .32, a + 1.28) if k == 0 else (a + bw - 1.28, a + bw - .32) if k == 2 else None
            w = (a + 1.55, a + bw - .30) if k == 0 else (a + .30, a + bw - 1.55) if k == 2 else (a + .40, a + bw - .40)
            if d and not (f == 0 and hit(*d)):
                P.append((*d, z + .02, z + 2.72))
            if not (f == 0 and hit(*w)):
                H.append((*w, z + 1.0, z + 2.72, 2 if k != 1 else 4))
        op = [(hole[0], hole[1], z, z + 2.9)] if hole and f == 0 else []
        F.wall(PW, 0, L, z, zc, [h[:4] for h in H] + P + op, .14, -D)
        for h in H:
            sc.window(F, h[0], h[1], h[2], h[3], -D - .07, h[4], .68), F.box(CC, h[0] - .05, h[1] + .05, -D - .05, -D + .07, h[2] - .07, h[2] + .009, "b", .01)
        for d in P:
            sc.door(F, *d, -D), F.box("PanelBlue", (d[0] + d[1]) / 2 - .28, (d[0] + d[1]) / 2 + .28, -D, -D + .25, z + 2.80, z + 2.98, "b", .004)
        if op:                                              # 门洞的侧壁，通到门厅
            for s, sg in ((hole[0], 1), (hole[1], -1)):
                m.quad(PW, F.pt(s, -D, z), F.pt(s, -D - .3, z), F.pt(s, -D - .3, z + 2.9), F.pt(s, -D, z + 2.9), F.vec(sg, 0, 0))
            m.quad("G3Floor", F.pt(hole[0], -D, z), F.pt(hole[1], -D, z), F.pt(hole[1], -D - .3, z), F.pt(hole[0], -D - .3, z), (0, 0, 1)), m.quad(PW, F.pt(hole[0], -D, z + 2.9), F.pt(hole[1], -D, z + 2.9), F.pt(hole[1], -D - .3, z + 2.9), F.pt(hole[0], -D - .3, z + 2.9), (0, 0, -1))
        m.quad("G3Floor", F.pt(0, 0, z), F.pt(L, 0, z), F.pt(L, -D, z), F.pt(0, -D, z), (0, 0, 1)), m.quad(PW, F.pt(0, 0, zc), F.pt(L, 0, zc), F.pt(L, -D, zc), F.pt(0, -D, zc), (0, 0, -1))
        for o in (-.40, -D + .02):
            m.quad("StepMaroon", F.pt(0, o, z + .0065), F.pt(L, o, z + .0065), F.pt(L, o + .13, z + .0065), F.pt(0, o + .13, z + .0065), (0, 0, 1))
        for i in range(n + 1):
            q = min(max(bw * i, .22), L - .22)
            prof = [(-.28, zc), (-D, zc), (-D, zc - .55), (-.28, zc - .20)]
            sc.fan(F, PW, prof, q - .12, -1), sc.fan(F, PW, prof, q + .12, 1)
            m.quad(PW, F.pt(q - .12, -D, zc - .55), F.pt(q + .12, -D, zc - .55), F.pt(q + .12, -.28, zc - .20), F.pt(q - .12, -.28, zc - .20), F.vec(0, -.2, -1))
            if not (f == 0 and hit(q - .22, q + .22)):
                F.box(PW, q - .20, q + .20, -D, -D + .20, z, zc - .5, "ub", .012)
                if f == 0:
                    F.box("WhiteStrip", q - .21, q + .21, -D, -D + .212, z, z + 1.05, "ub", .008)
            if i < n and i % 2 == 0:
                g = F.pt(bw * (i + .5), -1.05, 0)
                lamp(m, g[0], g[1], zc)
            if f and i < n and rng.random() < .3:
                ac(F, bw * (i + .5), z + .35, -D)
        ag.weather(F, rng, .1, L - .1, z + .05, zc, [h[:4] for h in H] + P + op, -D, PD, None, "Mortar", .5)
        if f == 0:                                          # 墙裙、宣传画、大管、电缆
            c = sorted([(d[0] - .08, d[1] + .08) for d in P] + [(h[0], h[1]) for h in op] + [(L, L)])
            a = 0
            for u, v in c:
                if u - a > .3:
                    F.box("WhiteStrip", a, u, -D, -D + .012, z, z + .92, "blr", 0)
                    s = a + .5
                    while s + 1.5 < u:
                        F.box(str(rng.choice(["PosterBlue", "Paper", "PosterYellow", "PanelBlue"], p=[.4, .3, .15, .15])), s, s + 1.35, -D + .012, -D + .026, z + .12, z + .86, "b", 0)
                        F.box("Paper", s + .1, s + .75, -D + .026, -D + .034, z + .30, z + .72, "b", 0), F.box("StandWhite", s + .82, s + 1.25, -D + .026, -D + .034, z + .22, z + .78, "b", 0)
                        s += rng.uniform(1.6, 2.6)
                a = v
            m.tube("Steel", [F.pt(0, -D + .62, zc - .62), F.pt(L, -D + .62, zc - .62)], .115, 14)
            m.tube("Tar", [F.pt(s, -D + .26 + rng.normal(0, .012), zc - .74 - .05 * abs(math.sin(s * 1.9))) for s in np.arange(0, L, .55)], .045, 7), m.tube("Tar", [F.pt(s, -D + .32 + rng.normal(0, .015), zc - .70 - .04 * abs(math.sin(s * 1.9 + .6))) for s in np.arange(0, L, .55)], .028, 6)
            for q in np.arange(.9, L, 1.7):
                for o in (-D + .20, -D + .80):
                    F.box("SteelGrey", q - .012, q + .012, o - .012, o + .012, zc - .78, zc, "tu", 0)
                F.box("SteelGrey", q - .02, q + .02, -D + .18, -D + .82, zc - .79, zc - .76, "", 0)
        for a, b in out:
            if f:
                edge(F, a, b, f)
            edge(F, a, b, 3) if f == 2 else None
    if link:
        F.box(PW, link[0], link[1], -.3, 0, ZS - .42, ZS, "lrt", 0)
    cut = sorted(list(gaps) + ([link] if link else []))
    a = 0
    for u, v in cut + [(L, L)]:                             # 一层外沿的瓷砖矮墙和台阶
        if u - a > .3:
            F.box("WhiteStrip", a, u, -.24, -.02, -.1, B0 + .92, "ub", .01), F.box("CapStone", a - .02, u + .02, -.30, .04, B0 + .92, B0 + .98, "", .012)
            for s in np.arange(a + .6, u - 1.5, 2.9):
                F.box(str(rng.choice(["PanelBlue", "PosterBlue", "Paper", "PosterYellow"])), s, s + 1.35, -.255, -.24, B0 + .14, B0 + .82, "f", 0)
        if v > u and (u, v) != link:
            for k in range(5):
                F.box("StepMaroon", u, v, -.24 if k == 4 else 0, .30 * (5 - k), B0 * k / 5, B0 * (k + 1) / 5 - (.009 if k == 4 else 0), "bu", .012)
        a = v


# ---------------------------------------------------------------- 北楼
NW, NM, NE = (547.8, -106.5, -87.0), (550.1, -86.75, -47.2), (548.0, -47.2, -21.2)
NN = (559.0, 561.2, 559.2)
LY0, LY1 = -64.15, -60.7                                  # 中连廊接口那一格


def north(m):
    zt = ZN
    b3 = (-67.55 + 86.75) / 6
    a = fr(m, NW[0], NW[1], -1, 0)
    loggia(a, "LMRLMR", BAY, 4, 2.0, list("我自信我出色"), doors=(0, 2, 5), pipes=(1, 4), ends=(.75, .02))
    BT = B0 + 2 * FH + PA                                  # 五条红竖幅：三楼栏板顶往下挂到一楼半（2023 年航拍 12.6 秒反算）
    banner(a, "红1", 5 * BAY, BT - 6.2, BT, .02, .74)
    b = fr(m, NM[0], -86.75, -1, 0)
    loggia(b, "LMRLMR", b3, 4, 2.0, list("我拼搏我成功"), doors=(2, 3), pipes=(1, 4), ends=(.3, 0))
    for s, k in ((2 * b3, "信"), (5 * b3, "灵气")):          # 2025 年俯拍：中段两条红竖幅
        banner(b, k, s, BT - 6.2, BT, .02, .74)
    b = fr(m, NM[0], -67.55, -1, 0)
    loggia(b, "BG", 3.4, 4, 2.0, pipes=(0,), ends=(0, .3))
    b = fr(m, NM[0], -60.2, -1, 0)
    loggia(b, "LMMR", BAY, 4, 2.0, ["飞扬", "赣中", "豪情", "满天"], doors=(3,), pipes=(1, 3), ends=(.3, 0))
    d = fr(m, NE[0], NE[1], -1, 0)
    loggia(d, "LMRLMRMR", BAY, 4, 2.0, list("崇德尚学务实争先"), doors=(0, 2, 3, 5), pipes=(1, 4, 6), ends=(.02, .9))
    banner(d, "红2", BAY, BT - 6.2, BT, .02, .74), banner(d, "红3", 3 * BAY, BT - 6.2, BT, .02, .74)
    G = Frame(m, (0, 0), (1, 0), (0, 1))
    for y, x0, x1, sg in ((-87.0 + .19, NW[0], NM[0], 1), (-47.2 - .19, NE[0], NM[0], -1)):       # 前后错开处的侧墙
        K = fr(m, x0 + .4 if sg > 0 else x1 - .3, y, 0, sg)
        K = Frame(m, (x0 + .3, y), (1, 0), (0, sg))
        brick_wall(K, x1 - x0 - .3, 0, zt + .72, [B0 + FH * f + d_ for f in range(5) for d_ in (.5, 2.3) if B0 + FH * f + d_ < zt + .5])
        eaves(Frame(m, (x0 - .8, y), (1, 0), (0, sg)), 0, x1 - x0, zt + .72, .3, .3)
    # 朝北的一面：教室大窗（没有近照，按航拍里看到的砖墙、小窗、白落水管做）
    old, sc.FH, sc.TC, sc.WT, sc.rng = (sc.FH, sc.TC, sc.WT), FH, BR, WS, rng
    seg = ((-106.5, -87.0, NN[0], NW[0]), (-87.0, -47.2, NN[1], NM[0]), (-47.2, -20.2, NN[2], NE[0]))
    for i, (y0, y1, x, xs) in enumerate(seg):
        K = fr(m, x, y1, 1, 0)
        sc.class_side(K, y1 - y0, B0, zt), K.box("GreyBrick", 0, y1 - y0, -.1, .04, -.3, B0, "blru")
        ag.weather(K, rng, .3, y1 - y0 - .3, B0, zt, [], 0, BRD, BRN, None, .35, foot=True, cracks=False)
        roof(m, xs - .75, x - .1, y0, y1, zt + RISE, vents=max(2, round((y1 - y0) / 7.4)))
        upstand(m, [(x - .17, y0, x - .17, y1)], zt + RISE, .60)
        for y in np.arange(y0 + 2, y1, 4.6):                 # 女儿墙里侧的支架
            G.box("SteelGrey", x - .42, x - .24, y - .03, y + .03, zt + RISE + .45, zt + RISE + .56, "", 0)
    sc.FH, sc.TC, sc.WT = old
    for y, sg in ((-87.0, 1), (-47.2, -1)):
        G.box("RoofBlack", NW[0] - .7, NN[1], y - .16, y + .16, zt + RISE - .1, zt + RISE + .45, "u", .02)
        K = Frame(m, (NN[0], y), (1, 0), (0, -sg))
        brick_wall(K, NN[1] - NN[0], 0, zt + 1.3, [])
    G.box("RoofBlack", NM[0] - .7, NN[1], -60.65, -60.25, zt + RISE - .1, zt + RISE + .45, "u", .02)
    roof_pipe(m, [(NN[0] - 1.5, -105.3), (NN[0] - .75, -105.2), (NN[0] - .75, -88), (NN[1] - .75, -86.4), (NN[1] - .75, -61.2), (NN[1] - 1.6, -60.9)], zt + RISE + .45)
    roof_pipe(m, [(NN[1] - .75, -59.8), (NN[1] - .75, -47.8), (NN[2] - .75, -46.4), (NN[2] - .75, -22.5)], zt + RISE + .45)
    # 两台银色屋顶风机、水箱（航1）
    for y in (-33.4, -28.6):
        m.cyl("Steel", 557.0, y, .30, zt + RISE, zt + RISE + .8, n=20), m.cyl("Steel", 557.0, y, .46, zt + RISE + .8, zt + RISE + 1.15, r1=.30, n=20, cap=True), m.tube("Steel", [(557, y, zt + RISE + .5), (558.0, y, zt + RISE + .5), (558.7, y + .2, zt + RISE + .35)], .20, 12)
    x, y, z = 554.6, -22.6, zt + RISE
    for i in (-1, 1):
        for j in (-1, 1):
            G.box("CapStone", x + i * .9 - .12, x + i * .9 + .12, y + j * .9 - .12, y + j * .9 + .12, z, z + .6, "ut", .01)
    G.box("CapStone", x - 1.2, x + 1.2, y - 1.2, y + 1.2, z + .6, z + .74, "", .02), m.cyl("Steel", x, y, .98, z + .74, z + 2.6, n=36), m.cyl("Steel", x, y, 1.02, z + 2.6, z + 2.95, r1=.12, n=36, cap=True)
    for q in np.arange(z + 1.0, z + 2.5, .3):
        m.cyl("SteelGrey", x, y, .995, q, q + .03, n=36)
    tower(m, 549.4, 557.4, -109.95, -106.65, zt + RISE + 3.3, -1, 4, zt + RISE), tower(m, 549.4, 557.8, -20.2, -15.8, zt + RISE + 3.3, 1, 4, zt + RISE)
    for y, sg, x in ((-106.62, -1, NN[0]), (-20.2, 1, NN[2])):       # 楼梯间北边剩下的一截山墙
        K = Frame(m, (557.4, y), (1, 0), (0, sg))
        brick_wall(K, x - 557.4, 0, zt + 1.3, [B0 + FH / 2 * k for k in range(1, 9)])
    K = fr(m, 549.38, -106.72, 0, -1)                      # 两头柱子外面露着的一点山墙
    brick_wall(K, 1.5, 0, zt + .72, [B0 + FH / 2 * k for k in range(1, 9)])
    K = fr(m, 549.2, -21.05, -1, 0)
    brick_wall(K, .95, 0, zt + .72, [B0 + FH / 2 * k for k in range(1, 9)])
    # 东头北面凸出去的一块和红棚（航1 第 9 秒）
    K = fr(m, 562.0, -31.0, 1, 0)
    H = [(1.2 + 2.2 * j, 2.4 + 2.2 * j, B0 + f * FH + 1.5, B0 + f * FH + 2.4) for f in range(4) for j in range(2)]
    brick_wall(K, 5.6, 0, zt + 1.0, [B0 + FH * f for f in range(1, 5)], H)
    sc.rng = rng
    for h in H:
        sc.window(K, *h, -.09, 2, 0)
    for y, sg in ((-31.0, 1), (-36.6, -1)):
        E = fr(m, 562.0 if sg > 0 else NN[2], y, 0, sg)
        E = Frame(m, (NN[2], y), (1, 0), (0, sg))
        brick_wall(E, 2.8, 0, zt + 1.0, [B0 + FH * f for f in range(1, 5)]), pipe(E, .5, 0, zt + .8), pipe(E, 2.3, 0, zt + .8)
    flat(m, "RoofBlack", NN[2] - .1, 562.0, -36.6, -31.0, zt + 1.0), upstand(m, [(561.87, -36.6, 561.87, -31), (NN[2], -36.47, 562, -36.47), (NN[2], -31.13, 562, -31.13)], zt + 1.0, .5)
    for y0 in np.arange(-30.6, -16.2, .92):
        m.quad("ShedRed", (NN[2] + .06, y0, 3.55), (NN[2] + .06, y0 + .92, 3.55), (563.4, y0 + .92, 2.75), (563.4, y0, 2.75), (.2, 0, 1))
        for q in np.arange(0, .92, .23):
            m.tube("ShedRed", [(NN[2] + .06, y0 + q, 3.57), (563.4, y0 + q, 2.77)], .026, 5)
    m.quad("RoofMetal", (NN[2] + .06, -30.6, 3.53), (NN[2] + .06, -15.88, 3.53), (563.4, -15.88, 2.73), (563.4, -30.6, 2.73), (0, 0, -1))
    for y in np.linspace(-30.3, -16.2, 5):
        m.cyl("SteelGrey", 563.2, y, .045, 0, 2.76, n=10)
    m.tube("SteelGrey", [(563.2, -30.4, 2.72), (563.2, -16.0, 2.72)], .035, 6)


# ---------------------------------------------------------------- 两条连廊
def link_mid(m):
    """中连廊：朝东白柱白栏杆的敞廊、顶上一条砖带；朝西大半是砖墙带窗，靠北一截窄下去、也是敞的，一层能穿过去。"""
    x0, x1, xk = XMN, NM[0], 541.0
    y1, yw, yn = LY1, -69.2, -65.0
    F = fr(m, x0, y1, 0, 1)                                # 朝东，走向朝北
    n, L = 7, x1 - x0
    bw, zt = L / n, ZS
    F.box(PW, 0, L, -.3, 0, zt - .55, zt + .02, "lr", .014), F.box(BR, 0, L, -.3, -.02, zt + .02, zt + .72, "lru", 0), F.box("Tar", -.05, L + .05, -.36, .05, zt + .72, zt + .80, "lr", .01)
    for i in range(n + 1):
        s = min(max(bw * i, .18), L - .18)
        F.box(PW, s - .18, s + .18, -.42, .03, 0, zt - .5, "ut", .016)
    for f in range(3):
        z = B0 + f * FH
        F.box(PW, 0, L, -.3, 0, z - .52, z - .007, "lr", .014) if f else F.box(WS, 0, L, -.3, 0, -.1, z, "lrut", 0)
        for i in range(n):
            a, b = bw * i + .18, bw * (i + 1) - .18
            if f or i not in (1, 5):
                p, q = F.pt(a, -.12, 0), F.pt(b, -.12, 0)
                hbars(m, p[:2], q[:2], z, "RailWhite", 1.0, 5)
            else:
                for k in range(5):
                    F.box("StepMaroon", a, b, .0, .30 * (5 - k), B0 * k / 5, B0 * (k + 1) / 5 - (.009 if k == 4 else 0), "bu", .012)
        gd = -2.15
        flr = [(0, L)]
        m.quad("G3Floor", F.pt(0, 0, z + .001), F.pt(L, 0, z + .001), F.pt(L, gd - .02, z + .001), F.pt(0, gd - .02, z + .001), (0, 0, 1)), m.quad(PW, F.pt(0, 0, z + FH - .32), F.pt(L, 0, z + FH - .32), F.pt(L, gd, z + FH - .32), F.pt(0, gd, z + FH - .32), (0, 0, -1))
        for i in range(n):
            a, b = bw * i, bw * (i + 1)
            if f == 0 and i == n - 1:                      # 穿堂
                continue
            D = [(a + .5, a + 1.46, z + .02, z + 2.72)] if i % 2 else []
            H = [(a + 2.0, b - .6, z + 1.0, z + 2.65)]
            F.wall(PW, a, b, z, z + FH - .3, D + H, .14, gd)
            sc.rng = rng
            for h in H:
                sc.window(F, *h, gd - .07, 3, .7)
            for d in D:
                sc.door(F, *d, gd), F.box("PanelBlue", d[1] + .15, d[1] + .55, gd, gd + .02, z + 1.5, z + 2.1, "b", .003)
            ag.weather(F, rng, a, b, z + .05, z + FH - .4, D + H, gd, PD, None, "Mortar", .6)
            q = F.pt(a + bw / 2, -1.05, 0)
            lamp(m, q[0], q[1], z + FH - .32)
            if i:
                F.box(PW, a - .11, a + .11, gd, -.28, z + FH - .72, z + FH - .32, "tbf", .01)
    S = fr(m, x0, yw, -1, 0)                                # 挨着南楼走廊的一头
    S.wall(PW, 0, y1 - 2.29 - yw, B0, zt, [], .1)
    # 朝西
    W = fr(m, x0, yw, 0, -1)
    W = Frame(m, (x0, yw), (1, 0), (0, -1))
    LW = xk - x0
    H = [(1.2 + 3.55 * j, 2.6 + 3.55 * j, B0 + f * FH + 1.0, B0 + f * FH + 2.6) for f in range(3) for j in range(7) if 1.2 + 3.55 * j + 1.4 < LW - .3]
    brick_wall(W, LW, 0, zt + .5, [B0 + FH * f + d for f in range(4) for d in (.62, 2.9) if B0 + FH * f + d < zt], H)
    sc.rng = rng
    for h in H:
        sc.window(W, *h, -.09, 2, .68), W.box(CC, h[0] - .06, h[1] + .06, -.05, .08, h[2] - .08, h[2] + .009, "b", .01)
    W.box(PW, -.02, LW + .3, -.3, .30, zt + .5, zt + .74, "", .014)
    for s in (.5, LW - .4):
        pipe(W, s, 0, zt + .4)
    K = fr(m, xk, yw, 1, 0)
    K = Frame(m, (xk, yw), (0, 1), (1, 0))
    brick_wall(K, yn - yw + 2.0, 0, zt + .5, [B0 + FH * f + .62 for f in range(3)]), K.box(PW, 0, yn - yw, -.3, .25, zt + .5, zt + .74, "", .014)
    N = Frame(m, (xk, yn), (1, 0), (0, -1))                 # 窄的一截：白框敞廊
    LN = x1 - xk
    for f in range(3):                                    # 里墙朝西的一面
        N.wall(PW, 0, LN if f else LN - L / n, B0 + f * FH, B0 + f * FH + FH - .3, [], .1, yn - (y1 - 2.30))
    for i in range(3):
        s = min(max(LN * i / 2, .18), LN - .18)
        N.box(PW, s - .18, s + .18, -.42, .03, 0, zt - .5, "ut", .016)
    for f in range(4):
        z = B0 + f * FH
        N.box(PW, 0, LN, -.3, 0, z - .52, z + (.02 if f == 3 else -.007), "lr", .014) if f else N.box(WS, 0, LN, -.3, 0, -.1, z, "lrut", 0)
        if 0 < f < 3:
            N.box(BR, 0, LN, -.2, -.08, z, z + .8, "lrut", 0), N.box(CC, 0, LN, -.26, 0, z + .8, z + .96, "lr", .012)
        if f < 3:
            flat(m, "G3Floor", xk - .1, x1, yn, y1 - 2.0, z + .0015), flat(m, PW, xk - .1, x1, yn, y1 - 2.0, z + FH - .3215, -1)
    N.box(BR, 0, LN, -.3, -.02, zt + .02, zt + .72, "lru", 0), N.box("Tar", 0, LN, -.36, .05, zt + .72, zt + .80, "lr", .01)
    for k in range(5):
        N.box("StepMaroon", 1.0, 4.2, 0, .30 * (5 - k), B0 * k / 5, B0 * (k + 1) / 5 - (.009 if k == 4 else 0), "bu", .012)
    roof(m, x0, xk, yw, y1 - .05, zt + .60, vents=3), roof(m, xk, x1, yn, y1 - .05, zt + .60, vents=1)
    upstand(m, [(x0, yw + .15, xk, yw + .15), (xk - .15, yw, xk - .15, yn), (xk, yn + .15, x1, yn + .15), (x0, y1 - .15, x1, y1 - .15)], zt + .6, .45)
    G = Frame(m, (0, 0), (1, 0), (0, 1))
    for x in np.arange(x0 + 1.2, x1 - 1, 2.1):             # 东边一排避雷支架和一根白软管
        m.tube("SteelGrey", [(x, y1 - .5, zt + .62), (x, y1 - .5, zt + 1.35), (x + .25, y1 - .2, zt + 1.35)], .015, 5)
    m.tube(PW, [(x, y1 - 1.1 + rng.normal(0, .10), zt + .64) for x in np.linspace(x0 + .5, x1 - .4, 26)], .022, 5)


def link_east(m):
    """东连廊：3 层全敞。朝院子白方柱、灰横杆栏杆、三层砖带金字；朝东砖方柱夹白条、砖带上白方块、顶上白格子棚架。"""
    x0, x1, yw, ye = XSN, NE[0], -21.55, -17.0
    n, L = 7, x1 - x0
    bw, zt = L / n, ZS
    W, E = fr(m, x1, yw, 0, -1), fr(m, x0, ye, 0, 1)
    W = Frame(m, (x1, yw), (-1, 0), (0, -1))
    E = Frame(m, (x0, ye), (1, 0), (0, 1)) if False else Frame(m, (x1, ye), (-1, 0), (0, 1))
    z2 = B0 + 2 * FH
    lift = 1.18                                          # 三层砖带高
    for F, east in ((W, 0), (E, 1)):
        for i in range(n + 1):
            s = min(max(bw * i, .20), L - .20)
            if east:                                      # 砖柱中间嵌白条，砖带上一个白方块
                F.box(BR, s - .55, s + .55, -.55, 0, 0, z2 + lift, "utlr" if False else "ut", .01), F.box(PW, s - .13, s + .13, 0, .05, 1.0, z2 - .75, "b", .012), F.box(PW, s - .16, s + .16, 0, .04, z2 + .35, z2 + .68, "b", .01)
                for z in (B0 + 2.3, B0 + FH + 2.3):
                    F.box(PW, s - .56, s + .56, -.56, .012, z, z + .20, "", .005)
            else:
                F.box(PW, s - .20, s + .20, -.46, 0, 0, z2 - .4, "ut", .018)
            F.box(PW, s - .19, s + .19, -.46, -.01, z2 + lift, zt - .1, "ut", .018)
        for f in range(2):
            z = B0 + f * FH
            F.box(PW, 0, L, -.32, -.03, z - .46, z - .007, "lr", .014) if f else F.box("PlanterCream", 0, L, -.32, -.03, -.1, z, "lrut", 0)
            for i in range(n):
                a, b = bw * i + (.56 if east else .20), bw * (i + 1) - (.56 if east else .20)
                if f == 0 and i in ((3, 4) if not east else (3,)) or (f == 0 and not east and i == 6):
                    w = (a if i != 4 else a - .4, b if i != 3 or east else b + .4)
                    for k in range(5):
                        F.box("StepMaroon", *w, -.04, .30 * (5 - k), B0 * k / 5, B0 * (k + 1) / 5 - (.009 if k == 4 else 0), "bu", .012)
                    continue
                p, q = F.pt(a, -.14, 0), F.pt(b, -.14, 0)
                hbars(m, p[:2], q[:2], z, "RailGrey", 1.02, 6)
        F.box(PW, 0, L, -.40, -.02, z2 - .42, z2 - .007, "lr", .014), F.box(BR, 0, L, -.34, -.045 if not east else 0, z2, z2 + lift, "lru", 0), F.box(CC, 0, L, -.42, .03, z2 + lift, z2 + lift + .16, "lr", .014)
        F.box(PW, 0, L, -.45, .0, zt - .40, zt - .02, "lrt", .014)
        for s in np.arange(.4, L, .5):
            if rng.random() < .45:
                ag.run(F, rng, PD, s, z2 - .004, rng.uniform(.03, .12), rng.uniform(.1, .38), -.016)
            if rng.random() < .3:
                ag.run(F, rng, BRD, s, z2 + lift - .004, rng.uniform(.04, .16), rng.uniform(.2, 1.0), (-.041 if not east else .004))
    eaves(W, 0, L, zt - .02, .55), eaves(E, 0, L, zt - .02, .25)
    for i in range(n):                                    # 檐口下的小黑落水口
        c = W.pt(bw * i + rng.uniform(.6, 1.2), .58, 0)
        m.tube("Tar", [(c[0], yw - .50, zt + .06), (c[0], yw - .72, zt - .02)], .035, 6)
    lt.line(W, "GoldG3", "惜光阴数月犹短　看众志成城　拼搏第一　　细安排一刻也长　比龙争虎斗　谁为争锋"[1:], .35 + 33.9 / 38.2, L - 1.0, z2 + .60, .80, o=-.042, thick=.06, side="GoldG3D", font="STXINWEI.TTF+12", wide=1.12)
    for f in range(3):
        z = B0 + f * FH
        flat(m, "G3Floor", x0, x1, yw + .05, ye - .05, z), flat(m, PW, x0, x1, yw + .05, ye - .05, z + FH - (.30 if f < 2 else .42), -1)
        for i in range(1, n):
            x = x0 + bw * i
            Frame(m, (0, 0), (1, 0), (0, 1)).box(PW, x - .13, x + .13, yw + .3, ye - .3, z + FH - .75, z + FH - .29, "t", .012)
        for i in range(0, n, 2):
            lamp(m, x0 + bw * (i + .5), (yw + ye) / 2, z + FH - (.30 if f < 2 else .42))
        LAMPS.append(((x0 + x1) / 2, (yw + ye) / 2, z + 2.9, 14, .35)) if f < 2 else None
    roof(m, x0, x1, yw - .4, ye + .2, zt + .225, vents=5)
    G = Frame(m, (0, 0), (1, 0), (0, 1))                   # 棚架：外梁、一根根横板
    G.box(PW, x0, x1, ye + 1.32, ye + 1.50, zt - .36, zt - .02, "", .014)
    for x in np.arange(x0 + .4, x1, .80):
        G.box(PW, x - .05, x + .05, ye + .24, ye + 1.32, zt - .30, zt - .04, "lr", .008)
    for i in range(n + 1):
        x = min(max(x0 + bw * i, x0 + .2), x1 - .2)
        G.box(PW, x - .15, x + .15, ye, ye + 1.32, zt - .42, zt - .06, "b", .012)


# ---------------------------------------------------------------- 院子
def planter(m, x0, x1, y0, y1, h=.62, mat="PlanterCream", balls=True, cap=True):
    """贴米黄小方砖的花坛，灰石压边，里面土、球形灌木、几丛草。"""
    F, w = Frame(m, (0, 0), (1, 0), (0, 1)), .16
    for a, b, c, d in ((x0, x1, y0, y0 + w), (x0, x1, y1 - w, y1), (x0, x0 + w, y0 + w, y1 - w), (x1 - w, x1, y0 + w, y1 - w)):
        F.box(mat, a, b, c, d, -.1, h, "ut", 0)
        F.box("CapStone", a - .03, b + .03, c - .03, d + .03, h, h + .06, "u", .012) if cap else None
    flat(m, "SoilDry", x0 + w, x1 - w, y0 + w, y1 - w, h - .08)
    L, ax_ = (y1 - y0, 1) if y1 - y0 > x1 - x0 else (x1 - x0, 0)
    s = .75 + rng.uniform(0, .3)
    while balls and s < L - .5:
        c = ((x0 + x1) / 2, y0 + s) if ax_ else (x0 + s, (y0 + y1) / 2)
        k = rng.uniform(.62, 1.0) * min(1.0, (min(x1 - x0, y1 - y0)) / 1.25)
        put(str(rng.choice(["BallA", "BallC", "BallD", "BallG", "BallB"], p=[.26, .24, .22, .18, .10])), c[0] + rng.normal(0, .06), c[1], h - .14, None, k)
        s += k * 1.15 + rng.gamma(1.5, .45) + .35
    for _ in range(int(L * 2.2)):
        p = (rng.uniform(x0 + .25, x1 - .25), rng.uniform(y0 + .25, y1 - .25))
        put(str(rng.choice(["GrassA", "GrassC", "WeedA", "LitterA", "WeedB"])), *p, h - .08, None, rng.uniform(.4, .9))


def drain(m, x0, x1, y0, y1, z):
    """沿楼的明沟：深色篦子。"""
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    F.box("Tar", x0, x1, y0, y1, z - .1, z + .004, "u", 0)
    L, ax_ = (y1 - y0, 1) if y1 - y0 > x1 - x0 else (x1 - x0, 0)
    for q in np.arange(0, L, .5):
        a = (x0 + .02, x1 - .02, y0 + q + .01, y0 + q + .49) if ax_ else (x0 + q + .01, x0 + q + .49, y0 + .02, y1 - .02)
        F.box("Mortar" if rng.random() < .85 else "StoneGrey2", *a, z - .02, z + .012 + rng.normal(0, .002), "u", .006)


def pave(m, x0, x1, y0, y1, z, a=.9, b=.6, ok=None, mats=("PlazaA", "PlazaB", "PlazaC", "PlazaD"), p=(.50, .30, .17, .03), seed=0, base=None, bond=.5):
    """一块块石板铺的地：每块颜色、高低、歪斜都不一样，深浅按大片水渍走；个别翘角、换过。缝里是垫层。ok(x, y) 判断在不在范围里。"""
    if base:
        flat(m, base, x0, x1, y0, y1, z - .015)
    X, Y = np.meshgrid(np.arange(x0, x1 - .05, b), np.arange(y0 - a, y1, a), indexing="ij")
    Y = Y + (np.arange(X.shape[0]) % 2)[:, None] * a * bond
    X, Y = X.ravel(), Y.ravel()
    xa, xb, ya, yb = X, np.minimum(X + b, x1), np.maximum(Y, y0), np.minimum(Y + a, y1)
    k = yb - ya > .06
    if ok is not None:
        k &= ok((xa + xb) / 2, (ya + yb) / 2)
    xa, xb, ya, yb = xa[k], xb[k], ya[k], yb[k]
    cx, cy, n = (xa + xb) / 2, (ya + yb) / 2, len(xa)
    w = .55 * nt.noise(cx, cy, 5.5, 71 + seed) + .35 * nt.noise(cx, cy, 1.9, 72 + seed) + rng.normal(0, .42, n)
    c = np.cumsum([p[3], p[1], p[0], p[2]])                # 深、暗、常、亮
    q = np.argsort(np.argsort(w)) / max(n, 1)
    idx = np.searchsorted(c / c[-1], q, side="right").clip(0, 3)
    g = .0032
    dz, tx, ty = rng.normal(0, .0011, n) + np.where(rng.random(n) > .988, .005, 0), rng.normal(0, .0013, n), rng.normal(0, .0013, n)
    P = np.stack([np.stack([u, v, z + dz + (u - cx) * tx + (v - cy) * ty], 1) for u, v in ((xa + g, ya + g), (xb - g, ya + g), (xb - g, yb - g), (xa + g, yb - g))], 1)
    off = rng.uniform(0, 7, (n, 1, 2))
    for i, name in enumerate((mats[3], mats[1], mats[0], mats[2])):
        t = P[idx == i][:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3, 3)
        o = np.repeat(off[idx == i], 2, 0)
        if len(t):
            m.tris(name, t, np.full(t.shape, [0, 0, 1.]), t[..., [1, 0]] + o)


def wear(m, x0, x1, y0, y1, z, ok, n_crack, n_stain):
    for _ in range(n_crack):
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        if ok(x, y):
            ag.crack(m, rng, x, y, rng.uniform(0, 6), rng.uniform(.5, 2.2), z + .0125, lambda u, v: bool(ok(u, v)), .4, .003)
    for _ in range(n_stain):
        x, y, q = rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(.25, 1.2)
        if all(ok(x + q * 1.3 * i, y + q * 1.3 * j) for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1))):
            ag.stain(m, rng, str(rng.choice(["PlazaD", "Silt", "PlazaB"], p=[.22, .04, .74])), x, y, q, z + .0085, rng.uniform(.3, .9), rng.uniform(0, 3))


def court(m, x0, x1, y0, y1, z=.085):
    """院子：和广场一样的浅色大石板，一米见方，发灰，水渍重。"""
    pave(m, x0, x1, y0, y1, z, 1.0, 1.0, None, p=(.44, .38, .10, .08), seed=9, base="Tar", bond=0)
    wear(m, x0, x1, y0, y1, z, lambda x, y: x0 < x < x1 and y0 < y < y1, int((x1 - x0) * (y1 - y0) / 80), int((x1 - x0) * (y1 - y0) / 60))


def courts(m):
    xs, xn = XSN, 547.8
    court(m, xs, xn - .02, -108.8, -69.2), court(m, xs, NM[0], LY1, -21.55)
    flat(m, "CourtStone", XMN - 1, NM[0], -69.2, LY1, .02), flat(m, "CourtStone", xn - .02, NM[0], -87, -69.2, .060), pave(m, 541.0, NM[0], -69.2, LY1 - 1, .085, 1.0, 1.0, base="Tar", bond=0)
    # 北楼前的花坛，台阶处断开
    P = [(NW[0], -106.5 + 1.8, -106.5 + 2 * BAY + BAY - 1.75), (NW[0], -106.5 + 3 * BAY + .1, -106.5 + 5 * BAY + BAY - 1.75), (NM[0], -86.4, -86.75 + 9.6 - 1.8), (NM[0], -86.75 + 9.6 + 1.8, -69.6), (NM[0], -60.0, -47.2 - 1.8),
         (NE[0], -47.2 + 1.8, -47.2 + 3 * BAY - 1.75), (NE[0], -47.2 + 3 * BAY + 1.75, -47.2 + 6 * BAY - 1.75), (NE[0], -47.2 + 6 * BAY + .1, -23.4)]
    for x, a, b in P:
        planter(m, x - 1.42, x - .02, a, b, .58)
    for a, b, x in ((-106.4, -87.1, NW[0]), (-86.7, -69.4, NM[0]), (-60.0, -47.5, NM[0]), (-46.9, -22, NE[0])):
        drain(m, x - 1.95, x - 1.65, a, b, .085)
    # 南楼北面走廊外的花坛
    for x, a, b in ((XSN, -106, -97), (XSN, -96, -91.2), (XMN, -78.6, -70.0), (XMN, -57.8, -51.4), (XSN, -40.6, -32), (XSN, -31, -25.6)):
        planter(m, x + .08, x + 1.28, a, b, .55)
    drain(m, XMN + 1.6, XMN + 1.9, -59.6, -43, .085), drain(m, XSN + 1.6, XSN + 1.9, -107, -89.5, .085)
    # 东连廊前的两段花坛（A13 照片里台阶两边）
    bw = (NE[0] - XSN) / 7
    planter(m, NE[0] - 3 * bw + .3, NE[0] - .5, -23.0, -21.62, .58), planter(m, XSN + bw + .2, NE[0] - 5 * bw - .2, -23.0, -21.62, .58)
    # 主席台和背景板
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    x0, x1, y0, y1, h = 524.8, 534.4, -59.3, -53.6, .88
    F.box("StagePink2", x0, x1, y0, y1, -.1, h, "ut", 0), F.box("StepMaroon", x0 - .04, x1 + .04, y0, y1 + .04, h, h + .05, "", .012)
    for k in range(5):
        F.box("StepMaroon", x0 - .30 * (5 - k), x0, y1 - 2.2, y1 - .3, h * k / 5, h * (k + 1) / 5, "ur", .012), F.box("StepMaroon", x1, x1 + .30 * (5 - k), y1 - 2.2, y1 - .3, h * k / 5, h * (k + 1) / 5, "ul", .012)
    B = Frame(m, (x0 + .5, y0 + .25), (1, 0), (0, 1))
    B.box("SteelGrey", 0, 8.6, -.06, 0, h + .10, h + 3.5, "", .01), B.box("BoardBlue", .03, 8.57, 0, .012, h + .13, h + 3.47, "b", 0)
    for s in np.arange(.4, 8.6, 1.95):
        m.tube("SteelGrey", [B.pt(s, -.06, h + 2.6), B.pt(s, -1.0, .2)], .025, 6)
    for q in (0, 1, 2, 3):                                 # 停的电动车不做；院里两根灯杆
        pass


def outside(m):
    """楼外面一圈：东侧门小雨棚、灰砖配电房、楼脚花坛、绿化带。"""
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    # 东侧门：白条砖边的小雨棚（高在第二道白线下面一点），白柱，生锈的方管架（B32）
    x, y, h = 512.9, -15.2, B0 + FH - .25
    F.box(WS, x, x + 1.9, y - 1.6, y + 1.25, h, h + .40, "", .01), F.box(PW, x + .1, x + .62, y - .3, y + .22, 0, h, "ut", .02)
    F.box("Rust", x - .7, x - .62, y + .05, y + .13, 0, h + .35, "u", 0), F.box("Rust", x - .7, x + .1, y + .05, y + .13, h + .27, h + .35, "", 0)
    for k in range(4):
        F.box("StepMaroon", x + .2 - .02 * k, x + 1.8, y + 1.2 - .30 * k - .3, y + 1.2 - .30 * k, 0, .20 * (k + 1), "u", .012)
    # 灰砖配电房：平顶，三道深灰线脚，棕红门，五级台阶
    x0, x1, y0, y1, z = 515.2, 519.1, -4.6, 1.6, 3.1
    for K, L, H in ((fr(m, x0, y0, -1, 0), y1 - y0, [(.70, 1.82, .85, 2.75), (3.6, 4.8, 1.6, 2.3)]), (fr(m, x1, y1, 1, 0), y1 - y0, []), (fr(m, x1, y0, 0, -1), x1 - x0, [(1.3, 2.5, 1.6, 2.3)]), (fr(m, x0, y1, 0, 1), x1 - x0, [(1.3, 2.5, 1.6, 2.3)])):
        K.wall("GreyBrick", 0, L, 0, z, H, .18)
        for i, (o, a, b) in enumerate(((.10, z - .10, z + .12), (.18, z + .15, z + .40), (.26, z + .43, z + .72))):
            K.box("StoneDark" if i != 1 else "StoneGrey2", -o, L + o, -.2, o, a, b, "b", .014)
        ag.weather(K, rng, .1, L - .1, .02, z - .1, H, 0, "StoneDark", None, None, .8, cracks=False)
        for h in H:
            if h[2] < 1:
                K.box("DoorRust", h[0], h[1], -.14, -.08, h[2], h[3], "b", .01)
                for u in (.12, .66):
                    for v in (.15, 1.0):
                        K.box("DoorRust", h[0] + u, h[0] + u + .42, -.08, -.06, h[2] + v, h[2] + v + .7, "b", .012)
                for k in range(5):
                    K.box("CapStone", h[0] - .25, h[1] + .25, 0, .9 + .28 * (4 - k), h[2] * k / 5 - .02, h[2] * (k + 1) / 5, "bu", .012)
            else:
                K.face("Dark", *h[:4], -.15)
                for q in np.arange(h[2] + .05, h[3], .09):
                    K.box("SteelGrey", h[0], h[1], -.13, -.08, q, q + .02, "lr", 0)
    flat(m, "RoofBlackL", x0, x1, y0, y1, z + .70)
    # 南面东头：米黄瓷砖花坛（B33）
    planter(m, 499.6, 505.2, -21.4, -16.2, .62), planter(m, 499.6, 505.2, -114.4, -109.2, .62)


# ---------------------------------------------------------------- 楼前广场
CX, CY, RI = 483.1, -64.75, 14.78                         # 半圆绿地的圆心、外圈半径
# 12 条放射花池（2023 年航拍反算）：每边从挨着楼的那条数起，(离正南的角度, 是不是绿篱)；绿篱 6.1×2.2 米，矮栽植 5.6×1.5 米
FAN = ((88.5, 0), (77.6, 1), (68.0, 0), (56.2, 1), (45.0, 0), (32.2, 1))
BEDS = tuple(tuple((CX - 30.7 * math.cos(math.radians(a)), CY + s * 30.7 * math.sin(math.radians(a)), (3.05, 1.10) if h else (2.80, .76)) for a, h in FAN) for s in (-1, 1))


# 广场外的几条石板路（2023 年航拍 12.6 秒反算，和卫星图对过）：两头、半宽
WAYS = (((463.6, -37.9), (446.0, -17.6), 1.25), ((446.0, -17.6), (443.6, -12.4), 1.2), ((490.0, -12.6), (433.6, -10.9), 1.15),
        ((462.5, -90.7), (446.4, -117.6), 1.2), ((446.4, -117.6), (434.0, -120.8), 1.15),
        ((491.9, -15.0), (491.9, 14.0), 2.7), ((492.0, -8.0), (501.0, -8.8), 1.05), ((501.0, -8.8), (508.5, -10.4), .95), ((508.5, -10.4), (562.0, -10.2), .90))
KEEP = ((433.4, 497.5, -126, 14.0), (497.5, 562.0, -14.6, 9.0), (346.0, 426.5, -59.0, 138.0), (562.0, 642.0, -122.0, 15.5))      # 这几块的树木照航拍一棵棵摆，别处的随机补树不进来


def in_plaza(x, y, ways=True):
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = np.hypot(x - CX, y - CY)
    a = (d < (35.2 if ways else 34.35)) & (x < 495.7) & (x > 440)
    a |= (x > 433.6) & (x < 458) & (y > -76) & (y < -52)
    a |= (x > 484) & (x < 495.7) & (y > -99.8) & (y < -29.8)            # 楼前主场地；再往两头只剩靠楼的一条
    a |= (x > 489.2) & (x < 495.7) & (y > -106) & (y < -14.5)
    a |= (x > 495) & (x < 504) & (np.abs(y - YC) < 9.6)
    for u, v, w in WAYS if ways else ():
        t = np.clip(((x - u[0]) * (v[0] - u[0]) + (y - u[1]) * (v[1] - u[1])) / ((v[0] - u[0]) ** 2 + (v[1] - u[1]) ** 2), 0, 1)
        a |= np.hypot(x - u[0] - t * (v[0] - u[0]), y - u[1] - t * (v[1] - u[1])) < w
    return a


def on_ground(x, y):
    """广场上能铺石板的地方：去掉半圆绿地、放射绿篱池、中间长圆绿篱、楼前绿化带。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = in_plaza(x, y, False) & ~((np.hypot(x - CX, y - CY) < RI + .02) & (x < 487.1))
    for side in BEDS:
        for bx, by, (hl, hw) in side:
            d = np.array([bx - CX, by - CY]) / math.hypot(bx - CX, by - CY)
            u, v = (x - bx) * d[0] + (y - by) * d[1], -(x - bx) * d[1] + (y - by) * d[0]
            ok &= ~((np.abs(u) < hl) & (np.abs(v) < hw))
    q = np.hypot(np.maximum(np.abs(x - 441.5) - 3.8, 0), y + 65.4)
    return ok & (q > 3.72)


def ring(m, mat, r0, r1, a0, a1, z, n=60, c=(CX, CY)):
    t = np.linspace(a0, a1, n + 1)
    k = np.column_stack([np.cos(t), np.sin(t)])
    P = np.stack([np.c_[np.array(c) + k * r, np.full(n + 1, z)] for r in (r0, r1)])
    m.grid(mat, P, np.full(P.shape, [0, 0, 1.]), np.stack([np.c_[t * r1, np.full(n + 1, r)] for r in (r0, r1)]))


def blocks(m, P, w, z0, h, out, mats=("CapStone", "CapStone", "StoneGrey1", "StoneWhite")):
    """沿弧线一块块的灰白石边。"""
    nt.curb_line(m, rng, P, out, w, z0, h, mats)


def bench(m, x, y, L=1.75):
    """黑铁条长椅，背朝绿篱。"""
    F = Frame(m, (x, y - L / 2), (0, 1), (1, 0))
    for o in np.linspace(.04, .44, 6):
        F.box("RailBlack", 0, L, o - .022, o + .022, .425, .445, "", .004)
    for i in range(6):
        z = .52 + .075 * i
        F.box("RailBlack", 0, L, -.03 - .02 * i, -.012 - .02 * i, z, z + .042, "", .004)
    for s in (.06, L / 2, L - .06):
        for a, b in (((.02, 0), (.02, .43)), ((.42, 0), (.42, .43)), ((.02, .43), (.44, .43)), ((.0, .43), (-.13, .98))):
            m.tube("RailBlack", [F.pt(s, a[0], a[1] + .09), F.pt(s, b[0], b[1] + .09 * (a[1] == 0))], .02, 6)
        m.tube("RailBlack", [F.pt(s, -.04, .66), F.pt(s, .24, .68), F.pt(s, .44, .60), F.pt(s, .43, .43)], .016, 6)


def notice(m, x, y0, y1):
    """宣传栏：深蓝立柱、蓝底白字的栏头、三块白框版面、上面一条白色薄檐（2023 年正面照近看）。版面小字看不清，不写真名真照片。"""
    F = fr(m, x, y0, -1, 0)
    L, w = y1 - y0, (y1 - y0) / 3
    for i in range(4):
        s = min(max(w * i, .07), L - .07)
        F.box("BoardNavy", s - .065, s + .065, -.09, .09, 0, 2.30, "u", .012), F.box("BoardNavy", s - .12, s + .12, -.36, .30, -.02, .06, "u", .01)
        F.box("PaintWhite", s - .02, s + .02, -.02, .02, 2.30, 2.44, "ut", 0)
    F.box("PaintWhite", -.20, L + .20, -.30, .42, 2.44, 2.50, "", .012), F.box("SteelGrey", -.14, L + .14, -.26, .38, 2.50, 2.53, "u", .01)
    for i in range(3):
        a, b = w * i + .075, w * (i + 1) - .075
        F.box("BoardNavy", a, b, -.05, .05, 1.94, 2.26, "lr", .008), pic(F, "栏头", a + .05, b - .05, 1.98, 2.22, .056)
        F.box("PaintWhite", a, b, -.06, .05, .70, 1.90, "", .012), F.box("BoardNavy", a, b, -.075, -.06, .70, 1.90, "f", 0)
        pic(F, "版%d" % int(rng.integers(4)), a + .075, b - .075, .775, 1.825, .056)
        F.face("ClearGlass", a + .06, b - .06, .76, 1.84, .074)
    F.box("PaintDirty", .07, L - .07, -.03, .03, .10, .62, "lr", .01)


def euro_lamp(m, x, y, h=3.4):
    """黑杆欧式路灯：带棱的底座、细杆、四面玻璃灯笼、尖顶（2022 图文第 32 张）。"""
    for r0, r1, a, b in ((.17, .17, 0, .10), (.13, .10, .10, .55), (.075, .055, .55, .62), (.045, .032, .62, h - .1), (.06, .06, 1.1, 1.16), (.06, .06, h - .55, h - .5), (.05, .15, h - .1, h)):
        m.cyl("PoleGrey", x, y, r0, a, b, r1=r1, n=14, cap=True)
    m.cyl("Lamp", x, y, .115, h, h + .36, r1=.17, n=6), m.cyl("PoleGrey", x, y, .26, h + .36, h + .52, r1=.07, n=18, cap=True), m.cyl("PoleGrey", x, y, .26, h + .34, h + .36, n=18, cap=True), m.cyl("PoleGrey", x, y, .035, h + .52, h + .66, r1=.01, n=8)
    for k in range(6):
        a = math.pi / 3 * k
        m.tube("PoleGrey", [(x + .118 * math.cos(a), y + .118 * math.sin(a), h), (x + .175 * math.cos(a), y + .175 * math.sin(a), h + .36)], .010, 5)
    LAMPS.append((x, y, h + .15, 11, .5))


def plaza(m, inst, lamps):
    """楼前广场（2022 年航拍、2023 年正面照、2025 年俯拍）。"""
    global INST, LAMPS, rng
    import sculpt as sp
    INST, LAMPS, rng = inst, lamps, np.random.default_rng(909)
    F, C, z = Frame(m, (0, 0), (1, 0), (0, 1)), np.array([CX, CY]), .085
    ok = on_ground
    # 垫层和石板
    flat(m, "Mortar", 433.6, 458, -76, -52, z - .013)
    ring(m, "Mortar", 0, 35.2, math.pi / 2 - .37, 3 * math.pi / 2 + .37, z - .022, 72)
    flat(m, "Mortar", 484, 495.7, -99.8, -29.8, z - .012), flat(m, "Mortar", 489.2, 495.7, -106, -99.8, z - .012), flat(m, "Mortar", 489.2, 495.7, -29.8, -14.5, z - .012), flat(m, "Mortar", 495.6, 499.5, YC - 9.6, YC + 9.6, z - .0115)
    line = lambda x, y: ((np.abs(np.hypot(x - CX, y - CY) - 20.6) < .11) | (np.abs(np.hypot(x - CX, y - CY) - 27.2) < .11)) & (x < 490)  # noqa: E731
    pave(m, 433.6, 503.6, -121.8, 14.2, z, .8, .8, ok, bond=0)
    for L, sd in (([(484.0, -29.8), (489.2, -29.8)], (0, 1)), ([(489.2, -29.8), (489.2, -13.9)], (-1, 0)), ([(484.0, -99.8), (489.2, -99.8)], (0, -1)), ([(489.2, -99.8), (489.2, -106)], (-1, 0)), ([(489.2, -106), (495.7, -106)], (0, -1))):
        nt.curb_line(m, rng, L, sd, .14, -.05, .15)
    t = np.radians(np.arange(0, 360, .5))                 # 大圆边上：一圈顺着弧的石板收边，外面一道石边
    K = np.column_stack([np.cos(t), np.sin(t)])
    Q = np.array([CX, CY]) + K * 35.2
    out = ~in_plaza(*(Q + K * .25).T) & (Q[:, 0] > 440) & (Q[:, 0] < 495.6)
    for g in np.split(np.arange(len(t)), np.nonzero(np.diff(out.astype(int)))[0] + 1):
        if out[g[0]] and len(g) > 3:
            nt.curb_line(m, rng, Q[g], K[g], .14, -.05, .15)
    for i in range(0, len(t), 4):
        a, b, r0, r1 = t[i] + .0002, t[i] + math.radians(2) - .0002, 33.7, 35.2
        p = [(CX + r * math.cos(q), CY + r * math.sin(q), z - .014) for r, q in ((r0, a), (r1, a), (r1, b), (r0, b))]
        if all(440 < q[0] < 495.7 for q in p):
            m.quad(("PlazaA", "PlazaB", "PlazaC")[int(rng.integers(3))], *p, (0, 0, 1))
    for i, (u, v, w) in enumerate(WAYS):
        d = np.subtract(v, u) / math.dist(u, v)
        e = np.array([-d[1], d[0]]) * w
        for g in (1, -1):                                  # 路两边的石边，碰到别的铺地就断开
            Q = [np.add(u, e * g) + d * q for q in np.arange(0, math.dist(u, v) + .01, .5)]
            hit = [bool(in_plaza(*(p + e / w * g * .22))) for p in Q]
            run = []
            for p, h in zip(Q + [None], hit + [True]):
                if h:
                    if len(run) > 2:
                        nt.curb_line(m, rng, [run[0], run[-1]], e / w * g, .12, -.05, .13)
                    run = []
                else:
                    run.append(p)
        t, L_ = Mesh(), math.dist(u, v)                    # 顺着路的方向铺，边上切齐；几条路接头处高低错开几毫米
        pave(t, 0, L_ + (w * .5 if i in (0, 1, 3, 6, 7) else 0), -w, w, 0, .8, .8, None, bond=0, seed=20 + i)
        for mat, L in t.d.items():
            for P, N_, U in L:
                m.d.setdefault(mat, []).append((np.column_stack([u[0] + d[0] * P[:, 0] - d[1] * P[:, 1], u[1] + d[1] * P[:, 0] + d[0] * P[:, 1], P[:, 2] + z - .007 * (1, 2, 1, 1, 2, 2, 1, 2, 1)[i]]).astype(np.float32), N_, U))
        m.quad("Mortar", *[(*q, z - .026) for q in (np.add(u, e), np.add(v, e), np.subtract(v, e), np.subtract(u, e))], (0, 0, 1))
    wear(m, 435, 495, -98, -32, z, ok, 30, 40)
    # 浅色弧线、放射线，交点上一块小黑雨水口
    for r in (20.6, 27.2):
        for a0 in np.arange(math.pi * .5 + .16, math.pi * 1.5 - .16, .035):
            q = C + r * np.array([math.cos(a0 + .017), math.sin(a0 + .017)])
            if ok(*q):
                ring(m, "PlazaC", r - .10, r + .10, a0, a0 + .0345, z + .0085, 1)
    for g in (-75, -45, -15, 15, 45, 75):
        a = math.pi + math.radians(g)
        d, e = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)]) * .10
        for r in np.arange(RI + .4, 34.4, .9):
            p, q = C + d * r, C + d * (r + .89)
            if ok(*p) and ok(*q):
                m.quad("PlazaC", *[(*v, z + .0100) for v in (p - e, q - e, q + e, p + e)], (0, 0, 1))
        for r in (17.6, 20.6, 24.0, 27.2, 31.0):
            p = C + d * r + rng.normal(0, .05, 2)
            if ok(*p):
                G = Frame(m, p, d, (-d[1], d[0]))
                G.box("Tar", -.21, .21, -.15, .15, z - .02, z + .013, "u", 0)
                for j in range(6):
                    G.box("PoleGrey", -.19 + .065 * j, -.155 + .065 * j, -.13, .13, z, z + .019, "u", 0)
    for y in np.arange(-101, -18, 6.2):
        if ok(493.4, y):
            F.box("Tar", 493.2, 493.6, y - .16, y + .16, z - .02, z + .012, "u", 0)
    # 广场外缘的石边
    t = np.linspace(math.radians(110.5), math.radians(162), 40)
    for s in (1, -1):
        P = C + 35.2 * np.column_stack([np.cos(t), s * np.sin(t)])
        nt.curb_line(m, rng, P, np.column_stack([np.cos(t), s * np.sin(t)]), .14, -.05, .17)
    nt.curb_line(m, rng, [(434.2, -76), (450.0, -76)], (0, -1), .14, -.05, .17), nt.curb_line(m, rng, [(434.2, -52), (450.4, -52)], (0, 1), .14, -.05, .17)
    # 半圆绿地
    R1, half = RI - 1.30, math.asin(3.9 / (RI - 1.3))
    a0, a1 = math.pi / 2 + .02 - .27, 3 * math.pi / 2 - .02 + .27
    lim = lambda r: math.pi / 2 - math.asin(min(1, 3.9 / r))  # noqa: E731
    ring(m, "RingGrey", R1, RI - .12, lim(RI), 2 * math.pi - lim(RI), z + .020, 90), ring(m, "RailBlack", RI - .125, RI, lim(RI), 2 * math.pi - lim(RI), z + .024, 90)
    for a in np.linspace(lim(RI), 2 * math.pi - lim(RI), 58):  # 棕石带的缝
        d, e = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)]) * .004
        m.quad("Tar", *[(*v, z + .0245) for v in (C + d * R1 - e, C + d * (RI - .13) - e, C + d * (RI - .13) + e, C + d * R1 + e)], (0, 0, 1))
    n = 72
    for r in (R1 + .02, RI):
        t = np.linspace(lim(RI), 2 * math.pi - lim(RI), n)
        k = np.column_stack([np.cos(t), np.sin(t)])
        P = np.stack([np.c_[C + k * r, np.full(n, q)] for q in (0, z + .022)])
        m.grid("RingGreyD", P, np.stack([np.c_[k, 0 * t]] * 2), P[..., [0, 2]])
    t = np.linspace(lim(R1), 2 * math.pi - lim(R1), 90)
    k = np.column_stack([np.cos(t), np.sin(t)])
    blocks(m, C + k * (R1 + .02), .20, -.05, z + .29, -k, ("StoneGrey1", "StoneGrey2", "StoneGrey2", "StoneGrey1"))
    for a in np.linspace(lim(RI) + .1, 2 * math.pi - lim(RI) - .1, 13):   # 外圈的小地灯
        p = C + (RI - .32) * np.array([math.cos(a), math.sin(a)])
        m.cyl("RailBlack", p[0], p[1], .055, z, z + .13, r1=.045, n=10, cap=True), m.cyl("Lamp", p[0], p[1], .04, z + .13, z + .135, n=10, cap=True)
    zi = z + .20
    top = lambda x, y: zi + .10 * (1 - np.clip(np.hypot(x - 480, y - CY) / 13, 0, 1) ** 2) + .025 * nt.noise(x, y, 2.2, 31)  # noqa: E731
    xs, ys = np.linspace(469.2, 484.4, 36), np.linspace(-79, -50.5, 66)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    d = np.hypot(X - CX, Y - CY)
    s = np.minimum(1, (R1 - .15) / np.maximum(d, .01))
    X, Y = np.where(X < CX, CX + (X - CX) * s, X), np.where(X < CX, CY + (Y - CY) * s, np.clip(Y, CY - R1 + .15, CY + R1 - .15))
    Q = np.dstack([X, Y, top(X, Y)])
    g = np.cross(np.gradient(Q, axis=0), np.gradient(Q, axis=1))
    g /= np.linalg.norm(g, axis=2, keepdims=True) + 1e-9
    g *= np.sign(g[..., 2:] + 1e-9)
    m.grid("Ground", Q, g, Q[..., :2] / 1.0)
    slab = lambda x, y: (x < 477.3) & (abs(y - CY) < 2.6)  # noqa: E731
    ROCK, inside_ = ((482.4, -60.4), (480.6, -61.9), (478.7, -59.7), (479.8, -67.5), (474.5, CY)), lambda x, y: (np.hypot(x - CX, y - CY) < R1 - .25) & (x < 484.5)  # noqa: E731
    for _ in range(6200):
        x, y = rng.uniform(469, 484.4), rng.uniform(-78.4, -51.2)
        if inside_(x, y) and not slab(x, y) and rng.random() < .80 + .5 * nt.noise(x, y, 2.6, 33):
            put(str(rng.choice(["GrassA", "GrassB", "GrassC"], p=[.42, .42, .16])), x, y, float(top(x, y)) - .02, None, [1.1, 1.1, rng.uniform(.28, .52)])
    for _ in range(90):
        x, y = rng.uniform(469, 484), rng.uniform(-78, -51.5)
        if inside_(x, y) and not slab(x, y):
            put(str(rng.choice(["WeedA", "WeedB", "LitterA", "LitterB"])), x, y, float(top(x, y)), None, rng.uniform(.3, .8))
    # 石像前的灰石板、黑抛光座、像
    pave(m, 469.9, 477.2, CY - 2.5, CY + 2.5, z + .315, .8, .6, None, mats=("StoneGrey1", "StoneGrey2", "StoneWhite", "StoneDark"), p=(.5, .34, .10, .06), base="Mortar")
    F.box("CapStone", 469.7, 477.3, CY - 2.62, CY - 2.5, 0, z + .36, "u", .015), F.box("CapStone", 469.7, 477.3, CY + 2.5, CY + 2.62, 0, z + .36, "u", .015), F.box("CapStone", 477.2, 477.34, CY - 2.62, CY + 2.62, 0, z + .36, "u", .015)
    sx, zz = 474.5, z + .315
    F.box("PolishBlack", sx - .86, sx + .86, CY - .86, CY + .86, zz, zz + .12, "u", .02), F.box("PolishBlack", sx - .78, sx + .78, CY - .78, CY + .78, zz + .12, zz + .86, "u", .015), F.box("PolishBlack", sx - .80, sx + .80, CY - .80, CY + .80, zz + .86, zz + .90, "", .012)
    fr(m, sx - .781, CY - .74, -1, 0).face("SignKongzi", 0, 1.48, zz + .12, zz + .86, .006, [(0, 1), (1, 1), (1, 0), (0, 0)])
    F.box("StatueStone", sx - .42, sx + .42, CY - .46, CY + .46, zz + .90, zz + 1.0, "u", .03)
    sp.add(m, "StatueStone", *sp.confucius(), at=(sx, CY, zz + .99))
    # 白色太湖石、零散小石头
    for (x, y), size, seed, yaw in (((482.6, -59.9), (1.7, 1.0, 1.65), 3, 1.3), ((482.2, -61.6), (1.8, .9, 1.15), 11, 1.6), ((481.9, -63.0), (1.9, .8, .62), 21, 1.4), ((481.4, -59.0), (1.1, .8, .75), 8, .4), ((478.7, -59.7), (.9, .5, .45), 5, 2.0),
                                    ((479.8, -67.5), (1.0, .7, .72), 14, 1.2), ((479.3, -68.9), (1.1, .7, .60), 17, 1.8), ((481.5, -72.4), (.5, .4, .3), 2, 0), ((483.4, -56.9), (.5, .4, .42), 6, .7)):
        sp.add(m, "TaihuWhite", *sp.taihu(size, seed, max(.028, size[2] * .030), 5 if size[2] > .7 else 2), at=(x, y, float(top(x, y)) - .05), yaw=yaw)
    # 弧边一圈推平的扁球、三丛松开长的矮松（位置按 2023 年航拍 12.6 秒，大小按正面照）
    for x, y, k in ((482.2, -77.0, .86), (478.9, -76.5, .92), (476.3, -75.0, 1.0), (473.9, -72.9, 1.05), (471.9, -70.2, 1.08), (471.8, -59.9, 1.06), (473.7, -57.1, 1.02), (476.1, -54.8, .98), (478.8, -53.3, .92), (482.0, -52.6, .84)):
        put(str(rng.choice(["ClipA", "ClipB", "ClipC"])), x, y, float(top(x, y)) - .03, None, [k * 1.02, k * .98, k * rng.uniform(.84, .96)])
    for x, y, k, q in ((476.6, -72.0, "PineC", 1.20), (479.4, -68.4, "PineD", 1.12), (477.9, -56.4, "PineC", 1.05), (480.6, -54.6, "PineD", .85)):
        put(k, x, y, zi, None, q)
    F.box("CapStone", 487.0, 487.14, -79.1, -50.4, -.05, z + .18, "u", .015), F.box("CapStone", 484.45, 487.0, -79.14, -79.0, -.05, z + .18, "u", .015), F.box("CapStone", 484.45, 487.0, -50.5, -50.36, -.05, z + .18, "u", .015)
    flat(m, "SoilDry", 484.4, 487.0, -79, -50.5, z + .13)
    for x_, h_ in ((484.92, .66), (486.60, .62)):           # 后面一条绿篱带：前后两道推平，中间圆球和造型松
        clip_line(m, [(x_, -79.0), (x_, -50.5)], z + .10, .74, h_)
    for y in (-78.65, -50.85):
        clip_line(m, [(485.2, y), (486.3, y)], z + .10, .70, .64)
    for y in (-77.4, -75.0, -70.1, -65.1, -60.1, -55.1):
        put(str(rng.choice(["ClipB", "BallA", "BallG"], p=[.4, .3, .3])), 485.76, y, z + .30, None, rng.uniform(.85, 1.0))
    for y, k, q in ((-72.6, "PineU", .95), (-67.3, "PineT", 1.12), (-62.8, "PineU", 1.05), (-57.7, "PineT", 1.10), (-52.4, "PineT", .95)):
        put(k, 485.76, y, z + .1, None, q)
    for y in (-69.4, -67.4, -58.3, -56.3):
        bench(m, 488.0, y)
    # 12 条放射绿篱池：一条平顶厚绿篱，一条石边矮栽植，交替
    for side in BEDS:
        for i, (x, y, (hl, hw)) in enumerate(side):
            d = np.array([x - CX, y - CY]) / math.hypot(x - CX, y - CY)
            p, q, e = np.array([x, y]) - d * hl, np.array([x, y]) + d * hl, np.array([-d[1], d[0]])
            G = Frame(m, (x, y), d, e)
            for a, b, c_, d_ in ((-hl, hl, -hw, -hw + .12), (-hl, hl, hw - .12, hw), (-hl, -hl + .12, -hw + .12, hw - .12), (hl - .12, hl, -hw + .12, hw - .12)):
                G.box("CapStone", a, b, c_, d_, -.05, z + .12, "u", .014)
            m.quad("SoilDry", *[(*(np.array([x, y]) + d * u + e * v), z + .07) for u, v in ((.1 - hl, .1 - hw), (hl - .1, .1 - hw), (hl - .1, hw - .1), (.1 - hl, hw - .1))], (0, 0, 1))
            if i % 2:
                for o in (-.60, 0, .60):
                    clip_line(m, [p + e * o + d * .04, q + e * o - d * .04], z + .03, .88, .74)
            else:
                for u in np.arange(.3 - hl, hl - .2, .36):
                    for v in np.arange(.22 - hw, hw - .15, .30):
                        k = np.array([x, y]) + d * (u + rng.normal(0, .06)) + e * (v + rng.normal(0, .05))
                        if rng.random() < .8:
                            put(str(rng.choice(["HedgeC", "HedgeF", "WeedB", "GrassC", "LitterA"], p=[.18, .34, .13, .20, .15])), k[0], k[1], z + .075, None, rng.uniform(.24, .40))
    # 中间长圆绿篱圈：外圈两米宽推平的绿篱，里面露着土，正中一棵圆球
    t = np.linspace(0, 2 * math.pi, 121)
    oval = lambda r: np.column_stack([441.5 + np.sign(np.cos(t)) * 3.8 * (np.abs(np.cos(t)) > .01) + r * np.cos(t), -65.4 + r * np.sin(t)])  # noqa: E731
    blocks(m, oval(3.66), .16, -.05, z + .15, -np.column_stack([np.cos(t), np.sin(t)]))
    m.poly("SoilDry", oval(3.6)[:-1], z + .09)
    for r in (3.16, 2.42):
        clip_line(m, oval(r), z + .05, .86, .70)
    put("OsmanthusB", 441.7, -65.3, z + .1, None, [.92, .92, .55])
    for _ in range(70):
        put(str(rng.choice(["GrassC", "WeedA", "LitterA", "WeedB"])), 441.5 + rng.uniform(-5, 5), -65.4 + rng.uniform(-1.8, 1.8), z + .09, None, rng.uniform(.4, .8))
    # 楼前绿化带：石路牙、草、修圆的大桂花，后面贴楼一溜米色方砖花坛
    for a, b in ((-111.0, -86.4), (-44.0, -14.8)):
        x0, x1 = 495.86, 501.3
        nt.curb_line(m, rng, [(495.72, a), (495.72, b)], (1, 0), .14, -.05, .19)
        nt.lawn(m, put, rng, x0, 499.9 if a < -100 else 499.7, a, b, .10, dens=1.5)
        planter(m, 500.0, 501.25, a + (4.2 if a < -100 else .2), b - (.2 if a < -100 else 7.2), .66)
        for y, k in (((-109.4, 1.35), (-105.9, 1.0), (-102.7, 1.52), (-99.9, 1.05), (-97.0, 1.62), (-92.6, 1.50), (-89.6, 1.10), (-87.2, 1.12)) if a < -100 else
                     ((-43.0, 1.35), (-40.2, 1.05), (-36.6, 1.62), (-33.5, 1.05), (-30.9, .95), (-28.5, 1.12), (-25.7, 1.08), (-23.3, 1.10), (-20.2, 1.25), (-16.3, 1.45))):
            put("Osmanthus" if k > 1.2 else "OsmanthusB", 497.75 + rng.normal(0, .12), y, .10, None, [k * .98, k * 1.02, k * rng.uniform(.94, 1.04)])
        nt.curb_line(m, rng, [(x0, b + (.1 if a < -100 else 0)), (499.9, b + (.1 if a < -100 else 0))], (0, 1), .14, -.05, .19)
    for s in (-1, 1):                                     # 门厅两侧、宣传栏后面的地：灌木和一棵小树
        a, b = sorted((YC + s * 10.3, YC + s * 21.1))
        nt.lawn(m, put, rng, 498.35, 503.0, a, b, .10, dens=1.2)
        F.box("CapStone", 498.2, 498.34, a, b, -.05, .20, "u", .014)
        put("TreeI" if s < 0 else "TreeJ", 500.6, YC + s * 14.2, .08, None, .52)
        for q in (11.6, 12.8, 16.4, 17.8, 19.6):
            put(str(rng.choice(["BallA", "BallC", "BallE", "HedgeE"])), 499.5 + rng.uniform(0, 2.0), YC + s * q, .10, None, rng.uniform(.9, 1.4))
        pave(m, 495.7, 498.2, a - .6, b + .6, z, .8, .8, base="Mortar", bond=0)
        notice(m, 497.6, *((-84.0, -76.8) if s < 0 else (-51.2, -43.9)))
    for x, y in ((514.5, -7.0), (526.5, -7.0), (538.5, -7.0), (550.0, -6.8)):
        euro_lamp(m, x, y)
    # 楼脚的矮绿篱（东头楼梯间旁边，B32）和小路边的圆球
    clip_line(m, [(499.8, -13.3), (511.6, -13.3)], .06, .9, .62), clip_line(m, [(516.0, -13.4), (547.0, -13.0)], .06, .9, .66)
    for x, y, k, q in ((514.6, -5.9, "BallA", 1.4), (519.0, -7.4, "BallC", 1.15), (522.6, -7.3, "BallA", 1.1), (529.4, -7.2, "BallG", 1.2), (534.0, -7.6, "BallA", 1.0), (541.6, -7.3, "BallC", 1.1), (546.4, -7.0, "BallA", 1.2), (553.5, -7.2, "BallG", 1.1)):
        put(k, x, y, .05, None, q)
    woods()


def woods():
    """广场两侧和东小路边的树：每一棵的位置、大小照 2023 年航拍 12.6 秒反算（python generated/g3ov.py 画圈核对），东小路的照 2023 年近照。数字是树冠半径（米）。"""
    P = {"RoundA": (2.25, ((456.5, -37.4, 2.3), (446.6, -41.0, 2.7), (449.6, -36.4, 2.1), (463.6, -15.5, 2.5), (487.0, -9.4, 1.9), (458.9, -121.7, 2.2), (460.2, -116.7, 1.9), (442.1, -113.4, 1.9), (454.3, -96.3, 2.3), (471.6, -10.0, 2.2))),
         "RoundB": (2.05, ((477.9, -15.6, 2.4), (478.3, -10.6, 2.2), (473.2, -119.9, 2.4), (485.8, -112.9, 2.3), (458.0, -108.7, 2.5), (444.7, -123.4, 2.4), (478.0, -113.8, 2.4), (496.3, -114.6, 2.1), (438.4, -18.2, 1.7), (439.1, -33.3, 1.6), (504.2, 0.5, 1.9), (507.4, 3.4, 1.8))),
         "Osmanthus": (1.15, ((463.1, -10.2, 1.75), (456.7, -15.1, 1.45), (448.8, -14.5, 1.5), (464.5, -4.3, 1.3), (483.4, -2.3, 1.15), (446.0, -9.0, 1.7), (439.0, -49.4, 1.7), (438.1, -42.2, 1.8), (438.7, -25.9, 1.7), (454.2, -90.9, 1.45), (467.7, -121.5, 1.7), (466.1, -115.9, 1.7), (472.3, -115.4, 1.6), (452.9, -123.7, 1.7), (451.5, -118.2, 1.6), (469.6, -103.8, 1.4))),
         "OsmanthusB": (1.05, ((456.4, -22.8, 1.0), (445.6, -79.7, 1.5), (447.4, -89.0, 1.1), (444.7, -91.2, 1.05), (436.5, -7.1, 1.1), (447.1, -50.3, 1.25), (441.8, -96.4, 1.15), (468.0, -20.0, 1.15), (482.1, -104.7, 1.4))),
         "TreeR": (1.90, ((462.7, -29.2, 1.95), (484.6, -20.6, 1.8), (460.5, -25.6, 1.75), (471.0, -20.8, 1.9), (454.7, -20.7, 1.6), (463.6, -20.4, 1.6), (478.1, -2.8, 2.0), (484.8, -107.4, 2.1), (481.2, -108.4, 1.9))),
         "Cedar": (3.90, ((457.5, -2.1, 3.5), (445.0, 1.2, 3.1), (438.0, 3.6, 3.2), (452.6, 5.4, 2.9), (479.1, -124.6, 2.6), (435.8, -103.6, 3.3), (435.4, -92.6, 3.4), (436.2, -81.9, 3.3), (436.0, -114.7, 3.2))),
         "TreeP": (2.10, ((487.0, 5.1, 2.3), (483.2, 9.6, 2.1))),
         "ClipB": (.74, tuple((x, y, .74 * k) for x, y, k in ((487.4, -27.9, 1.05), (482.0, -28.4, 1.2), (476.0, -28.6, 1.15), (468.4, -31.1, 1.2), (453.5, -43.8, 1.25), (487.8, -101.2, 1.1), (479.9, -101.4, 1.15), (474.5, -101.1, 1.2), (468.1, -98.9, 1.25), (463.0, -95.9, 1.2), (454.1, -86.7, 1.3)))),
         "FeatherB": (3.60, ((435.8, -37.8, 1.8), (435.6, -30.1, 1.8), (435.5, -22.1, 1.75), (435.3, -14.3, 1.9), (448.6, -101.8, 1.7), (499.3, -11.9, 4.3), (533.0, -12.0, 3.0), (556.0, -5.0, 3.6))),
         "FeatherA": (6.00, ((520.0, -8.0, 6.2), (541.5, 3.6, 5.2))),
         "TreeB": (3.0, ((520.6, -12.7, 2.5), (545.6, -12.2, 2.3), (528.0, 4.6, 3.0), (551.0, 3.0, 3.0))),
         "PineC": (1.60, ((512.9, -1.0, 1.5), (509.5, 2.5, 1.6)))}
    for k, (r0, L) in P.items():
        for x, y, r in L:
            put(k, x, y, .04, None, r / r0 * (1 if k == "ClipB" else rng.uniform(.96, 1.04)))
    # 靠南路的一长条矮灌木：红叶石楠和黄绿的修剪绿篱一段一段接着
    for x, a, b, mat in ((435.0, -50.5, -13.8, 1), (436.3, -50.0, -13.4, 1), (435.6, -125.0, -77.5, 1), (437.0, -125.0, -77.5, 1)):
        for y in np.arange(a, b, .92):
            g = nt.noise(np.array(y), np.array(x), 6.5, 77)
            if g < -.55:
                continue
            put("HedgeF" if g < .12 else "HedgeD", x + rng.normal(0, .05), y, .05, 90 + rng.normal(0, 4), [1.0, rng.uniform(1.0, 1.3), rng.uniform(.62, .82)])


def build(inst, lamps):
    global INST, LAMPS, rng
    INST, LAMPS, rng = inst, lamps, np.random.default_rng(2025)
    m = Mesh()
    south(m), north(m), link_mid(m), link_east(m), courts(m), outside(m)
    return m
