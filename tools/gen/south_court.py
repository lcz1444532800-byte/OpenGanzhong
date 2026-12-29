"""南区楼群外观：文晏楼、文晟楼、中间教学楼、圆塔、弧形连廊、后面的教学楼。

本地坐标：原点在广场中间（底图像素 500,1524），x 是楼群的北，y 是楼群的东，整体再转 3°。
层高、窗宽是对照视频和照片推算的，没有实测，登记在 reference/measurements.csv。
用法：python tools/gen/south_court.py，输出到 generated/meshes。
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "gen")]
from meshkit import Frame, Mesh  # noqa: E402

OUT = ROOT / "generated" / "meshes"
rng = np.random.default_rng(1923)
TC, WT, GB, PW, CC = "Terracotta", "WhiteTile", "GreyBrick", "PaintWhite", "Concrete"


def window(F, s0, s1, z0, z1, o, nx=2, transom=.68, frame="Alu", bars=False):
    """铝合金窗：外框、竖梃、横档、玻璃。玻璃贴图从 16 种室内里随机挑一种。"""
    w, i = .055, rng.integers(16)
    u0, v0, f = i % 4 / 4 + .004, i // 4 / 4 + .004, bool(rng.integers(2))
    ua, ub = (u0, u0 + .242) if f else (u0 + .242, u0)
    k = 4.0  # 材质会除以 4 米
    F.face("Glass", s0, s1, z0, z1, o - .03, [(ua * k, (v0 + .242) * k), (ub * k, (v0 + .242) * k), (ub * k, v0 * k), (ua * k, v0 * k)])
    F.box(frame, s0, s1, o - .05, o + .02, z0, z0 + w, "bu")
    F.box(frame, s0, s1, o - .05, o + .02, z1 - w, z1, "bt")
    for j in range(nx + 1):
        c = s0 + (s1 - s0) * j / nx
        a, b = (c, c + w) if j == 0 else (c - w, c) if j == nx else (c - w / 2, c + w / 2)
        F.box(frame, a, b, o - .05, o + .025, z0 + w, z1 - w, "btu")
    if nx > 1 and not bars and rng.random() < .30:  # 有的窗开着，开多大不一定：推拉扇挪到隔壁那扇后面（P0012、P0014 里就没有两排窗是一样的）
        pw, j = (s1 - s0) / nx, int(rng.integers(nx))
        zt = (z0 + (z1 - z0) * transom - w / 2) if transom and rng.random() < .8 else z1 - w
        g = (pw - w) * rng.uniform(.35, 1.0)
        a = s0 + pw * j + w / 2
        l = a if j else a + pw - w - g
        F.face("Dark", l, l + g, z0 + w, zt, o - .012)
        e = l + g if j == 0 else l  # 拉开的扇的边框
        F.box(frame, e - .025, e + .025, o - .03, o + .012, z0 + w, zt, "bu")
    if transom:
        z = z0 + (z1 - z0) * transom
        F.box(frame, s0 + w, s1 - w, o - .05, o + .022, z - w / 2, z + w / 2, "blr")
    if bars:
        for j in range(1, int((s1 - s0) / .13)):
            c = s0 + j * .13
            F.box("Steel", c - .008, c + .008, o + .10, o + .116, z0, z1, "btu")
        for z in np.linspace(z0 + .05, z1 - .05, 4):
            F.box("Steel", s0, s1, o + .095, o + .12, z - .012, z + .012, "blr")


def ac_unit(F, s, z, o=0.0):
    """空调外机：不是同一批装的，位置、高低差一截，有的缺着。"""
    if rng.random() < .10:
        return
    s, z = s + rng.normal(0, .07), z + rng.normal(0, .035)
    F.box(PW, s - .42, s + .42, o + .08, o + .40, z, z + .58, "f")
    F.face("AC", s - .42, s + .42, z, z + .58, o + .40, [(0, 1), (1, 1), (1, 0), (0, 0)])
    for d in (-.3, .3):
        F.box("Steel", s + d - .02, s + d + .02, o, o + .42, z - .05, z)
    F.m.tube(PW, [F.pt(s + .44, o + .2, z + .2), F.pt(s + .52, o + .1, z + .1), F.pt(s + .55, o + .03, z + .5), F.pt(s + .55, o + .03, z + .9)], .025, 6)


def pipe(F, s, z0, z1, o=.09, r=.055):
    p = F.pt(s, o, 0)
    F.m.cyl(PW, p[0], p[1], r, z0, z1, n=10)
    for z in np.arange(z0 + .8, z1, 1.9):
        F.m.cyl(PW, p[0], p[1], r + .015, z, z + .06, n=10, cap=True)


def fan(F, mat, pts, s, sign):
    """竖直的侧面多边形，pts 是 (o, z)。"""
    p = [F.pt(s, o, z) for o, z in pts]
    n = F.vec(sign, 0, 0)
    for i in range(1, len(p) - 1):
        t = np.array([[p[0], p[i], p[i + 1]]])
        uv = np.array([[pts[0], pts[i], pts[i + 1]]], float) * [1, -1]
        F.m.tris(mat, t, np.full((1, 3, 3), n), uv)


def rail(F, pts, z, h=.42, step=.12):
    """栏杆：pts 是 (s, o) 折线。"""
    P = [F.pt(s, o, z + h) for s, o in pts]
    F.m.tube(PW, P, .03, 8)
    F.m.tube(PW, [(x, y, z + .06) for x, y, _ in P], .015, 6)
    d = [0.0]
    for a, b in zip(P, P[1:]):
        d.append(d[-1] + math.dist(a, b))
    for q in np.arange(0, d[-1], step):
        x, y = (float(np.interp(q, d, [p[k] for p in P])) for k in (0, 1))
        F.m.cyl(PW, x, y, .009, z, z + h, n=5)


# ---------------------------------------------------------------- 文晏楼、文晟楼
E0, LEN, WID = -8.3, 34.2, 26.0
Z1, Z2, Z3, ZC, ZR = .9, 4.6, 8.3, 12.0, 13.5


def office_side(F, L, bays=9, seed=0):
    F.box(GB, 0, L, -.1, .05, -.3, Z1, "blru")
    m = .7
    bw = (L - 2 * m) / bays
    c = [m + bw * (i + .5) for i in range(bays)]
    h12 = [(x - .9, x + .9, z, z + 1.7) for x in c for z in (Z1 + 1.0, Z2 + 1.0)]
    F.wall(TC, 0, L, Z1, 8.95, h12, .16)
    F.wall(TC, 0, L, 8.95, ZC, [(x - 1.2, x + 1.2, 9.25, 11.65) for x in c], .22)
    for z in (4.38, 8.08):
        F.box(WT, 0, L, 0, .035, z, z + .47, "blr")
    for a, b, z0, z1 in h12:
        window(F, a, b, z0, z1, -.13, 2, .7, bars=z0 < 3)
        F.box(CC, a - .06, b + .06, -.02, .07, z0 - .07, z0, "b")
        F.box(TC, a - .28, b + .28, 0, .58, z1 + .24, z1 + .42, "b")
        for s in (a - .1, (a + b) / 2, b + .1):
            F.box(TC, s - .07, s + .07, 0, .48, z1 + .08, z1 + .24, "bt")
    for x in c:
        window(F, x - 1.2, x + 1.2, 9.25, 11.65, -.18, 3, .66)
        F.box(CC, x - 1.25, x + 1.25, -.02, .06, 9.18, 9.25, "b")
        r = rng.random()
        if r < .45:
            ac_unit(F, x + rng.choice([-.6, .6]), 8.58)
        if r > .55:
            ac_unit(F, x + rng.choice([-.5, .5]), 4.88)
        if r > .8:
            ac_unit(F, x - .5, 1.2)
    # 三层窗之间上宽下窄的斜柱
    prof = [(0, 8.9), (.16, 8.9), (.98, ZC), (0, ZC)]
    for i in range(bays + 1):
        s = m + bw * i
        a, b = s - .24, s + .24
        fan(F, TC, prof, a, -1)
        fan(F, TC, prof, b, 1)
        F.m.quad(TC, F.pt(a, .16, 8.9), F.pt(b, .16, 8.9), F.pt(b, .98, ZC), F.pt(a, .98, ZC), F.vec(0, 1, -.26))
        F.m.quad(TC, F.pt(a, 0, 8.9), F.pt(b, 0, 8.9), F.pt(b, .16, 8.9), F.pt(a, .16, 8.9), (0, 0, -1))
    for i in (2, 5, 8):
        pipe(F, m + bw * i + .36, .1, ZC)


def roof_edge(F, L, a, b, cap0=True, cap1=True):
    """白色出挑檐口加陶土色女儿墙。"""
    F.box(WT, a, b, 0, 1.2, ZC, ZC + .5, "btu")
    F.m.quad(PW, F.pt(a, 0, ZC), F.pt(b, 0, ZC), F.pt(b, 1.2, ZC), F.pt(a, 1.2, ZC), (0, 0, -1))
    F.box(CC, a, b, 0, 1.23, ZC + .5, ZC + .54, "bu")
    F.box("Dark", a, b, 1.1, 1.16, ZC - .012, ZC, "t")


def skylight(m, x0, x1, y0, y1, z):
    """接近平的浅色玻璃采光顶，四周一圈米色钢格架。"""
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    F.box(CC, x0 - .2, x1 + .2, y0 - .2, y1 + .2, z - .2, z + .25, "u")
    top, e = z + 1.9, .75
    for lo, hi, fix, ax in ((x0, x1, y0, 0), (x0, x1, y1, 0), (y0, y1, x0, 1), (y0, y1, x1, 1)):
        n = round((hi - lo) / 1.25)
        q = np.linspace(lo, hi, n + 1)

        def pt(t, zz, fix=fix, ax=ax):
            return (t, fix, zz) if ax == 0 else (fix, t, zz)
        for zz in (z + .3, z + .85, z + 1.4, top - .05):
            m.tube("Cream", [pt(lo, zz), pt(hi, zz)], .045, 6)
        for i, t in enumerate(q):
            m.tube("Cream", [pt(t, z + .25), pt(t, top)], .04, 6)
            if i < n:
                a, b = (q[i], q[i + 1]) if i % 2 else (q[i + 1], q[i])
                m.tube("Cream", [pt(a, z + .3), pt(b, z + .85)], .022, 5)
                m.tube("Cream", [pt(b, z + .85), pt(a, z + 1.4)], .022, 5)
    X0, X1, Y0, Y1 = x0 - e, x1 + e, y0 - e, y1 + e
    cx, cy, apex = (X0 + X1) / 2, (Y0 + Y1) / 2, top + .55
    A = np.array([cx, cy, apex])
    cs = [np.array(p) for p in ((X0, Y0, top), (X1, Y0, top), (X1, Y1, top), (X0, Y1, top))]
    for i in range(4):
        a, b = cs[i], cs[(i + 1) % 4]
        n = np.cross(b - a, A - a)
        n = n / np.linalg.norm(n) * (1 if n[2] > 0 else -1)
        t = np.array([[a, b, A]])
        L, H = np.linalg.norm(b - a), np.linalg.norm((a + b) / 2 - A)
        m.tris("SkyGlass", t, np.full((1, 3, 3), n), np.array([[[0, H], [L, H], [L / 2, 0]]]))
        up = n * .06
        m.tube("PaintWhite", [a + up, A + up], .05, 6)
        m.tube("Alu", [a + up, b + up], .07, 6)
        k = int(L / 2.5)
        for j in range(1, k):
            f = j / k
            h = 1 - abs(2 * f - 1)
            p = a + (b - a) * f
            top_p = p + (A - (a + b) / 2) * h
            m.tube("PaintWhite", [p + up, top_p + up], .03, 5)
        for j in range(1, int(H / 2.5)):
            f = j * 2.5 / H
            m.tube("Alu", [a + (A - a) * f + up, b + (A - b) * f + up], .025, 5)
    m.poly("Dark", [(X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1)], top - .02, False)


def hall(F, sc, sign):
    """西面门厅：台阶、四根花岗岩柱、浮雕、金字、三段拱形天窗。"""
    a, b, d = sc - 5.7, sc + 5.7, 5.0
    F.box("GraniteSteps", a - .1, b + .1, 0, d + .15, -.2, Z1, "bu")
    for k in range(1, 6):
        z = Z1 - .15 * k
        F.box("GraniteSteps", a + .2, b - .2, d + .15, d + .15 + .34 * k, -.2, z, "bu")
        F.box("Dark", a + .2, b - .2, d + .12 + .34 * k, d + .153 + .34 * k, z - .012, z + .002, "bu")
    for s in (a - .55, b - .2):
        F.box("GraniteDark", s, s + .75, d - .1, d + 2.05, -.2, Z1 + .12, "u")
    zt = 4.4
    for i in range(4):
        s = a + .42 + (b - a - .84) * i / 3
        for o in (d - .85, .9):
            F.box("GraniteRed", s - .38, s + .38, o, o + .76, Z1, zt, "tu")
            F.box("GraniteDark", s - .43, s + .43, o - .05, o + .81, Z1, Z1 + .16, "u")
    F.box(PW, a, b, 0, d, zt, zt + .02, "tfblr")
    for s in (sc - 3.5, sc, sc + 3.5):
        for o in (1.9, 3.6):
            p = F.pt(s, o, 0)
            F.m.cyl("Lamp", p[0], p[1], .17, zt - .06, zt, n=20, cap=True)
    # 玻璃门：黑框包金边
    F.box("Dark", a, b, -.05, .3, Z1, zt, "btu")
    for i in range(3):
        c = a + .42 + (b - a - .84) * (i + .5) / 3
        w = 1.45
        window(F, c - w, c + w, Z1 + .02, zt - .55, .37, 4, .78, "Gold")
        for q in (-w - .1, w):
            F.box("Gold", c + q, c + q + .1, .3, .42, Z1, zt - .4, "bu")
        F.box("Gold", c - w - .1, c + w + .1, .3, .42, zt - .55, zt - .4, "b")
        for q in (-.1, .1):
            F.m.tube("Steel", [F.pt(c + q, .46, Z1 + .75), F.pt(c + q, .46, Z1 + 1.55)], .02, 8)
    for s in (sc - 3.75, sc + 3.75):  # 青花大瓷瓶
        x, y, _ = F.pt(s + (.9 if s < sc else -.9), 1.2, 0)
        prof = [(.20, 0), (.24, .06), (.20, .16), (.30, .55), (.35, .95), (.31, 1.25), (.17, 1.5), (.13, 1.66), (.15, 1.8), (.23, 1.92)]
        for (r0, z0), (r1, z1) in zip(prof, prof[1:]):
            F.m.cyl("Vase", x, y, r0, Z1 + z0, Z1 + z1, r1=r1, n=28)
    # 上部墙体
    H = [(sc + q - 1.5, sc + q + 1.5, 6.92, 7.48) for q in (-3.68, 0, 3.68)]
    F.wall(TC, a, b, zt, 7.62, H, .14, d)
    for h in H:
        window(F, *h, d - .1, 4, 0)
    fz = 5.32
    F.box(CC, a + .12, b - .12, d, d + .06, fz - .05, fz + 1.38, "b")
    F.face("Frieze", a + .15, b - .15, fz, fz + 1.33, d + .064, [(1, 1), (0, 1), (0, 0), (1, 0)])
    F.box(TC, a - .08, b + .08, d - .3, d + .24, 7.62, 9.3, "b")
    F.box("Dark", a - .13, b + .13, d - .35, d + .30, 9.3, 9.4, "b")
    F.box("Dark", a - .1, b + .1, d - .1, d + .27, 7.57, 7.62, "bt")
    for s, g in ((a, "r"), (b, "l")):
        F.box(TC, min(s, s + (.001 if g == "r" else -.001)), max(s, s), 0, d, zt, 9.3, "tufb")
    F.face(sign, sc - 2.95, sc + 2.95, 7.72, 9.19, d + .275, [(1, 1), (0, 1), (0, 0), (1, 0)])
    # 拱形天窗：四分之一椭圆
    oc, zc, ro, rz = 1.3, 9.35, d - 1.45, 2.65
    th = np.linspace(0, math.pi / 2, 19)

    def arc(k):
        return [(oc + (ro + k) * math.cos(t), zc + (rz + k) * math.sin(t)) for t in th]

    def strip(mat, s0, s1, k, flat=False):
        p = arc(k)
        pos = np.array([[F.pt(s, o, z) for o, z in p] for s in (s0, s1)])
        nr = np.array([[F.vec(0, math.cos(t) / (ro + k), 0)[:2] + (math.sin(t) / (rz + k),) for t in th]] * 2)
        nr /= np.linalg.norm(nr, axis=2)[..., None]
        L = np.concatenate([[0], np.cumsum([math.dist(q, w) for q, w in zip(p, p[1:])])])
        F.m.grid(mat, pos, nr, np.array([[(s, -l) for l in L] for s in (s0, s1)]))
    strip("Frosted", a + .2, b - .2, 0)
    for i in range(4):
        s = a + .27 + (b - a - .54) * i / 3
        strip(TC, s - .27, s + .27, .22)
        for e, sg in ((s - .27, -1), (s + .27, 1)):
            p = arc(.22) + [(oc, zc)]
            fan(F, TC, p[::-1], e, sg)
        if i < 3:
            s2 = a + .27 + (b - a - .54) * (i + 1) / 3
            for j in (1, 2, 3):
                q = s + (s2 - s) * j / 4
                F.m.tube(PW, [F.pt(q, o, z) for o, z in arc(.03)], .03, 6)
            for t in (3, 9, 14):
                F.m.tube(PW, [F.pt(s, *arc(.03)[t]), F.pt(s2, *arc(.03)[t])], .02, 6)
    F.box("Roof", a, b, 0, oc + .1, 11.7, 12.0, "bu")
    return a, b


def wing_front(F, s0, s1, posts):
    """门厅两侧的墙：三层是七根半圆槽纹柱，下面两层是整块石板。"""
    c, w = (s0 + s1) / 2, 1.9
    F.box(GB, s0, s1, -.1, .05, -.3, Z1, "blru")
    F.wall(TC, s0, s1, Z1, ZC, [(c - w, c + w, 9.05, 11.6)], .42)
    F.face(TC, c - w, c + w, 9.05, 11.6, -.42)
    for z in (4.38, 8.08):
        F.box(WT, s0, s1, 0, .035, z, z + .47, "blr")
    for i in range(7):
        s = c - w + .27 + i * .56
        for k in range(12):  # 槽纹
            t0 = math.radians(15 * k)
            for (r0, r1, f0, f1) in ((.245, .245, 0, .6), (.245, .215, .6, .8), (.215, .245, .8, 1)):
                q = [(math.cos(t0 + math.radians(15 * f)) * r, math.sin(t0 + math.radians(15 * f)) * r) for f, r in ((f0, r0), (f1, r1))]
                (sa, oa), (sb, ob) = q
                n = F.vec(oa - ob, sb - sa, 0) if sb < sa else F.vec(ob - oa, sa - sb, 0)
                n = F.vec((sa + sb), (oa + ob), 0)
                F.m.quad(CC, F.pt(s + sa, oa - .42, 9.05), F.pt(s + sb, ob - .42, 9.05), F.pt(s + sb, ob - .42, 11.6), F.pt(s + sa, oa - .42, 11.6), n)
    for z in (5.15, 1.45):
        for q in (-1.5, 1.5):
            F.box(CC, c + q - 1.15, c + q + 1.15, 0, .06, z, z + 2.65, "b")
    if posts:
        for i in range(6):
            s = s0 + .4 + (s1 - s0 - .8) * i / 5
            F.box("Alu", s - .09, s + .09, .02, .2, ZC + .54, ZR + .28, "u")


def office(n0, sign, posts_high):
    m = Mesh()
    n1 = n0 + WID
    S = Frame(m, (n0, E0), (0, 1), (-1, 0))
    No = Frame(m, (n1, E0), (0, 1), (1, 0))
    W = Frame(m, (n0, E0), (1, 0), (0, -1))
    Ea = Frame(m, (n0, E0 + LEN), (1, 0), (0, 1))
    office_side(S, LEN)
    office_side(No, LEN)
    office_side(Ea, WID, 7)
    a, b = hall(W, WID / 2, sign)
    wing_front(W, 0, a, not posts_high)
    wing_front(W, b, WID, posts_high)
    W.box(TC, a, b, -.3, 0, Z2, ZR, "u")
    for z in (4.38, 8.08):
        W.box(WT, a, b, 0, .035, z, z + .47, "blr")
    for F, L in ((S, LEN), (No, LEN)):
        roof_edge(F, L, -1.2, L + 1.2)
    roof_edge(Ea, WID, 0, WID)
    roof_edge(W, WID, 0, WID)
    for F, L in ((S, LEN), (No, LEN), (Ea, WID), (W, WID)):
        F.box(TC, 0, L, -.24, .012, ZC + .5, ZR, "tu")
        F.box("Dark", -.03, L + .03, -.29, .05, ZR, ZR + .09)
    m.poly("Roof", [(n0, E0), (n1, E0), (n1, E0 + LEN), (n0, E0 + LEN)], ZC + .75)
    skylight(m, n0 + 4.3, n1 - 4.3, E0 + 6.6, E0 + 28.4, ZC + .95)
    for q in range(4):
        F = Frame(m, (n0 + 1.5 + q * .01, E0 + 8 + q * 6), (1, 0), (0, -1))
        F.box(PW, 0, .9, 0, .4, ZC + .85, ZC + 1.6)
    return m


# ---------------------------------------------------------------- 中间四层教学楼
FH, B0 = 3.5, .9
SC, SO, R = 15.0, 2.6 + 32.9, 32.9


def arc_pts(r, th):
    return [(SC + r * math.sin(t), SO - r * math.cos(t)) for t in th]


def arc_slab(F, r0, r1, half, z0, z1, side, top, bottom=None, n=48):
    th = np.linspace(-half, half, n + 1)
    a, b = arc_pts(r0, th), arc_pts(r1, th)
    for pts, sg, r in ((a, 1, r0), (b, -1, r1)):
        pos = np.array([[F.pt(s, o, z) for s, o in pts] for z in (z0, z1)])
        nr = np.array([[F.vec(-sg * math.sin(t), sg * math.cos(t), 0) for t in th]] * 2)
        F.m.grid(side, pos, nr, np.array([[(r * t, -z) for t in th] for z in (z0, z1)]))
    for z, mt, up in ((z1, top, 1), (z0, bottom, -1)):
        if mt:
            pos = np.array([[F.pt(s, o, z) for s, o in q] for q in (a, b)])
            F.m.grid(mt, pos, np.full(pos.shape, [0, 0, up], float), pos[..., [1, 0]] * [1, -1])
    for i in (0, -1):
        F.m.quad(side, F.pt(*a[i], z0), F.pt(*b[i], z0), F.pt(*b[i], z1), F.pt(*a[i], z1), F.vec(math.copysign(1, th[i]), 0, 0))


def door(F, a, b, z0, z1, o):
    """教室门：暗红门框、上亮窗、门板上下两块压线、一条小玻璃、拉手、磨花的踢脚；四扇里有一扇开着。"""
    zd = z0 + 2.06
    for q in (a, b - .06):
        F.box("DoorRed", q, q + .06, o - .12, o - .03, z0, z1, "b")
    F.box("DoorRed", a, b, o - .12, o - .03, zd, zd + .06, "b"), F.box("DoorRed", a, b, o - .12, o - .03, z1 - .06, z1, "b")
    window(F, a + .06, b - .06, zd + .06, z1 - .06, o - .08, 2, 0, "DoorRed", True)
    if rng.random() < .25:  # 开着：里面黑，门扇贴在里墙上
        F.face("Dark", a + .06, b - .06, z0, zd, o - .115)
        F.box("DoorRed", a + .06, a + .11, o - .9, o - .1, z0, zd, "u")
        return
    F.face("DoorRed", a + .06, b - .06, z0, zd, o - .085)
    for q, h in ((z0 + .16, .62), (z0 + .92, .34)):
        for u0, u1, v0, v1 in ((a + .17, b - .17, q, q + .03), (a + .17, b - .17, q + h - .03, q + h), (a + .17, a + .20, q, q + h), (b - .20, b - .17, q, q + h)):
            F.box("DoorRed", u0, u1, o - .085, o - .068, v0, v1, "b")
    F.box("Dark", a + .30, b - .30, o - .085, o - .078, z0 + 1.42, z0 + 1.92, "b", 0)
    F.box("SteelGrey", a + .11, a + .15, o - .085, o - .03, z0 + .98, z0 + 1.12, "b"), F.box("SteelGrey", a + .06, b - .06, o - .085, o - .079, z0, z0 + .13, "b", 0)


def back_wall(F, s0, s1, z, bay, mat, o, doors=True):
    """外走廊里面那道墙：窗和暗红色门交替。"""
    n = max(1, round((s1 - s0) / bay))
    bw = (s1 - s0) / n
    H, D = [], []
    for i in range(n):
        c = s0 + bw * (i + .5)
        if doors and i % 5 in (0, 4):
            D.append((c - .5, c + .5, z + .02, z + 2.55))
        else:
            H.append((c - bw * .38, c + bw * .38, z + 1.0, z + 2.65))
    F.wall(mat, s0, s1, z, z + FH - .4, H + D, .12, o)
    for h in H:
        window(F, *h, o - .08, 2, .7)
    for a, b, z0, z1 in D:
        door(F, a, b, z0, z1, o)


E = .008  # 梁边比楼板、吊顶错开 8 毫米，叠在同一高度会闪
G0, TOP0 = .36, 4.27  # 教学楼正门一层：地面只高两级台阶（P0014 里几乎和院子齐平）；吊顶离地 3.9 米，跳起来不碰头


def corridor(F, L, z0, floors, major=3, bay=2.0, detail=True, first_open=False, gap=None):
    """外走廊立面：白柱、陶土色栏板、白色楼板边、后墙。"""
    n = max(1, round(L / bay))
    bw = L / n
    for f in range(floors):
        z = z0 + f * FH
        if gap and not f:  # 一层有一段是穿过去的通道
            for s0, s1 in ((0, gap[0]), (gap[1], L)):
                if s1 - s0 > .4:
                    back_wall(F, s0, s1, z, bw, WT, -2.2)
            for s_, sg in ((gap[0], 1), (gap[1], -1)):
                F.m.quad(WT, F.pt(s_, -2.2, z), F.pt(s_, -2.8, z), F.pt(s_, -2.8, z + FH - .42), F.pt(s_, -2.2, z + FH - .42), F.vec(sg, 0, 0))
            for zq, u, mt in ((z, 1, "Floor"), (z + FH - .42, -1, PW)):
                F.m.quad(mt, F.pt(gap[0], -2.2, zq), F.pt(gap[1], -2.2, zq), F.pt(gap[1], -2.8, zq), F.pt(gap[0], -2.8, zq), (0, 0, u))
        elif not first_open or f:
            back_wall(F, 0, L, z, bw, WT if f or not first_open else TC, -2.2)
        zc = TOP0 if first_open and not f else z + FH - .42
        if not first_open or f:
            F.m.quad("Floor", F.pt(0, 0, z), F.pt(L, 0, z), F.pt(L, -2.2, z), F.pt(0, -2.2, z), (0, 0, 1))
        F.m.quad(PW, F.pt(0, 0, zc), F.pt(L, 0, zc), F.pt(L, -2.2, zc), F.pt(0, -2.2, zc), (0, 0, -1))
        F.box(WT, 0, L, -.3, 0, zc - E, z + FH - E, "blr")
        if f:
            F.box(TC, 0, L, -.24, -.06, z, z + 1.02, "blru")
            F.box(CC, 0, L, -.28, -.02, z + 1.02, z + 1.10, "b")
            F.box(WT, 0, L, -.24, -.2, z, z + 1.02, "ftulr")
    for i in range(n + 1):
        big = major and i % major == 0
        w = .34 if big else .20
        s = min(max(i * bw, w), L - w)
        F.box(WT, s - w, s + w, -.42, .06 if big else -.01, (z0 + FH if not big else G0) if first_open else z0, z0 + floors * FH - .4, "tu")
        if first_open and not big:
            continue
    zt = z0 + floors * FH
    F.box(WT, -.1, L + .1, -.3, .55, zt, zt + .42, "bu")
    F.m.quad(PW, F.pt(0, 0, zt), F.pt(L, 0, zt), F.pt(L, .55, zt), F.pt(0, .55, zt), (0, 0, -1))
    F.box(TC, 0, L, -.3, 0, zt + .42, zt + 1.35, "u")
    F.box("Dark", -.03, L + .03, -.36, .06, zt + 1.35, zt + 1.45)


def tower(F, s, o, z0, ztop):
    x, y, _ = F.pt(s, o, 0)
    r, m = 2.4, F.m
    m.cyl(TC, x, y, r, 0, z0 + .5, n=48)
    k, z = 0, z0 + .5
    while z + 1.75 < ztop - 1.9:
        m.cyl(PW, x, y, r + .22, z, z + .34, n=56, cap=True)
        m.cyl(PW, x, y, r + .30, z + .10, z + .24, n=56, cap=True)
        a = np.linspace(0, 360, 57)
        for i in range(14):  # 弧形玻璃分成 14 片
            u = rng.integers(4) / 4
            c, d = math.radians(a[i * 4]), math.radians(a[i * 4 + 4])
            t = np.linspace(c, d, 5)
            pos = np.array([[(x + r * .985 * math.cos(q), y + r * .985 * math.sin(q), zz) for q in t] for zz in (z + .34, z + 1.75)])
            nr = np.array([[(math.cos(q), math.sin(q), 0) for q in t]] * 2)
            m.grid("GlassCurve", pos, nr, np.array([[(j * .25 + u, v) for j in range(5)] for v in (1.4, 0)]))
            m.cyl("Alu", x + r * math.cos(c), y + r * math.sin(c), .028, z + .34, z + 1.75, n=6)
        if k % 2 == 0:
            for q in np.radians(np.arange(0, 360, 4.5)):
                m.cyl(PW, x + (r - .12) * math.cos(q), y + (r - .12) * math.sin(q), .012, z + .34, z + 1.15, n=4)
            m.cyl(PW, x, y, r + .012, z + 1.12, z + 1.17, n=48)
        k, z = k + 1, z + 1.75
    m.cyl(PW, x, y, r + .26, z, z + .4, n=56, cap=True)
    m.cyl(TC, x, y, r, z + .4, ztop, n=48)
    m.cyl("Dark", x, y, r + .07, ztop, ztop + .1, n=48, cap=True)


PASS = (9.0, 21.0)  # 中间教学楼穿堂的左右墙（沿立面的米数），宽 12 米


def trim():
    """穿堂看得见、碰不着的吊顶和过梁：实际只有 2.8 米高，但角色跳起来有 3.9 米，做成实体会碰头。"""
    m = Mesh()
    G, (a, b), z = Frame(m, (-21.3, 34.3), (1, 0), (0, 1)), PASS, G0 + 2.82
    for o0, o1 in ((-.42, .012), (-6.12, -5.80)):  # 东口、西口两道过梁
        G.box(TC, a, b, o0, o1, z, TOP0 - .01, "tlr")
        for o, sg in ((o0, -1), (o1, 1)):
            G.box(WT, a, b, *sorted((o, o + sg * .03)), z + .42, z + .72, "lr" + ("f" if sg < 0 else "b"))
    for q in np.linspace(a, b, 5)[1:-1]:
        G.box(PW, q - .12, q + .12, -5.8, -.42, z - .02, z + .1, "tfb")
    m.quad(PW, G.pt(a, -5.8, z + .1), G.pt(b, -5.8, z + .1), G.pt(b, -.42, z + .1), G.pt(a, -.42, z + .1), (0, 0, -1))
    for s in (12.0, 15.0, 18.0):
        for o in (-1.8, -4.4):
            x, y, _ = G.pt(s, o, 0)
            m.cyl("Lamp", x, y, .16, z + .05, z + .1, n=20, cap=True)
    # 南边墙上的爬山虎：从墙角往上长，越高越稀
    from plants import leaves
    r = np.random.default_rng(7)
    n = 9000
    S = np.concatenate([r.gamma(2.0, .8, n), r.uniform(0, 6.2, 2600)])
    Z = np.concatenate([.3 + 11.5 * r.beta(1.1, 1.7, n), .2 + 2.2 * r.random(2600)])
    top = 11.5 * np.exp(-S / 3.2) + 1.0 + .9 * np.sin(S * 3.1) + .5 * np.sin(S * 7.7)
    C4 = [2.2, 4.9]
    win = np.zeros(len(S), bool)
    for c0 in C4:
        for f in range(4):
            win |= (abs(S - c0) < .98) & (Z > B0 + f * FH + .9) & (Z < B0 + f * FH + 2.7)
    keep = (S < 7) & (Z < top) & ~win
    S, Z = S[keep], Z[keep]
    k = len(S)
    out = np.tile(np.array(G.vec(0, 1, 0), float), (k, 1))
    base = np.array([G.pt(s, 0, z) for s, z in zip(S, Z)]) + out * r.uniform(.02, .13, k)[:, None]
    leaves(m, "LeafIvy", r, base, r.normal(0, .5, (k, 3)) + [0, 0, -.8] + out * .35, out, .19, .15, .2, .15, .6)
    return m


def centre():
    m = Mesh()
    F = Frame(m, (-21.3, 26.0), (1, 0), (0, -1))
    L, zt = 30.0, B0 + 4 * FH
    corridor(F, L, B0, 4, first_open=True)
    # 一层：陶土色墙，中间三格是穿堂
    a, b = PASS
    for s0, s1 in ((0, a), (b, L)):
        n = 3
        bw = (s1 - s0) / n
        H = [(s0 + bw * (i + .5) - .95, s0 + bw * (i + .5) + .95, B0 + .95, B0 + 2.65) for i in range(n)]
        F.wall(TC, s0, s1, G0, TOP0, H, .14, -2.2)
        for h in H:
            window(F, *h, -2.3, 3, .7, bars=True)
    for s, g in ((a, 1), (b, -1)):
        F.m.quad(WT, F.pt(s, -2.2, G0), F.pt(s, -8.3, G0), F.pt(s, -8.3, TOP0), F.pt(s, -2.2, TOP0), F.vec(g, 0, 0))
    F.m.quad(PW, F.pt(a, -2.34, TOP0), F.pt(b, -2.34, TOP0), F.pt(b, -8.16, TOP0), F.pt(a, -8.16, TOP0), (0, 0, -1))
    for s0, s1 in ((a, a + .9), (11.66, 12.34), (17.66, 18.34), (b - .9, b)):  # 四根深色方柱：中间一跨 5.3 米，两头贴墙（2022-08 实拍）
        F.box("GraniteDark", s0, s1, -8.02, -7.46, G0, TOP0, "tu")
    # 东面（朝内院）
    G = Frame(m, (-21.3, 34.3), (1, 0), (0, 1))
    A, B = 12.3, 17.7  # 中间阳台凹口；两边各四扇窗，按 2022-08 背面照片量的间距
    C4 = [2.2, 4.9, 7.5, 10.6]
    for f in range(4):
        z = B0 + f * FH
        H = [(q - .9, q + .9, z + 1, z + 2.6) for c0 in C4[:4 if f else 3] for q in (c0, L - c0)]
        G.wall(TC, 0, L, z if f else G0, z + FH, H + [(a, b, G0, TOP0) if not f else (A, B, z, z + FH - .8)], .14)
        for h in H:
            window(G, *h, -.1, 3, .7)
            if rng.random() < .6:
                ac_unit(G, h[0] + .35, h[2] - .75)
        for s0, s1 in ((0, A), (B, L)):
            G.box(WT, s0, s1, 0, .035, z + FH - .42, z + FH - .12, "blr")
        if f:  # 凹进去的阳台
            G.box(WT, A - .02, B + .02, 0, .04, z + FH - .8, z + FH - .42, "bt")
            hs = [(A + 1.75, A + 2.75, z + 1.0, z + 2.6), (A + 3.25, A + 4.9, z + 1.0, z + 2.6)]  # 从左到右：深色门、窄窗、宽窗
            G.wall(PW, A, B, z, z + FH, hs + [(A + .4, A + 1.4, z + .02, z + 2.55)], .12, -1.6)
            for h, nx in zip(hs, (1, 2)):
                window(G, *h, -1.68, nx, .7)
            G.face("DoorRed", A + .4, A + 1.4, z + .02, z + 2.55, -1.67)
            for q, sg in ((A, 1), (B, -1)):
                m.quad(PW, G.pt(q, -1.6, z), G.pt(q, -.141, z), G.pt(q, -.141, z + FH), G.pt(q, -1.6, z + FH), G.vec(sg, 0, 0))
    th = np.linspace(-1, 1, 41)
    wave = [(15 + 4.1 * t, .06 + .5 * (1 + math.cos(math.pi * t))) for t in th]  # 两头收平、中间鼓出的波浪形
    slope = [math.atan(-.5 * math.pi / 4.1 * math.sin(math.pi * t)) for t in th]
    nr = np.array([[G.vec(-math.sin(k), math.cos(k), 0) for k in slope]] * 2)

    def curve(mat, z0, z1, d=0.0, back=.18):
        for o_, sg in ((d, 1), (d - back, -1)):
            m.grid(mat, np.array([[G.pt(s, o + o_, z) for s, o in wave] for z in (z0, z1)]), nr * sg, np.array([[(s, -z) for s, _ in wave] for z in (z0, z1)]))
        for z, up in ((z0, -1), (z1, 1)):
            for (s, o), (s2, o2) in zip(wave, wave[1:]):
                m.quad(mat, G.pt(s, o + d - back, z), G.pt(s2, o2 + d - back, z), G.pt(s2, o2 + d, z), G.pt(s, o + d, z), (0, 0, up))
    for f in (1, 2, 3, 4):
        z = B0 + f * FH
        t_ = .12 if f == 1 else .42  # 穿堂出口上面这层板做薄，不然跳起来碰头；白边往上移，看着不变
        curve(WT, z - t_, z - t_ + .42, .03), curve(TC, z - t_ + .42, z + (1.05 if f < 4 else 1.35)), curve("Dark" if f > 3 else CC, z + (1.05 if f < 4 else 1.35), z + (1.10 if f < 4 else 1.43), .04, .26)
        for zq, up, mt in ((z, 1, "Floor" if f < 4 else "Roof"), (z - t_, -1, PW)):
            for (s, o), (s2, o2) in zip(wave, wave[1:]):
                m.quad(mt, G.pt(s, -1.6, zq + E), G.pt(s2, -1.6, zq + E), G.pt(s2, o2 - .02, zq + E), G.pt(s, o - .02, zq + E), (0, 0, up))
        if f < 4:
            for h in (1.24, 1.38):
                m.tube("Steel", [G.pt(s, o - .08, z + h) for s, o in wave], .022, 8)
    for s0, s1 in ((0, A), (B, L)):
        G.box(TC, s0, s1, -.3, 0, zt, zt + 1.35, "u"), G.box("Dark", s0, s1, -.36, .06, zt + 1.35, zt + 1.45)
    for q in (8.75, L - 8.75):
        pipe(G, q, B0, zt + .3)
    G.box(GB, 0, a, -.1, .04, -.3, G0 + .5, "bu"), G.box(GB, b, L, -.1, .04, -.3, G0 + .5, "bu")
    for k, w in enumerate((1.12, .78, .44)):  # 穿堂出来三级通长浅台阶，比穿堂略宽
        G.box("GraniteSteps", a - .5 - .12 * (2 - k), b + .5 + .12 * (2 - k), 0, w, -.2, G0 - .09 * (2 - k), "bu", .008)
    m.poly("Roof", [(-21.3, 26), (8.7, 26), (8.7, 34.3), (-21.3, 34.3)], zt + .6)
    # 圆塔和塔后的实墙
    for s0, s1, st in ((-4.7, 0, -1.5), (L, L + 4.7, L + 1.5)):
        F.box(TC, s0, s1, -8.3, .6, 0, zt + 2.0, "u")
        for z in (B0 + FH * 3 - .3, zt + .2):
            F.box(WT, s0 - .03, s1 + .03, -8.33, .635, z, z + .42, "tu")
        F.box("Dark", s0 - .05, s1 + .05, -8.35, .65, zt + 2.0, zt + 2.1)
        for f in (1, 2, 3):
            sg = s0 if s0 < 0 else s1
            K = Frame(m, F.pt(sg, 0, 0)[:2], (0, 1), F.vec(-1 if s0 < 0 else 1, 0, 0)[:2])
            K.box("Alu", 3, 4.8, 0, .04, B0 + f * FH + .9, B0 + f * FH + 2.6, "b")
            window(K, 3.05, 4.75, B0 + f * FH + .95, B0 + f * FH + 2.55, .09, 2, .7)
        tower(F, st, 1.7, B0, zt + 3.4)
        pipe(F, (s1 - .25) if s0 < 0 else (s0 + .25), .9, zt, .72)
    # 平台和弧形台阶
    half = math.asin(16.6 / R)
    F.box("GraniteSteps", -4.7, L + 4.7, 0, .7, -.2, G0 - E, "bu")
    for s0, s1 in ((-4.7, 0), (L, L + 4.7)):
        F.box("GraniteSteps", s0 + .004, s1 - .004, -8.3, 0, -.2, G0, "bu")
    F.m.quad("Floor", F.pt(0, 0, G0), F.pt(L, 0, G0), F.pt(L, -8.16, G0), F.pt(0, -8.16, G0), (0, 0, 1))
    arc_slab(F, R - 1.9, R + 3.2, half, -.2, G0 - E, "GraniteSteps", "GraniteSteps")
    for k in range(1, 3):
        arc_slab(F, R - 1.9 - .36 * k, R - 1.9 - .36 * (k - 1), half, -.2, G0 - .12 * k, "GraniteSteps", "GraniteSteps")
    # 二层弧形连廊
    h2 = math.asin(20.6 / R)
    arc_slab(F, R - 1.25, R + 1.25, h2, B0 + FH - .12, B0 + FH + .0, "GraniteRed", "Floor", PW, 72)  # 板底 4.28 米，下面起跳不碰头
    for r in (R - 1.25, R + 1.13):
        arc_slab(F, r, r + .12, h2, B0 + FH - .12, B0 + FH + .72, "GraniteRed", "GraniteRed", None, 72)
        rail(F, arc_pts(r + .06, np.linspace(-h2, h2, 60)), B0 + FH + .72, .4, .14)
    for t in (-.46, -.30, .30, .46):
        s, o = arc_pts(R, [t])[0]
        x, y, _ = F.pt(s, o, 0)
        m.cyl("GraniteRed", x, y, .36, 0, B0 + FH - .12, n=28)
        m.cyl("GraniteDark", x, y, .43, 0, G0 + .15, n=28, cap=True)
    # 三层中间的弧形挑台，由两根高柱托着
    zb, w = B0 + 2 * FH, 6.4
    th = np.linspace(-1, 1, 33)
    front = [(SC + w * t, 1.0 + 2.1 * (1 - t * t) ** .5 if abs(t) < 1 else 1.0) for t in th]
    front = [(SC + w * t, .3 + 2.9 * math.cos(t * 1.2)) for t in th]
    for q, zz0, zz1 in ((0, zb - .55, zb + .75),):
        pos = np.array([[F.pt(s, o, z) for s, o in front] for z in (zz0, zz1)])
        nr = np.array([[F.vec(.52 * t, 1, 0) for t in th]] * 2)
        nr /= np.linalg.norm(nr, axis=2)[..., None]
        m.grid("GraniteRed", pos, nr, np.array([[(s, -z) for s, _ in front] for z in (zz0, zz1)]))
        m.grid("GraniteRed", pos - nr * .12, -nr, np.array([[(s, -z) for s, _ in front] for z in (zz0, zz1)]))
        for (s, o), (s2, o2) in zip(front, front[1:]):
            m.quad(PW, F.pt(s, 0, zz0), F.pt(s2, 0, zz0), F.pt(s2, o2, zz0), F.pt(s, o, zz0), (0, 0, -1))
            m.quad("Floor", F.pt(s, 0, zb), F.pt(s2, 0, zb), F.pt(s2, o2, zb), F.pt(s, o, zb), (0, 0, 1))
            m.quad("GraniteRed", F.pt(s, o - .13, zz1), F.pt(s2, o2 - .13, zz1), F.pt(s2, o2, zz1), F.pt(s, o, zz1), (0, 0, 1))
        for i in (0, -1):
            s, o = front[i]
            F.box("GraniteRed", s - .06, s + .06, 0, o, zz0, zz1)
        rail(F, [(s, o - .06) for s, o in front], zz1, .4, .14)
    for s in (SC - 3.3, SC + 3.3):
        x, y, _ = F.pt(s, 2.6, 0)
        m.cyl("GraniteRed", x, y, .40, 0, zb - .55, n=28)
        m.cyl("GraniteDark", x, y, .47, 0, G0 + .15, n=28, cap=True)
    return m


def wc_side(F, L):
    """厕所楼朝院子的一面：白墙、小高窗，正中一根柱子两边各一扇深色门，门边小牌子写男、女。"""
    n = max(2, 2 * round(L / 8.2))
    bw, zt = L / n, B0 + 4 * FH
    for f in range(4):
        z = B0 + f * FH
        zf = z if f else .17  # 一层的门直接开在院子地面上（P0014）
        H, D = [], []
        for i in range(n):
            c0, sg = bw * i, 1 if i < n / 2 else -1
            if i in (n // 2 - 1, n // 2):  # 靠中柱是门，另一头是窄窗
                d = c0 + bw - 1.02 if sg > 0 else c0 + 1.02
                w = c0 + .95 if sg > 0 else c0 + bw - .95
                D.append((d - .56, d + .56, zf + .01, z + 2.75, sg)), H.append((w - .42, w + .42, z + 1.85, z + 2.55, 2))
            else:
                H.append((c0 + bw / 2 - .92, c0 + bw / 2 + .92, z + 1.85, z + 2.55, 3))
        F.wall(PW, 0, L, zf, z + FH - .42, [h[:4] for h in H] + [d[:4] for d in D], .14, -2.2)
        for h in H:
            window(F, *h[:4], -2.27, h[4], 0)
        for a, b, z0, z1, sg in D:
            F.box("DoorGrey", a, b, -2.36, -2.306, z0, z0 + 2.05, "bu")  # 门扇：竖向压条
            for s in np.arange(a + .09, b - .04, .115):
                F.box("DoorGrey", s - .018, s + .018, -2.30, -2.285, z0 + .06, z0 + 1.99, "b")
            F.box("Alu", a, b, -2.36, -2.25, z0 + 2.05, z0 + 2.11, "b"), window(F, a, b, z0 + 2.11, z1, -2.28, 1, 0)
            for q in (a, b - .05):
                F.box("Alu", q, q + .05, -2.36, -2.25, z0, z1, "b")
            F.box("Steel", (b - .16) if sg > 0 else (a + .10), (b - .10) if sg > 0 else (a + .16), -2.285, -2.235, z0 + .95, z0 + 1.15, "b")
            s, u = (a - .34 if sg > 0 else b + .34), 0 if sg > 0 else .5  # 左边男，右边女
            F.box("Alu", s - .17, s + .17, -2.2, -2.185, zf + 1.62, zf + 1.96, "b", .004)
            F.face("WcSign", s - .16, s + .16, zf + 1.63, zf + 1.95, -2.178, [(u, 1), (u + .5, 1), (u + .5, 0), (u, 0)])
        F.m.quad("Floor", F.pt(0, 0, zf), F.pt(L, 0, zf), F.pt(L, -2.2, zf), F.pt(0, -2.2, zf), (0, 0, 1))
        F.m.quad(PW, F.pt(0, 0, z + FH - .42), F.pt(L, 0, z + FH - .42), F.pt(L, -2.2, z + FH - .42), F.pt(0, -2.2, z + FH - .42), (0, 0, -1))
        F.box(WT, 0, L, -.3, -.02, z + FH - .42 - E, z + FH - E, "blr")
        if f:
            F.box(TC, 0, L, -.22, -.08, z + .12, z + 1.0, "blr"), F.box(CC, 0, L, -.27, -.03, z + 1.0, z + 1.09, "b")
            for i in range(n):  # 栏板上凸出的竖条
                for s in np.linspace(bw * i + .2, bw * (i + 1) - .2, 5):
                    F.box(TC, s - .10, s + .10, -.08, -.045, z + .12, z + 1.0, "bu")
        elif f == 0:  # 一层顶下的水管
            F.m.tube("SteelGrey", [F.pt(.1, -.42, z + 2.86), F.pt(L - .1, -.42, z + 2.86)], .05, 8)
    for i in range(n + 1):
        s = min(max(i * bw, .19), L - .19)
        F.box(WT, s - .19, s + .19, -.40, .03, 0, zt - .4, "tu")
    F.m.tube("PaintWhite", [F.pt(bw * 1.5, -2.12, .2), F.pt(bw * 1.5, -2.12, zt - .5)], .055, 8)
    F.box(WT, -.1, L + .1, -.3, .55, zt, zt + .42, "bu")
    F.m.quad(PW, F.pt(0, 0, zt), F.pt(L, 0, zt), F.pt(L, .55, zt), F.pt(0, .55, zt), (0, 0, -1))
    F.box(TC, 0, L, -.3, 0, zt + .42, zt + 1.35, "u"), F.box("Dark", -.03, L + .03, -.36, .06, zt + 1.35, zt + 1.45)


def wc_back(F, L):
    """厕所楼背面：一排排小高窗和下水管。"""
    n, zt = max(2, round(L / 4.1)), B0 + 4 * FH
    bw = L / n
    for f in range(4):
        z = B0 + f * FH
        H = [(bw * (i + .5) - .9, bw * (i + .5) + .9, z + 1.7, z + 2.5) for i in range(n)]
        F.wall(WT, 0, L, z, z + FH, H, .14)
        for h in H:
            window(F, *h, -.09, 3, 0)
        F.box(TC, 0, L, 0, .03, z + FH - .42, z + FH - .1, "blr")
    for i in range(1, n):
        pipe(F, bw * i, B0, zt)
    F.box(TC, 0, L, -.3, 0, zt, zt + 1.35, "u"), F.box("Dark", -.03, L + .03, -.36, .06, zt + 1.35, zt + 1.45)


# ---------------------------------------------------------------- 后面的教学楼：三排，每排五段错位（卫星图），走廊悬挑没有柱子（2022-08 天井实拍）
# (东西起, 东西止, 南墙, 北墙)，本地坐标米
ROWS = {
    "N": [(26.1, 35.0, 53.4, 63.4), (35.0, 46.0, 55.1, 65.2), (46.0, 57.0, 56.8, 66.9), (57.0, 67.6, 58.5, 68.6), (67.6, 93.6, 58.7, 68.5)],
    "M": [(25.0, 36.0, 14.2, 23.8), (36.0, 47.0, 12.9, 22.4), (47.0, 58.0, 11.6, 21.0), (58.0, 69.0, 10.2, 19.5), (69.0, 94.0, 10.0, 19.2)],
    "S": [(25.9, 36.2, -31.6, -21.4), (36.2, 46.6, -30.0, -19.7), (46.6, 57.0, -28.3, -18.0), (57.0, 67.2, -26.6, -16.3), (67.2, 93.0, -27.1, -17.0)],
}
DEEP = 2.2  # 走廊进深


def parapet(F, s0, s1, f, z, rail_=True):
    """悬挑走廊外沿：白瓷砖楼板边、陶土色栏板、两道不锈钢扶手。f=0 只有上一层楼板边。"""
    F.box(WT, s0, s1, -.22, 0, z + FH - .42 - E, z + FH - E, "b")
    if f:
        F.box(TC, s0, s1, -.2, -.012, z, z + 1.02, "bu"), F.box(CC, s0, s1, -.23, .01, z + 1.02, z + 1.07, "b")
        for h in (1.17, 1.29):
            F.m.tube("Steel", [F.pt(s0, -.11, z + h), F.pt(s1, -.11, z + h)], .022, 8)
        for q in np.linspace(s0 + .08, s1 - .08, max(2, round((s1 - s0) / 1.9) + 1)):
            F.m.tube("Steel", [F.pt(q, -.11, z + 1.05), F.pt(q, -.11, z + 1.29)], .018, 6)


def roof_lip(F, s0, s1, zt):
    F.box(TC, s0, s1, -.25, -.012, zt, zt + 1.35, "u"), F.box("Dark", s0 - .02, s1 + .02, -.30, .07, zt + 1.35, zt + 1.41), F.box(TC, s0, s1, -.012, .045, zt + 1.10, zt + 1.35, "lrt")


def gallery(F, L, z0, floors, caps):
    """悬挑外走廊。caps：两头各要封多宽的墙（从里墙往外量）。"""
    for f in range(floors):
        z = z0 + f * FH
        back_wall(F, 0, L, z, 2.35, PW, -DEEP)
        F.m.quad("Floor2", F.pt(0, 0, z), F.pt(L, 0, z), F.pt(L, -DEEP, z), F.pt(0, -DEEP, z), (0, 0, 1))
        zc = z + FH - .42
        F.m.quad(PW, F.pt(0, 0, zc), F.pt(L, 0, zc), F.pt(L, -DEEP, zc), F.pt(0, -DEEP, zc), (0, 0, -1))
        n = max(1, round(L / 2.35))
        bw = L / n
        for i in range(n + 1):
            q = min(max(bw * i, .13), L - .13)
            prof = [(-.22, zc), (-DEEP, zc), (-DEEP, zc - .58), (-.22, zc - .16)]  # 挑梁：根上厚、梢上薄
            fan(F, PW, prof, q - .12, -1), fan(F, PW, prof, q + .12, 1)
            F.m.quad(PW, F.pt(q - .12, -DEEP, zc - .58), F.pt(q + .12, -DEEP, zc - .58), F.pt(q + .12, -.22, zc - .16), F.pt(q - .12, -.22, zc - .16), F.vec(0, -.2, -1))
            w = .20 if i % 2 else .13
            F.box(PW if i % 3 else WT, q - w, q + w, -DEEP, -DEEP + (.40 if i % 2 else .16), z, zc - .5, "ub")  # 墙垛
            if i < n:
                x0, x1 = q + rng.uniform(.10, .45), bw * (i + 1) - rng.uniform(.10, .45)
                d = rng.choice([.62, .62, .78, .46])
                if rng.random() < .90:
                    F.box(PW, x0, x1, -DEEP, -DEEP + d, z + 2.70, z + 2.70 + (.24 if d > .5 else .12), "b")
                if f and rng.random() < .16:
                    ac_unit(F, (x0 + x1) / 2, z + .35, -DEEP)
                g = F.pt(bw * (i + .5), -1.05, 0)
                if i % 2 == 0:
                    F.m.cyl("Lamp", g[0], g[1], .14, zc - .07, zc, n=16, cap=True)
        F.m.tube(PW, [F.pt(0, -DEEP + .06, zc - .66), F.pt(L, -DEEP + .06, zc - .66)], .022, 6)  # 线管
        if f == 0:
            F.m.tube("SteelGrey", [F.pt(0, -.52, zc - .34), F.pt(L, -.52, zc - .34)], .062, 10), F.m.tube(PW, [F.pt(0, -.78, zc - .30), F.pt(L, -.78, zc - .30)], .032, 8)
            for q in np.arange(1.0, L, 2.6):
                F.box("Steel", q - .015, q + .015, -.86, -.42, zc - .42, zc - .40), F.box("Steel", q - .008, q + .008, -.65, -.634, zc - .40, zc, "tu")
        parapet(F, 0, L, f, z)
        for s_, w, sg in ((0, caps[0], 1), (L, caps[1], -1)):
            if w > .02:
                F.m.quad(PW, F.pt(s_, -DEEP, z), F.pt(s_, -DEEP + w, z), F.pt(s_, -DEEP + w, zc), F.pt(s_, -DEEP, zc), F.vec(sg, 0, 0))
    roof_lip(F, 0, L, z0 + floors * FH)


def class_side(F, L, z0, zt):
    """教室朝外的一面：一排大窗，窗上通长的白色遮阳板，窗下空调。"""
    n = max(1, round(L / 2.75))
    bw = L / n
    H = [(bw * (i + .5) - 1.0, bw * (i + .5) + 1.0, z0 + f * FH + 1, z0 + f * FH + 2.65) for i in range(n) for f in range(4)]
    F.wall(TC, 0, L, z0, zt, H, .14)
    for h in H:
        c_ = (h[0] + h[1]) / 2
        window(F, *h, -.1, 3, .7, bars=h[2] < z0 + 2)
        F.box(CC, h[0] - .07, h[1] + .07, -.10, .085, h[2] - .08, h[2] + .012, "b")
        j = rng.uniform(0, .10)
        F.box(PW, h[0] - .10 - j, h[1] + .10 + j, 0, .46 + rng.normal(0, .015), h[3] + .13, h[3] + .21, "b")
        for q in (h[0] + .12, h[1] - .12):
            fan(F, PW, [(0, h[3] - .10), (0, h[3] + .13), (.30, h[3] + .13)], q - .03, -1), fan(F, PW, [(0, h[3] - .10), (0, h[3] + .13), (.30, h[3] + .13)], q + .03, 1)
        if rng.random() < .46:
            ac_unit(F, c_ + rng.uniform(-.55, .45), h[2] - .74 - rng.uniform(0, .16))
    for f in range(4):
        z = z0 + f * FH
        F.box(WT, 0, L, 0, .035, z + FH - .42, z + FH, "blr")
    for i in range(n + 1):
        q = min(max(bw * i, .16), L - .16)
        F.box(TC, q - .16, q + .16, 0, .075, z0, zt, "ub")
        if i % 3 == int(L * 10) % 3 or i == n:
            pipe(F, q + (.26 if i < n else -.26), z0 - .6, zt, .13)
    F.m.tube("Dark", [F.pt(0, .05, z0 + 2 * FH - .52), F.pt(L * .5, .055, z0 + 2 * FH - .56), F.pt(L, .05, z0 + 2 * FH - .52)], .012, 5)  # 沿墙拉的线
    roof_lip(F, 0, L, zt)


def plain_side(F, L, z0, zt):
    F.wall(TC, 0, L, z0, zt, [], .14)
    if L > 5:  # 山墙：中间一列小窗、两道落水管
        for f in range(4):
            c_ = L * .5
            F.box("Alu", c_ - .62, c_ + .62, 0, .03, z0 + f * FH + 1.35, z0 + f * FH + 2.55, "b"), window(F, c_ - .6, c_ + .6, z0 + f * FH + 1.37, z0 + f * FH + 2.53, .07, 2, 0)
            F.box(CC, c_ - .7, c_ + .7, 0, .10, z0 + f * FH + 1.27, z0 + f * FH + 1.35, "b")
        pipe(F, .45, z0 - .6, zt), pipe(F, L - .5, z0 - .6, zt)
    for f in range(1, 5):
        F.box(WT, 0, L, 0, .035, z0 + f * FH - .42, z0 + f * FH, "blr")
    roof_lip(F, 0, L, zt)


def ribbed(F, s0, s1, z, inner=True):
    """连廊的栏板：陶土色、外面凸出竖条、白压顶（V0002、P0014）。"""
    F.box(TC, s0, s1, -.22, -.08, z, z + 1.0, "lru" if inner else "blru"), F.box(CC, s0, s1, -.27, -.03, z + 1.0, z + 1.08, "lr")
    n = max(2, round((s1 - s0) / .72))
    for s in s0 + (np.arange(n) + .5) * (s1 - s0) / n:
        F.box(TC, s - .10, s + .10, -.08, -.045, z + .06, z + 1.0, "bu")


def open_link(m, xs, y0, y1, g0, sides=(True, True), solid=()):
    """四层都敞开的柱廊：两排白瓷砖方柱、楼板、栏板、吊顶灯。xs：柱子的 x；solid：不做栏板的格子编号。"""
    a, b, zt = xs[0], xs[-1], B0 + 4 * FH
    Ea, We = Frame(m, (0, y1), (1, 0), (0, 1)), Frame(m, (0, y0), (1, 0), (0, -1))
    for f in range(1, 5):
        z = B0 + f * FH
        for F in (Ea, We):
            F.box(WT, a, b, -.3, -.02, z - .42 - E, z - E, "lrb")
        if f < 4:
            m.quad("Floor", (a, y0, z), (b, y0, z), (b, y1, z), (a, y1, z), (0, 0, 1))
        m.quad(PW, (a, y0, z - .42), (b, y0, z - .42), (b, y1, z - .42), (a, y1, z - .42), (0, 0, -1))
        for x0, x1 in zip(xs, xs[1:]):
            m.cyl("Lamp", (x0 + x1) / 2, (y0 + y1) / 2, .15, z - .48, z - .42, n=16, cap=True)
            Q = Frame(m, (0, 0), (1, 0), (0, 1))
            Q.box(PW, x1 - .12, x1 + .12, y0 + .3, y1 - .3, z - .72, z - .42, "tfb") if x1 < b else None
    for i, (x0, x1) in enumerate(zip(xs, xs[1:])):
        for f in range(1, 4) if i not in solid else ():
            for F, on in ((We, sides[0]), (Ea, sides[1])):
                if on:
                    ribbed(F, x0 + .19, x1 - .19, B0 + f * FH)
    for x in xs:
        s = min(max(x, a + .19), b - .19)
        for F in (Ea, We):
            F.box(WT, s - .19, s + .19, -.40, .03, g0 - .3, zt - .4, "tu")
    for F, sg in ((Ea, 1), (We, -1)):
        F.box(WT, a, b, -.3, .55 if sg > 0 else .02, zt, zt + .42, "lr" + ("b" if sg > 0 else "b"))
        F.box(TC, a, b, -.3, 0, zt + .42, zt + 1.2, "lru"), F.box("Dark", a, b, -.36, .06, zt + 1.2, zt + 1.3, "lr")
    m.quad("Roof", (a, y0, zt + .5), (b, y0, zt + .5), (b, y1, zt + .5), (a, y1, zt + .5), (0, 0, 1))


def west_link(m):
    """北天井西面：四层敞开的柱廊，朝院子一整条粉红花岗石台阶；后面能看见文晟楼的墙（V0002 开头、P0014）。"""
    x0, x1, y0, y1, zf = 23.8, 53.4, 27.2, 30.2, B0 - .025
    xs = [x0 + 4.0 * i for i in range(5)] + [x0 + 17.6 + 4.0 * i for i in range(4)]  # 中间夹一个 1.6 米的窄跨
    open_link(m, xs, y0, y1, 0)
    Q = Frame(m, (0, 0), (1, 0), (0, 1))
    Q.box("Floor2", x0, x1, y0 - .02, y1 + 1.2, -.2, zf, "bfulr"), Q.box("Floor2", x0, 49.0, 25.92, y0 - .02, -.2, zf, "bfulr"), Q.box("Floor2", 49.0, x1, 26.6, y0 - .02, -.2, zf, "bfulr")
    Q.box("GraniteSteps", 44.9, 49.0, 25.80, 25.92, -.2, zf + .12, "u")
    for k in range(5):
        Q.box("GranitePink", x0, x1, y1 + 1.18, y1 + 1.22 + .33 * (k + 1), -.2, zf - .157 * (k + .06), "bulr", .008)
    for x in xs:  # 柱脚一圈粉花岗石
        s = min(max(x, x0 + .19), x1 - .19)
        for y in (y0 + .19, y1 - .21):
            Q.box("GranitePink", s - .34, s + .34, y - .34, y + .34, zf - .02, zf + .006, "u", 0)
    for x0_, x1_ in ((24.6, 39.6),):  # 文晟楼墙根的砖边花台
        Q.box("PaverRed", x0_, x1_, 26.05, 26.95, zf, zf + .38, "u"), Q.box("Soil", x0_ + .12, x1_ - .12, 26.17, 26.83, zf + .3, zf + .385, "u")
    # 开水房：铝框玻璃小间，门口红地垫
    a, b, yw, yf, h = 40.4, 44.6, 25.95, 27.15, zf + 2.75
    K = Frame(m, (a, yf), (1, 0), (0, 1))
    for s0, s1 in ((0, 1.4), (1.4, 2.8), (2.8, 4.2)):
        window(K, s0 + .03, s1 - .03, zf + .02, h - .1, 0, 2 if s0 != 1.4 else 1, .75)
    K.box("Alu", 0, b - a, -.08, .03, h - .1, h, "")
    for x, sg in ((a, -1), (b, 1)):
        S = Frame(m, (x, yw), (0, 1), (sg, 0))
        window(S, .02, yf - yw - .02, zf + .9, h - .1, 0, 1, 0), S.box("Alu", 0, yf - yw, -.05, .02, zf, zf + .9, "u")
    m.quad(PW, (a, yw, h + .01), (b, yw, h + .01), (b, yf, h + .01), (a, yf, h + .01), (0, 0, 1))
    Q.box("Red", a + 1.4, a + 2.8, yf + .2, yf + 1.3, zf, zf + .012, "u")
    # 吊顶下的银色大水管和线槽
    zp = B0 + FH - .42
    for y, r, z in ((29.35, .10, zp - .42), (29.05, .055, zp - .36), (27.9, .055, zp - .38)):
        m.tube("SteelGrey", [(x0 + .1, y, z), (x1 - .1, y, z)], r, 12)
    Q.box("Alu", x0 + .1, x1 - .1, 28.30, 28.55, zp - .40, zp - .30, "lr")
    for x in np.arange(x0 + 1.2, x1, 2.4):
        Q.box("Steel", x - .02, x + .02, 27.8, 29.5, zp - .56, zp - .53)
        for y in (27.8, 29.48):
            Q.box("Steel", x - .01, x + .01, y, y + .02, zp - .53, zp, "tu")
    # 公告栏挂在北头两根柱子之间
    Q.box("Alu", 45.6, 48.6, 27.22, 27.30, zf + .95, zf + 2.25, "u"), Q.face("PanelBlue", 45.66, 48.54, zf + 1.0, zf + 2.2, 27.305)


def stairs(m, x0, x1, y0, y1, g0):
    """双跑楼梯：y0 是走廊一侧。每层先往东上到平台，再折回来。"""
    Q, mid, w = Frame(m, (0, 0), (1, 0), (0, 1)), (x0 + x1) / 2, .06
    yl = y1 - 1.35
    lv = [g0] + [B0 + f * FH for f in (1, 2, 3)]
    for za, zb in zip(lv, lv[1:]):
        n = round((zb - za) / 2 / .172)
        h, d, zm = (zb - za) / 2 / n, (yl - y0) / n, (za + zb) / 2
        for k in range(n):
            z = za + h * (k + 1)
            Q.box("Floor2", x0, mid - w, y0 + d * k, y0 + d * (k + 1) + .02, max(z - .32, za - .1), z, "lr", .008)
            z = zm + h * (k + 1)
            Q.box("Floor2", mid + w, x1, yl - d * (k + 1) - .02, yl - d * k, z - .32, z, "lr", .008)
        Q.box("Floor2", x0, x1, yl, y1, zm - .16, zm, "lrf")
        for x, a, b, p, q in ((mid - w - .04, y0, yl, za, zm), (mid + w + .04, yl, y0, zm, zb)):
            m.tube("Steel", [(x, a, p + h + .92), (x, b, q + .92)], .028, 8)
            for t in np.linspace(.03, .97, 9):
                m.cyl("Steel", x, a + (b - a) * t, .012, p + (q - p) * t, p + h + .92 + (q - p) * t, n=5)


def east_link(m):
    """北天井东面：从北到南是两跨敞开、一段厕所、一跨楼梯间、两跨敞开（V0002、2022-08 天井实拍）。"""
    y0, y1, g, zt = 67.5, 74.4, .17, B0 + 4 * FH
    X = (19.1, 28.4, 33.9, 50.6, 58.6)
    Q = Frame(m, (0, 0), (1, 0), (0, 1))
    We, Ea = Frame(m, (X[2], y0), (1, 0), (0, -1)), Frame(m, (X[2], y1), (1, 0), (0, 1))
    open_link(m, [X[0], 23.75, X[1]], y0, y1, 0), open_link(m, [X[3], 54.6, X[4]], y0, y1, 0)
    Q.box("Floor2", X[0], X[1], y0, y1, -.2, g, "ulr"), Q.box("Floor2", X[3], X[4], y0, y1, -.2, g, "ulr")
    wc_side(We, X[3] - X[2]), wc_back(Ea, X[3] - X[2])
    We.box(GB, 0, X[3] - X[2], 0, .04, -.3, g - E, "bu"), Ea.box(GB, 0, X[3] - X[2], 0, .04, -.3, B0 - E, "bu")
    yc = y0 + 2.2
    for x, sg in ((X[2], -1), (X[3], 1)):  # 厕所两头的山墙：走廊那 2.2 米是通的
        S = Frame(m, (x, yc), (0, 1), (sg, 0))
        S.wall(PW, 0, y1 - yc, 0, zt, [], .1)
    m.quad("Roof", (X[2], y0, zt + .6), (X[3], y0, zt + .6), (X[3], y1, zt + .6), (X[2], y1, zt + .6), (0, 0, 1))
    # 楼梯间：陶土色墙，每层一个大方洞，一层敞着能看见楼梯
    a, b = X[1], X[2]
    L = b - a
    W, K = Frame(m, (a, y0), (1, 0), (0, -1)), Frame(m, (a, y1), (1, 0), (0, 1))
    holes = [(.9, L - .9, B0 + f * FH + 1.05, B0 + f * FH + 2.75) for f in (1, 2, 3)]
    W.wall(TC, 0, L, g - .02, zt + 1.35, holes + [(.75, L - .75, g - .02, B0 + FH - .5)], .25)
    W.wall(TC, 0, L, g - .02, zt + 1.35, holes + [(.75, L - .75, g - .02, B0 + FH - .5)], .0, -.25)
    K.wall(TC, 0, L, 0, zt + 1.35, [(1.2, L - 1.2, B0 + f * FH - .75, B0 + f * FH + .85) for f in (1, 2, 3)], .2)
    for f in (1, 2, 3):
        window(K, 1.2, L - 1.2, B0 + f * FH - .75, B0 + f * FH + .85, -.12, 3, 0)
        W.box(WT, 0, L, 0, .035, B0 + f * FH - .42, B0 + f * FH, "blr")
    W.box("Dark", 0, L, -.31, .06, zt + 1.35, zt + 1.45), K.box("Dark", 0, L, -.31, .06, zt + 1.35, zt + 1.45)
    Q.box("Floor2", a, b, y0 + .01, y1 - .01, -.2, g, "ulrbf")
    for f in range(1, 5):
        z = B0 + f * FH
        if f < 4:
            m.quad("Floor", (a, y0 + .25, z), (b, y0 + .25, z), (b, yc, z), (a, yc, z), (0, 0, 1)), Q.box(PW, a, b, yc - .02, yc, z - .16, z - .004, "blr")
            m.quad(PW, (a, y0 + .25, z - .16), (b, y0 + .25, z - .16), (b, yc, z - .16), (a, yc, z - .16), (0, 0, -1))
    m.quad(PW, (a, y0, zt - .1), (b, y0, zt - .1), (b, y1, zt - .1), (a, y1, zt - .1), (0, 0, -1)), m.quad("Roof", (a, y0, zt + .6), (b, y0, zt + .6), (b, y1, zt + .6), (a, y1, zt + .6), (0, 0, 1))
    for x, sg in ((a, 1), (b, -1)):
        S = Frame(m, (x + sg * .012, yc), (0, 1), (sg, 0))
        S.wall(PW, 0, y1 - yc, 0, zt - .1, [], .1)
        if x == a:  # 朝南边敞开那一跨的外墙面
            Frame(m, (x - .012, yc), (0, 1), (-1, 0)).wall(TC, 0, y1 - yc, 0, zt, [], .1)
    stairs(m, a + .02, b - .02, yc, y1 - .02, g)


def rows():
    import campus_layout as c
    a = math.radians(3.0)

    def loc(p):
        x, y = (1524 - p[1]) * .602, (p[0] - 500) * .602
        return (x * math.cos(a) + y * math.sin(a), -x * math.sin(a) + y * math.cos(a))
    m, zt = Mesh(), B0 + 4 * FH
    for name, blocks in ROWS.items():
        out = 1 if name == "S" else -1  # 走廊朝向：北排、中排朝南，南排朝北，所以南边天井两侧走廊面对面
        for i, (y0, y1, xs, xn) in enumerate(blocks):
            L = y1 - y0
            front, rear = (xn, xs) if out > 0 else (xs, xn)
            F = Frame(m, (front, y0), (0, 1), (out, 0))
            G = Frame(m, (rear, y0), (0, 1), (-out, 0))
            step = lambda k: 0 if not 0 <= k < len(blocks) else ((blocks[k][3] if out > 0 else blocks[k][2]) - front) * out  # 邻段比这段凸出多少
            caps = [DEEP if not 0 <= k < len(blocks) else min(max(step(k), 0), DEEP) for k in (i - 1, i + 1)]
            gallery(F, L, B0, 4, caps), class_side(G, L, B0, zt)
            F.box(GB, 0, L, -.1, .04, -.3, B0 - E, "bu"), G.box(GB, 0, L, -.1, .04, -.3, B0, "bu")
            m.poly("Roof", [(xs, y0), (xn, y0), (xn, y1), (xs, y1)], zt + .6)
            if i + 1 < len(blocks):  # 和下一段之间的错台：走廊一侧敞开，教室一侧是实墙
                d, nx = step(i + 1), blocks[i + 1]
                hi, sg = (nx[3] if out > 0 else nx[2]) if d > 0 else front, -1 if d > 0 else 1
                if abs(d) > .05:
                    K = Frame(m, (hi - out * abs(d), y1), (out, 0), (0, sg))
                    for f in range(4):
                        parapet(K, 0, abs(d), f, B0 + f * FH)
                    roof_lip(K, 0, abs(d), zt), K.box(GB, 0, abs(d), -.1, .04, -.3, B0, "bu")
                r2 = nx[2] if out > 0 else nx[3]
                e = (r2 - rear) * -out  # 下一段的背面凸出多少
                if abs(e) > .05:
                    K = Frame(m, (min(rear, r2), y1), (1, 0), (0, -1 if e > 0 else 1))
                    plain_side(K, abs(e), B0, zt), K.box(GB, 0, abs(e), -.1, .04, -.3, B0, "bu")
        for y, sg, (_, _, xs, xn) in ((blocks[0][0], -1, blocks[0]), (blocks[-1][1], 1, blocks[-1])):
            K = Frame(m, (xs, y), (1, 0), (0, sg))
            plain_side(K, xn - xs, B0, zt), K.box(GB, 0, xn - xs, 0, .04, -.3, B0, "bu")
    for name, _, p, *_ in c.ground_buildings():  # 东西两侧的连廊
        if name not in ("Teach_W1", "Teach_E1", "Teach_E2"):
            continue
        q = [loc(k) for k in p]
        if sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(q, q[1:] + q[:1])) < 0:
            q = q[::-1]
        for (x1, y1), (x2, y2) in zip(q, q[1:] + q[:1]):
            L = math.dist((x1, y1), (x2, y2))
            F = Frame(m, (x1, y1), (x2 - x1, y2 - y1), (y2 - y1, x1 - x2))
            if L > 8 and abs(F.o[1]) > .6 and name == "Teach_E2":
                F.box(GB, 0, L, 0, .04, -.3, .17 - E if F.o[1] < 0 else B0 - E, "bu")
                if F.o[1] < 0:  # 天井东头那栋每层是男、女厕所两间（用户说明，P0014 实拍）
                    wc_side(F, L)
                else:
                    wc_back(F, L)
        for i in range(1, len(q) - 1) if name == "Teach_E2" else ():
            t = np.array([[(*q[0], zt + .6), (*q[i], zt + .6), (*q[i + 1], zt + .6)]])
            m.tris("Roof", t, np.full((1, 3, 3), [0, 0, 1.0]), t[..., [1, 0]])
    west_link(m), east_link(m)
    # 屋顶上的楼梯间
    for x, y, w, d, h in ((14.5, 27, 6, 5, 3.4), (-26, 63, 6, 6, 3.2), (13, 70, 6, 6, 3.2), (28.4, 69.7, 5.5, 4.7, 3.2), (60, 27, 6, 6, 3.2), (62, 69, 6, 6, 3.2)):
        F = Frame(m, (x, y), (1, 0), (0, 1))
        F.box(TC, 0, w, 0, d, zt, zt + h - .1, "ut")
        F.box(WT, -.3, w + .3, -.3, d + .3, zt + h - .35, zt + h)
        F.box(TC, .1, w - .1, .1, d - .1, zt + h, zt + h + .7, "u")
    return m


def build(which):
    global rng
    rng = np.random.default_rng(sum(map(ord, which)) * 7)  # 每栋楼自己的随机数，不然两栋方楼的窗和空调一模一样
    m = {"Wenyan": lambda: office(-53.0, "SignWenyan", True), "Wensheng": lambda: office(18.8, "SignWensheng", False),
         "TeachCentre": centre, "TeachRows": rows, "TeachTrim": trim}[which]()
    OUT.mkdir(parents=True, exist_ok=True)
    m.save(OUT / f"SM_{which}.glb")
    return which, m.count(), sorted(m.d)


if __name__ == "__main__":  # 可以只写要重做的名字
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(build, sys.argv[1:] or ("Wenyan", "Wensheng", "TeachCentre", "TeachTrim", "TeachRows")):
            print(*r)
