"""十二栋宿舍：米白涂料墙、粉色线脚带黑缝、窗台窗套、空调、凹阳台晾衣服、一层两扇小窗的楼梯塔、粗喷灰山墙、楼顶水箱。

照 P0007、P0008（近照）、校庆片 V0001:512、2022-08 图文（2 号楼、6 号楼正面，宿舍院子，松悦楼）、航拍（屋顶、全校俯视）做；平面照卫星图。
大门在西头山墙：高出屋面的楼梯塔旁边凹进去一条，下面是门和带栏板的雨篷。东头山墙没有照片，按平的一列小窗做。每栋单独一套随机数：窗、空调、衣服、水痕都不一样。
用法：python tools/gen/dorm.py → SM_DormS / DormM / DormN / DormU.glb
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "gen")]
import ageing as ag  # noqa: E402
import letters as lt  # noqa: E402
import meshkit  # noqa: E402
import natural as nt  # noqa: E402
from meshkit import Frame, Mesh  # noqa: E402

OUT = ROOT / "generated" / "meshes"
W, G, PK = "DormCream", "DormGable", "DormPink"
FH, NF, Z0 = 3.5, 5, .35
ZR = Z0 + NF * FH + .03     # 屋面 17.88
ZT = ZR + 1.25              # 女儿墙顶 19.1
m, rng = Mesh(), np.random.default_rng(1)


def bands(F, s0, s1, o=0.0, zs=None):
    """粉色线脚：每层一道，上下各一条暗红的细线（P0007、P0008）。"""
    for z in zs or [Z0 + FH * (f + 1) - .30 for f in range(NF)]:
        F.box(PK, s0, s1, o - .05, o + .022, z, z + .30, "blr", 0)
        for q in (z - .018, z + .30):
            F.box("BandLine", s0, s1, o - .05, o + .012, q, q + .018, "blr", 0)


def win(F, s0, s1, z0, z1, o, lo, nx=2, tr=.68, bars=False, curtain=True):
    """窗：白色铝合金，上亮窗；外面有抹灰的窗套，窗台挑出来。楼层高的省掉小圆角。"""
    b, w = (None if lo else 0), .052
    i = rng.integers(16)
    u0, v0, k = i % 4 / 4 + .004, i // 4 / 4 + .004, 4.0
    ua, ub = (u0, u0 + .242) if rng.random() < .5 else (u0 + .242, u0)
    F.face("Glass", s0, s1, z0, z1, o - .03, [(ua * k, (v0 + .242) * k), (ub * k, (v0 + .242) * k), (ub * k, v0 * k), (ua * k, v0 * k)])
    if curtain and rng.random() < .45:  # 拉了一半的窗帘，在玻璃后面看得见的样子
        a = s0 + w + (s1 - s0 - 2 * w) * rng.uniform(0, .5)
        F.face("DormCurtain" if rng.random() < .6 else "Curtain", a, min(a + (s1 - s0) * rng.uniform(.25, .5), s1 - w), z0 + w, z1 - w, o - .024)
    F.box("Alu", s0, s1, o - .05, o + .02, z0, z0 + w, "bu", b), F.box("Alu", s0, s1, o - .05, o + .02, z1 - w, z1, "bt", b)
    for j in range(nx + 1):
        c = s0 + (s1 - s0) * j / nx
        p, q = (c, c + w) if j == 0 else (c - w, c) if j == nx else (c - w / 2, c + w / 2)
        F.box("Alu", p, q, o - .05, o + .025, z0 + w, z1 - w, "btu", b)
    zt = z0 + (z1 - z0) * tr if tr else z1 - w
    if tr:
        F.box("Alu", s0 + w, s1 - w, o - .05, o + .022, zt - w / 2, zt + w / 2, "blr", b)
    if rng.random() < .35 and not bars:  # 开着的扇
        pw = (s1 - s0) / nx
        g, a = (pw - w) * rng.uniform(.35, 1), s0 + (0 if rng.random() < .5 else (nx - 1) * pw) + w / 2
        F.face("Dark", a, a + g, z0 + w, zt - w / 2, o - .012)
    if bars:
        for c in np.arange(s0 + .10, s1 - .04, .115):
            F.box("Steel", c - .008, c + .008, o + .05, o + .066, z0, z1, "btu", 0)
        for z in np.linspace(z0 + .1, z1 - .1, 4):
            F.box("Steel", s0, s1, o + .045, o + .07, z - .011, z + .011, "blr", 0)


def casing(F, h, sill=True):
    """窗套：上面一条平板，下面挑出来的窗台（P0008）。"""
    a, b, c, d = h
    F.box(W, a - .10, b + .10, -.02, .055, d + .0, d + .15, "b", .008)
    if sill:
        F.box(W, a - .13, b + .13, -.02, .095, c - .16, c, "b", .010)


def ac(F, s, z, lo):
    """空调外机：旧新不一，支架、管子、接水管；有几台外壳发黄。"""
    b = None if lo else 0
    s, z = s + rng.normal(0, .05), z + rng.normal(0, .05)
    mat = "AcOld" if rng.random() < .4 else "PaintWhite"
    F.box(mat, s - .40, s + .40, .10, .40, z, z + .55, "f", b)
    F.face("AC", s - .40, s + .40, z, z + .55, .40, [(0, 1), (1, 1), (1, 0), (0, 0)])
    for d in (-.28, .28):
        F.box("Rust" if rng.random() < .5 else "Steel", s + d - .018, s + d + .018, 0, .42, z - .045, z, "b", 0)
        F.box("Rust", s + d - .015, s + d + .015, 0, .03, z - .30, z, "b", 0)
    sg = rng.choice((-1, 1))
    F.m.tube("PipeWrap", [F.pt(s + sg * .42, .25, z + .18), F.pt(s + sg * .50, .12, z + .10), F.pt(s + sg * .52, .04, z + .45), F.pt(s + sg * .52, .035, z + .95), F.pt(s + sg * .50, -.05, z + 1.02)], .024, 6)
    if rng.random() < .6:  # 滴水管
        F.m.tube("PaintWhite", [F.pt(s - sg * .2, .30, z), F.pt(s - sg * .24, .16, z - .3), F.pt(s - sg * .22, .05, z - rng.uniform(.6, 1.8))], .008, 5)
    ag.run(F, rng, "DormCreamD", s + rng.uniform(-.25, .25), z - .02, rng.uniform(.06, .2), rng.uniform(.4, 1.0), .0100)


def pipe(F, s, z0, z1, mat="PaintWhite", r=.052, o=.085):
    p = F.pt(s, o, 0)
    F.m.cyl(mat, p[0], p[1], r, z0, z1, n=10)
    for z in np.arange(z0 + rng.uniform(.3, .9), z1, 1.75):
        F.m.cyl("Rust" if rng.random() < .4 else mat, p[0], p[1], r + .012, z, z + .05, n=10, cap=True)


CLOTHES = ("UniBlue", "UniBlue", "UniBlue", "UniNavy", "PaintWhite", "Dark", "ClothRed", "ClothGrey", "ClothKhaki", "ClothPink")


def laundry(F, s0, s1, z, o, n):
    """一根晾衣杆，挂着校服、毛巾、床单。衣服是带袖子的薄片，微微鼓起。"""
    F.m.tube("Steel", [F.pt(s0, o, z), F.pt(s1, o, z)], .012, 6)
    s = s0 + rng.uniform(.1, .3)
    while s < s1 - .3 and n > 0:
        mat, w, L = CLOTHES[int(rng.integers(len(CLOTHES)))], rng.uniform(.34, .62), rng.uniform(.55, .95)
        t, q = rng.uniform(0, 6), o + rng.uniform(-.02, .02)
        if s + w > s1:
            break
        U, V = np.linspace(0, 1, 7), np.linspace(0, 1, 6)
        P = np.array([[F.pt(s + w * (u + .08 * (v - .3) * (u - .5)), q + .045 * v * math.sin(u * 7 + t) + .03 * math.sin(v * 3 + t), z - .02 - L * v) for u in U] for v in V], float)
        nr = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
        nr /= np.linalg.norm(nr, axis=2)[..., None] + 1e-9
        uv = np.dstack(np.meshgrid(U * w, V * L))
        F.m.grid(mat, P, nr, uv), F.m.grid(mat, P - nr * .003, -nr, uv)
        if rng.random() < .55 and L < .85:  # 袖子
            for e in (0, 1):
                a = np.array(F.pt(s + w * e, q, z - .05)); d = np.array(F.vec(.16 if e else -.16, .02, 0)) + [0, 0, -.42]
                k = np.array(F.vec(0, 1, 0)); u = np.array([0, 0, -.17])
                for sg in (1, -1):
                    F.m.quad(mat, a + k * .002 * sg, a + d + k * .002 * sg, a + d + u * .7 + np.array(F.vec(-.05 if e else .05, 0, 0)) + k * .002 * sg, a + u + k * .002 * sg, k * sg)
        s += w + rng.uniform(.03, .22)
        n -= 1


def wall(F, L, mat, H, z1=ZT, lo=0.0, s0=0.0, d=None, bare="Mortar", k=1.0, depth=.13):
    """一面墙：开洞、压顶、线脚、做旧。"""
    F.wall(mat, s0, L, lo, z1, H, depth)
    ag.weather(F, rng, s0, L, max(lo, .02), z1 - .02, H, 0, d or mat + "D", mat + "N", bare, k * .5)
    if z1 > ZR:
        bands(F, s0, L)


def rooms(F, L, n, lo_f=0, side=1, w=2.0, h=1.95, sill=.85, d=None, p_ac=.93, mat=W):
    """n 个房间：每间一扇窗，窗边一台空调。返回洞口。"""
    bw, H = L / n, []
    for f in range(lo_f, NF):
        for i in range(n):
            c = bw * (i + .5) + side * .36
            H.append((c - w / 2, c + w / 2, Z0 + f * FH + sill, Z0 + f * FH + sill + h))
    return H, [(c, p_ac) for c in ()]


def dress(F, H, nx, side=1, p_ac=.9, bars0=True, cl=.10):
    for a, b, c, d in H:
        f = int((c - Z0) // FH)
        win(F, a, b, c, d, -.085, f < 2, nx, bars=bars0 and f == 0 and rng.random() < .85)
        casing(F, (a, b, c, d))
        if p_ac and rng.random() < p_ac:
            ac(F, a - .62 if side > 0 else b + .62, c - .12 + rng.uniform(-.05, .15), f < 2)
        if f and rng.random() < cl:  # 窗外伸出去的晾衣架
            z = c + .15
            for s in (a + .15, b - .15):
                F.m.tube("Steel", [F.pt(s, 0, z), F.pt(s, .62, z + .05)], .010, 5)
            for o in (.3, .58):
                laundry(F, a + .1, b - .1, z + .04, o, int(rng.integers(0, 3)))


def loggia(F, L, deep=1.45):
    """凹阳台：一层一格，栏板、洗手台、门连窗、晾着衣服；有几户自己封了铝合金窗。"""
    a, b = .35, L - .35
    H = [(a, b, Z0 + f * FH + (1.05 if f else .0), Z0 + f * FH + FH - .325) for f in range(NF)]
    F.wall(W, 0, L, 0, ZT, H, .18)
    ag.weather(F, rng, 0, L, .02, ZT - .02, H, 0, "DormCreamD", "DormCreamN", "Mortar", 1.1)
    bands(F, 0, L)
    P, q = F.pt, F.m.quad
    for f, (_, _, c, d) in enumerate(H):
        z = Z0 + f * FH
        e = d + .1
        q("Mortar", P(a, -.18, z), P(b, -.18, z), P(b, -deep, z), P(a, -deep, z), (0, 0, 1))
        q("DormCreamN", P(a, -.18, e), P(b, -.18, e), P(b, -deep, e), P(a, -deep, e), (0, 0, -1))
        for s, sg in ((a, 1), (b, -1)):
            q("DormCreamN", P(s, -.18, z), P(s, -deep, z), P(s, -deep, e), P(s, -.18, e), F.vec(sg, 0, 0))
        q("DormCreamN", P(a, -.18, z), P(b, -.18, z), P(b, -.18, c), P(a, -.18, c), F.vec(0, -1, 0))
        G2 = Frame(F.m, P(0, -deep, 0)[:2], F.a, F.o)
        dr, wn = (a + .3, a + 1.2, z + .02, z + 2.45), (a + 1.45, min(b - .3, a + 3.3), z + .95, z + 2.45)
        G2.wall("DormCreamN", a, b, z, e, [dr, wn], .1)
        G2.face("DoorRed" if rng.random() < .4 else "DoorCream", *dr, -.07), G2.box("DoorGrey", dr[0], dr[1], -.09, -.02, dr[3] - .05, dr[3], "b", 0)
        win(G2, *wn, -.06, False, 2)
        F.box("Alu", a, b, -.12, -.05, c + .10, c + .15, "b", 0)
        for s in np.arange(a + .3, b, 1.05):
            F.box("Alu", s - .02, s + .02, -.11, -.06, c, c + .10, "tu", 0)
        if f and rng.random() < .28:   # 封了窗的
            win(F, a, b, c, d, -.10, f < 2, 4, .66)
        else:
            for o in (-.42, -.85):
                laundry(F, a + .12, b - .12, d - .12, o, int(rng.integers(1, 6)))
            if rng.random() < .6:  # 盆、桶
                p = P(rng.uniform(a + .4, b - .4), -.75, 0)
                m.cyl(("UniBlue", "ClothRed", "ClothPink")[int(rng.integers(3))], p[0], p[1], .17, z, z + .17, r1=.22, n=16)
        if f == 0:
            for s in np.arange(a + .12, b, .13):
                F.box("Steel", s - .009, s + .009, -.12, -.10, c, d, "btu", 0)
            for zz in (c + .9, c + 1.9):
                F.box("Steel", a, b, -.125, -.095, zz - .012, zz + .012, "blr", 0)


def slim(F, L, lit):
    """山墙边上凸出来的楼梯塔：一层两扇横的小窗（P0007），底下是侧门、扶手台阶和牌子。"""
    c, H = L / 2, []
    for f in range(NF):
        z = Z0 + f * FH
        H += [(c - .52, c + .52, z + .75, z + 1.30), (c - .52, c + .52, z + 2.25, z + 2.80)]
    if lit:
        H = H[2:]
        H.append((c - .5, c + .5, Z0, Z0 + 2.3))
    wall(F, L, W, H, ZT - .55, k=.9)
    for h in H:
        if h[3] - h[2] > 1:
            F.box("DoorGrey", h[0], h[1], -.12, -.05, h[2], h[3], "b"), F.box("Steel", h[1] - .16, h[1] - .12, -.05, 0, h[2] + 1.0, h[2] + 1.15, "b"), F.face("Dark", h[0] + .2, h[1] - .2, h[3] - .6, h[3] - .25, -.045)
        else:
            win(F, *h, -.085, h[2] < 6, 2, 0, bars=h[2] < 3, curtain=False), casing(F, h)


def gable(F, L, k=1.0, pipes=True):
    """山墙：粗喷灰，灰一些；两边留一条平的包角；根部一溜管子。"""
    F.wall(G, .28, L, 0, ZT, (), .1), F.face(W, 0, .28, 0, ZT, 0)
    ag.weather(F, rng, .28, L, .02, ZT - .02, (), 0, "DormGableD", "DormGableN", "Mortar", .7 * k)
    bands(F, 0, L)
    if pipes and L > 4:  # 包着铝皮的热水管，在一层顶上横着走，再拐上去（P0007、P0008）
        z, o = 3.72 + rng.uniform(-.1, .1), .20
        s0, s1 = .5, L - .4
        F.m.tube("PipeFoil", [F.pt(s0, .02, z - 2.9), F.pt(s0, o, z - 2.8), F.pt(s0, o, z - .15), F.pt(s0 + .15, o, z), F.pt(s1, o, z + .05)], .11, 12)
        for s in np.arange(s0 + .6, s1, 1.6):
            F.box("Rust", s - .02, s + .02, 0, .33, z - .15, z - .11, "b", 0)
        F.m.tube("Rust", [F.pt(s1 - .3, .06, .3), F.pt(s1 - .3, .06, z + 1.6)], .02, 6)
    pipe(F, L - .16, .1, ZT)


def base(F, s0, s1, h=.74):
    """墙根一圈灰色仿石瓷砖（6 号楼门前看得清）。"""
    if s1 - s0 > .1:
        F.box("DormBase", s0, s1, -.02, .016, -.1, h, "b", 0), F.box("DormCreamD", s0, s1, -.02, .022, h, h + .02, "b", 0)


def west_front(north, no="", name="", duct=False):
    """西头山墙。从北往南：一条带窗的墙、凸出的楼梯塔（高出屋面）、凹进去的一条（窗，下面是大门）、整片山墙。"""
    v0, v1, v2, tw, rc, up = 4.4, 6.3, 9.0, -.95, .85, 1.95
    # 北头一条：每层一扇窗，底层带铁栏
    F, L = edge((0, north), (0, v2))
    H = [(L / 2 - .52, L / 2 + .52, Z0 + FH * f + .80, Z0 + FH * f + 2.55) for f in range(NF)]
    wall(F, L, W, H, k=.8), cap(F, L), dress(F, H, 2, p_ac=0, cl=0), base(F, 0, L), pipe(F, .22, .1, ZT)
    # 楼梯塔
    F, L = edge((tw, v2), (tw, v1))
    c = L / 2
    H = [(c - .56, c + .56, Z0 + FH * f + z, Z0 + FH * f + z + .52) for f in range(1 if no == "2" else 0, NF) for z in (.62, 2.18)] + [(c - .56, c + .56, ZR + .35, ZR + .87), (c - .56, c + .56, ZR + 1.75, ZR + 2.27)]
    F.wall(W, 0, L, 0, ZT + up, H, .13), bands(F, 0, L), base(F, 0, L), cap(F, L, ZT + up)
    ag.weather(F, rng, 0, L, .02, ZT + up - .02, H, 0, "DormCreamD", "DormCreamN", "Mortar", .55)
    for h in H:
        win(F, *h, -.085, False, 2, 0, bars=h[2] < 3.2, curtain=False), casing(F, h)
    E, l = edge((0, v2), (tw, v2))                       # 塔的北侧
    E.face(W, 0, l, 0, ZT + up, 0), bands(E, 0, l), cap(E, l, ZT + up), base(E, 0, l), ag.weather(E, rng, 0, l, .02, ZT, (), 0, "DormCreamD", None, "Mortar", .5)
    E, l = edge((tw, v1), (rc, v1))                      # 塔的南侧，一直到凹进去的墙
    E.face(W, 0, l, 0, ZT + up, 0), bands(E, 0, l), cap(E, l, ZT + up), base(E, 0, l, .60), ag.weather(E, rng, 0, l, .02, ZT, (), 0, "DormCreamD", None, "Mortar", .5)
    # 塔顶的盒子往里伸四米半，墙头高出屋面，一侧有铁爬梯
    bx = 4.6
    for a, b in (((rc, v1), (bx, v1)), ((bx, v1), (bx, v2)), ((bx, v2), (0, v2))):
        E, l = edge(a, b)
        E.face(W, 0, l, ZR, ZT + up, 0), cap(E, l, ZT + up), ag.weather(E, rng, 0, l, ZR, ZT + up - .05, (), 0, "DormCreamD", None, "Mortar", 1.3, foot=False)
        if a == (rc, v1):
            for z in np.arange(ZR + .5, ZT + up, .30):
                E.m.tube("Rust", [E.pt(l - .9, .0, z), E.pt(l - .9, .16, z), E.pt(l - .5, .16, z), E.pt(l - .5, .0, z)], .010, 5)
    m.quad("DormRoof", (X + v1, Y + tw, ZT + up - .75), (X + v2, Y + tw, ZT + up - .75), (X + v2, Y + bx, ZT + up - .75), (X + v1, Y + bx, ZT + up - .75), (0, 0, 1))
    for a, b in (((tw, v1), (bx, v1)), ((bx, v1), (bx, v2)), ((bx, v2), (tw, v2)), ((tw, v2), (tw, v1))):
        E, l = edge(a, b)
        E.m.quad("DormCreamD", E.pt(0, -.2, ZT + up - .75), E.pt(l, -.2, ZT + up - .75), E.pt(l, -.2, ZT + up), E.pt(0, -.2, ZT + up), E.vec(0, -1, 0))
    # 凹进去的一条
    F, L = edge((rc, v1), (rc, v0))
    c, zd = L / 2, .62
    door = (c - .80, c + .80, zd, zd + 2.25)
    H = [(c - .52, c + .52, Z0 + FH * f + .80, Z0 + FH * f + 2.55) for f in range(1, NF)]
    wall(F, L, W, H + [door], k=.8), cap(F, L), dress(F, H, 2, p_ac=0, cl=0)
    E, l = edge((rc, v0), (0, v0))                       # 大山墙的北侧面
    E.face(W, 0, l, 0, ZT, 0), bands(E, 0, l), cap(E, l), ag.weather(E, rng, 0, l, .02, ZT, (), 0, "DormCreamD", None, "Mortar", .5)
    entrance(F, L, door, no)
    # 整片山墙
    F, L = edge((0, v0), (0, 0))
    gable(F, L, .9, duct), cap(F, L), base(F, 0, L)
    F.box("AluPanel", .55, 2.75, .02, .06, 1.45, 2.50, "b", .01), F.face("Notice", .62, 2.68, 1.50, 2.45, .066, [(0, 1), (1, 1), (1, 0), (0, 0)])
    F.box("SignBlue", .10, .42, .02, .035, 2.0, 2.45, "b", 0), F.face("SignText", .13, .39, 2.05, 2.40, .038, [(0, 1), (1, 1), (1, 0), (0, 0)])
    if name:
        for i, ch in enumerate(name):
            lt.put(F, "Gold", ch, L / 2 - .1, 15.4 - 1.75 * i, 1.45, .10, .07, "STKAITI.TTF")
            for d in (-.4, .4):
                q = F.pt(L / 2 - .1 + d, 0, 15.4 - 1.75 * i)
                m.tube("SteelGrey", [q, F.pt(L / 2 - .1 + d, .10, 15.4 - 1.75 * i)], .012, 5)
        ag.damp(F, rng, "DormCreamD", L / 2 - .1, 11.0, .5, .003, 1.4)
    if no == "2":                                          # 2 号楼楼梯塔底下贴着一大幅蓝画
        F, L = edge((tw, v2), (tw, v1))
        F.box("SignBlue", .12, L - .12, .004, .012, .85, 3.35, "b", 0)
        lt.line(F, "PaintWhite", "文明健康", .55, 1.95, 2.85, .34, o=.012, thick=.003, font="msyhbd.ttc"), lt.line(F, "PaintWhite", "有你有我", .55, 1.95, 2.42, .34, o=.012, thick=.003, font="msyhbd.ttc")


def entrance(F, L, door, no):
    """大门：米黄门套、玻璃双开门、红底白字楼号；带栏板的雨篷；四级台阶贴蓝标语，两边弧形挡墙，旁边不锈钢坡道。"""
    a, b, z0, z1 = door
    c = (a + b) / 2
    for s0, s1 in ((a - .17, a), (b, b + .17)):
        F.box("DoorCream", s0, s1, -.10, .05, z0, z1 + .42, "bu", .01)
    F.box("DoorCream", a, b, -.10, .05, z1, z1 + .42, "b", 0)
    if no:
        F.box("SignRed", a + .02, b - .02, .05, .085, z1 + .05, z1 + .40, "b", .004), lt.line(F, "PaintWhite", no + "号楼", c - .44, c + .44, z1 + .215, .27, o=.086, thick=.004, font="msyhbd.ttc")
    F.face("Dark", a, b, z0, z1, -.5)
    for i in range(2):
        s0, s1 = a + (b - a) * i / 2 + .02, a + (b - a) * (i + 1) / 2 - .02
        F.face("GlassTeal", s0 + .06, s1 - .06, z0 + .10, z1 - .06, -.075)
        F.box("Alu", s0, s0 + .06, -.10, -.05, z0, z1, "btu", .004), F.box("Alu", s1 - .06, s1, -.10, -.05, z0, z1, "btu", .004), F.box("Alu", s0, s1, -.10, -.05, z0, z0 + .10, "b", .004), F.box("Alu", s0, s1, -.10, -.05, z1 - .06, z1, "b", .004)
        F.box("SignBlue", s0 + .12, s1 - .12, -.074, -.071, z1 - .30, z1 - .18, "b", 0)
        k = (s0 + s1) / 2
        F.box("Red", k - .13, k + .13, -.074, -.071, z0 + 1.02, z0 + 1.30, "b", 0), F.box("PaintWhite", k - .10, k + .10, -.0705, -.070, z0 + 1.05, z0 + 1.27, "b", 0)
        h = s1 - .11 if i == 0 else s0 + .11
        m.tube("Steel", [F.pt(h, -.05, z0 + .85), F.pt(h, -.01, z0 + .87), F.pt(h, -.01, z0 + 1.28), F.pt(h, -.05, z0 + 1.30)], .014, 7)
    # 雨篷：底板和一圈实心栏板，栏板上原来有字，掉得只剩印子
    s0, s1, o1, u0, u1 = c - 1.35, c + 1.62, 2.35, 3.28, 4.42
    F.box(W, s0 + .12, s1 - .12, .0, o1 - .12, u0 - .16, u0, "b", .012), F.box(W, s0, s1, .0, o1, u0, u1, "b", .014)
    m.quad("DormRoof", F.pt(s0 + .12, .05, u1 + .012), F.pt(s1 - .12, .05, u1 + .012), F.pt(s1 - .12, o1 - .12, u1 + .012), F.pt(s0 + .12, o1 - .12, u1 + .012), (0, 0, 1))
    G = Frame(m, F.pt(0, o1, 0)[:2], F.a, F.o)
    ag.weather(G, rng, s0, s1, u0 + .02, u1 - .02, (), 0, "DormCreamD", None, "Mortar", 1.2, foot=False)
    if no:
        lt.line(G, "DormPink", no + "-1", c - .25, c + .30, (u0 + u1) / 2, .36, o=.003, thick=.004, font="msyh.ttc")
    p = F.pt(c, 1.1, 0)
    m.cyl("Lamp", p[0], p[1], .13, u0 - .23, u0 - .16, n=14, cap=True)
    # 平台和台阶
    n, oo = 4, 2.05
    r, tr = z0 / n, .31
    F.box("StepGrey", a - .10, b + .35, -.1, oo, -.1, z0, "b", .012)
    for i in range(1, n):
        F.box("StepGrey", a - .10, b + .35, oo, oo + tr * i, -.1, z0 - r * i, "b", .012)
    T = ("健康生活每一天", "让城市更文明", "共享文明之旅")
    for i in range(3):
        o = oo + tr * i + .001
        zz = z0 - r * (i + .5)
        F.box("SignBlue", a + .10, b + .18, o - .001, o + .003, zz - r * .40, zz + r * .40, "b", 0)
        lt.line(F, "PaintWhite", T[i], a + .36, b - .02, zz, .092, o=o + .003, thick=.001, font="msyhbd.ttc")
    ln = oo + tr * n
    for q, sg in ((a - .10, -1),):                         # 北边的弧形挡墙：前低后高，往外撇
        t = np.linspace(0, 1, 13)
        O, Z, S = .2 + (ln - .1) * t, z0 + .30 - (z0 + .08) * np.clip((t - .30) / .70, 0, 1) ** 1.4, q + sg * (.02 + .34 * np.clip((t - .55) / .45, 0, 1) ** 2)
        for k in range(12):
            A = [(S[k], O[k]), (S[k + 1], O[k + 1]), (S[k + 1] + sg * .16, O[k + 1]), (S[k] + sg * .16, O[k])]
            z_ = [Z[k], Z[k + 1], Z[k + 1], Z[k]]
            m.quad("Curb", *[F.pt(*u, w) for u, w in zip(A, z_)], (0, 0, 1))
            for i, j, d in ((0, 1, -sg), (3, 2, sg)):
                m.quad("Curb", F.pt(*A[i], -.1), F.pt(*A[j], -.1), F.pt(*A[j], z_[j]), F.pt(*A[i], z_[i]), F.vec(d, 0, 0))
        m.quad("Curb", F.pt(S[-1], O[-1], -.1), F.pt(S[-1] + sg * .16, O[-1], -.1), F.pt(S[-1] + sg * .16, O[-1], Z[-1]), F.pt(S[-1], O[-1], Z[-1]), F.vec(0, 1, 0))
    # 坡道：平台南边顺着往外下去，两边不锈钢扶手
    s0, s1, o0, o1 = b + .37, b + 1.42, oo - .35, oo + 3.15
    P = F.pt
    m.quad("SteelWhite", P(s0, o0, z0 - .01), P(s1, o0, z0 - .01), P(s1, o1, .085), P(s0, o1, .085), (0, 0, 1))
    m.quad("OldConcrete", P(s0, o1, -.1), P(s1, o1, -.1), P(s1, o1, .085), P(s0, o1, .085), F.vec(0, 1, 0))
    for s, d in ((s0, -1), (s1, 1)):
        m.quad("OldConcrete", P(s, o0, -.1), P(s, o1, -.1), P(s, o1, .085), P(s, o0, z0 - .01), F.vec(d, 0, 0))
        zz = lambda o: z0 + (.085 - z0) * np.clip((o - o0) / (o1 - o0), 0, 1)  # noqa: E731
        for h in (.45, .88):
            m.tube("Steel", [P(s, o0 - .05, zz(o0) + h), P(s, o0 + .3, zz(o0 + .3) + h), P(s, o1 - .1, zz(o1 - .1) + h), P(s, o1 + .10, zz(o1) + h - .02)], .019, 8)
        for o in (o0, o0 + 1.15, o0 + 2.3, o1 - .06):
            q = P(s, o, 0)
            m.cyl("Steel", q[0], q[1], .021, zz(o) - .02, zz(o) + .90, n=9, cap=True)
    F.box("StepGrey", b + .35, b + 1.42, -.1, o0, -.1, z0 - .008, "b", .01)


def roof_things(x0, y0, W_, D, seed_tank=True):
    """屋顶：水箱、太阳能、排气管、爬梯、女儿墙里的杂物。"""
    if rng.random() < .35:
        x, y = x0 + D * .72, y0 + rng.uniform(4, W_ - 4)
        m.cyl("TankSteel", x, y, 1.05, ZR + .9, ZR + 2.7, n=32, cap=True), m.cyl("TankSteel", x, y, 1.05, ZR + 2.7, ZR + 2.95, r1=.15, n=32, cap=True)
        for z in np.arange(ZR + 1.1, ZR + 2.7, .24):
            m.cyl("SteelGrey", x, y, 1.07, z, z + .02, n=32)
        for a in range(4):
            m.cyl("Rust", x + .8 * math.cos(a * 1.57 + .8), y + .8 * math.sin(a * 1.57 + .8), .05, ZR, ZR + .9, n=6)
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    for i in range(4 if W_ > 25 else 2):                # 一排白色方通气柱，戴着小帽子（7193… 航拍屋顶）
        x, y = x0 + D * .48 + rng.normal(0, .05), y0 + W_ * (i + .9) / (4.8 if W_ > 25 else 2.8)
        F.box("PaintWhite", x - .14, x + .14, y - .14, y + .14, ZR, ZR + 1.05, "u", .01), F.box("Dark", x - .11, x + .11, y - .11, y + .11, ZR + 1.05, ZR + 1.14, "", 0), F.box("PaintWhite", x - .19, x + .19, y - .19, y + .19, ZR + 1.14, ZR + 1.21, "", .008)
    for _ in range(int(D * W_ / 26)):                    # 屋面：积水印、补过的、裂的
        x, y = x0 + rng.uniform(3.4, D - 1.4), y0 + rng.uniform(1.5, W_ - 1.5)
        k = int(rng.integers(3))
        ag.stain(m, rng, ("AsphaltPatch", "Silt", "OldConcreteD")[k], x, y, rng.uniform(.4, 1.3), ZR + .0045 + .004 * k, rng.uniform(.3, .8), rng.uniform(0, 3))
    for i in range(0):   # 太阳能热水器（航拍里宿舍屋顶没有）：一排真空管加白桶
        x, y = x0 + D * .45 + rng.uniform(-.4, .4), y0 + 6 + i * 3.1
        for j in range(16):
            m.tube("Dark", [(x - 1.3, y + j * .11, ZR + .35), (x, y + j * .11, ZR + 1.55)], .028, 5)
        m.tube("PaintWhite", [(x + .1, y - .15, ZR + 1.7), (x + .1, y + 1.9, ZR + 1.7)], .23, 14)
        for q in (y, y + 1.7):
            m.tube("Steel", [(x + .2, q, ZR), (x + .15, q, ZR + 1.6)], .02, 5), m.tube("Steel", [(x - 1.4, q, ZR), (x - 1.3, q, ZR + .4)], .02, 5)


def slab_roof(pts, z=ZR):
    """屋面：一条条防水卷材，接缝压着沥青。pts 是顺次的 (x, y) 矩形列表。"""
    for x0, x1, y0, y1 in pts:
        m.quad("DormRoof", (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), (0, 0, 1))


def cap(F, L, z=ZT, w=.22, o=.05):
    F.box(W, -.03, L + .03, -w, o, z, z + .10, "", .015)
    F.m.quad("DormCreamD", F.pt(0, -w + .02, ZR), F.pt(L, -w + .02, ZR), F.pt(L, -w + .02, z), F.pt(0, -w + .02, z), F.vec(0, -1, 0))


def edge(a, b):
    """从 a 到 b（(东, 北)），外侧在右手边。"""
    d = np.subtract(b, a).astype(float)
    L = float(np.hypot(*d))
    d /= L
    return Frame(m, (X + a[1], Y + a[0]), (d[1], d[0]), (-d[0], d[1])), L


X = Y = 0.0


def dorm(x, y, W_, D, seed, west=True, east=True, half=None, no="", name="", duct=False, glazed=False):
    """一栋。(x, y) 是西南角，W_ 东西长，D 南北深。half='W'/'E' 是只有半栋的（东头那组）。"""
    global X, Y, rng
    X, Y, rng = x, y, np.random.default_rng(seed)
    meshkit.BEVEL = .012
    ag_side = 1
    a, b, c = 8.2, 5.4, W_ / 2 - 13.6      # 外段、阳台段、中间一半
    s1, s2 = 1.1, 3.0                        # 每段往里退
    north = D
    # 南面，从西往东；外侧朝南
    if half:
        L = W_
        cuts = [(0, 8.2, 0, "A"), (8.2, 13.0, s1, "B"), (13.0, L, s1 if L < 17 else s2, "A2")]
    else:
        cuts = [(0, a, 0, "A"), (a, a + b, s1, "B"), (a + b, W_ - a - b, s2, "S"), (W_ - a - b, W_ - a, s1, "B"), (W_ - a, W_, 0, "A")]
    roof, prev = [], None
    for u0, u1, v, kind in cuts:
        # edge 的外侧在右手边：往东走，右手是南
        F, L = edge((u0, v), (u1, v))
        if prev is not None and prev != v:  # 侧面的小转角
            lo_, hi_ = sorted((prev, v))
            R, l = edge((u0, prev), (u0, v))
            R.face(W, 0, l, 0, ZT, 0), bands(R, 0, l), cap(R, l)
        if kind == "B":
            loggia(F, L)
        elif kind == "S":                             # 中间也是一格格阳台（全校俯拍 4y8qta）
            loggia(F, L)
        else:
            n = max(1, round(L / 4.0))
            H, _ = rooms(F, L, n)
            wall(F, L, W, H), dress(F, H, 3 if L / n > 3.6 else 2)
        cap(F, L)
        if u0 == 0 and west:      # 西头大门上面凹进去的一条不能铺屋面
            roof += [(X + v, X + 4.4, Y, Y + .85), (X + 6.3, X + north, Y, Y + .85), (X + v, X + north, Y + .85, Y + u1)]
        else:
            roof.append((X + v, X + north, Y + u0, Y + u1))
        prev = v
    slab_roof(roof)
    # 北面：两头各一个楼梯塔，中间是一排窗和立管
    F, L = edge((W_, north), (0, north))
    n = max(3, round(L / 3.35))
    H, _ = rooms(F, L, n, w=1.5, h=1.75, sill=.95, side=-1)
    if False:   # 北面底层正中也有个门（照片里没看到，不做）
        i = n // 2
        H = [h for h in H if not (h[2] < 2 and abs((h[0] + h[1]) / 2 - L * (i + .5) / n) < 1.2)] + [(L * (i + .5) / n - .75, L * (i + .5) / n + .75, Z0, Z0 + 2.4)]
    rib = []
    if glazed:                                          # 最北一排朝荷塘的一面，中间是每层一长条玻璃窗（俯拍 bjgdd6）
        g0, g1 = L * .30, L * .71
        H = [h for h in H if h[1] < g0 - .1 or h[0] > g1 + .1]
        rib = [(g0, g1, Z0 + FH * f + .98, Z0 + FH * f + 2.80) for f in range(NF)]
    wall(F, L, W, H + rib), cap(F, L), base(F, 0, L)
    for h in rib:
        win(F, *h, -.085, h[2] < 5, 13, .66, curtain=False), casing(F, h)
        for _ in range(3):
            q = rng.uniform(h[0] + .5, h[1] - 1.5)
            F.face("DormCurtain" if rng.random() < .5 else "Curtain", q, q + rng.uniform(.6, 1.2), h[2] + .06, h[3] - .06, -.105)
    dress(F, [h for h in H if h[2] > .6], 2, -1, p_ac=.5, cl=.06)
    for h in H:
        if h[2] < .6:
            F.box("DoorGrey", h[0], h[1], -.12, -.05, h[2], h[3], "b"), F.box(W, h[0] - .5, h[1] + .5, 0, 1.1, h[3] + .25, h[3] + .40, "b"), F.box("StepBeige", h[0] - .3, h[1] + .3, 0, 1.1, 0, Z0 - .05, "bu")
    for i in range(1, n, 2):
        pipe(F, L * i / n, .05, ZT - .2, "PaintWhite" if rng.random() < .6 else "PipeGrey", .055 if rng.random() < .6 else .04)
    if west:
        west_front(north, no, name, duct)
        E, l = edge((0, 4.4), (0, 0))
        for row in range(2):                              # 墙根一溜暖瓶（2 号楼门前、V0001:512）
            for q in np.arange(1.1, l - .3, .15):
                if rng.random() < .55:
                    p = E.pt(q + rng.normal(0, .02), .55 + row * .17 + rng.normal(0, .02), 0)
                    c_ = ("ClothRed", "UniBlue", "ClothPink", "FlaskGreen", "Steel")[int(rng.integers(5))]
                    m.cyl(c_, p[0], p[1], .062, .02, .30, n=10), m.cyl(c_, p[0], p[1], .062, .30, .355, r1=.028, n=10), m.cyl("Cream", p[0], p[1], .030, .355, .40, n=8, cap=True)
    if east:
        F, L = edge((W_, 0), (W_, north))
        H = [(L / 2 - .5, L / 2 + .5, Z0 + FH * f + k, Z0 + FH * f + k + .55) for f in range(NF) for k in (.75, 2.25)]
        F.wall(G, 0, L, 0, ZT, H, .13), bands(F, 0, L), cap(F, L), base(F, 0, L), pipe(F, L - .25, .1, ZT)
        ag.weather(F, rng, 0, L, .02, ZT - .02, H, 0, "DormGableD", "DormGableN", "Mortar", .7)
        for h in H:
            win(F, *h, -.085, False, 2, 0, bars=h[2] < 3.2, curtain=False), casing(F, h)
    if not half:      # 靠东头的第二个楼梯间，贴着北边出屋面；蓝铁门、小雨篷、铁爬梯（航拍屋顶）
        u0, u1, v0, z1 = W_ * .70, W_ * .70 + 3.3, north - 4.7, ZT + 1.55
        for a, b in (((u0, north), (u0, v0)), ((u0, v0), (u1, v0)), ((u1, v0), (u1, north)), ((u1, north), (u0, north))):
            E, l = edge(a, b)
            E.face(W, 0, l, ZR if a[1] != north or b[1] != north else ZT - .1, z1, 0), cap(E, l, z1), ag.weather(E, rng, 0, l, ZT, z1 - .05, (), 0, "DormCreamD", None, "Mortar", 1.2, foot=False)
        m.quad("DormRoof", (X + v0, Y + u0, z1 - .4), (X + north, Y + u0, z1 - .4), (X + north, Y + u1, z1 - .4), (X + v0, Y + u1, z1 - .4), (0, 0, 1))
        E, l = edge((u0, north), (u0, v0))
        E.box("Blue", l - 1.55, l - .65, -.02, .025, ZR + .12, ZR + 2.1, "b"), E.box(W, l - 1.85, l - .35, 0, .7, ZR + 2.22, ZR + 2.34, "b")
        for z in np.arange(ZR + .5, z1, .30):
            E.m.tube("Rust", [E.pt(.5, 0, z), E.pt(.5, .16, z), E.pt(.9, .16, z), E.pt(.9, 0, z)], .010, 5)
    roof_things(X, Y, W_, D)
    # 散水：贴墙一圈水泥，裂了几处
    for p, q in (((-.0, 0), (W_, 0)), ((W_, 0), (W_, north)), ((W_, north), (0, north)), ((0, north), (0, 0))):
        F, L = edge(p, q)
        F.box("Mortar", -.6, L + .6, -3.2 if p[1] == 0 and q[1] == 0 else 0, .75, -.2, .045, "bu", .01)
        for s in np.arange(1, L, rng.uniform(2.6, 3.6)):
            F.box("Tar", s, s + .012, .02, .74, .03, .0465, "bu", 0)
        for s in np.arange(.4, L - .4, .9):
            if rng.random() < .5:
                q_ = F.pt(s + rng.uniform(-.3, .3), .72, 0)
                PLANT.append((q_[0], q_[1]))


def long_wing(x, y, W_, D, seed):
    """东头那组南北向的一段：朝院子（西）是外走廊，朝东是窗。"""
    global X, Y, rng
    X, Y, rng = x, y, np.random.default_rng(seed)
    F, L = edge((0, D), (0, 0))   # 西面
    n = round(L / 3.8)
    H, _ = rooms(F, L, n)
    wall(F, L, W, H), dress(F, H, 3), cap(F, L)
    F, L = edge((W_, 0), (W_, D))
    H, _ = rooms(F, L, n, w=1.6)
    wall(F, L, W, H), dress(F, H, 2, p_ac=.6), cap(F, L)
    for i in range(1, n, 2):
        pipe(F, L * i / n, .05, ZT - .2)
    for p, q in (((0, 0), (W_, 0)), ((W_, D), (0, D))):
        F, L = edge(p, q)
        H = [(L / 2 - .5, L / 2 + .5, Z0 + FH * f + k, Z0 + FH * f + k + .55) for f in range(NF) for k in (.75, 2.25)]
        wall(F, L, W, H), cap(F, L)
        for h in H:
            win(F, *h, -.085, False, 2, 0, curtain=False), casing(F, h)
    slab_roof([(X, X + D, Y, Y + W_)]), roof_things(X, Y, W_, D)
    F = Frame(m, (X, Y), (1, 0), (0, 1))
    F.box("Mortar", -.75, D + .75, -.75, W_ + .75, -.2, .075, "u", .01)


PLANT = []
SETS = {   # 名: [(西南角 x, y, 东西长, 南北深, 随机种子)]，位置照 campus_layout.py
    "DormS": [(254.9, -46.0, 33.7, 10.9, 101, True, True, None, "", "松悦樓", True), (255.6, -.8, 33.7, 10.9, 102), (255.9, 45.0, 33.7, 10.9, 103)],
    "DormM": [(292.3, -44.8, 33.7, 10.9, 111, True, True, None, "2"), (292.7, -.2, 33.7, 10.9, 112, True, True, None, "6"), (293.6, 44.8, 33.7, 10.9, 113)],
    "DormN": [(329.2, -44.9, 33.7, 10.9, 121), (329.6, -.0, 33.7, 10.9, 122), (330.0, 45.1, 33.7, 10.9, 123)],
}

if __name__ == "__main__":
    import json
    for name, L in SETS.items():
        m = Mesh()
        for q in L:
            dorm(*q, glazed=name == "DormN")
        m.save(OUT / f"SM_{name}.glb")
        print(name, m.count(), sorted(m.d))
    m = Mesh()
    dorm(296.3, 89.3, 17.6, 9.6, 131, True, False, "W"), dorm(258.0, 89.3, 17.6, 8.6, 132, True, False, "W"), long_wing(267.0, 107.2, 13.6, 29.5, 133)
    m.save(OUT / "SM_DormU.glb")
    print("DormU", m.count())
    (ROOT / "generated" / "dorm_feet.json").write_text(json.dumps([[round(float(a), 2), round(float(b), 2)] for a, b in PLANT]))
