"""科技楼（6 层天文塔、弧形连廊、5 层外廊长楼）、艺术楼（黑色弧屋面）、大报告厅、车棚。照 V0001:304、589，抖音 2023 航拍、2024 图文和卫星图。

大报告厅只看得见屋顶和墙头，门窗、连廊是推的；车棚没有照片，按常见样式。
用法：python tools/gen/tech.py → SM_Tech.glb。平面照 campus_layout.py 的轮廓，高度按照片推算。
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "gen")]
import ageing as ag  # noqa: E402
import campus_layout as c  # noqa: E402
import letters as lt  # noqa: E402
from meshkit import Frame, Mesh  # noqa: E402
from south_court import OUT, pipe, window  # noqa: E402

m, rng = Mesh(), np.random.default_rng(620)
W, OR = "TechWhite", "TechPeach"


def outline(name):
    a, p = math.radians(3.0), next(t[2] for t in c.ground_buildings() if t[0] == name)
    q = [((1524 - y) * .602 * math.cos(a) + (x - 500) * .602 * math.sin(a), -(1524 - y) * .602 * math.sin(a) + (x - 500) * .602 * math.cos(a)) for x, y in p]
    area = sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(q, q[1:] + q[:1]))
    return q if area > 0 else q[::-1]


def edges(q):
    for (x1, y1), (x2, y2) in zip(q, q[1:] + q[:1]):
        yield math.dist((x1, y1), (x2, y2)), Frame(m, (x1, y1), (x2 - x1, y2 - y1), (y2 - y1, x1 - x2))


def lid(q, z, mat="RoofGrey"):
    """不规则平面的屋顶：一个角一个角地切三角形。"""
    q, cr = list(q), lambda a, b, d: (b[0] - a[0]) * (d[1] - a[1]) - (b[1] - a[1]) * (d[0] - a[0])
    while len(q) > 2:
        for i in range(len(q)):
            a, b, d = q[i - 1], q[i], q[(i + 1) % len(q)]
            if cr(a, b, d) > 1e-9 and not any(cr(a, b, p) >= 0 and cr(b, d, p) >= 0 and cr(d, a, p) >= 0 for p in q if p not in (a, b, d)):
                t = np.array([[(*a, z), (*b, z), (*d, z)]])
                m.tris(mat, t, np.full((1, 3, 3), [0, 0, 1.0]), t[..., [1, 0]])
                q.pop(i)
                break
        else:
            return


def dirty(F, s0, s1, z0, z1, H=(), k=1.0, **kw):
    ag.weather(F, rng, s0, s1, z0, z1, H, 0, "TechWhiteD", "TechWhiteN", "Mortar", k * .6, wet=1.7 * k, **kw)


def inner(F, L, z0, z1, o=-.3):
    """女儿墙朝屋顶的一面。"""
    F.m.quad(W, F.pt(0, o, z0), F.pt(L, o, z0), F.pt(L, o, z1), F.pt(0, o, z1), F.vec(0, -1, 0))
    G = Frame(m, F.pt(0, o, 0)[:2], F.a, -np.asarray(F.o))      # 女儿墙里面一道挨一道的黑水印（V0001:304 连廊屋顶）
    for s in np.arange(.15, L - .1, .30):
        ag.run(G, rng, "TechWhiteD", s + rng.uniform(-.08, .08), z1 - .01, rng.uniform(.14, .36), (z1 - z0) * rng.uniform(.45, .8), .0065, thr=-.25)


def ac(F, s, z):
    import dorm
    dorm.m, dorm.rng = m, rng
    dorm.ac(F, s, z, False)


def shift(P, d):
    """折线往右手边平移 d 米。"""
    P = np.asarray(P, float)
    t = np.gradient(P, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    return P + d * np.stack([t[:, 1], -t[:, 0]], 1)


def curtain(mat, P, z0, z1, flip=1):
    """沿折线立起来的一条面，朝右手边（flip=-1 朝左）。"""
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    t = np.gradient(P, axis=0)
    n = flip * np.stack([t[:, 1], -t[:, 0], 0 * t[:, 0]], 1) / np.linalg.norm(t, axis=1)[:, None]
    m.grid(mat, np.stack([np.c_[P, np.full(len(P), z)] for z in (z1, z0)]), np.stack([n, n]), np.stack([np.c_[u, np.full(len(P), -z)] for z in (z1, z0)]))


def deck(mat, A, B, z, up=1):
    """两条折线之间的平面。"""
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))]
    G = np.stack([np.c_[P, np.full(len(P), z)] for P in (A, B)])
    m.grid(mat, G, np.full(G.shape, [0, 0, float(up)]), np.stack([np.c_[u, np.full(len(A), k)] for k in (0, 1.4)]))


LV = [.45, 4.65, 8.25, 11.85, 15.45, 19.05, 22.65]      # 各层楼面；层高按 V0001:304 反求相机算的（3.6 米），一层高些
NF = 5                                                # 长楼 5 层，塔 6 层，艺术楼西侧矮楼 4 层（抖音航拍数的）


def look(a, b):
    """从外面看，a 在左、b 在右的一面墙。"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    return float(np.linalg.norm(d)), Frame(m, a, d, (-d[1], d[0]))


def resample(P, n):
    P = np.asarray(P, float)
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    t = np.linspace(0, u[-1], n)
    return np.stack([np.interp(t, u, P[:, i]) for i in (0, 1)], 1)


def round_(P, n, k=3):
    """把折线的拐角磨圆。"""
    P = resample(P, n)
    for _ in range(k):
        P[1:-1] = (P[:-2] + 2 * P[1:-1] + P[2:]) / 4
    return P


def runs(P):
    """折线一段一段的（起点、方向、长度、外侧方向），短的合并。"""
    i = 0
    while i < len(P) - 1:
        j = i + 1
        while j < len(P) - 1 and np.linalg.norm(P[j] - P[i]) < 2.0:
            j += 1
        d = P[j] - P[i]
        L = float(np.linalg.norm(d))
        if L > .2:
            yield i, j, L, Frame(m, P[i], d, (d[1], -d[0]))
        i = j


def gallery(IN, OUTP, floors, roof=NF, coffer=True):
    """外走廊：白栏板，顶上一道橙色压顶、楼板边一道橙线，线上面有一截一截的滴水槽，栏板里面是一格一格的凹框（V0001:304）。"""
    for f in floors:
        z, top = LV[f], f == roof
        h = 1.18 if top else 1.02
        curtain(W, OUTP, z - .46, z + h), curtain("TechWhiteN" if not top else "TechWhiteD", shift(OUTP, -.15), z, z + h, -1)
        deck(W, IN, OUTP, z - .46, -1), deck("Floor2" if not top else "RoofGrey", IN, shift(OUTP, -.15), z)
        for i, j, L, F in runs(OUTP):
            P = OUTP[i:j + 1] if i == 0 or j == len(OUTP) - 1 else OUTP[i:j + 1]
            cap = OR if rng.random() < .72 else "TechPeachD"
            A, B = shift(OUTP, .05)[i:j + 1], shift(OUTP, -.20)[i:j + 1]
            curtain(cap, A, z + h - .06, z + h + .07), deck("TechSoot" if rng.random() < .7 else cap, A, B, z + h + .07), deck(cap, OUTP[i:j + 1], A, z + h - .06, -1), curtain(cap, B, z + h - .06, z + h + .07, -1)
            A = shift(OUTP, .032)[i:j + 1]
            curtain(OR, A, z - .10, z + .05), deck(OR, A, P, z + .05), deck(OR, P, A, z - .10, -1)
            if rng.random() < .8:                         # 橙线上面断断续续的滴水槽
                curtain("Dark", shift(OUTP, .004)[i:j + 1], z + .075, z + .098)
            for _ in range(rng.poisson(L * 1.1)):         # 压顶和橙线底下淌的脏水
                w = min(rng.uniform(.04, .30), L * .5)
                ag.run(F, rng, "TechWhiteD", rng.uniform(w, L - w), z + h - .07, w, rng.uniform(.25, .85), .0075)
            for _ in range(rng.poisson(L * .8)):
                w = min(rng.uniform(.04, .22), L * .5)
                ag.run(F, rng, "TechWhiteD", rng.uniform(w, L - w), z - .11, w, rng.uniform(.10, .30), .0075)
            if top and rng.random() < .55:                # 屋顶栏板上的方泄水口
                s = rng.uniform(.4, L - .4)
                F.box("Dark", s - .07, s + .07, .002, .006, z - .02, z + .16, "b", 0), ag.run(F, rng, "TechWhiteD", s, z - .11, .10, .32, .0085, thr=-9)
            if coffer and not top and L > 1.2:            # 里面的凹框
                G = Frame(m, F.pt(0, -.15, 0)[:2], F.a, -np.asarray(F.o))
                for a, b, c_, d_ in ((.06, L - .06, z + h - .20, z + h - .12), (.06, L - .06, z + .16, z + .24), (.06, .16, z + .24, z + h - .20), (L - .16, L - .06, z + .24, z + h - .20)):
                    G.box("TechWhiteD", a, b, 0, .022, c_, d_, "b", .004)


TOK = {"3": 2.1, "2": 1.15, "d": .98, "S": 2.75}        # 三扇窗、两扇窗、门、敞开的楼梯间


def rowplan(seq, L):
    """一层走廊里门窗的排法，按总长匀开。字母见 TOK，"."是小空，"-"是挂空调的宽墙垛。"""
    gap = {".": .42, "-": .95, "|": .62}
    tot = sum(TOK.get(k, 0) + gap.get(k, 0) for k in seq)
    k_ = (L - sum(TOK.get(k, 0) for k in seq)) / max(.1, tot - sum(TOK.get(k, 0) for k in seq))
    s, out = 0.0, []
    for k in seq:
        w = TOK[k] if k in TOK else gap[k] * k_
        out.append((k, s, s + w))
        s += w
    return out


def corridor_wall(F, L, seq, floors, zcap):
    """走廊里的墙：红门、三扇窗、两扇窗，墙垛上挂空调、贴班牌和告示（2023 航拍）。"""
    plan, HO, DO, SO = rowplan(seq, L), [], [], []
    for f in floors:
        z = LV[f]
        for k, a, b in plan:
            if k in "32":
                HO.append((a, b, z + .92, z + 2.75))
            elif k == "d":
                DO.append((a, b, z + .02, z + 2.75))
            elif k == "S":
                SO.append((a, b, z + .02, z + 3.02))
    z0, z1 = LV[floors[0]], zcap
    F.wall(W, 0, L, z0 - .4, z1, HO + DO + SO, .2)
    dirty(F, 0, L, z0, z1, HO + DO + SO, .22)
    for h in HO:
        window(F, *h, -.14, 3 if h[1] - h[0] > 1.8 else 2, .70)
        F.box(W, h[0] - .06, h[1] + .06, 0, .05, h[2] - .07, h[2], "b", .006)
        if rng.random() < .30:                            # 窗边一块小告示
            s = h[0] - .24 if rng.random() < .5 else h[1] + .24
            F.box(str(rng.choice(["Paper", "BoardGreen", "PanelBlue", "Paper"])), s - .13, s + .13, .003, .018, h[2] + .55, h[2] + .92, "b", .002)
    for h in DO:
        F.box("DoorRed", h[0], h[1], -.14, -.08, h[2], h[2] + 2.12, "b"), window(F, h[0] + .04, h[1] - .04, h[2] + 2.18, h[3] - .04, -.09, 2, 0, "DoorRed")
        F.box("DoorRed", h[0], h[1], -.14, -.06, h[2] + 2.12, h[2] + 2.18, "", .004), F.box("DoorRed", h[0], h[0] + .06, -.14, -.04, h[2], h[3], "", .004), F.box("DoorRed", h[1] - .06, h[1], -.14, -.04, h[2], h[3], "", .004)
        for z_, k in ((.22, .72), (1.10, .82)):
            F.box("DoorRed", h[0] + .16, h[1] - .16, -.08, -.066, h[2] + z_, h[2] + z_ + k, "b", .006)
        F.box("SteelGrey", h[1] - .15, h[1] - .11, -.08, -.03, h[2] + .98, h[2] + 1.12, "b", 0)
        F.box("PanelBlue", h[1] + .05, h[1] + .30, .003, .02, h[2] + 1.95, h[2] + 2.13, "b", .002)
        if rng.random() < .35:
            F.box("Paper", h[0] + .32, h[0] + .32 + .21, -.066, -.064, h[2] + 1.35, h[2] + 1.65, "b", 0)
    for h in SO:                                          # 敞开的楼梯间：一跑一跑的实心栏板
        a, b, z, zt = h
        for x_, g in ((a, 1), (b, -1)):
            m.quad("TechWhiteD", F.pt(x_, -.2, z), F.pt(x_, -4.2, z), F.pt(x_, -4.2, z + 3.6), F.pt(x_, -.2, z + 3.6), F.vec(g, 0, 0))
        F.face("TechWhiteD", a, b, z, z + 3.6, -4.2)
        m.quad("Floor2", F.pt(a, 0, z + .008), F.pt(b, 0, z + .008), F.pt(b, -1.2, z + .008), F.pt(a, -1.2, z + .008), (0, 0, 1))
        mid = (a + b) / 2
        for x0, x1, o0, o1, za, zb in ((a, mid - .05, -1.2, -3.2, z, z + 1.8), (mid + .05, b, -3.2, -1.2, z + 1.8, z + 3.6)):
            m.quad("Floor2", F.pt(x0, o0, za), F.pt(x1, o0, za), F.pt(x1, o1, zb), F.pt(x0, o1, zb), (0, 0, 1)), m.quad("TechWhiteD", F.pt(x0, o0, za - .16), F.pt(x1, o0, za - .16), F.pt(x1, o1, zb - .16), F.pt(x0, o1, zb - .16), (0, 0, -1))
            e = x1 if x0 == a else x0
            for g in (-1, 1):
                m.quad("TechWhiteN", F.pt(e + g * .04, o0, za - .1), F.pt(e + g * .04, o1, zb - .1), F.pt(e + g * .04, o1, zb + .95), F.pt(e + g * .04, o0, za + .95), F.vec(g, 0, 0))
            m.tube("DoorRed", [F.pt(e, o0, za + 1.0), F.pt(e, o1, zb + 1.0)], .03, 6)
        m.quad("Floor2", F.pt(a, -3.2, z + 1.8), F.pt(b, -3.2, z + 1.8), F.pt(b, -4.2, z + 1.8), F.pt(a, -4.2, z + 1.8), (0, 0, 1)), m.quad("TechWhiteD", F.pt(a, -3.2, z + 1.66), F.pt(b, -3.2, z + 1.66), F.pt(b, -4.2, z + 1.66), F.pt(a, -4.2, z + 1.66), (0, 0, -1))
    for f in floors:
        z = LV[f]
        for k, a, b in plan:
            if k == "-" and rng.random() < .62:
                ac(F, (a + b) / 2, z + .30)
        for s in np.arange(1.8, L, 3.7):
            p = F.pt(s, .8, 0)
            m.cyl("Lamp", p[0], p[1], .13, LV[f + 1] - .53, LV[f + 1] - .46, n=12, cap=True)


def bands(F, L, floors, o=.026, h=.17):
    """山墙、塔身上一层一道的宽粉带。"""
    for f in floors:
        F.box(OR, 0, L, -.01, o, LV[f] - h, LV[f] + h, "b", .006)
        for _ in range(rng.poisson(L * .55)):             # 粉带自己也淌花了，线底下拖着灰印子
            s = rng.uniform(.2, max(.21, L - .2))
            ag.run(F, rng, "TechPeachD", s, LV[f] + h - .005, rng.uniform(.08, .5), 2 * h - .02, o + .0065)


def long_wing():
    q = outline("Tech")
    A, B, C, D, E, F_, G, H_, I, J, K, L_ = [np.array(p) for p in q]
    zt = LV[NF]
    # 南面走廊：东边一长段直的，西头三道波浪，接到去塔楼的弧形连廊
    n = 9
    wave = []
    for a, b in zip((J, J + (K - J) * .5, K), (J + (K - J) * .5, K, L_)):
        d = b - a
        o = np.array([d[1], -d[0]]) / np.linalg.norm(d)
        t = np.linspace(0, 1, n)[:-1]
        wave += [(a + d * k, a + d * k + o * (1.45 + .75 * math.sin(math.pi * k) ** .8)) for k in t]
    wave = [w for w in wave if w[1][1] > 23.2]
    d = (J - I) / np.linalg.norm(J - I)
    o = np.array([d[1], -d[0]])
    str_ = [(I + d * k, I + o * 1.55 + d * k) for k in np.linspace(1.55, np.linalg.norm(J - I) - .4, 26)]
    gallery(np.array([p[0] for p in str_ + wave]), np.array([p[1] for p in str_ + wave]), range(1, NF + 1))
    ends = wave[-1][1]
    for a, b, seq in ((J, I, ".2.3-3.2.d|3.2.dS|d.2.3-3.2.d|3.2.d|d.2.3."), (K, J, ".d.3.2.d-3."), (L_, K, ".3.d.2.3-3.d.")):
        S, F = look(a, b)
        corridor_wall(F, S, seq, range(NF), zt + 1.0), inner(F, S, zt, zt + 1.0, -.2)
        F.box("TechCoping", 0, S, -.22, .05, zt + .98, zt + 1.12, "", .012)
        for s in np.arange(3.4, S - 1, 7.0):               # 走廊外侧的方柱
            F.box(W, s - .2, s + .2, 1.02, 1.40, .1, zt - .4, "u", .012), F.box("TechWhiteD", s - .205, s + .205, 1.015, 1.405, .1, .34, "bu", 0)
    # 北面：窗、空调、落水管。没有近照，窗的样子照南面
    for a, b in ((B, A), (C, B), (D, C)):
        S, F = look(a, b)
        k = max(1, round(S / 3.9))
        bw = S / k
        HO = [(bw * i + .8, bw * (i + 1) - .8, LV[f] + .95, LV[f] + 2.75) for f in range(NF) for i in range(k)] if S > 5 else []
        F.wall(W, 0, S, -.3, zt + 1.0, HO, .2), dirty(F, 0, S, .05, zt + .95, HO, .45), inner(F, S, zt, zt + 1.0, -.2)
        for h in HO:
            window(F, *h, -.14, 3, .72), F.box(W, h[0] - .1, h[1] + .1, 0, .10, h[2] - .10, h[2], "b", .01)
            if rng.random() < .38:
                ac(F, h[0] - .55, h[2] - .15)
            for g in (h[0], h[1]):
                if rng.random() < .3:
                    ag.run(F, rng, "TechWhiteD", g, h[2] - .1, rng.uniform(.04, .1), rng.uniform(.2, .7), .0065)
        bands(F, S, range(1, NF))
        F.box(W, 0, S, -.01, .46, zt - .12, zt + .12, "", .012), F.box("TechCoping", 0, S, -.22, .05, zt + .98, zt + 1.12, "", .012)
        for s in np.arange(.4, S, 9.0):
            pipe(F, s, .1, zt - .2, .12)
        F.box("Mortar", -.2, S + .2, 0, .6, -.2, .08, "bu", .01)
    # 西山墙：整片白墙，只有四道粉带；墙脚一块宣传画
    S, F = look(A, L_)
    F.wall(W, 0, S, -.3, zt + 1.0, [], .2), dirty(F, 0, S, .05, zt + .9, (), .55), bands(F, S, range(1, NF)), inner(F, S, zt, zt + 1.0, -.2)
    F.box("TechCoping", 0, S, -.22, .05, zt + .98, zt + 1.12, "", .012), F.box("GreyBrick", 0, S, 0, .03, 0, .42, "b", .006), pipe(F, .35, .1, zt + .9, .12)
    F.box("SteelGrey", 1.9, 6.0, .02, .10, 1.35, 3.35, "", .012), F.box("BoardGreenD", 1.98, 5.92, .10, .108, 1.43, 3.27, "b", 0)
    for _ in range(34):                                   # 看不清画的什么，只有青绿色块和几张小图
        a, z = rng.uniform(2.05, 5.3), rng.uniform(1.5, 2.95)
        F.box(str(rng.choice(["BoardGreen", "Paper", "PanelBlue", "ClothPink", "BoardGreen"])), a, a + rng.uniform(.18, .55), .108, .113 + rng.uniform(0, .006), z, z + rng.uniform(.10, .30), "b", 0)
    lid([tuple(p) for p in (L_, A, B, C, D, E, I, J, K)], zt + .02)
    for _ in range(11):                                   # 屋顶上的排气管、水箱、出屋面的小房
        x, y = 183.5 + rng.uniform(-2, 2), rng.uniform(46, 86)
        m.cyl("PaintWhite", x, y, .07, zt, zt + rng.uniform(1.2, 1.9), n=8, cap=True), m.cyl("SteelGrey", x, y, .14, zt + 1.5, zt + 1.62, n=10, cap=True) if rng.random() < .5 else None
    for y in (52, 71):
        m.cyl("TankSteel", 184.5, y, .95, zt + .5, zt + 2.3, n=28, cap=True), m.cyl("TankSteel", 184.5, y, .95, zt + 2.3, zt + 2.6, n=28, r1=.2)
        for k in range(4):
            m.tube("Rust", [(184.5 + .7 * math.cos(k * 1.57), y + .7 * math.sin(k * 1.57), zt), (184.5 + .7 * math.cos(k * 1.57), y + .7 * math.sin(k * 1.57), zt + .5)], .03, 5)
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    for y0, y1 in ((60.5, 66.5), (80, 85)):
        F.box(W, 182.2, 185.6, y0, y1, zt, zt + 1.3, "u", .015), F.box("TechCoping", 182.0, 185.8, y0 - .2, y1 + .2, zt + 1.3, zt + 1.42, "", .012)
    return ends


def link(ends):
    """塔楼和长楼之间的弧形连廊。南边栏板从塔的东角出来先往北、再甩弯接上长楼的波浪；北边栏板在长楼山墙角上绕成半个圆阳台（V0001:304、2024 航拍）。"""
    S1 = round_([tuple(ends), (180.4, 21.9), (177.2, 18.8), (172.8, 15.9), (168.2, 14.2), (163.4, 13.7), (160.2, 13.6), (158.7, 12.6)], 60, 6)
    N0 = round_([(163.3, 8.0), (167.6, 8.9), (171.6, 10.0), (176.0, 12.2), (179.6, 14.8), (182.0, 16.4), (182.5, 17.2)], 44, 5)
    cx, cy, r = 184.45, 17.2, 1.95
    t = np.radians(np.linspace(180, 360, 25)[1:])
    N1 = np.vstack([N0, np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1)])
    IN_N = np.vstack([resample(S1[::-1], len(N0)) * .5 + N0 * .5, np.repeat([[cx, cy + .05]], len(t), 0)])
    IN_S = resample(N0[::-1], len(S1)) * .5 + S1 * .5
    gallery(IN_S, S1, range(1, NF + 1)), gallery(IN_N, N1, range(1, NF + 1))
    zt = LV[NF] - .46
    for P, k, L in ((S1, -.42, (14, 34)), (N0, -.42, (10, 24, 38))):      # 靠塔的是圆柱，中间的是方柱
        for n_, i in enumerate(L):
            p = shift(P, k)[i]
            m.cyl(W, *p, .27, 0, zt, n=24), m.cyl("TechWhiteD", *p, .275, 0, .36, n=24)
    for i in (17, 30):
        p = shift(N1[:44], -2.4)[i]
        F = Frame(m, p, N1[i + 1] - N1[i], (1, 0))
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    m.grid("Mortar", np.stack([np.c_[resample(S1[::-1], 44), np.full(44, .30)], np.c_[N0, np.full(44, .30)]]), np.full((2, 44, 3), [0, 0, 1.0]), np.stack([np.c_[np.linspace(0, 24, 44), np.full(44, v)] for v in (0, 5)]))


CURVE = np.array([(129, 17.1), (131, 17.0), (135.6, 16.8), (142.4, 16.8), (148.5, 16.95), (150.5, 17.25), (153, 18.0), (155.5, 19.1), (158.1, 20.5), (160.3, 21.7), (162.5, 22.7), (165.5, 23.6), (168.8, 24.1), (174, 24.35), (186, 24.3)])


def art():
    """艺术楼（长楼东头往南拐的一翼）：黑屋面从北头 24 米高一路滑到 17 米，南头挑出 4 米多，两榀白桁架撑着；
    西边贴一座 4 层矮楼，朝西是走廊，西南角一摞圆玻璃楼梯，南墙竖排「藝術樓」（2023 航拍、2024 图文）。"""
    xs = np.linspace(131.1, 184.2, 110)
    zs = np.interp(xs, CURVE[:, 0], CURVE[:, 1])
    for _ in range(18):
        zs[1:-1] = (zs[:-2] + 2 * zs[1:-1] + zs[2:]) / 4
    f = lambda x: np.interp(x, xs, zs)  # noqa: E731
    XS, XN, Y0, Y1, YL, XV = 135.6, 183.4, 88.0, 101.8, 86.7, 149.0
    ZT = LV[4]
    # 黑屋面：一幅一幅的防水卷材，搭接处有一道细棱，补过的地方颜色浅一点
    sl = np.gradient(zs, xs)
    nn = np.stack([-sl, 0 * sl, np.ones_like(sl)], 1) / np.sqrt(1 + sl ** 2)[:, None]
    u = np.r_[0, np.cumsum(np.hypot(np.diff(xs), np.diff(zs)))]
    ya, yb, n = Y0 - .55, Y1 + .55, 15
    for i in range(n):
        a, b = ya + (yb - ya) * i / n, ya + (yb - ya) * (i + 1) / n
        w = .006 * np.sin(xs * rng.uniform(.5, 1.3) + rng.uniform(0, 6)) + .004 * np.sin(xs * rng.uniform(2, 4))
        P = np.stack([np.stack([xs, np.full(len(xs), y), zs + w + e], 1) for y, e in ((a, .012), (b, 0))], 1)
        m.grid("RoofBlack" if rng.random() < .7 else "RoofBlackB", P, np.stack([nn, nn], 1), np.stack([np.c_[u, np.full(len(u), y)] for y in (a, b)], 1))
    lo = zs - .36
    m.grid("TechWhiteN", np.stack([np.stack([xs, np.full(len(xs), y), lo], 1) for y in (ya, yb)], 1), np.stack([-nn, -nn], 1), np.stack([np.c_[xs, np.full(len(xs), y)] for y in (ya, yb)], 1))
    for y, sg in ((ya, -1), (yb, 1)):                     # 檐口：上面一道粉边，下面白
        for mt, dz0, dz1, o in ((OR, .05, -.12, .035), (W, -.12, -.36, 0)):
            P = np.stack([np.stack([xs, np.full(len(xs), y + sg * o), zs + z], 1) for z in (dz0, dz1)], 1)
            m.grid(mt, P, np.full(P.shape, [0, float(sg), 0]), P[..., [0, 2]])
        P = np.stack([np.stack([xs, np.full(len(xs), v), zs + .05], 1) for v in (y + sg * .035, y - sg * .12)], 1)
        m.grid(OR, P, np.stack([nn, nn], 1), P[..., :2])
    for x, sg in ((xs[0], -1), (xs[-1], 1)):
        z = float(f(x))
        m.quad(OR, (x + sg * .03, ya, z - .12), (x + sg * .03, yb, z - .12), (x + sg * .03, yb, z + .05), (x + sg * .03, ya, z + .05), (sg, 0, 0)), m.quad(W, (x, ya, z - .36), (x, yb, z - .36), (x, yb, z - .12), (x, ya, z - .12), (sg, 0, 0))

    def upper(F, L, xof, z0, H):
        """上面按弧线收头的墙，一条一条拼，窗洞让开。"""
        e = sorted({0.0, L, *[h[i] for h in H for i in (0, 1)], *np.arange(0, L, .9)})
        for a, b in zip(e, e[1:]):
            if b - a < 1e-6:
                continue
            za, zb = float(f(xof(a))) - .34, float(f(xof(b))) - .34
            z = z0
            for h in sorted((h for h in H if h[0] <= (a + b) / 2 <= h[1]), key=lambda h: h[2]):
                m.quad(W, F.pt(a, 0, z), F.pt(b, 0, z), F.pt(b, 0, h[2]), F.pt(a, 0, h[2]), F.vec(0, 1, 0))
                z = h[3]
            m.quad(W, F.pt(a, 0, z), F.pt(b, 0, z), F.pt(b, 0, zb), F.pt(a, 0, za), F.vec(0, 1, 0))
        for h in H:
            for p, g in ((h[2], 1), (h[3], -1)):
                m.quad(W, F.pt(h[0], 0, p), F.pt(h[1], 0, p), F.pt(h[1], -.2, p), F.pt(h[0], -.2, p), (0, 0, g))
            for s, g in ((h[0], 1), (h[1], -1)):
                m.quad(W, F.pt(s, 0, h[2]), F.pt(s, 0, h[3]), F.pt(s, -.2, h[3]), F.pt(s, -.2, h[2]), F.vec(g, 0, 0))
            window(F, *h, -.14, 3, .7), F.box(W, h[0] - .1, h[1] + .1, 0, .09, h[2] - .10, h[2], "b", .01)

    # 主楼西墙，露在矮楼屋面以上的部分。从西边看，左是北
    L, F = look((XN, Y0), (XS, Y0))
    r1 = [(c0 - 1.15, c0 + 1.15, LV[5] + .9, LV[5] + 2.95) for c0 in (10.7, 14.6, 18.8)]
    r2 = [(c0 - 1.15, c0 + 1.15, LV[4] + .9, LV[4] + 2.95) for c0 in (10.6, 14.5, 18.7, 22.6)]
    upper(F, L, lambda s: XN - s, ZT - .3, r1 + r2)
    dirty(F, 6, L, ZT + .1, ZT + 1.1, [h for h in r2], .4)
    for s in (9.1, 12.6, 16.7, 20.6, 24.4, 28.3, 32.4):   # 竖着一道道窄墙肋
        z1 = float(f(XN - s)) - .36
        F.box(W, s - .13, s + .13, 0, .11, ZT, z1, "bu", .012)
    zb = LV[5]
    F.box(OR, 0, 23.6, 0, .024, zb - .10, zb + .06, "b", .005)
    c0, t = (3.4, 21.45), np.linspace(0, 2 * math.pi, 41)   # 圆窗，九宫格的窗棂，一圈粉色边
    m.tube(OR, [F.pt(c0[0] + 1.42 * math.cos(k), .02, c0[1] + 1.42 * math.sin(k)) for k in t], .075, 8)
    for a, b in zip(t, t[1:]):
        m.tris("Glass", np.array([[F.pt(c0[0], .015, c0[1]), F.pt(c0[0] + 1.38 * math.cos(a), .015, c0[1] + 1.38 * math.sin(a)), F.pt(c0[0] + 1.38 * math.cos(b), .015, c0[1] + 1.38 * math.sin(b))]]), np.full((1, 3, 3), F.vec(0, 1, 0)), np.array([[(.5, .5), (.5 + .45 * math.cos(a), .5 + .45 * math.sin(a)), (.5 + .45 * math.cos(b), .5 + .45 * math.sin(b))]]))
    for k in (-.46, .46):
        w = math.sqrt(1.38 ** 2 - k * k)
        F.box("Alu", c0[0] - w, c0[0] + w, .01, .05, c0[1] + k - .03, c0[1] + k + .03, "", 0), F.box("Alu", c0[0] + k - .03, c0[0] + k + .03, .01, .05, c0[1] - w, c0[1] + w, "", 0)
    ac(F, 25.3, ZT + .25), ac(F, 26.6, ZT + .15)
    # 紧挨长楼的一段，下面到地；每层一个敞开的楼梯口
    L, F = look((XN, Y0), (177.0, Y0))
    corridor_wall(F, L, "..S....", range(4), ZT - .3)
    # 矮楼：西面走廊、南面「藝術樓」、圆玻璃楼梯
    YW, YG = 82.0, 80.2
    L, F = look((177.6, YW), (XV, YW))
    corridor_wall(F, L, "|d.2.3-3.2.d|d.2.3-3.", range(4), ZT - .3)
    xx = np.linspace(XV + 1.2, 177.5, 16)
    gallery(np.stack([xx, np.full(16, YW)], 1), np.stack([xx, np.full(16, YG)], 1), range(1, 4), roof=9)
    G = Frame(m, (0, 0), (1, 0), (0, 1))
    G.box(W, XV, 178.6, YG - .25, Y0, ZT - .5, ZT - .02, "", .015), G.box("RoofBlackB", XV + .12, 178.5, YG - .1, Y0, ZT - .02, ZT + .03, "u", 0), G.box(OR, XV - .02, 178.6, YG - .285, YG - .25, ZT - .12, ZT + .05, "", .006)
    for s in np.arange(XV + 7, 177, 7.2):
        G.box(W, s - .2, s + .2, YG + .22, YG + .60, .1, ZT - .5, "u", .012), G.box("TechWhiteD", s - .205, s + .205, YG + .215, YG + .605, .1, .34, "bu", 0)
    L, F = look((XV, YG + .9), (XV, YL))                  # 朝南的「藝術樓」墙
    F.wall(W, 0, L, -.3, ZT + .05, [], .2), dirty(F, 0, L, .05, ZT - .1, (), .8)
    for k in range(9):
        z = ZT - .28 - 1.8 * k
        F.box(OR, 0, L, -.01, .024, z - .13, z + .13, "b", .005) if z > .3 else None
    for i, ch in enumerate("藝術樓"):
        lt.put(F, "SignBronze", ch, 3.55, ZT - 1.20 - 1.8 * i, 1.02, .05, .05, "FZSTK.TTF")
    for i in range(7):                                    # 落款，一列小字
        F.box("SignBronze", 2.78, 2.86, .012, .03, ZT - 4.15 - .15 * i, ZT - 4.07 - .15 * i, "b", 0)
    pipe(F, L - .5, .1, ZT - .1, .12)
    for z in np.arange(2.0, 15, 2.0):
        F.box("Rust", L - .58, L - .42, .02, .19, z, z + .05, "b", 0)
    for k in range(9):                                    # 每道粉带底下都拖着灰绿的水印，靠落水管那头最重（2023-02 图文）
        z = ZT - .42 - 1.8 * k
        for _ in range(6 if z > 1.5 else 0):
            s = L - .25 - rng.gamma(1.6, .8)
            if s > .5:
                ag.run(F, rng, "TechWhiteD", s, z, rng.uniform(.10, .42), rng.uniform(.5, 1.2), .0085, thr=-.1)
    sx, sy, r = XV + 1.35, YG + .95, 1.75
    a0, a1 = 95, 285                                      # 朝东南转到朝西北，露在外面的一大半
    k = 0
    z = ZT + .45
    m.cyl(W, sx, sy, r + .22, ZT - 1.0, z, a0 - 10, a1, n=40), m.cyl("RoofBlackB", sx, sy, r + .1, z - .06, z - .05, n=40, cap=True), m.cyl(OR, sx, sy, r + .25, z - .02, z + .08, a0 - 10, a1, n=40)
    m.cyl("TechWhiteN", sx, sy, r + .05, z - .06, z + .08, a0 - 10, a1, n=40, inward=True)
    q = np.radians(np.linspace(a0 - 10, a1, 41))
    ringp = lambda rr: np.stack([sx + rr * np.cos(q), sy + rr * np.sin(q)], 1)  # noqa: E731
    deck(OR, ringp(r + .25), ringp(r + .05), z + .08), deck(W, ringp(r), ringp(r + .22), ZT - 1.0, -1)
    z = ZT - 1.0
    while z > 1.6:
        m.cyl("GlassTower", sx, sy, r, z - 1.15, z, a0, a1, n=40)
        for a in np.radians(np.linspace(a0 + 8, a1 - 8, 5)):
            m.tube("Alu", [(sx + (r + .012) * math.cos(a), sy + (r + .012) * math.sin(a), z - 1.15), (sx + (r + .012) * math.cos(a), sy + (r + .012) * math.sin(a), z)], .024, 6)
        z -= 1.15
        lo_ = max(.0, z - .65)
        m.cyl(W, sx, sy, r + .24, lo_, z, a0 - 10, a1, n=40), deck(W, ringp(r + .24), ringp(r - .02), z), deck(W, ringp(r - .02), ringp(r + .24), lo_, -1)
        m.cyl("TechWhiteD", sx, sy, r + .243, z - .06, z - .02, a0 - 10, a1, n=40)
        # 里面的楼梯平台影子
        m.cyl("TechWhiteD", sx, sy, r - .35, z - .1, z + .35, a0, a1, n=24)
        z = lo_
        k += 1
    # 南半截：四层，墙往外多出一米多，上面一圈白檐
    L, F = look((XV, YL), (XS, YL))
    H = [(s, s + 2.3, LV[f] + .9, LV[f] + 2.9) for f in range(4) for s in (2.3, 6.9)]
    F.wall(W, 0, L, -.3, ZT, H, .2), dirty(F, 0, L, .05, ZT - .5, H, .7)
    for h in H:
        window(F, *h, -.14, 3, .7), F.box(W, h[0] - .1, h[1] + .1, 0, .09, h[2] - .10, h[2], "b", .01)
    for z in (LV[1], LV[2], LV[3], ZT - .42):
        F.box(OR, 0, L, -.01, .024, z - .20, z - .06, "b", .005), F.box(OR, 0, L, -.01, .024, z + .06, z + .14, "b", .005)
    F.box(W, -.3, L + .3, -1.4, .28, ZT - .12, ZT + .30, "", .015), F.box("RoofBlackB", 0, L, -1.35, .2, ZT + .30, ZT + .32, "u", 0)
    LS, F = look((XS, YL), (XS, Y1))                      # 南头
    H = [(s, s + w, LV[f] + .75, LV[f] + 2.95) for f in range(1, 4) for s, w in ((.9, .8), (4.3, .8), (LS - 4.9, .8), (LS - 1.6, .8))]
    F.wall(W, 0, LS, -.3, ZT, H, .2), dirty(F, 0, LS, .05, ZT - .5, H, .6)
    for h in H:
        window(F, *h, -.14, 1, .7)
    F.box(W, 0, LS, -.3, 0, ZT, float(f(XS)) - .34, "b", 0)
    for z in (LV[1], LV[2], LV[3], ZT - .42):
        F.box(OR, 0, LS, -.01, .024, z - .20, z - .06, "b", .005), F.box(OR, 0, LS, -.01, .024, z + .06, z + .14, "b", .005)
    F.box("BluePale", 5.4, LS - 5.3, 0, .55, LV[3] + .25, LV[3] + 1.85, "", .02)
    for s in (1.75, LS - 1.7):                            # 白桁架：一根大斜撑，里面两折小撑
        p = lambda o, z: F.pt(s, o, z)  # noqa: E731
        b0, b1 = np.array([.12, LV[2] + .25]), np.array([4.15, 16.62])
        j1, j2 = b0 + (b1 - b0) * .70, b0 + (b1 - b0) * .36
        for a, b, r_ in ((b0, b1, .17), ((.1, 16.5), j1, .13), (j1, (.1, j1[1]), .10), ((.1, j1[1]), j2, .12), (j2, (.1, j2[1]), .10)):
            m.tube(W, [p(*a), p(*b)], r_, 10)
        F.box(W, s - .3, s + .3, 0, .16, LV[2], LV[2] + .6, "", .012)
        ag.run(Frame(m, F.pt(0, .16, 0)[:2], F.a, F.o), rng, "TechWhiteD", s, LV[2] + .02, .3, 1.2, .0065 - .16)
    # 东面没有照片，照西面的窗排
    L, F = look((XS, Y1), (XN, Y1))
    H = [(s, s + 2.2, LV[k_] + .9, LV[k_] + 2.9) for k_ in range(4) for s in np.arange(1.6, L - 2.5, 4.3)]
    F.wall(W, 0, L, -.3, ZT, H, .2), dirty(F, 0, L, .05, ZT, H, .6), bands(F, L, range(1, 5))
    for h in H:
        window(F, *h, -.14, 3, .7), F.box(W, h[0] - .1, h[1] + .1, 0, .09, h[2] - .10, h[2], "b", .01)
        if rng.random() < .3:
            ac(F, h[1] + .95, h[2] - .5)
    upper(F, L, lambda s: XS + s, ZT, [(s, s + 2.2, LV[k_] + .9, LV[k_] + 2.9) for k_, s0 in ((4, 25), (5, 29.3)) for s in np.arange(s0, L - 2.5, 4.3)])
    for s in (6, 21, 38):
        pipe(F, s, .1, float(f(XS + s)) - .5, .12)
    L, F = look((XN, Y1), (XN, Y0))
    F.face(W, 0, L, 0, float(f(XN)) - .34, 0), dirty(F, 0, L, .05, 22, (), .6), bands(F, L, range(1, 6))
    # 脚下连着大报告厅的一层矮房，南面一道长弧墙，东头是圆的，屋顶围着栏板
    P = round_([(135.7, 102.2), (133.9, 101.4), (132.7, 98.8), (132.8, 95.5), (134.2, 90.0), (136.8, 82.0), (139.0, 74.6)], 60, 5)
    z = 5.1
    curtain(W, P, -.3, z), curtain("TechWhiteD", shift(P, -.22), LV[1] - .5, z, -1), curtain("GreyBrick", shift(P, .04), -.2, .45)
    A, B = shift(P, .05), shift(P, -.26)
    curtain("TechCoping", A, z - .04, z + .10), deck("TechCoping", A, B, z + .10), curtain("TechCoping", B, z - .04, z + .10, -1), deck("TechCoping", P, A, z - .04, -1)
    for a, b in ((3.55, 3.80), (4.15, 4.25)):
        curtain(OR, shift(P, .02), a, b)
    lid([(134.6, 101.0), (133.0, 98.6), (133.1, 95.6), (134.5, 90.2), (137.1, 82.2), (139.2, 75.5), (150.2, 75.5), (150.2, 88.2), (135.8, 88.2), (135.8, 101.6)], LV[1] - .45, "RoofGrey")
    for i, j, L, F in runs(P):
        if L > 1.9 and rng.random() < .62:
            F.box("TechWhiteN", L / 2 - .82, L / 2 + .82, -.02, .05, 1.15, 3.15, "", .01), window(F, L / 2 - .7, L / 2 + .7, 1.25, 3.05, .07, 2, .6)
        for _ in range(rng.poisson(1.2)):
            ag.run(F, rng, "TechWhiteD", rng.uniform(.2, L - .2), z - .05, rng.uniform(.04, .16), rng.uniform(.3, 1.2), .0065)


def hall():
    """大报告厅：白墙、蓝色铁皮平顶、西南角是圆的，北面一条带顶的过道接到科技楼。"""
    q = outline("BigHall")   # 逆时针：(162,49)(161.6,75)(138.6,74)(142.6,57.5)(144.5,47.7)(149,41.5)(156.2,42.3)
    P = np.array(q)
    ctrl = np.array([P[3], (P[3] + P[4]) / 2 + [-.7, -.2], P[4] + [-.6, -.7], P[5] + [-.3, -1.2], P[6] + [.6, -.7], P[0]])
    k = np.linspace(0, len(ctrl) - 1, 46)
    arc = np.stack([np.interp(k, range(len(ctrl)), ctrl[:, i]) for i in (0, 1)], 1)
    for _ in range(14):
        arc[1:-1] = (arc[:-2] + 2 * arc[1:-1] + arc[2:]) / 4
    zt, zr = 7.4, 6.7
    for a, b, bay in ((P[0], P[1], 4.3), (P[1], P[2], 4.6), (P[2], P[3], 4.2)):
        L = float(np.linalg.norm(b - a))
        F = Frame(m, a, b - a, ((b - a)[1], -(b - a)[0]))
        n = round(L / bay)
        w = L / n
        north = bay == 4.3
        H = [(w * i + w / 2 - .7, w * i + w / 2 + .7, 1.3, 5.2) for i in range(n) if not (north and i == 1)]
        if north:
            H.append((w * 1.5 - 1.5, w * 1.5 + 1.5, .30, 3.0))
        F.wall(W, 0, L, -.3, zt, H, .28), dirty(F, 0, L, .5, zt - .1, H, 1.3), inner(F, L, zr, zt - .4)
        for h in H:
            if h[2] > 1:
                window(F, *h, -.20, 2, .5), F.box("TechWhiteN", h[0] - .16, h[1] + .16, 0, .14, h[2] - .14, h[2], "b", .01)
                if rng.random() < .35:
                    ac(F, h[1] + .75, 1.0)
            else:
                for i in range(4):
                    a_, b_ = h[0] + (h[1] - h[0]) * i / 4, h[0] + (h[1] - h[0]) * (i + 1) / 4
                    F.box("DoorRed", a_ + .01, b_ - .01, -.22, -.15, h[2], 2.45, "b"), F.face("SkyGlass", a_ + .14, b_ - .14, 1.35, 2.25, -.148)
                    F.box("Steel", b_ - .12 if i % 2 == 0 else a_ + .09, b_ - .09 if i % 2 == 0 else a_ + .12, -.15, -.10, 1.1, 1.6, "b", 0)
                window(F, h[0], h[1], 2.45, h[3], -.18, 4, 0)
                for i in range(2):
                    F.box("StepBeige", h[0] - 1, h[1] + 1, 0, 1.6 + .34 * (1 - i), .15 * i, .15 * (i + 1), "bu", .012)
        for i in range(n + 1):   # 壁柱
            F.box(W, max(0, w * i - .22), min(L, w * i + .22), 0, .16, 0, zt - .55, "bu", .015)
        F.box("GreyBrick", 0, L, 0, .05, 0, .55, "b", .01), F.box(OR, 0, L, 0, .17, 5.75, 5.95, "b", .01), F.box(W, -.1, L + .1, -.3, .20, zt - .45, zt, "", .015)
        pipe(F, .5, .1, zt - .5, .24), pipe(F, L - .5, .1, zt - .5, .24)
    fl = 1 if (shift(arc, 1)[20] - arc[20])[1] < 0 else -1
    curtain(W, arc, -.3, zt, fl), curtain("GreyBrick", shift(arc, .05 * fl), -.2, .55, fl), curtain(OR, shift(arc, .02 * fl), 5.75, 5.95, fl)
    deck(W, shift(arc, .2 * fl), shift(arc, -.3 * fl), zt), curtain(W, shift(arc, .2 * fl), zt - .45, zt, fl), deck(W, shift(arc, .2 * fl), arc, zt - .45, -1), curtain("TechWhiteD", shift(arc, -.3 * fl), zr, zt, -fl)
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(arc, axis=0), axis=1))]
    for s in np.arange(1.6, u[-1] - 1, 2.6):   # 圆角上一扇扇竖长窗
        i = int(np.searchsorted(u, s))
        a, b = arc[i - 1], arc[i]
        F = Frame(m, a, (b - a) * fl, ((b - a)[1] * fl, -(b - a)[0] * fl))
        F.box("TechWhiteN", -.62, .62, .0, .10, 1.2, 5.3, "b", .012), window(F, -.5, .5, 1.3, 5.2, .13, 2, .5)
        for _ in range(3):
            ag.run(F, rng, "TechWhiteD", rng.uniform(-.55, .55), 1.18, rng.uniform(.05, .16), rng.uniform(.2, .6), .0065 + .02)
    # 蓝铁皮顶：低缓的单坡，一条条波纹，边上一圈排水沟
    poly = [P[0] + [-.5, .5], P[1] + [-.5, -.5], P[2] + [.5, -.5], P[3] + [.7, .4], P[4] + [.9, 1.6], P[5] + [1.6, 3.6], P[6] + [-.3, 1.4]]
    lid([tuple(p) for p in poly], zr, "RoofGrey")
    ys = np.arange(46.5, 74, .9)
    for i, y in enumerate(ys):
        lo = 139.6 + max(0, (73 - y)) * .20 + (2.2 if y < 50 else 0) + max(0, 49 - y) * 1.0
        a, b = (lo, y, zr + .10), (160.9, y, zr + .52)
        mt = "RoofBlueSheet" if rng.random() < .85 else "RoofBlueSheetB"
        m.quad(mt, a, (lo, y + .9, zr + .10), (160.9, y + .9, zr + .52), b, (-.02, 0, 1)), m.tube(mt, [(lo, y, zr + .13), (160.9, y, zr + .55)], .035, 5)
    # 到科技楼的带顶过道
    for x in np.arange(164.5, 178.6, 3.4):
        for y in (55.4, 58.2):
            m.cyl("SteelWhite", x, y, .07, 0, 3.05, n=12), m.cyl("Mortar", x, y, .16, 0, .12, n=12, cap=True)
        m.tube("SteelWhite", [(x, 55.2, 3.05), (x, 58.4, 3.05)], .045, 8)
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    for y in (55.4, 58.2):
        m.tube("SteelWhite", [(162.2, y, 3.05), (178.8, y, 3.05)], .04, 8)
    ts = np.linspace(-1, 1, 9)
    P2 = np.array([[(x, 56.8 + 1.9 * t, 3.12 + .42 * (1 - t * t)) for t in ts] for x in np.linspace(162.0, 179.0, 12)])
    N2 = np.array([[(0, .44 * t, 1) for t in ts] for _ in range(12)])
    m.grid("RoofBlueSheet", P2, N2, P2[..., :2]), m.grid("RoofUnder", P2 - [0, 0, .015], -N2, P2[..., :2])
    F.box("SlabWalk", 162, 178.8, 55.0, 58.6, -.1, .07, "u", .01)


def bike(x, y, a, mat, ebike):
    """停着的自行车、电动车。"""
    ca, sa = math.cos(a), math.sin(a)
    lean = rng.normal(.10, .03)
    P = lambda u, v, z: (x + u * ca - (v + z * lean) * sa, y + u * sa + (v + z * lean) * ca, z + .08)  # noqa: E731
    t = np.linspace(0, 2 * math.pi, 17)
    r = .24 if ebike else .32
    for u in (-.52, .52):
        m.tube("Dark", [P(u + r * math.cos(k), 0, r + r * math.sin(k)) for k in t], .035 if ebike else .018, 6)
        for k in range(0, 16, 2 if not ebike else 4):
            m.tube("Steel", [P(u, 0, r), P(u + r * math.cos(t[k]), 0, r + r * math.sin(t[k]))], .004 if not ebike else .02, 3)
    if ebike:
        U, V = np.linspace(-.62, .30, 9), np.linspace(-1, 1, 6)
        for sg in (1, -1):
            G = np.array([[P(u, sg * .13 * math.cos(v * .9), .42 + .20 * v + .06 * math.sin(u * 5)) for u in U] for v in V])
            m.grid(mat, G, np.full(G.shape, [-sa * sg, ca * sg, .2]), np.dstack(np.meshgrid(U, V)))
        m.tube("Dark", [P(-.60, 0, .74), P(-.2, 0, .72), P(.02, 0, .70)], .10, 8), m.tube(mat, [P(.34, 0, .25), P(.40, 0, .60), P(.33, 0, .95)], .09, 8)
        m.tube("Dark", [P(-.7, 0, .85), P(-.7, 0, 1.0)], .10, 8)
    else:
        for q in (((-.52, 0, r), (-.16, 0, .30), (.40, 0, .80)), ((-.52, 0, r), (-.22, 0, .80), (.38, 0, .86)), ((-.16, 0, .30), (-.24, 0, .92)), ((.52, 0, r), (.36, 0, 1.0))):
            m.tube(mat, [P(*k) for k in q], .017, 6)
        m.tube("Dark", [P(-.36, 0, .94), P(-.12, 0, .95)], .05, 6)
        for k in range(5):
            m.tube("Steel", [P(.55 + .07 * k * 0, -.13 + .065 * k, .72), P(.72, -.13 + .065 * k, .95)], .005, 3)
    m.tube("Steel", [P(.33, -.28, 1.0), P(.36, 0, 1.03), P(.33, .28, 1.0)], .013, 6)


def shed():
    """车棚：钢管柱、弧形蓝铁皮，停着自行车和电动车。"""
    x0, x1, y0, y1 = 223.4, 232.9, 41.2, 67.8
    F = Frame(m, (0, 0), (1, 0), (0, 1))
    F.box("Mortar", x0 - .3, x1 + .3, y0 - .3, y1 + .3, -.15, .08, "u", .02)
    for _ in range(12):
        ag.crack(m, rng, rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(0, 6), rng.uniform(1, 4), .094, lambda a, b: x0 < a < x1 and y0 < b < y1, .5, .006)
        ag.stain(m, rng, "Tar", rng.uniform(x0 + 1, x1 - 1), rng.uniform(y0 + 1, y1 - 1), rng.uniform(.08, .25), .088, .8, 0, 20)
    f = lambda x: 2.45 + .75 * math.sin(math.pi * (x - x0 + .6) / (x1 - x0 + 1.2))  # noqa: E731
    xs = np.linspace(x0 - .6, x1 + .6, 15)
    for y in np.linspace(y0 + .4, y1 - .4, 8):
        for x in (x0 + .3, x1 - .3):
            m.cyl("PoleBlue", x, y, .055, .08, f(x), n=12), F.box("Rust", x - .11, x + .11, y - .11, y + .11, .08, .095, "b", 0)
        m.tube("PoleBlue", [(x, y, f(x) - .06) for x in xs], .035, 6), m.tube("PoleBlue", [(x0 + .3, y, f(x0 + .3) - .05), (x1 - .3, y, f(x1 - .3) - .05)], .022, 6)
        for x in np.linspace(x0 + 1.8, x1 - 1.8, 5):
            m.tube("PoleBlue", [(x, y, f(x0 + .3) - .05), (x, y, f(x) - .06)], .014, 5)
    for x in xs[1::3]:
        m.tube("PoleBlue", [(x, y0, f(x) - .02), (x, y1, f(x) - .02)], .02, 5)
    y = y0 - .3
    while y < y1 + .3:   # 波纹板一张一张搭着，有几张锈了、换过
        mt = rng.choice(["RoofBlueSheet", "RoofBlueSheet", "RoofBlueSheetB", "RoofBlueSheet", "RustSheet"], p=[.4, .3, .18, .05, .07])
        ys = np.linspace(y, y + .92, 13)
        G = np.array([[(x, q, f(x) + .012 * math.cos((q - y) * 2 * math.pi / .15) + (.006 if int(y * 10) % 2 else 0)) for q in ys] for x in xs])
        g = np.gradient(np.array([f(x) for x in xs]), xs)
        N3 = np.array([[(-k, .5 * math.sin((q - y) * 2 * math.pi / .15), 1) for q in ys] for k in g])
        N3 /= np.linalg.norm(N3, axis=2)[..., None]
        m.grid(str(mt), G, N3, G[..., :2]), m.grid("RoofUnder", G - [0, 0, .01], -N3, G[..., :2])
        y += .90
    for row, x, a in ((0, x0 + 1.3, 0.0), (1, x1 - 1.3, math.pi)):
        y = y0 + .7
        while y < y1 - .5:
            if rng.random() < .72:
                e = rng.random() < .45
                bike(x + rng.normal(0, .12), y, a + rng.normal(0, .09), str(rng.choice(["ClothRed", "UniBlue", "PaintWhite", "Dark", "ClothGrey", "FlaskGreen", "PoleBlue"])), e)
            y += rng.uniform(.52, .85)


def tower():
    """天文塔：6 层，朝西南（主路）三层挑窗，顶上「科技樓」，再上面两片往外张的墙夹着一个圆鼓，托着银色圆顶（V0001:304）。"""
    N_, W_, S_, E_ = [np.array(p) for p in ((163.5, 8.2), (157.1, 1.3), (151.4, 6.4), (158.4, 13.3))]
    zt = LV[6]
    # 西南面
    L, F = look(W_, S_)
    b0, b1, PJ = .68, 6.02, .85
    H = [(2.85, 4.25, 19.75, 21.40), (1.5, 5.2, LV[1] + .95, LV[1] + 2.35), (1.6, 4.4, 1.5, 3.3)]
    F.wall(W, 0, L, -.3, zt + 1.15, H, .25), dirty(F, 0, L, .05, zt - .3, H, .6)
    for h, k in zip(H, (2, 4, 3)):
        window(F, *h, -.18, k, .68), F.box(W, h[0] - .1, h[1] + .1, 0, .10, h[2] - .10, h[2], "b", .012)
    F.box("TechWhiteD", 1.3, 5.4, 0, .62, LV[1] + 2.45, LV[1] + 2.62, "", .015)
    for f in range(1, 7):
        for a, b in ((0, b0), (b1, L)) if 3 <= f <= 5 else ((0, L),):
            F.box(OR, a, b, -.01, .026, LV[f] - .17, LV[f] + .17, "b", .006)
    F.box("TechCoping", -.05, L + .05, -.25, .05, zt + 1.13, zt + 1.25, "", .012)
    G = Frame(m, F.pt(0, PJ, 0)[:2], F.a, F.o)
    for f in (4, 3, 2):                                   # 5、4、3 层的挑窗
        z = LV[f + 1]
        F.box(OR, b0, b1, 0, PJ, z - .63, z + .02, "b", .012), F.box(W, b0, b1, 0, PJ, LV[f] + .02 if f > 2 else LV[f] - .05, LV[f] + .95, "", .012), F.box(W, b0 - .01, b1 + .01, 0, PJ + .02, z - 1.70, z - 1.32, "", .012)
        F.box("TechCoping", b0 - .05, b1 + .05, 0, PJ + .07, LV[f] + .95, LV[f] + 1.02, "", .010)
        for za, zb in ((z - 1.32, z - .63), (LV[f] + 1.02, z - 1.70)):
            tall = zb - za > .8
            window(G, b0 + .04, b1 - .04, za, zb, -.06, 5 if tall else 4, 0)
            for (p, q) in (((b1, 0), (b1, PJ)), ((b0, PJ), (b0, 0))):    # 两侧的玻璃
                a, b = F.pt(*p, 0)[:2], F.pt(*q, 0)[:2]
                T = Frame(m, a, np.subtract(b, a), np.asarray(F.a) * (1 if p[0] == b1 else -1))
                window(T, .04, PJ - .04, za, zb, -.05, 1, 0)
        for _ in range(9):                                # 粉梁和窗台下淌的脏水
            ag.run(G, rng, "TechWhiteD", rng.uniform(b0 + .2, b1 - .2), LV[f] + .93, rng.uniform(.08, .36), rng.uniform(.2, .7), .0065)
        for _ in range(7):
            ag.run(G, rng, "TechPeachD", rng.uniform(b0 + .2, b1 - .2), z - .02, rng.uniform(.06, .2), rng.uniform(.2, .55), .0065)
    z = LV[5]
    F.box(W, b0, b1, 0, PJ, z + .02, z + .92, "", .012), F.box("TechPeachD", b0 - .06, b1 + .06, 0, PJ + .08, z + .92, z + 1.02, "", .012)
    for s in (.95, 1.5, 2.6, 3.7, 4.9, 5.6):
        ag.run(G, rng, "TechWhiteD", s, z + .9, rng.uniform(.12, .4), rng.uniform(.3, .85), .0065)
    pipe(F, 6.42, .1, zt - .1, .12), F.box("SteelGrey", 6.34, 6.50, .02, .2, zt - .1, zt + .02, "", 0)
    for z in np.arange(1.6, zt - .5, 1.9):
        F.box("Rust", 6.34, 6.50, .02, .19, z, z + .05, "b", 0)
    for i, ch in enumerate("科技樓"):
        lt.put(F, "SignBronze", ch, 2.05 + 1.38 * i, zt + .42 - .05 * i, 1.0, .05, .06, "FZSTK.TTF")
    for i in range(8):                                    # 落款
        F.box("SignBronze", 5.62, 5.69, .012, .028, zt + .55 - .13 * i, zt + .62 - .13 * i, "b", 0)
    # 东南、西北、东北三面
    for (a, b), wins in (((S_, E_), ((.95, .8, 1), (7.35, 1.3, 1))), ((N_, W_), ((1.2, 1.2, 0), (7.95, 1.1, 1))), ((E_, N_), ())):
        L, F = look(a, b)
        H = []
        for f in range(6):
            z = LV[f + 1]
            for s, w, tall in wins:
                H += [(s, s + w, z - 1.15, z - .78), (s, s + w, z - 2.75, z - 1.62)] if tall else [(s, s + w, z - 1.38, z - 1.02), (s, s + w, z - 2.66, z - 2.30)]
            if not wins and f:
                H.append((L / 2 - 1.0, L / 2 + 1.0, LV[f] + .02, LV[f] + 2.5)) if f < 5 else None
        F.wall(W, 0, L, -.3, zt + .25, H, .22), dirty(F, 0, L, .05, zt - .3, H, .55), bands(F, L, range(1, 7))
        for h in H:
            if wins:
                window(F, *h, -.15, 2 if h[1] - h[0] > 1 else 1, 0)
            else:
                F.face("Dark", h[0], h[1], h[2], h[3], -.21)
            if wins and rng.random() < .5:
                ag.run(F, rng, "TechWhiteD", rng.uniform(h[0], h[1]), h[2] - .02, rng.uniform(.04, .1), rng.uniform(.2, .8), .0065)
        if (a == S_).all():
            for f in (1, 2):
                ac(F, 1.25, LV[f + 1] - 3.45)
                m.tube("PaintWhite", [F.pt(1.9, .06, LV[f + 1] - 3.0), F.pt(1.95, .06, LV[f + 1] - 2.0), F.pt(1.92, .04, LV[f + 1] - 1.6)], .025, 6)
        if (a == N_).all():                                # 墙脚一排粉红的宣传栏
            F.box("SteelGrey", .8, 7.6, .02, .09, 1.5, 3.2, "", .01), F.box("ClothPink", .9, 7.5, .09, .094, 1.6, 3.1, "b", 0)
            for i in range(7):
                F.box("Paper", 1.05 + .92 * i, 1.75 + .92 * i, .094, .098, 1.75 + rng.uniform(0, .1), 2.9, "b", 0)
            pipe(F, .4, .1, zt - .1, .12)
        F.box("GreyBrick", 0, L, 0, .03, 0, .45, "b", .006), F.box("TechCoping", 0, L, -.25, .04, zt + .24, zt + .34, "", .012)
    q = [tuple(p) for p in (W_, N_, E_, S_)]
    lid(q[::-1], zt + .02)
    # 往外张的两片墙：底窄顶宽，后面用斜墙连上
    z1, top = zt + 3.05, []
    for (a, b), s0, s1, s2 in (((S_, E_), 1.15, 7.7, 9.1), ((N_, W_), None, None, None)):
        L, F = look(a, b)
        if s0 is None:
            s0, s1, s2 = L - 1.15, L - 7.7, L - 9.1
        g = 1 if s1 > s0 else -1
        for o, k in ((0.0, 1), (-.32, -1)):
            m.quad(W, F.pt(s0, o, zt + .2), F.pt(s1, o, zt + .2), F.pt(s2, o, z1), F.pt(s0, o, z1), F.vec(0, k, 0))
        m.quad(W, F.pt(s0, 0, zt + .2), F.pt(s0, -.32, zt + .2), F.pt(s0, -.32, z1), F.pt(s0, 0, z1), F.vec(-g, 0, 0)), m.quad(W, F.pt(s1, 0, zt + .2), F.pt(s1, -.32, zt + .2), F.pt(s2, -.32, z1), F.pt(s2, 0, z1), F.vec(g, 0, -.4))
        F.box("TechCoping", min(s0, s2) - .04, max(s0, s2) + .04, -.36, .05, z1 - .02, z1 + .08, "", .012), ag.run(F, rng, "TechWhiteD", (s0 + s2) / 2, z1 - .03, .5, .9, .0065)
        for _ in range(14):
            ag.run(F, rng, "TechWhiteD", rng.uniform(min(s0, s1) + .3, max(s0, s1) - .3), z1 - .03, rng.uniform(.08, .4), rng.uniform(.5, 2.2), .0065)
        top.append((F.pt(s1, -.16, zt + .2), F.pt(s2, -.16, z1), F.pt(s0, -.16, z1)))
    (a0, a1, a2), (b0_, b1_, b2) = top
    m.quad(W, a0, b0_, b1_, a1, (.7, .7, -.3)), m.quad("TechWhiteD", a0, b0_, b1_, a1, (-.7, -.7, .3))
    # 圆鼓和里头的窗，朝西南
    d = np.array([-(S_ - W_)[1], (S_ - W_)[0]]) / np.linalg.norm(S_ - W_)
    C = (N_ + W_ + S_ + E_) / 4 + d * 1.05
    az = math.degrees(math.atan2(d[1], d[0]))
    R = 2.75
    m.cyl(W, *C, R, zt, z1, az - 100, az + 100, n=48), m.cyl(W, *C, R + .42, z1 - .16, z1 + .12, n=64, cap=True), m.cyl("TechWhiteD", *C, R + .425, z1 - .16, z1 - .10, n=64)
    v = np.radians(np.linspace(0, 360, 65))
    deck(W, np.stack([C[0] + (R - .3) * np.cos(v), C[1] + (R - .3) * np.sin(v)], 1), np.stack([C[0] + (R + .42) * np.cos(v), C[1] + (R + .42) * np.sin(v)], 1), z1 - .16, -1)
    poly = [a1[:2], a2[:2], b2[:2], b1_[:2]]
    m.poly("RoofGrey", [tuple(p) for p in (poly if sum(p[0] * q_[1] - q_[0] * p[1] for p, q_ in zip(poly, poly[1:] + poly[:1])) > 0 else poly[::-1])], z1 - .05)
    F = Frame(m, C + d * (R + .02), (d[1], -d[0]), d)
    F.box(W, -1.38, 1.38, -.42, .02, zt + .78, zt + 2.80, "", .012), window(F, -1.26, 1.26, zt + .90, zt + 2.68, .05, 3, 0)
    # 银色圆顶：一瓣一瓣的铁皮，瓣和瓣之间压着棱，皮子有些起皱；两道锈了的导轨翻过顶，上面扣一块盖板
    Rd, z0, n = 3.02, z1 + .12, 36
    zc = z0 + 2.32
    v = np.linspace(-.875, math.pi / 2 - .02, 26)
    for i in range(n):
        a = np.linspace(i, i + 1, 6) * 2 * math.pi / n
        ph, am = rng.uniform(0, 6), rng.uniform(.004, .014)
        P = np.array([[(lambda rr: (C[0] + rr * math.cos(t) * math.cos(u), C[1] + rr * math.cos(t) * math.sin(u), zc + rr * math.sin(t)))(Rd + .020 * math.sin(math.pi * j / 5) + am * math.sin(9 * t + ph) * math.sin(math.pi * j / 5)) for j, u in enumerate(a)] for t in v])
        du, dv = np.gradient(P, axis=1), np.gradient(P, axis=0)
        nr = np.cross(du, dv)
        nr /= np.linalg.norm(nr, axis=2)[..., None] + 1e-9
        nr *= np.sign((nr * (P - [*C, zc])).sum(2))[..., None]
        m.grid("DomeSteel" if rng.random() < .8 else "DomeSteelB", P, nr, np.array([[(u * Rd, -t * Rd) for u in a] for t in v]))
        m.tube("DomeSteelB", [(C[0] + (Rd + .004) * math.cos(t) * math.cos(a[0]), C[1] + (Rd + .004) * math.cos(t) * math.sin(a[0]), zc + (Rd + .004) * math.sin(t)) for t in v[:-2]], .014, 5)
    m.cyl("DomeSteelB", *C, Rd * math.cos(.875) + .09, z0 - .02, z0 + .16, n=64, cap=True)
    e = np.array([d[1], -d[0]])
    rot = math.radians(-14)
    d2 = d * math.cos(rot) + e * math.sin(rot)
    e2 = np.array([d2[1], -d2[0]])
    for k in (-.78, .78):
        t = np.linspace(-.72, 1.95, 34)
        rr = math.sqrt(Rd ** 2 - k * k) + .05
        c_ = [(*(C + d2 * rr * math.cos(q_) + e2 * k), zc + rr * math.sin(q_)) for q_ in t]
        m.tube("RailRust", c_, .062, 6), m.tube("DomeSteelB", [(p[0] + e2[0] * .12, p[1] + e2[1] * .12, p[2]) for p in c_], .03, 5)
    F = Frame(m, C, e2, d2)
    F.box("DomeSteelB", -1.05, 1.05, -.75, .75, zc + Rd - .12, zc + Rd + .16, "", .03), F.box("SteelGrey", -1.12, 1.12, -.82, .82, zc + Rd + .16, zc + Rd + .20, "", .01)


if __name__ == "__main__":
    e = long_wing()
    link(e), art(), tower(), hall(), shed()
    m.save(OUT / "SM_Tech.glb")
    print("Tech", m.count(), sorted(m.d))
