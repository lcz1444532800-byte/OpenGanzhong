"""河与教学楼之间的小花园：小报告厅旁窄道出来的紫藤花架、东西向乱石板路、樱花树、六角亭。

依据：V0002 的 38～67 秒（花架、石板路两侧）、P0016（六角亭）、卫星图（楼和河的距离；路被楼影盖住，位置是推算）。
本地坐标和 south_site.py 一样。用法：python tools/gen/river_garden.py
输出 SM_RiverGarden.glb、SM_GardenVines.glb（藤蔓，不挡人）和 instances_Garden.json。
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

W = 4.6                      # 石板路宽
YP, X0, X1 = 25.45, 65.4, 81.9   # 花架中线、两头
PAV = (95.2, 25.45)          # 六角亭
Y0, Y1 = 6.0, 104.7          # 石板路从小报告厅门前到致远路


def path_x(y):
    """石板路中线：接着小报告厅门前的乱石小路，绕过半圆厅后笔直往东。"""
    return float(np.interp(y, [-20, 7, 10, 13, 16, 19], [81.91, 81.91, 82.4, 83.6, 84.35, 84.6]))


def main():
    rng = np.random.default_rng(97)
    m, v, INST = Mesh(), Mesh(), {}
    Q = Frame(m, (0, 0), (1, 0), (0, 1))

    wob = lambda v, k: v + rng.normal(0, k, len(v))  # 差不多等距，但不齐

    def put(kind, x, y, z=0.0, yaw=None, s=1.0):
        INST.setdefault(kind, []).append((x, y, z, rng.uniform(0, 360) if yaw is None else yaw, s))

    def band(mat, a, b, z, up=(0, 0, 1)):
        p = np.array([[(x, y, z) for x, y in q] for q in (a, b)], float)
        m.grid(mat, p, np.broadcast_to(np.array(up, float), p.shape).copy(), p[..., [1, 0]] * [1, -1])

    def edge(line, side, w=.12, h=.13):
        nt.curb_line(m, rng, line, side, w, -.05, h)

    def hedge(x0, y0, x1, y1, w=.8, h=.75, low=.12):
        nt.hedge(m, put, rng, x0, y0, x1, y1, .1, w, h, low)

    # ---- 乱石板路
    ys = np.concatenate([np.linspace(Y0, 21, 24), np.linspace(23, Y1, 40)])
    a, b = [(path_x(y) - W / 2, y) for y in ys], [(path_x(y) + W / 2, y) for y in ys]
    nt.crazy(m, rng, lambda s_, t_: (path_x(s_) + t_, s_), Y0, Y1, -W / 2, W / 2, .095, border=.46, sides=(1, 0))
    cut = lambda L, lo, hi: ([p for p in L if p[1] < lo] + [(path_x(lo) + (L[0][0] - path_x(L[0][1])), lo)], [(path_x(hi) + (L[0][0] - path_x(L[0][1])), hi)] + [p for p in L if p[1] > hi])
    for q, sd, lo, hi in ((a, (-1, 0), 23.9, 27.0),):  # 只有靠教学楼一侧有石沿，对着花架断开；靠河一侧是绿篱和土边（V0002:54s）
        for part in cut(q, lo, hi):
            edge(part, np.array(sd, float))
    nt.silt(m, rng, [(path_x(y) + W / 2 + .03, y) for y in ys if y > 27.4], .1005, (-1, 0), .24), nt.silt(m, rng, [(path_x(y) - W / 2 + .01, y) for y in ys if y > 27.4], .1005, (1, 0), .12)
    # 去亭子、再到廊桥头的小路
    for x0, x1, w in ((path_x(26) + W / 2, PAV[0] - 2.4, 1.3), (PAV[0] + 2.4, 107.0, 1.3)):
        yy = lambda x: YP + (0 if x < PAV[0] else (x - PAV[0]) / 12 * .85)
        nt.crazy(m, rng, lambda s_, t_: (s_, yy(s_) + t_), x0, x1, -w, w, .09, .19, .16)
        for sg in (-1, 1):
            edge([(x0 + .15, yy(x0) + sg * w), (x1, yy(x1) + sg * w)], np.array([0, sg], float), .12, .13)

    # ---- 花架：棕红木柱、横梁、冰裂格挂落、两侧条凳
    hw, H, n = 1.42, 2.62, 6
    bay = (X1 - X0) / n
    nt.relief_yard(m, put, rng, X0 - .2, X1 + .38, YP - 1.75, YP + 1.75, .10, nt.plaid(4, 1, False), dirt=.6)
    for sg in (-1, 1):
        y = YP + sg * 1.75
        Q.box("Curb", X0 - .2, X1 + .3, *sorted((y, y + sg * .12)), -.05, .13, "u")
        y = YP + sg * hw
        for i in range(n + 1):
            x = X0 + bay * i
            Q.box("RailStone", x - .15, x + .15, y - .15, y + .15, 0, .24, "u"), Q.box("RedWood", x - .085, x + .085, y - .085, y + .085, .2, H, "u")
        Q.box("RedWood", X0 - .55, X1 + .55, y - .06, y + .06, H, H + .17), Q.box("RedWood", X0, X1, y - .03, y + .03, H - .46, H - .40)
        for i in range(n):
            xa, xb = X0 + bay * i + .085, X0 + bay * (i + 1) - .085
            r = np.random.default_rng(300 + i)
            K = Frame(m, (xa, y), (1, 0), (0, 1))
            L = xb - xa
            top = np.sort(r.uniform(.05, L - .05, 9))
            for k, t in enumerate(top):  # 冰裂纹：长短不一的斜木条互相搭
                u = np.clip(t + r.uniform(-.42, .42), .02, L - .02)
                m.tube("RedWood", [K.pt(t, 0, H - .01), K.pt(u, 0, H - .41)], .014, 5)
                if k:
                    f = r.uniform(.25, .75)
                    m.tube("RedWood", [K.pt(top[k - 1], 0, H - .40 * f), K.pt(t, 0, H - .40 * (1 - f))], .012, 5)
            for e, d in ((0, 1), (L, -1)):  # 柱头两边的角花
                m.tube("RedWood", [K.pt(e, 0, H - .95), K.pt(e + d * .10, 0, H - .72), K.pt(e + d * .32, 0, H - .50), K.pt(e + d * .42, 0, H - .42)], .02, 5)
            yb = y - sg * .30  # 条凳
            for s in (.35, L - .35):
                Q.box("Concrete", xa + s - .07, xa + s + .07, yb - .17, yb + .17, .09, .42, "u")
            for k in range(4):
                Q.box("RedWood", xa + .06, xb - .06, yb - .19 + k * .10, yb - .19 + k * .10 + .08, .42, .465)
    for x in np.arange(X0 - .4, X1 + .5, .62):  # 顶上一根根横梁，两头挑出、削尖
        Q.box("RedWood", x - .035, x + .035, YP - hw - .45, YP + hw + .45, H + .17, H + .31)
    # 藤：从柱脚盘上去，在顶上铺开；春天挂紫花
    from plants import leaves, unit
    pts = []
    for i in range(0, n + 1):
        for sg in (-1, 1):
            if (i + (sg > 0)) % 2:
                continue
            x, y = X0 + bay * i, YP + sg * hw
            t = np.linspace(0, 1, 26)
            m2 = [(x + .13 * math.cos(9 * k + i), y + .13 * math.sin(9 * k + i), .1 + 2.75 * k) for k in t]
            v.tube("Bark", m2, .035 - .015 * t, 7)
            for j in range(5):
                a_ = rng.uniform(-.9, .9) + (0 if sg < 0 else math.pi)
                p = [np.array(m2[-1])]
                for k in range(8):
                    a_ += rng.normal(0, .35)
                    q = p[-1] + [.42 * math.sin(a_), .42 * math.cos(a_) * 1.0, 0]
                    q[1] = np.clip(q[1], YP - 1.95, YP + 1.95)
                    q[0], q[2] = np.clip(q[0], X0 - .7, X1 + .7), H + .34 + .10 * math.sin(k * 1.7 + j)
                    p.append(q)
                v.tube("Bark", p, np.linspace(.018, .006, 9), 5)
                pts += p[1:]
    pts = np.array(pts)
    k = 15000
    c0 = pts[rng.integers(0, len(pts), k)] + rng.normal(0, 1, (k, 3)) * [.34, .30, .10]
    c0[:, 2] = np.maximum(c0[:, 2], H + .12 + .3 * (rng.random(k) - .8))
    leaves(v, "LeafVine", rng, c0, rng.normal(0, .7, (k, 3)) + [0, 0, -.25], np.tile([0, 0, 1.0], (k, 1)) + rng.normal(0, .35, (k, 3)), .12, .055, .2, .2, .5)
    B, D = [], []
    for _ in range(230):  # 一串串紫花
        p = pts[rng.integers(len(pts))] + rng.normal(0, .25, 3) * [1, 1, 0]
        L, q = rng.uniform(.22, .42), 60
        t = rng.random(q)
        an = rng.uniform(0, 6.28, q)
        rr = .055 * (1 - .75 * t)
        B.append(np.stack([p[0] + rr * np.cos(an), p[1] + rr * np.sin(an), H + .16 - L * t], 1)), D.append(np.stack([np.cos(an), np.sin(an), 0 * an - .35], 1))
    B, D = np.concatenate(B), np.concatenate(D)
    leaves(v, "LeafWist", rng, B, D, D, .040, .034, .3, .2, .4)

    # ---- 六角亭（P0016）：红柱、灰瓦攒尖、翘角
    px, py = PAV
    R, ze, zt = 2.25, 3.05, 5.05
    hexa = lambda r, z, off=0.0: [(px + r * math.cos(math.pi / 3 * i + off), py + r * math.sin(math.pi / 3 * i + off), z) for i in range(7)]
    for r, z0, z1 in ((R + .85, -.1, .20), (R + .5, .20, .38)):
        p = hexa(r, 0)
        for i in range(6):
            q0, q1 = p[i], p[i + 1]
            nx, ny = (q0[0] + q1[0]) / 2 - px, (q0[1] + q1[1]) / 2 - py
            m.quad("GraniteSteps", (*q0[:2], z0), (*q1[:2], z0), (*q1[:2], z1), (*q0[:2], z1), (nx, ny, 0))
        m.poly("SlabWalk", [k[:2] for k in p[:6]], z1)
    P = hexa(R, 0)
    for i in range(6):
        x, y, _ = P[i]
        m.cyl("RailStone", x, y, .19, .36, .50, r1=.15, n=18, cap=True), m.cyl("RedLacquer", x, y, .115, .48, ze + .05, n=18)
        x2, y2, _ = P[i + 1]
        L = math.dist((x, y), (x2, y2))
        o = ((x + x2) / 2 - px, (y + y2) / 2 - py)
        F = Frame(m, (x, y), (x2 - x, y2 - y), o)
        F.box("RedLacquer", 0, L, -.06, .06, ze - .20, ze + .02), F.box("RedLacquer", .1, L - .1, -.02, .02, ze - .28, ze - .24), F.box("RedLacquer", .1, L - .1, -.02, .02, ze - .60, ze - .56)
        for k_, s in enumerate(np.arange(.14, L - .1, .185)):
            d = .32 + (.16 if min(s, L - s) < .34 else 0)
            F.box("RedLacquer", s - .012, s + .012, -.012, .012, ze - .24 - d, ze - .24)
            if k_ % 2 and s + .2 < L - .1:
                F.box("RedLacquer", s, s + .185, -.012, .012, ze - .44, ze - .416)
        if abs(o[0]) > .3 * abs(o[1]) and abs(o[1]) < .6:
            continue
        F.box("PaintWhite", .13, L - .13, -.09, .09, .38, .80, "ub"), F.box("RedLacquer", .13, L - .13, -.22, .16, .80, .86)
        for s in np.arange(.24, L - .16, .17):
            m.tube("RedLacquer", [F.pt(s, .12 + .30 * math.sin(w * 1.9) * w, .86 + .46 * w) for w in np.linspace(0, 1, 5)], .016, 5)
        F.box("RedLacquer", .1, L - .1, .37, .44, 1.30, 1.36)
    ov = R + 1.05

    def roof(i, u, t):
        """第 i 面，u 沿檐口 -1～1，t 从檐口 0 到宝顶 1。"""
        a0, a1 = math.pi / 3 * i, math.pi / 3 * (i + 1)
        k = abs(u) ** 3.5 * (1 - t) ** 2.2
        r = ov * (1 - t) * (1 + .09 * k) + .10 * t
        p0, p1 = np.array([math.cos(a0), math.sin(a0)]) * r, np.array([math.cos(a1), math.sin(a1)]) * r
        q = p0 + (p1 - p0) * (u + 1) / 2
        return np.array([px + q[0], py + q[1], ze - .12 + (zt - ze) * t ** 1.45 + .62 * k + .32 * t])
    U, T = np.linspace(-1, 1, 17), np.linspace(0, 1, 13)
    for i in range(6):
        g = np.array([[roof(i, u, t) for u in U] for t in T])
        nr = np.cross(np.gradient(g, axis=1), np.gradient(g, axis=0))
        nr *= np.where(nr[..., 2:] < 0, -1, 1)
        nr /= np.linalg.norm(nr, axis=2)[..., None] + 1e-9
        nr[-1] = nr[-2]
        uv = np.dstack([np.tile(U * 1.6, (13, 1)), np.tile(-T[:, None] * 3, (1, 17))])
        m.grid("RoofTileGrey", g + [0, 0, .12], nr, uv), m.grid("RedLacquer", g, -nr, uv)
        for u0, u1, a_, b_ in zip(U, U[1:], g[0], g[0][1:]):  # 檐口
            m.quad("RedLacquer", a_, b_, b_ + [0, 0, .12], a_ + [0, 0, .12], (a_[0] - px, a_[1] - py, 0))
        for w in np.linspace(-.93, .93, 13):  # 筒瓦：垂直檐口往上，到戗脊为止
            q = [roof(i, w / max(1 - t, 1e-3), t) + [0, 0, .135] for t in np.linspace(0, 1 - abs(w), 9) if abs(w) / max(1 - t, 1e-3) <= 1.001]
            if len(q) > 2:
                m.tube("RoofTileGrey", q, .045, 6)
        q = [roof(i, -1, t) + [0, 0, .20] for t in np.linspace(0, 1, 14)]
        d = q[0] - q[1]
        m.tube("RoofTileGrey", [q[0] + d * 1.3 + [0, 0, .20]] + q, [.03] + [.075] * 14, 8)
    for (r0, z0), (r1, z1) in zip(*(lambda k: (k, k[1:]))([(.26, 0), (.30, .12), (.14, .22), (.22, .42), (.24, .55), (.12, .72), (.05, .86), (.001, 1.02)])):
        m.cyl("RoofTileGrey", px, py, r0, zt + .30 + z0, zt + .30 + z1, r1=max(r1, 1e-3), n=20)

    for y in range(36, 104, 13):  # 路边矮灯（位置猜的）
        x = path_x(y) + W / 2 + .35
        m.cyl("Dark", x, y, .09, 0, .4, n=14, cap=True), m.cyl("Dark", x, y, .04, .4, 2.75, n=12)
        m.cyl("Lamp", x, y, .13, 2.75, 3.10, r1=.17, n=16, cap=True), m.cyl("Dark", x, y, .26, 3.10, 3.22, r1=.05, n=16, cap=True)

    # ---- 绿化：路南一排刷白树干的樱花，路北绿篱、球灌木和樱花，再往北是杂树
    pxs = path_x(60)
    clear = lambda x, y: math.dist((x, y), PAV) > 5.2 and not (23 < y < 28.2)
    for y in wob(np.arange(30.6, 102, 5.1), .55):
        put("Cherry" + "ABCDEF"[int(rng.integers(6))], pxs - W / 2 - 1.9 + rng.normal(0, .25), y, .03, None, rng.uniform(1.05, 1.42))
    for y in wob(np.arange(33.2, 102, 6.4), .8):
        put("Cherry" + "ABCDEF"[int(rng.integers(6))], pxs + W / 2 + 2.5 + rng.normal(0, .35), y, .03, None, rng.uniform(1.0, 1.38))
    for y in wob(np.arange(38, 101, 9.5), 1.4):
        put("Cherry" + "ABCDEF"[int(rng.integers(6))], 74.6 + rng.normal(0, 1.0), y, .03, None, rng.uniform(.75, 1.1))
    hedge(pxs + W / 2 + .75, 28.6, pxs + W / 2 + .75, 103.8)
    for y in wob(np.arange(31.0, 103, 3.4), .55):
        put("BallA" if rng.random() < .75 else "BallB", pxs + W / 2 + 1.95 + rng.normal(0, .18), y, 0, None, rng.uniform(.65, 1.4))
    for y in wob(np.arange(33.1, 103, 5.1), .7):
        put("BallA", pxs - W / 2 - 1.0 + rng.normal(0, .12), y, 0, None, rng.uniform(.6, 1.15))
    for y in (22.6, 28.4):  # 花架出口两旁的球灌木
        for x in (79.4, 80.9):
            put("BallA", x, y, 0, None, rng.uniform(1.0, 1.25))
    for x in np.arange(66.8, 78, 1.9):  # 花架靠教学楼一侧
        put("BallA", x, 28.1, 0, None, rng.uniform(.75, 1.0))
    spots = []
    bank = lambda y: float(np.interp(y, [-18, 27, 106], [114.2, 111.0, 107.4]))
    for _ in range(900):
        x, y = rng.uniform(92.4, 104), rng.uniform(30, 102)
        if len(spots) < 30 and x < bank(y) - 7.0 and clear(x, y) and all(math.dist((x, y), q) > 4.3 for q in spots):
            spots.append((x, y))
            put(("TreeA", "TreeB", "TreeC", "TreeD", "TreeE")[int(rng.integers(5))], x, y, 0, None, rng.uniform(.75, 1.05))
    for y in np.arange(28.5, 104, 1.1):  # 落叶被风扫到路两边（P0006），中间只有零星几片
        for sx, k in ((-W / 2 - .3, .8), (W / 2 + .1, .85), (-W / 2 + .45, .45), (W / 2 - .5, .45), (0, .10)):
            if rng.random() < k:
                put("Litter" + "AB"[int(rng.integers(2))], pxs + sx + rng.normal(0, .25), y + rng.uniform(-.5, .5), .10, None, rng.uniform(.7, 1.3))
    pav = lambda x, y: np.hypot(x - PAV[0], y - PAV[1]) - 3.2
    for x0, x1, y0, y1, aw in ((69.6, pxs - W / 2 - .13, 28.6, 104.2, None), (pxs + W / 2 + .02, 103, 28.0, 104.2, lambda x, y: np.minimum(pav(x, y), np.interp(y, [-18, 27, 106], [114.2, 111.0, 107.4]) - 5.2 - x)),
                              (81.0, 104, 8, 23.6, lambda x, y: np.minimum(pav(x, y), x - np.interp(y, [7, 10, 13, 16, 19], [81.91, 82.4, 83.6, 84.35, 84.6]) - W / 2 - .02))):
        nt.lawn(m, put, rng, x0, x1, y0, y1, .075, away=aw, weeds=.24)
    for y in np.arange(28, 104, .32):  # 石板路靠河一侧没有石沿，杂草从土边长到石板上（V0002:54s）
        if rng.random() < .75:
            put(("WeedA", "WeedB", "GrassC")[int(rng.integers(3))], pxs + W / 2 + rng.uniform(-.06, .22), y, .07, None, rng.uniform(.45, .85))

    for y in np.arange(29, 104, .85):  # 落花，只有春天看得见；落叶只有几片
        for _ in range(2):
            put("PetalA" if rng.random() < .5 else "PetalB", pxs + rng.uniform(-W / 2 + .3, W / 2 - .3), y, .097, None, rng.uniform(.8, 1.3))
        put("PetalA", pxs - W / 2 - rng.uniform(.6, 3.2), y, .02, None, 1.3)
        if rng.random() < .30:
            put("LitterB", pxs + rng.uniform(-2, 2), y, .097, None, rng.uniform(.7, 1.1))
    for M, n_ in ((m, "RiverGarden"), (v, "GardenVines")):
        nt.warp(M)
        M.save(ROOT / "generated" / "meshes" / f"SM_{n_}.glb")
        print(n_, M.count(), sorted(M.d))
    out = nt.dump(ROOT / "generated" / "instances_Garden.json", INST, 97, nt.relief)
    print({k_: len(vv) for k_, vv in out.items()})


if __name__ == "__main__":
    main()
