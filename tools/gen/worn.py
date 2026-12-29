"""方块的「旧」做法：棱不是一条直线，宽窄不一，有磕碰；离棱几厘米以内带一个「磨损」标记，材质据此露底、掉漆、积灰。

标记随法线走（法线长度 = 10 + 编码/8），存盘时变成顶点颜色：红 = 1－磨损，绿 = 这一块料自己的深浅。
依据：P0001 灯脚、箅子边的水泥，P0017 花池，V0002 石板路两边半埋的条石，V0004 花坛红砖边。
"""
import math
import re
from pathlib import Path

import numpy as np

_src = (Path(__file__).resolve().parents[1] / "import_detail.py").read_text(encoding="utf-8")
_blk = _src[_src.index("SURFACES = {"):]
TEXOF = dict(re.findall(r'"(\w+)": \("(\w+)",', _blk[:_blk.index("\n}")]))
STONE = {"DormWall", "OxStone", "PaverRelief", "BankStone", "BaseTile", "BrickTile", "BrownStone", "Concrete", "Court", "Curb", "FanPave", "Frieze", "GraniteDark", "GranitePale", "GraniteRed", "GraniteSteps", "GreyBrick", "GymGrey", "GymWhite",
         "HistBrick", "OldConcrete", "PaverRed", "Paving", "PavingEdge", "RockFace", "RoofTile", "Roughcast", "ShopTile", "Slab", "SlabDark", "SquareTile", "Stucco", "Terracotta", "Terrazzo", "Vase", "WhiteStrip", "WhiteTile", "Motto", "Roof"}
WOOD = {"BoardWood", "BoardWoodB", "RedWood", "BenchRed", "Bark", "SignWood", "BoatWoodA", "BoatWoodB", "BoatWoodC", "RedPillar", "RedLacquer"}
SOFT = {"Silt", "DirtDry", "DirtPale", "SoilDry", "BedSoil", "BedSoilB", "Ground", "Rope", "Moss", "Pelmet", "HedgeCore", "ClipCore", "Tar", "Dark", "Paper", "LotusCore", "LotusPod", "Petal", "Lamp", "RoomDark", "RoomGrey", "Soil"}


def kind(mat):
    """石 = 石头水泥砖墙（会磕掉角），木，漆 = 金属和油漆（棱上掉漆），空 = 不管。"""
    t = TEXOF.get(mat)
    if mat in WOOD or t == "Bark":
        return "木"
    if t in STONE:
        return "石"
    if mat in SOFT or mat.startswith(("Line", "Glass", "Cloth", "Curtain", "Leaf")) or t:
        return ""
    return "漆"


def code(n, e, tone):
    """给单位法线带上标记。e：0～1 离棱多近；tone：0～1 这块料的深浅。"""
    v = np.round(np.clip(e, 0, 1) * 15) + 16 * np.round(np.clip(tone, 0, 1) * 14)
    return np.asarray(n, float) * (10 + np.asarray(v) / 8)[..., None]


def wash(n, w):
    """给单位法线带上「水渍有多重」（0～1）。存盘时变成顶点颜色的蓝：蓝 = 1－水渍。0 的地方和旁边的墙一模一样，所以水痕的边是化开的。"""
    return np.asarray(n, float) * (60 + 20 * np.clip(np.asarray(w, float), 0, 1))[..., None]


def decode(n):
    """→ (单位法线, 顶点颜色 uint8 (k,4) 或 None)"""
    L = np.linalg.norm(n, axis=1)
    on, wet = (L > 9.9) & (L < 50), L >= 50
    u = n / np.maximum(L, 1e-9)[:, None]
    c = np.full((len(n), 4), 255, np.uint8)
    if on.any():
        v = np.clip(np.round((L[on] - 10) * 8), 0, 239).astype(int)
        c[on, 0], c[on, 1] = 255 - (v % 16) * 17, (v // 16) * 17
    if wet.any():
        c[wet, 2] = np.clip(np.round(255 * (1 - (L[wet] - 60) / 20)), 0, 255)
    return u.astype(np.float32), (c if on.any() or wet.any() else None)


def _seed(p):
    return int(abs(p[0] * 7919.3 + p[1] * 104729.7 + p[2] * 1299.1) * 100) % (2 ** 32)


def radii(rng, n, b, small, brittle):
    """一条棱上 n 个截面各自的圆角大小：先是缓缓的宽窄，再是零星磕碰。"""
    k = b * np.clip(.75 + .32 * np.sin(np.arange(n) * rng.uniform(.5, 1.4) + rng.uniform(0, 6)) + rng.normal(0, .22, n), .30, 1.7)
    if brittle:
        hit = rng.random(n) < brittle
        k[hit] += rng.uniform(.004, .024, hit.sum()) * rng.random(hit.sum())
    return np.minimum(k, small * .34)


def rough_box(F, mat, lo, hi, on, b, k):
    """F 是立面坐标，lo/hi 是两个对角，on[(轴, 0或1)] 是这个面做不做。"""
    P0 = np.array(F.pt(*lo), float)
    A = np.array([F.vec(1, 0, 0), F.vec(0, 1, 0), (0, 0, 1)], float)
    lo, hi = np.array(lo, float), np.array(hi, float)
    D = hi - lo
    small = D.min()
    rng = np.random.default_rng(_seed((P0[0], P0[1], P0[2] + D[0])))
    tone = float(np.clip(rng.normal(.5, .20), 0, 1))
    step = (.075 if P0[2] < 1.0 and D.max() < 1.6 else (.13 if D.max() < 2.6 else .26) if P0[2] < 1.9 else .36 if P0[2] < 3.6 else .9) * (1 if k == "石" else 1.7)
    N = [int(np.clip(round(d / max(step, d / 90)), 1, 90)) for d in D]
    br = {"石": .055, "木": .02}.get(k, 0)
    cor = {}
    for c in np.ndindex(2, 2, 2):
        cor[c] = min(b * rng.uniform(.6, 1.6) + (rng.uniform(.005, .026) if br and rng.random() < .15 else 0), small * .34)
    R = {}   # (轴 w, 另两轴的哪一头) → 每个截面的 (位置, 圆角)
    for w in range(3):
        a, c = [q for q in range(3) if q != w]
        for i in (0, 1):
            for j in (0, 1):
                e0, e1 = [0, 0, 0], [0, 0, 0]
                e0[a], e0[c], e1[a], e1[c], e1[w] = i, j, i, j, 1
                r = radii(rng, N[w] + 1, b, small, br)
                r[0], r[-1] = cor[tuple(e0)], cor[tuple(e1)]
                t = np.linspace(lo[w] + (r[0] if on[(w, 0)] else 0), hi[w] - (r[-1] if on[(w, 1)] else 0), N[w] + 1)
                if N[w] > 2:
                    t[1:-1] += rng.uniform(-.28, .28, N[w] - 1) * (t[1] - t[0])
                R[(w, i, j)] = (t, r)
    V = lambda f: A[f[0]] * (1 if f[1] else -1)  # noqa: E731
    W = lambda q: P0 + (np.asarray(q) - lo) @ A  # noqa: E731
    pos, nrm, uvs = [], [], []

    def uv_of(p, n):
        if abs(n[2]) > .7:
            return p[..., [1, 0]] * [1, -1]
        t = np.array([-n[1], n[0]]) / math.hypot(n[0], n[1])
        return np.stack([p[..., :2] @ t, -p[..., 2]], -1)

    def edge(f, g):
        """面 f 上靠近面 g 的那条边：(截面位置, 圆角)。"""
        w = 3 - f[0] - g[0]
        a = min(f[0], g[0])
        i, j = (f[1], g[1]) if f[0] == a else (g[1], f[1])
        return w, *R[(w, i, j)]
    for f in on:
        if not on[f]:
            continue
        nf = V(f)
        u, w = [a for a in range(3) if a != f[0]]
        base = hi[f[0]] if f[1] else lo[f[0]]
        band = [min(.075, .30 * D[q]) for q in (u, w)]
        out, inn, no, eo = [], [], [], []
        for g, rev in (((w, 0), 0), ((u, 1), 0), ((w, 1), 1), ((u, 0), 1)):
            ax, t, r = edge(f, g)
            q = np.zeros((len(t), 3))
            q[:, f[0]], q[:, ax] = base, t
            s = q.copy()
            q[:, g[0]] = (hi[g[0]] - r if g[1] else lo[g[0]] + r) if on[g] else (hi if g[1] else lo)[g[0]]
            gb, ab = band[0 if g[0] == u else 1], band[0 if ax == u else 1]
            s[:, g[0]] = hi[g[0]] - gb if g[1] else lo[g[0]] + gb
            s[:, ax] = np.clip(t, lo[ax] + ab, hi[ax] - ab)
            nn = nf + (.30 * V(g) if on[g] else 0)
            if rev:
                q, s = q[::-1], s[::-1]
            out.append(q[:-1]), inn.append(s[:-1])
            no.append(np.broadcast_to(nn / np.linalg.norm(nn), (len(q) - 1, 3))), eo.append(np.full(len(q) - 1, 1.0 if on[g] else 0.0))
        out, inn, no, eo = W(np.concatenate(out)), W(np.concatenate(inn)), np.concatenate(no), np.concatenate(eo)
        c = W([(lo[i] + hi[i]) / 2 if i != f[0] else base for i in range(3)])
        j = np.r_[1:len(out), 0]
        a0, a1, b0, b1 = out, out[j], inn, inn[j]
        n0, ni = code(no, eo, tone), code(np.broadcast_to(nf, no.shape), 0 * eo, tone)
        n1, n2 = N[u], N[w]
        if max(D[u], D[w]) > 2.2 * min(D[u], D[w]):       # 长条面：两条长边对着连，不从中心放射（几百米长的针状三角形后面会被切成几百万片）
            q = max(n1, n2)
            e0 = (np.arange(q + 1) + (0 if n1 >= n2 else n1)) % len(b0)
            e1 = ((2 * n1 + n2 if n1 >= n2 else 2 * n1 + 2 * n2) - np.arange(q + 1)) % len(b0)
            X, Y = b0[e0], b0[e1]
            mid = np.concatenate([np.stack([X[:-1], X[1:], Y[1:]], 1), np.stack([X[:-1], Y[1:], Y[:-1]], 1)])
        else:
            mid = np.stack([b0, b1, np.broadcast_to(c, b0.shape)], 1)
        T = np.concatenate([np.stack([a0, a1, b1], 1), np.stack([a0, b1, b0], 1), mid])
        M = np.concatenate([np.stack([n0, n0[j], ni], 1), np.stack([n0, ni, ni], 1), np.broadcast_to(ni[0], mid.shape)])
        pos.append(T), nrm.append(M), uvs.append(uv_of(T, nf))
    fs = [f for f in on if on[f]]
    for x, f in enumerate(fs):
        for g in fs[x + 1:]:
            if f[0] == g[0]:
                continue
            ax, t, r = edge(f, g)
            q = np.zeros((len(t), 3))
            q[:, ax] = t
            a, c_ = q.copy(), q.copy()
            a[:, f[0]], a[:, g[0]] = (hi if f[1] else lo)[f[0]], (hi[g[0]] - r if g[1] else lo[g[0]] + r)
            c_[:, g[0]], c_[:, f[0]] = (hi if g[1] else lo)[g[0]], (hi[f[0]] - r if f[1] else lo[f[0]] + r)
            a, c_ = W(a), W(c_)
            na, nc = V(f) + .30 * V(g), V(g) + .30 * V(f)
            na, nc = code(na / np.linalg.norm(na), 1.0, tone), code(nc / np.linalg.norm(nc), 1.0, tone)
            T = np.concatenate([np.stack([a[:-1], a[1:], c_[1:]], 1), np.stack([a[:-1], c_[1:], c_[:-1]], 1)])
            m1, m2 = np.stack([na, na, nc]), np.stack([na, nc, nc])
            M = np.concatenate([np.broadcast_to(m1, (len(t) - 1, 3, 3)), np.broadcast_to(m2, (len(t) - 1, 3, 3))])
            pos.append(T), nrm.append(M), uvs.append(uv_of(T, V(f)))
    for c, r in cor.items():
        F3 = [(i, c[i]) for i in range(3)]
        if all(on[q] for q in F3):
            p = []
            for i in range(3):
                q = np.array([(hi[a] - r if c[a] else lo[a] + r) for a in range(3)])
                q[i] = (hi if c[i] else lo)[i]
                p.append(q)
            T = W(np.array(p))[None]
            pos.append(T), nrm.append(code(np.array([V(q) for q in F3]), np.ones(3), tone)[None]), uvs.append(uv_of(T, V(F3[0])))
    T, M, U = np.concatenate(pos), np.concatenate(nrm), np.concatenate(uvs)
    ok = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) > 1e-7
    F.m.tris(mat, T[ok], M[ok], U[ok])


def rough_line(m, mat, p):
    """标线：漆边一点点啃缺，整条细看不是尺子画的。p 是四个角。返回 True 表示已经画了。"""
    p = np.asarray(p, float)
    a, b_ = p[1] - p[0], p[3] - p[0]
    La, Lb = np.linalg.norm(a), np.linalg.norm(b_)
    if La < Lb:
        p, La, Lb = p[[1, 2, 3, 0]], Lb, La
    if not (.04 < Lb < .8) or La < .3 or La > 400:
        return False
    rng = np.random.default_rng(_seed(p[0]))
    n = max(2, int(La / .16))
    t = np.linspace(0, 1, n + 1)
    lo, hi = p[0] + (p[1] - p[0]) * t[:, None], p[3] + (p[2] - p[3]) * t[:, None]
    o = (hi - lo) / Lb
    s = t * La
    ph = rng.uniform(0, 6, 4)
    drift = .008 * np.sin(s * .55 + ph[0]) + .005 * np.sin(s * 1.7 + ph[1])
    e0 = drift + rng.normal(0, .0020, n + 1) + (rng.random(n + 1) < .05) * rng.uniform(.003, .011, n + 1)
    e1 = drift - rng.normal(0, .0020, n + 1) - (rng.random(n + 1) < .05) * rng.uniform(.003, .011, n + 1)
    A, B, C = lo + o * e0[:, None], (lo + hi) / 2 + o * drift[:, None], hi + o * e1[:, None]
    g = np.stack([A, B, C])
    nr = np.stack([code(np.broadcast_to([0., 0, 1], A.shape), np.full(n + 1, q), .5) for q in (1., 0., 1.)])
    m.grid(mat, g, nr, g[..., [1, 0]] * [1, -1])
    return True


RING = .055


def hole_edges(F, mat, rev, hs, o, depth, z0):
    """墙上门窗洞口的四条边：抹灰的棱磨圆、磕碰过，靠边一圈带磨损标记。hs = [(a, b, c, d)]。落地的洞口底下不做。"""
    pos, nrm, uvs, rp, rn, ru = [], [], [], [], [], []
    nf = np.array(F.vec(0, 1, 0), float)
    t2 = np.array([-nf[1], nf[0]])
    At = lambda s, q, z: np.stack(np.broadcast_arrays(F.p0[0] + F.a[0] * s + F.o[0] * q, F.p0[1] + F.a[1] * s + F.o[1] * q, z), -1)  # noqa: E731
    for a, b, c, d in hs:
        P0 = F.pt(a, o, c)
        rng = np.random.default_rng(_seed(P0))
        tone = .5
        floor = c <= z0 + 1e-6
        step = .17 if P0[2] < 3.0 else .7
        r = RING
        sides = [((a, d), (b, d), (0, 1), (0, -1)), ((b, d), (b, c), (1, 0), (-1, 0)), ((a, c), (a, d), (-1, 0), (1, 0))] + ([] if floor else [((b, c), (a, c), (0, -1), (0, 1))])
        for p, q, away, inw in sides:
            p, q, away = np.array(p, float), np.array(q, float), np.array(away, float)
            L = np.linalg.norm(q - p)
            n = int(np.clip(round(L / step), 1, 60))
            t = np.linspace(0, 1, n + 1)
            k = np.clip(radii(rng, n + 1, .009, 1, .05 if P0[2] < 3.0 else 0), .004, .035)
            k[0] = k[-1] = .009
            e = (q - p) / L
            base = p + (q - p) * t[:, None]
            m1, m2 = np.ones(n + 1) * 0, np.ones(n + 1) * 0
            ext = np.zeros((n + 1, 2))
            lowp, lowq = floor and abs(p[1] - c) < 1e-6, floor and abs(q[1] - c) < 1e-6
            ext[0] = 0 if lowp else -e
            ext[-1] = 0 if lowq else e
            out = base + (away + ext) * r
            mid = base + (away + ext * 0) * k[:, None]
            mid[0] += ext[0] * k[0]
            mid[-1] += ext[-1] * k[-1]
            A, B = At(out[:, 0], o, out[:, 1]), At(mid[:, 0], o, mid[:, 1])
            C, D = At(base[:, 0], o - k, base[:, 1]), At(base[:, 0], o - depth, base[:, 1])
            ni = np.array(F.vec(inw[0], 0, 0), float) + [0, 0, inw[1]]
            nb = nf + .35 * ni
            nb, nc = nb / np.linalg.norm(nb), (ni + .35 * nf) / np.linalg.norm(ni + .35 * nf)
            cA, cB, cC = code(nf, 0., tone), code(nb, 1., tone), code(nc, 1., tone)
            for X, Y, nx, ny in ((A, B, cA, cB), (B, C, cB, cC)):
                T = np.concatenate([np.stack([X[:-1], X[1:], Y[1:]], 1), np.stack([X[:-1], Y[1:], Y[:-1]], 1)])
                M = np.concatenate([np.broadcast_to(np.stack([nx, nx, ny]), (n, 3, 3)), np.broadcast_to(np.stack([nx, ny, ny]), (n, 3, 3))])
                pos.append(T), nrm.append(M), uvs.append(np.stack([T[..., :2] @ t2, -T[..., 2]], -1))
            T = np.concatenate([np.stack([C[:-1], C[1:], D[1:]], 1), np.stack([C[:-1], D[1:], D[:-1]], 1)])
            u_ = T[..., [1, 0]] * [1, -1] if abs(ni[2]) > .7 else np.stack([T[..., :2] @ np.array([-ni[1], ni[0]]), -T[..., 2]], -1)
            rp.append(T), rn.append(np.broadcast_to(ni, T.shape)), ru.append(u_)
    for m_, x, y, z in ((mat, pos, nrm, uvs), (rev, rp, rn, ru)):
        if x:
            F.m.tris(m_, np.concatenate(x), np.concatenate(y), np.concatenate(z))


def roundable(holes, s0, s1, z0, z1):
    """哪些洞口四周留得出磨边的地方。"""
    out = []
    for i, h in enumerate(holes):
        a, b, c, d = h[:4]
        g = RING
        ok = b - a > .15 and d - c > .15 and a - g > s0 and b + g < s1 and d + g < z1 and (c - g > z0 or c <= z0 + 1e-6)
        for j, k in enumerate(holes):
            if ok and j != i and k[0] < b + 2.02 * g and k[1] > a - 2.02 * g and k[2] < d + 2.02 * g and k[3] > c - 2.02 * g:
                ok = False
        out.append(ok)
    return out
