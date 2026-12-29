"""让地面、路边、草木不像复制粘贴：全场共用的「不整齐」。

哪些该乱、乱到什么程度，都照实拍定（2026-12-23 用户指出太直太平之后重看全部照片）：
  路面     中间拱起、局部沉几厘米，边上积土，有补丁和井盖（P0001、P0004）
  路缘石   一块一块的，长短、高低、颜色略有差别
  石板路   大小不一的碎石板，灰、粉、白、锈色混着，边上压一排长条石（V0002、P0006）
  草坪     有起伏、秃斑、杂草丛，靠路边和树根最稀（V0002:37s、P0025）
  绿篱     顶上高低起伏、冒新枝，粗细不匀（P0004、P0022）
  树、灌木  每棵的胖瘦、高矮、歪斜都不同（P0006、P0012）
砖墙、花砖、栏杆、标线实拍里就是整齐的，不要在这里打乱。
坐标都是南区本地坐标，单位米。
"""
import json
import math

import numpy as np

import worn

from meshkit import Frame

MID = -30.6  # 主路中线


def noise(x, y, size, seed=0):
    """平滑的随机起伏，-1～1，size 是一个起伏大约多少米。"""
    x, y = np.asarray(x, float) / size, np.asarray(y, float) / size
    i, j = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    u, v = x - i, y - j
    u, v = u * u * u * (u * (u * 6 - 15) + 10), v * v * v * (v * (v * 6 - 15) + 10)

    def h(a, b):
        q = np.sin(a * 127.1 + b * 311.7 + seed * 74.7) * 43758.5453
        return (q - np.floor(q)) * 2 - 1
    return (h(i, j) * (1 - u) + h(i + 1, j) * u) * (1 - v) + (h(i, j + 1) * (1 - u) + h(i + 1, j + 1) * u) * v


def fade(v, a, b):
    t = np.clip((np.asarray(v, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def relief(x, y):
    """地面比设计标高高多少（米）。所有贴地的东西都用它，标线、井盖、路缘石才会跟着一起起伏。

    校门、桥头、操场、致远路那边是另外的模型，到交界处收回 0。
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    k = fade(x, -77, -69) * (1 - fade(x, 94, 101)) * fade(y, -60, -47) * (1 - fade(y, 96, 104))
    k = k * (1 - .6 * fade(x, -26, -21) * (1 - fade(x, 59, 62)) * fade(y, 22, 28) * (1 - fade(y, 70, 74)))  # 两个天井接着室内地面，起伏小一些
    k = k + (1 - fade(x, -101, -97.5)) + fade(x, 146, 154)  # 门外的金海路、文昌楼前的环路
    s = .016 * noise(x, y, 7, 1) + .012 * noise(x, y, 19, 2) + .004 * noise(x, y, 2.3, 3)
    crown = .095 * np.clip(1 - ((y - MID) / 9.1) ** 2, 0, 1) * fade(x, -76, -62) * (1 - fade(x, 84, 98))  # 主路横坡约 2%
    crown = crown + .13 * np.clip(1 - ((x + 120) / 13.2) ** 2, 0, 1)
    return k * s + crown


def split(p, n, u, longest):
    """把长三角形从最长边中点劈开，直到每条边都不超过 longest。相邻面劈在同一个点上，不会裂缝。"""
    out = []
    while len(p):
        e = np.linalg.norm(p[:, [1, 2, 0]] - p, axis=2)
        k = e.argmax(1)
        big = e.max(1) > longest
        out.append((p[~big], n[~big], u[~big]))
        p, n, u, k = p[big], n[big], u[big], k[big]
        if not len(p):
            break
        r = np.arange(len(p))
        a, b, c = k, (k + 1) % 3, (k + 2) % 3
        L, R = [], []
        for q in (p, n, u):
            m = (q[r, a] + q[r, b]) / 2
            L.append(np.stack([q[r, a], m, q[r, c]], 1)), R.append(np.stack([m, q[r, b], q[r, c]], 1))
        p, n, u = (np.concatenate([s, t]) for s, t in zip(L, R))
    return [np.concatenate([o[i] for o in out]) for i in range(3)]


def warp(mesh, longest=.9, top=.75, shift=relief, tall=True):
    """整个模型跟着地面起伏走；贴地的大面先切细。tall=False：楼用，只动 1.2 米以下，檐口窗台还是平的。"""
    for mat, parts in mesh.d.items():
        p, n, u = (np.concatenate([q[i] for q in parts]).reshape(-1, 3, d) for i, d in ((0, 3), (1, 3), (2, 2)))
        low = p[..., 2].max(1) < top
        a = split(p[low], n[low], u[low], longest) if low.any() else [p[:0], n[:0], u[:0]]
        p, n, u = (np.concatenate([x, y[~low]]).astype(np.float32) for x, y in zip(a, (p, n, u)))
        x, y = p[..., 0].astype(float), p[..., 1].astype(float)
        z = shift(x, y)
        ln = np.linalg.norm(n, axis=2, keepdims=True)    # 法线长度里带着磨损标记（见 worn.py），改完方向要还原长度
        n /= np.maximum(ln, 1e-9)
        flat = n[..., 2] > .97
        e = .05
        n[..., 0][flat] -= ((shift(x + e, y) - z) / e)[flat]
        n[..., 1][flat] -= ((shift(x, y + e) - z) / e)[flat]
        n *= ln / (np.linalg.norm(n, axis=2, keepdims=True) + 1e-9)
        p[..., 2] += z if tall else z * (1 - fade(p[..., 2], .3, 1.2))
        mesh.d[mat] = [(p.reshape(-1, 3), n.reshape(-1, 3), u.reshape(-1, 2))]


def curb(m, rng, x0, x1, y0, y1, z0, h, mats=("Curb", "Curb", "CurbB", "CurbC")):
    """一溜路缘石：每块 60～100 厘米，缝宽、高低、歪斜都不一样，偶尔有一块沉下去。"""
    lx = abs(x1 - x0) >= abs(y1 - y0)
    a, b, w = (x0, x1, y1 - y0) if lx else (y0, y1, x1 - x0)
    c = (y0 + y1) / 2 if lx else (x0 + x1) / 2
    n = max(1, round((b - a) / .8))
    cut = np.linspace(a, b, n + 1)
    cut[1:-1] += rng.uniform(-.10, .10, n - 1) if n > 1 else 0
    for s0, s1 in zip(cut, cut[1:]):
        s, d = (s0 + s1) / 2, rng.normal(0, .004)
        dz = rng.normal(0, .004) - (rng.uniform(.012, .028) if rng.random() < .07 else 0)
        t = rng.normal(0, .0035)
        o = (s, c + d) if lx else (c + d, s)
        F = Frame(m, o, (1, t) if lx else (t, 1), (-t, 1) if lx else (1, -t))
        L = (s1 - s0) / 2 - rng.uniform(.002, .007)
        F.box(mats[int(rng.integers(len(mats)))], -L, L, -w / 2, w / 2, z0, h + dz, "u", bevel=rng.uniform(.010, .024))


def silt(m, rng, line, z, side, width=.22, mat="Silt"):
    """贴着路边的一条积土：宽窄不定，断断续续。line 是路边线，side 指向路中间。"""
    P = np.array(line, float)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    t = np.arange(0, d[-1], .16)
    q = np.stack([np.interp(t, d, P[:, i]) for i in (0, 1)], 1)
    sd = np.array(side, float) / np.linalg.norm(side)
    w = np.clip(width * (.62 + .55 * noise(t, 0 * t, 1.9, 11) + .30 * noise(t, 0 * t, .45, 12) + rng.normal(0, .05, len(t))), 0, None)
    a = np.column_stack([q, np.full(len(t), z)])
    b = np.column_stack([q + sd * w[:, None], np.full(len(t), z - .0025)])
    g = np.stack([a, b])
    m.grid(mat, g, np.broadcast_to([0., 0, 1], g.shape).copy(), g[..., [1, 0]] * [1, -1])
    k = int(d[-1] * 7)      # 土里夹着小石子
    if k and mat == "Silt":
        i = rng.integers(0, len(t), k)
        grit(m, rng, q[i] + sd * (w[i] * rng.uniform(.05, 1.4, k))[:, None], z - .001)


def grit(m, rng, P, z, lo=.0025, hi=.010, mats=("StoneGrey2", "AsphaltDust", "StoneRust", "AsphaltPatch")):
    """路边扫不走的碎石子：每粒是个压扁的小疙瘩。P 是 (k,2) 的位置，z 是地面高度（数或每粒一个）。"""
    P = np.asarray(P, float)
    if not len(P):
        return
    k = len(P)
    r = lo + (hi - lo) * rng.random(k) ** 2.6
    a = rng.uniform(0, 6.283, k)[:, None] + np.arange(5) * 1.2566 + rng.normal(0, .22, (k, 5))
    q = r[:, None] * rng.uniform(.65, 1.25, (k, 5))
    zz = np.broadcast_to(z, k).astype(float)
    ring = np.stack([P[:, :1] + q * np.cos(a), P[:, 1:] + q * np.sin(a), np.repeat(zz[:, None] - .001, 5, 1)], -1)
    top = np.column_stack([P + rng.normal(0, .25, (k, 2)) * r[:, None], zz + r * rng.uniform(.55, 1.1, k)])
    T = np.stack([ring, np.roll(ring, -1, 1), np.repeat(top[:, None], 5, 1)], 2)
    N = np.cross(T[:, :, 1] - T[:, :, 0], T[:, :, 2] - T[:, :, 0])
    N /= np.linalg.norm(N, axis=2, keepdims=True) + 1e-12
    N *= np.sign(N[..., 2:]) + (N[..., 2:] == 0)
    pick = rng.integers(0, len(mats), k)
    for i, mat in enumerate(mats):
        g = pick == i
        if g.any():
            t = T[g].reshape(-1, 3, 3)
            m.tris(mat, t, np.repeat(N[g].reshape(-1, 1, 3), 3, 1), t[..., [1, 0]] * 3 + rng.uniform(0, 2))


def relief_paving(m, rng, x0, x1, y0, y1, z, kind, u=.25, skip=None, wear=1.0):
    """压花砖地：25 厘米一块，一块一块铺，深浅高低歪斜都差一点；kind(i, j) 给半米格的颜色名（全场统一编号，接缝对得上）。换过的、裂的、沉的、缺一块长草的都有。"""
    I, J = np.arange(math.floor(x0 / u + 1e-6), math.ceil(x1 / u - 1e-6)), np.arange(math.floor(y0 / u + 1e-6), math.ceil(y1 / u - 1e-6))
    got = {}
    names = ("PvRed", "PvGreen", "PvWhite", "PvYellow")
    holes = []
    for i in I:
        for j in J:
            a, b, c, d = max(i * u, x0), min(i * u + u, x1), max(j * u, y0), min(j * u + u, y1)
            if b - a < .02 or d - c < .02 or (skip and skip((a + b) / 2, (c + d) / 2)):
                continue
            k = kind(int(i) // 2, int(j) // 2)
            q = float(noise(a, c, 3.1, 81)) + .5 * float(noise(a, c, .9, 82))
            if rng.random() < .0035 * wear:
                k = names[int(rng.integers(4))]                      # 换过的砖，颜色对不上
            elif q > .62 + .5 * rng.random() / max(wear, .3):
                k += "D"                                              # 发黑、长过青苔的一片
            dz = .0035 * q + rng.normal(0, .0009)
            if rng.random() < .0006 * wear:
                holes.append((a, b, c, d))
                got.setdefault("SoilDry", []).append(((a, b, c, d), z - .022, (0, 0)))
                continue
            got.setdefault(k, []).append(((a, b, c, d), z + dz, rng.normal(0, .0036, 2)))
    for k, L in got.items():
        R = np.array([q[0] for q in L], float)
        Z = np.array([q[1] for q in L], float)
        t = np.array([q[2] for q in L], float)
        a, b, c, d = R.T
        P = np.stack([np.stack([p, q, Z + (p - (a + b) / 2) * t[:, 0] + (q - (c + d) / 2) * t[:, 1]], 1) for p, q in ((a, c), (b, c), (b, d), (a, d))], 1)
        T = P[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3, 3)
        N = np.repeat(np.column_stack([-t, np.ones(len(t))]), 6, 0).reshape(-1, 3, 3)
        N /= np.linalg.norm(N, axis=2, keepdims=True)
        tone = np.repeat(np.clip(.5 + .24 * rng.normal(0, 1, len(R)) + .2 * noise(a, c, 1.7, 83), .02, .98), 6).reshape(-1, 3)
        m.tris(k, T, worn.code(N, np.zeros(tone.shape), tone) if k != "SoilDry" else N, T[..., [1, 0]] * [1, -1])
    A = (x1 - x0) * (y1 - y0)
    g = np.column_stack([rng.uniform(x0, x1, int(A * 1.6)), rng.uniform(y0, y1, int(A * 1.6))])
    if skip:
        g = g[[not skip(*q) for q in g]]
    grit(m, rng, g, z + .003, .0015, .006, ("StoneGrey2", "StoneRust", "AsphaltDust"))
    return holes


def plaid(n=4, line=1, yellow=True, off=(0, 0)):
    """红底、黄绿格线、白交点、红块中间一朵黄（6 号楼门前）。n 朵一个循环。"""
    def f(i, j):
        a, b = (i + off[0]) % n, (j + off[1]) % n
        la, lb = a >= n - line, b >= n - line
        c = (n - line - 1) / 2
        return "PvWhite" if la and lb else "PvGreen" if la or lb else "PvYellow" if yellow and a == c and b == c else "PvRed"
    return f


def relief_yard(m, put, rng, x0, x1, y0, y1, z, kind, skip=None, wear=1.0, dirt=1.0):
    """一整片压花砖广场：缝底、砖、积水印和油渍、边上缝里的草、落叶。"""
    m.quad("JointDirt", (x0, y0, z - .014), (x1, y0, z - .014), (x1, y1, z - .014), (x0, y1, z - .014), (0, 0, 1))
    for a, b, c, d in relief_paving(m, rng, x0, x1, y0, y1, z, kind, skip=skip, wear=wear):
        for _ in range(3):
            put("GrassC" if rng.random() < .6 else "WeedA", rng.uniform(a, b), rng.uniform(c, d), z - .03, None, rng.uniform(.2, .5))
    A = (x1 - x0) * (y1 - y0)
    for i in range(int(A / 22 * dirt)):                  # 滴上去的灰浆、口香糖、油点：都很小
        r = rng.uniform(.012, .06)
        x, y = rng.uniform(x0 + r, x1 - r), rng.uniform(y0 + r, y1 - r)
        if not (skip and skip(x, y)):
            blob(m, rng, ("Silt", "OldConcrete", "Tar", "OldConcreteD")[int(rng.integers(4))], x, y, r, z + .0078, 13, sq=rng.uniform(.4, 1))
    for _ in range(int(A / 26)):
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        if not (skip and skip(x, y)):
            put("LitterA" if rng.random() < .5 else "LitterB", x, y, z + .010, None, rng.uniform(.4, .9))
    for _ in range(int((x1 - x0 + y1 - y0) / 1.6)):       # 缝里钻出来的草，都在边上
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        k = rng.integers(4)
        x, y = (x0 + .08, y) if k == 0 else (x1 - .08, y) if k == 1 else (x, y0 + .08) if k == 2 else (x, y1 - .08)
        if not (skip and skip(x, y)):
            put("WeedA" if rng.random() < .4 else "GrassC", x, y, z - .02, None, rng.uniform(.14, .40))


def crumble(m, rng, line, side, z, width=.07):
    """沥青边啃烂的一条：贴着箅子、路沿参差不齐发黑，掉着碎渣（P0001 箅子旁）。line 是边线，side 指向路中间。"""
    P = np.array(line, float)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    t = np.arange(0, d[-1], .045)
    q = np.stack([np.interp(t, d, P[:, i]) for i in (0, 1)], 1)
    sd = np.array(side, float) / np.linalg.norm(side)
    w = np.clip(width * (.75 + .9 * noise(t, 0 * t, .8, 21) + .8 * noise(t, 0 * t, .16, 22) + rng.normal(0, .22, len(t))), .004, width * 2.6)
    g = np.stack([np.column_stack([q, np.full(len(t), z + .0018)]), np.column_stack([q + sd * w[:, None], np.full(len(t), z + .0010)])])
    m.grid("AsphaltPatch", g, np.broadcast_to([0., 0, 1], g.shape).copy(), g[..., [1, 0]] * [1, -1])
    k = int(d[-1] * 34)
    if k:
        i = rng.integers(0, len(t), k)
        grit(m, rng, q[i] + sd * (w[i] * rng.uniform(0, 1.9, k))[:, None] + rng.normal(0, .02, (k, 2)), z + .001, .002, .009, ("AsphaltPatch", "Tar", "StoneGrey2", "AsphaltDust"))


def blob(m, rng, mat, x, y, r, z, n=22, h=None, sq=1.0):
    """不规则的一小片（秃斑、油渍、补丁）。h 是地面高度函数。"""
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    k = r * (1 + .22 * np.sin(a * 2 + rng.uniform(0, 6)) + .14 * np.sin(a * 3 + rng.uniform(0, 6)) + rng.normal(0, .07, n))
    f = lambda q: np.array([[px, py, z + (h(px, py) if h else 0)] for px, py in q])
    out, mid = np.stack([x + k * np.cos(a), y + sq * k * np.sin(a)], 1), np.stack([x + .5 * k * np.cos(a), y + sq * .5 * k * np.sin(a)], 1)
    O, M, C = f(out) - [0, 0, .006], f(mid), f([(x, y)])[0]
    for i in range(n):
        j = (i + 1) % n
        t = np.array([[C, M[i], M[j]], [M[i], O[i], O[j]], [M[i], O[j], M[j]]])
        m.tris(mat, t, np.full(t.shape, [0, 0, 1.]), t[..., [1, 0]] * [1, -1])


def bump(x, y, d):
    """草坪自己的起伏；d 是离边多远，边上收平。"""
    return (.045 * noise(x, y, 3.1, 21) + .022 * noise(x, y, 1.1, 22) + .045) * fade(d, 0, .9) - .028 * (1 - fade(d, 0, .35))


def lawn(m, put, rng, x0, x1, y0, y1, z, holes=(), dens=1.1, weeds=.16, away=None, ground=True, cell=.42):
    """一片草坪：地面起伏、秃斑、草的疏密和高矮都有变化，边上的草会漫出来。away(x, y) 是离障碍物多远，负的地方不长草、地面沉到底下。"""
    box = lambda x, y: np.minimum(np.minimum(x - x0, x1 - x), np.minimum(y - y0, y1 - y))
    dist = lambda x, y: np.minimum(box(x, y), away(x, y)) if away else box(x, y)
    if ground:
        X, Y = (np.linspace(a, b, max(2, int((b - a) / cell) + 1)) for a, b in ((x0, x1), (y0, y1)))
        gx, gy = np.meshgrid(X, Y)
        f = lambda a, b: z + bump(a, b, dist(a, b)) - .16 * fade(-dist(a, b), .02, .45)
        e = .06
        gz = f(gx, gy)
        nr = np.stack([-(f(gx + e, gy) - f(gx - e, gy)) / (2 * e), -(f(gx, gy + e) - f(gx, gy - e)) / (2 * e), np.ones_like(gx)], 2)
        inner = (dist(gx, gy) > .1)[..., None]
        nr = np.where(inner, nr, [0, 0, 1.])
        nr = nr / np.linalg.norm(nr, axis=2, keepdims=True)
        tri = lambda a: np.stack([a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]], 2).reshape(-1, 4, a.shape[-1])
        D = tri(dist(gx, gy)[..., None])[..., 0].max(1) > -.45  # 离草地远的格子不要，不然会把路和河盖住
        t = lambda a: tri(a)[D][:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3, a.shape[-1])
        m.tris("Ground", t(np.dstack([gx, gy, gz])), t(nr), t(np.dstack([gy, -gx])))
    A = (x1 - x0) * (y1 - y0)
    bald = []
    for _ in range(int(A * .035) + (rng.random() < .5)):  # 踩秃、树荫下长不起来的地方
        r = rng.uniform(.25, .8)
        if min(x1 - x0, y1 - y0) < 2 * r + .3:
            continue
        x, y = rng.uniform(x0 + r + .1, x1 - r - .1), rng.uniform(y0 + r + .1, y1 - r - .1)
        if dist(x, y) < r + .1:
            continue
        bald.append((x, y, r))
        if ground:
            hh = lambda a, b: float(bump(a, b, dist(a, b)))  # noqa: E731
            blob(m, rng, "BaldSoil", x, y, r * .78, z + .010, 26, h=hh, sq=rng.uniform(.55, 1))
            for _ in range(int(5 + r * 16)):      # 秃的地方没有整齐的边：四周还零零碎碎露着土
                t_, d_ = rng.uniform(0, 6.283), r * (.62 + .75 * rng.random())
                a_, b_ = x + d_ * math.cos(t_), y + d_ * math.sin(t_)
                if dist(a_, b_) > .12:
                    blob(m, rng, "BaldSoil", a_, b_, rng.uniform(.03, .13) * (1.4 - d_ / r * .5), z + .0085, 9, h=hh, sq=rng.uniform(.4, 1))
            k_ = int(r * 60)
            g_ = np.column_stack([x + r * .7 * rng.normal(0, .6, k_), y + r * .7 * rng.normal(0, .6, k_)])
            g_ = g_[[dist(*q_) > .1 for q_ in g_]]
            if len(g_):
                grit(m, rng, g_, z + .012 + np.array([hh(*q_) for q_ in g_]), .003, .012, ("StoneGrey2", "StoneRust", "BaldSoil"))
    for _ in range(int(A * .09)):       # 草里总有没扫掉的落叶
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        if dist(x, y) > .25 and float(noise(x, y, 4.1, 36)) > -.05:
            put("LitterA" if rng.random() < .5 else "LitterB", x, y, z + .018 + float(bump(x, y, float(dist(x, y)))), None, rng.uniform(.6, 1.15))
    out = lambda x, y: any(a - .3 < x < b + .3 and e_ - .3 < y < f_ + .3 for a, b, e_, f_ in holes) or dist(x, y) < 0
    n = int(A * dens)
    nx = max(1, round(math.sqrt(n * (x1 - x0) / (y1 - y0))))
    ny = max(1, round(n / nx))
    for i in range(nx):
        for j in range(ny):
            x, y = x0 + (x1 - x0) * (i + rng.uniform(.05, .95)) / nx, y0 + (y1 - y0) * (j + rng.uniform(.05, .95)) / ny
            d = float(dist(x, y))
            lush = float(.5 + .42 * noise(x, y, 5.5, 31) + .25 * noise(x, y, 1.7, 32))
            if out(x, y) or any(math.hypot(x - a, y - b) < r * .8 for a, b, r in bald) or rng.random() > .72 + .6 * lush:
                continue
            q = rng.random()
            kind = "GrassC" if lush < .33 or q < .12 else "GrassA" if q < .56 else "GrassB"
            hgt = np.clip(.62 + .75 * lush + rng.normal(0, .14), .45, 1.6)
            put(kind, x, y, z + float(bump(x, y, d)), None, [rng.uniform(.85, 1.25), rng.uniform(.85, 1.25), hgt])
            if rng.random() < weeds * (1.6 if lush > .7 else .7):
                put("WeedA" if rng.random() < .55 else "WeedB", x + rng.uniform(-.4, .4), y + rng.uniform(-.4, .4), z + float(bump(x, y, d)), None, rng.uniform(.6, 1.35))


def hedge(m, put, rng, x0, y0, x1, y1, z=.1, w=.8, h=.75, low=0.0, red=None):
    """一段绿篱。几种叶丛随机选，互相搭着；高低、粗细、左右都按平缓的起伏变，偶尔缺一小截。"""
    L = math.dist((x0, y0), (x1, y1))
    if L < .8:
        return
    z -= low
    G = Frame(m, (x0, y0), (x1 - x0, y1 - y0), (y0 - y1, x1 - x0))
    G.box("HedgeCore", .30, L - .30, -w / 2 + .17, w / 2 - .17, z - .1, z + h - .22, "u")
    yaw, sw, sh = math.degrees(math.atan2(y1 - y0, x1 - x0)), w / .8, h / .75
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    red = bool(noise(x0, y0, 23, 5) > .15) if red is None else red
    n = max(1, round(L / .80))
    for i in range(n):
        s = min(max((i + .5 + rng.uniform(-.18, .18)) * L / n, .42), L - .42)
        x, y = x0 + ux * s, y0 + uy * s
        a, b = float(noise(x, y, 4.3, 41)), float(noise(x, y, 1.6, 42))
        if n > 6 and rng.random() < .012:
            continue
        o = .045 * a + rng.normal(0, .022)
        fresh = red and noise(x, y, 6, 43) > -.3 and rng.random() < .75
        k = ("HedgeE", "HedgeF")[int(rng.integers(2))] if fresh else "Hedge" + "ABCD"[int(rng.integers(4))]
        put(k, x - uy * o, y + ux * o, z, yaw + 180 * rng.integers(2) + rng.normal(0, 3.5), [1.04 + rng.uniform(0, .14), sw * (1 + .09 * a + .05 * b + rng.normal(0, .03)), sh * (.98 + .075 * a + .065 * b + rng.normal(0, .03))])
    for s in (.36, L - .36):  # 两头也要有叶子
        put("HedgeC", x0 + ux * s, y0 + uy * s, z, yaw + 90 + rng.normal(0, 6), [sw * .86, .8, sh * rng.uniform(.88, 1.0)])


TONES = (("StoneGrey1", .16), ("StoneGrey2", .30), ("StonePink", .28), ("StoneWhite", .06), ("StoneRust", .10), ("StoneDark", .10))      # V0002:46 秒：青灰石板和粉石板掺着铺


def crazy(m, rng, at, s0, s1, t0, t1, z, size=.20, border=.26, skip=None, sides=(1, 1)):
    """乱石板路：每块石板都是单独的多边形，大小、颜色、高低各不同，边上压一排长条石。

    at(s, t) 把「沿路、横向」换成本地 x、y；每块约 0.02～0.35 平方米（V0002:46s 近景）。
    """
    from scipy.spatial import Voronoi
    names, pr = [k for k, _ in TONES], np.array([p for _, p in TONES])

    def stone(poly, mat, gap=.010, rough=.0022):
        """poly 逆时针凸多边形（s, t）。缩进半条缝，顶面稍微歪一点，四周往下倒个小边；石边是敲出来的，毛糙、没有尖角。"""
        P = np.asarray(poly, float)
        c = P.mean(0)
        tone = rng.uniform(.1, .9)
        e = np.roll(P, -1, 0) - P
        ln = np.linalg.norm(e, axis=1)
        P, e = P[ln > .012], None
        if len(P) < 3:
            return
        r = np.abs(np.cross(np.roll(P, -1, 0) - P, c - P)) / np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
        if r.min() < .017:
            return
        g = gap * rng.uniform(.6, 1.5)
        A = c + (P - c) * (1 - g / r.min())
        out_ = []
        for u_, v_, w_ in zip(np.roll(A, 1, 0), A, np.roll(A, -1, 0)):      # 磨掉尖角，长边中间再加一两个毛口
            l0, l1 = np.linalg.norm(u_ - v_), np.linalg.norm(w_ - v_)
            k0, k1 = min(rng.uniform(.003, .013), l0 * .2), min(rng.uniform(.003, .013), l1 * .2)
            out_ += [v_ + (u_ - v_) / l0 * k0, v_ + (w_ - v_) / l1 * k1]
            for q_ in range(1, int(l1 / .085) + 1):
                f_ = (q_ + rng.uniform(-.25, .25)) / (int(l1 / .085) + 1)
                out_.append(v_ + (w_ - v_) * np.clip(f_, k1 / l1 + .05, .92 - k1 / l1))
        A = np.array(out_)
        d_ = A - c
        dl = np.linalg.norm(d_, axis=1)[:, None]
        A = c + d_ * (1 - np.clip(rng.normal(.0012, rough, len(A)), 0, .008)[:, None] / dl)
        B = c + (A - c) * (1 - rng.uniform(.003, .007, len(A))[:, None] / dl)
        w = lambda q: np.array([at(*k) for k in q])
        A, B, C = w(A), w(B), np.array(at(*c))
        tl, dz = rng.normal(0, .008, 2), rng.normal(0, .003) - (rng.uniform(.004, .012) if rng.random() < .05 else 0)
        top = lambda q: np.column_stack([q, z + dz + (q - C) @ tl])
        T, S = top(B), np.column_stack([A, np.full(len(A), z - .014)])
        cc = np.array([*C, z + dz])
        nt = np.array([-tl[0], -tl[1], 1.])
        off = rng.uniform(0, 3, 2)
        uv = lambda q: q[..., [1, 0]] * [1, -1] + off
        k = len(T)
        j = (np.arange(k) + 1) % k
        tri = np.stack([np.repeat(cc[None], k, 0), T, T[j]], 1)
        nt /= np.linalg.norm(nt)
        ec = np.broadcast_to(worn.code(np.stack([nt] * 3), np.array([0, .8, .8]), tone), tri.shape)
        m.tris(mat, tri, ec.copy(), uv(tri))
        o = (T + T[j]) / 2 - cc
        o[:, 2] = np.linalg.norm(o[:, :2], axis=1) * .8
        for t in (np.stack([T, S, S[j]], 1), np.stack([T, S[j], T[j]], 1)):
            m.tris(mat, t, worn.code(np.repeat((o / np.linalg.norm(o, axis=1)[:, None])[:, None], 3, 1), np.full(t.shape[:2], .9), tone), uv(t))
    a, b = t0 + border * sides[0], t1 - border * sides[1]
    nc = max(4, int((s1 - s0) * (b - a) / 1.1))  # 先分成一米左右的大块，再像敲石头那样一刀刀劈开：劈出来的多是歪四边形和长条（P0006、V0002:46s）
    P = np.column_stack([rng.uniform(s0, s1, nc), rng.uniform(a, b, nc)])
    near = lambda c, v, w=3.0: P[np.abs(P[:, c] - v) < w]
    mir = lambda c, v: near(c, v) * (np.array([-1, 1]) if c == 0 else np.array([1, -1])) + (np.array([2 * v, 0]) if c == 0 else np.array([0, 2 * v]))
    V = Voronoi(np.concatenate([P, mir(0, s0), mir(0, s1), mir(1, a), mir(1, b)]))

    def area(q):
        x, y = q.T
        return abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2

    def cleave(q, out):
        A = area(q)
        want = size * size * rng.choice([.45, 1.0, 1.9, 3.2], p=[.30, .40, .22, .08])
        if A < want or A < .012:
            out.append(q)
            return
        c = q.mean(0)
        ev = np.linalg.eigh(np.cov((q - c).T))[1][:, 1]  # 多半横着长边劈，刀口歪一点
        th = math.atan2(ev[1], ev[0]) + rng.normal(0, .30) + (math.pi / 2 if rng.random() < .13 else 0)
        nv = np.array([math.cos(th), math.sin(th)])
        h = (q - c) @ nv
        k = rng.uniform(.30, .70)
        h = h - (h.min() + (h.max() - h.min()) * k)
        L, R = [], []
        for i in range(len(q)):
            j = (i + 1) % len(q)
            (L if h[i] < 0 else R).append(q[i])
            if (h[i] < 0) != (h[j] < 0):
                x = q[i] + (q[j] - q[i]) * h[i] / (h[i] - h[j])
                L.append(x), R.append(x)
        for t in (L, R):
            if len(t) > 2:
                cleave(np.array(t), out)
    cold = np.array([k in ("StoneGrey1", "StoneGrey2", "StoneDark") for k in names])
    for i in range(len(P)):
        reg = V.regions[V.point_region[i]]
        if -1 in reg or len(reg) < 3:
            continue
        q = V.vertices[reg]
        out = []
        cleave(q[np.argsort(np.arctan2(*(q - q.mean(0)).T[::-1]))], out)
        for q in out:
            c = at(*q.mean(0))
            if (skip and skip(*c)) or rng.random() < .010:  # 偶尔缺一块，露出底下的水泥
                continue
            u = float(noise(c[0], c[1], 1.7, 71)) * 1.5  # 同一车石料颜色相近：灰绿的一片，粉的一片
            w = pr * np.exp(np.where(cold, u, -u))
            stone(q, names[rng.choice(len(names), p=w / w.sum())], .0032)
    for u0, u1 in ((t0, a), (b, t1)):
        if u1 - u0 < .02:
            continue
        s = s0
        while s < s1 - .1:
            e = min(s1, s + rng.uniform(.45, 1.15))
            if not (skip and skip(*at((s + e) / 2, (u0 + u1) / 2))):
                stone([(s, u0), (e, u0), (e, u1), (s, u1)], ("StoneRust", "StoneRust", "StoneGrey2", "StonePink")[int(rng.integers(4))], .006, .004)
            s = e
    S = np.linspace(s0, s1, max(2, int((s1 - s0) / .5)))
    base = np.array([[(*at(s, t), z - .0065) for s in S] for t in (t0, t1)])      # 缝填得浅，深了远处会整片发黑
    m.grid("JointDirt", base, np.broadcast_to([0., 0, 1], base.shape).copy(), base[..., [1, 0]] * [1, -1])


def high_lamp(m, rng, x, y, z, d):
    """高杆路灯：下面六成白、上面和灯臂蓝，灯头朝 y 的 d 方向（V0001:44、589）。z 是杆脚高度。"""
    F, (tx, ty) = Frame(m, (0, 0), (1, 0), (0, 1)), rng.normal(0, .006, 2)  # 立了二十年，多少有点歪
    P = lambda h: (x + tx * h, y + ty * h)  # noqa: E731
    m.tube("PaintWhite", [(*P(z), z), (*P(1.05), 1.05)], .105, 20), m.tube("PaintWhite", [(*P(1.05), 1.05), (*P(1.13), 1.13)], [.105, .075], 20)
    m.tube("PaintWhite", [(*P(1.13), 1.13), (*P(5.1), 5.1)], [.075, .064], 16), m.tube("PoleBlue", [(*P(5.1), 5.1), (*P(8.5), 8.5)], [.066, .048], 16)
    F.box("SteelGrey", x - .045, x + .045, y - d * .100, y - d * .112, .55, .86, "", .004)  # 检修门
    cx_, cy_ = P(7.6)
    t = np.linspace(0, 1, 15)
    m.tube("PoleBlue", np.stack([0 * t + cx_, cy_ + d * 2.35 * t, 7.55 + 1.15 * np.sin(t * 1.65)], 1), .040 - .012 * t, 10)
    m.tube("PoleBlue", np.stack([0 * t + cx_, cy_ - d * .78 * np.sin(t * math.pi) ** .8, 6.35 + 1.95 * t], 1), .020, 8)
    m.tube("PoleBlue", np.stack([0 * t + cx_, cy_ + d * 1.3 * t, 6.5 + 1.95 * np.sin(t * 1.4)], 1), .020, 8)
    e = np.linspace(0, 1, 9)
    w_ = np.array([.05, .09, .125, .14, .145, .14, .12, .085, .03])
    top = np.array([[(cx_ + w_[i] * math.cos(v), cy_ + d * (2.2 + .82 * e[i]), 8.70 - .05 * e[i] + .085 * math.sin(v) * (w_[i] / .145)) for v in np.linspace(0, math.pi, 9)] for i in range(9)])
    nr = np.array([[(math.cos(v), 0, math.sin(v)) for v in np.linspace(0, math.pi, 9)]] * 9)
    m.grid("SteelWhite", top, nr, np.zeros((9, 9, 2)))
    y0, y1 = sorted((cy_ + d * 2.26, cy_ + d * 2.96))
    F.box("Lamp", cx_ - .10, cx_ + .10, y0, y1, 8.645, 8.665, "")


def curb_line(m, rng, line, side, w, z0, h, mats=("Curb", "Curb", "CurbB", "CurbC")):
    """沿折线或弧线的路缘石。line 是靠路的那条边，side 指向背着路的一侧（一个方向，或每点一个）。"""
    P = np.asarray(line, float)[:, :2]
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    n = max(1, round(d[-1] / .78))
    cut = np.linspace(0, d[-1], n + 1)
    cut[1:-1] += rng.uniform(-.09, .09, max(n - 1, 0))
    at = lambda s: np.array([np.interp(s, d, P[:, i]) for i in (0, 1)])
    S = np.broadcast_to(np.asarray(side, float)[..., :2], P.shape)
    for s0, s1 in zip(cut, cut[1:]):
        a, b = at(s0), at(s1)
        t = (b - a) / (np.linalg.norm(b - a) + 1e-9)
        o = np.array([-t[1], t[0]])
        o *= np.sign(o @ S[np.searchsorted(d, (s0 + s1) / 2).clip(0, len(P) - 1)]) or 1
        c = (a + b) / 2 + o * (w / 2 + rng.normal(0, .004))
        L = np.linalg.norm(b - a) / 2 - rng.uniform(.002, .007)
        dz = rng.normal(0, .004) - (rng.uniform(.012, .028) if rng.random() < .07 else 0)
        Frame(m, c, t, o).box(mats[int(rng.integers(len(mats)))], -L, L, -w / 2, w / 2, z0, h + dz, "u", bevel=rng.uniform(.010, .024))


BALLS = {"BallA": ("BallA", "BallC", "BallD", "BallC", "BallG"), "BallB": ("BallB", "BallE")}
TREES = {"TreeA": ("TreeA", "TreeC", "TreeG", "TreeH"), "TreeC": ("TreeA", "TreeC", "TreeG", "TreeH")}


def vary(rng, kind, x, y, z, yaw, s):
    """同一个模型摆出来也要各不相同：胖瘦、高矮、歪斜。返回 (种类, x, y, z, yaw, [三向大小], 前后歪, 左右歪)。"""
    k3 = list(s) if isinstance(s, (list, tuple)) else [s] * 3
    p = r = 0.0
    if kind in TREES:
        kind = TREES[kind][int(rng.integers(len(TREES[kind])))]
    if kind.startswith(("Tree", "Cherry", "Willow", "Palm", "Gink")):
        a, b = rng.uniform(.88, 1.13), rng.uniform(.95, 1.05)
        k3 = [k3[0] * a * b, k3[1] * a / b, k3[2] * rng.uniform(.87, 1.12)]
        t = {"C": 3.2, "W": 3.0}.get(kind[0], 1.9)
        p, r = np.clip(rng.normal(0, t, 2), -6, 6)
        x, y = x + rng.normal(0, .16), y + rng.normal(0, .16)
    elif kind.startswith("Ball"):
        if kind in BALLS:
            kind = BALLS[kind][int(rng.integers(len(BALLS[kind])))]
        a = rng.uniform(.88, 1.14)
        k3 = [k3[0] * a * rng.uniform(.93, 1.07), k3[1] * a, k3[2] * rng.uniform(.80, 1.10)]
        p, r = rng.normal(0, 3.0, 2)
        x, y = x + rng.normal(0, .06), y + rng.normal(0, .06)
    elif kind in ("HedgeA", "HedgeB") and not isinstance(s, (list, tuple)):  # 还没改用 hedge() 的老写法
        a, b = float(noise(x, y, 4.3, 41)), float(noise(x, y, 1.6, 42))
        kind, yaw = "Hedge" + "ABCD"[int(rng.integers(4))], yaw + rng.normal(0, 3.5)
        k3 = [s * rng.uniform(1.03, 1.16), s * (1 + .09 * a + .05 * b), s * (.98 + .075 * a + .065 * b + rng.normal(0, .03))]
    elif kind in ("GrassA", "GrassB") and not isinstance(s, (list, tuple)):
        lush = float(.5 + .42 * noise(x, y, 5.5, 31) + .25 * noise(x, y, 1.7, 32))
        kind, yaw = "GrassC" if lush < .3 else kind, rng.uniform(0, 360)
        k3 = [s * rng.uniform(.9, 1.2), s * rng.uniform(.9, 1.2), s * float(np.clip(.62 + .75 * lush, .45, 1.6))]
    elif kind.startswith(("Litter", "Petal")):
        k3 = [k3[0] * rng.uniform(.8, 1.3), k3[1] * rng.uniform(.8, 1.3), k3[2]]
    return kind, x, y, z, yaw, k3, float(p), float(r)


def dump(path, inst, seed, shift=None, extra=None):
    """写植物位置：每条 [x, y, z, 朝向, [三向大小], 前后歪, 左右歪]，世界坐标厘米。"""
    import campus_layout as c
    rng = np.random.default_rng(seed)
    al = math.radians(3.0)
    ox, oy = c.to_world([(500, 1524)])[0]
    out = {}
    for kind, v in inst.items():
        for q in v:
            k, x, y, z, yaw, s, p, r = vary(rng, kind, *q)
            if k.startswith("Cherry"):  # 秋天树底下一层落叶，被风扫得东一堆西一堆（P0006）
                for _ in range(11):
                    e, t = abs(rng.normal(0, 1.7)) + .3, rng.uniform(0, 6.28)
                    fx, fy, g = x + e * math.cos(t), y + e * math.sin(t), rng.uniform(.8, 1.6)
                    out.setdefault("Fall" + "AB"[int(rng.integers(2))], []).append([round(float(ox + (fx * math.cos(al) - fy * math.sin(al)) * 100), 1), round(float(oy + (fx * math.sin(al) + fy * math.cos(al)) * 100), 1),
                                                                                     round(float((max(z, .135) + (shift(fx, fy) if shift else 0)) * 100), 1), round(float(rng.uniform(0, 360)), 1), [round(g, 3)] * 2 + [1.0], 0, 0])
            z += float(shift(x, y)) if shift else 0
            out.setdefault(k, []).append([round(float(ox + (x * math.cos(al) - y * math.sin(al)) * 100), 1), round(float(oy + (x * math.sin(al) + y * math.cos(al)) * 100), 1), round(float(z * 100), 1),
                                          round(float(yaw) + 3, 1), [round(float(e), 3) for e in s], round(p, 1), round(r, 1)])
    for kind, v in (extra or {}).items():  # 已经是世界坐标的
        for q in v:
            k, _, _, _, yaw, s, p, r = vary(rng, kind, 0, 0, 0, q[3], q[4])
            out.setdefault(k, []).append([round(float(q[0] + rng.normal(0, 25)), 1), round(float(q[1] + rng.normal(0, 25)), 1), round(float(q[2]), 1), round(float(yaw), 1), [round(float(e), 3) for e in s], round(p, 1), round(r, 1)])
    path.write_text(json.dumps(out))
    return out
