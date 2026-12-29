"""树、绿篱、草。每片叶子都是真的面片（中间有折痕），叶子贴图和颜色变化在材质里做。

UV 的约定：u 的整数部分是这片叶子的随机编号，小数部分横跨叶宽；v 从叶柄 0 到叶尖 1。
用法：python tools/gen/plants.py，输出到 generated/meshes。
"""
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from meshkit import Frame, Mesh  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "generated" / "meshes"


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def leaves(m, mat, rng, base, d, out, length, width, fold=.25, droop=.18, soft=.6):
    """base 叶柄位置，d 叶子伸出方向，out 树冠朝外方向（让整棵树的明暗更柔和）。"""
    n = len(base)
    d = unit(d)
    side = unit(np.cross(d, unit(out + rng.normal(0, .55, (n, 3)))))
    up = np.cross(side, d)
    up *= np.where((up * (out + [0, 0, .6])).sum(1) < 0, -1, 1)[:, None]
    L = (length * rng.uniform(.7, 1.2, n))[:, None]
    W = (width * rng.uniform(.8, 1.15, n))[:, None] / 2
    rid = rng.integers(0, 8, n)

    def p(v, s):
        w = {0: 0, .32: .92, .7: .78, 1: 0}[v]
        return base + d * L * v + side * W * s * w + up * (W * fold * abs(s) * (w > 0)) - np.array([0, 0, 1.0]) * L * droop * v * v
    nr = unit(up * (1 - soft) + unit(out) * soft)
    tri = [((0, 0), (.32, -1), (1, 0)), ((.32, -1), (.7, -1), (1, 0)), ((0, 0), (.32, 1), (1, 0)), ((.32, 1), (.7, 1), (1, 0))]
    for t in tri:
        pos = np.stack([p(v, s) for v, s in t], 1)
        uv = np.stack([np.stack([rid + .5 + .46 * s * (0 < v < 1), np.full(n, .02 + .96 * v)], 1) for v, s in t], 1)
        m.tris(mat, pos, np.repeat(nr[:, None], 3, 1), uv)


def tree(seed, n, length, width, crown, h, trunk_h, trunk_r, leaf="LeafDark", clump=26, spread=.34):
    """crown 半径；树冠是椭球，叶子成簇长在小枝末端，外密内疏。"""
    rng, m = np.random.default_rng(seed), Mesh()
    zc, rz = (trunk_h + h) / 2, (h - trunk_h) / 2
    lean = rng.normal(0, .10, 2)
    zs = np.linspace(-.1, h * .82, 9)
    bend = np.stack([lean[0] * (zs / h) ** 2 * 3, lean[1] * (zs / h) ** 2 * 3, zs], 1)
    m.tube("Bark", bend, trunk_r * np.array([1.5, 1.05, 1, .92, .8, .62, .45, .28, .12]), 12)
    k = n // clump
    u = unit(rng.normal(0, 1, (k, 3)))
    lump = 1 + .22 * np.sin(u[:, 0] * 5 + seed) * np.cos(u[:, 1] * 4 + u[:, 2] * 3 + seed * 2)
    r = rng.uniform(.25, 1, k) ** .42 * lump
    tip = u * r[:, None] * [crown, crown, rz] * [1, 1, 1]
    tip[:, 2] = np.where(tip[:, 2] < -.55 * rz, -.55 * rz + rng.normal(0, .1, k), tip[:, 2]) + zc
    for i in range(0, k, max(1, k // 75)):  # 大枝
        t = tip[i]
        z0 = max(trunk_h * .85, min(t[2] - np.hypot(t[0], t[1]) * .7, h * .75))
        a = np.array([np.interp(z0, zs, bend[:, 0]), np.interp(z0, zs, bend[:, 1]), z0])
        mid = (a + t) / 2 + [0, 0, -.10 * np.linalg.norm(t - a)] + rng.normal(0, .08, 3)
        m.tube("Bark", [a, (a + mid) / 2, mid, (mid + t) / 2, t], trunk_r * np.array([.34, .27, .2, .12, .05]), 5)
    c = np.repeat(tip, clump, 0)
    q = unit(rng.normal(0, 1, (len(c), 3)))
    base = c + q * (rng.random(len(c)) ** .5)[:, None] * spread
    out = unit((base - [0, 0, zc]) / [crown, crown, rz])
    leaves(m, leaf, rng, base, q + out * .7 + [0, 0, .15], out, length, width)
    return m


def crown(seed, R=2.5, h=7.4, trunk_h=1.9, trunk_r=.16, n=42000, length=.135, width=.064, leaf="LeafDark", lobes=64, stems=1, taper=.28, core=.36):
    """常绿阔叶树：几十个大小不一的叶团叠成树冠，叶子有深有浅地长满一层，团里只留很小的暗芯挡光。"""
    rng, m = np.random.default_rng(seed), Mesh()
    zc, rz = (trunk_h + h) / 2, (h - trunk_h) / 2
    i = np.arange(lobes)
    v, a = 1 - 2 * (i + .5) / lobes, i * 2.39996 + rng.normal(0, .35, lobes)
    q = np.sqrt(1 - v * v)
    u = np.stack([q * np.cos(a), q * np.sin(a), v], 1)
    r = R * rng.uniform(.17, .42, lobes) * (1 - .7 * taper * np.maximum(v, 0))
    side = 1 + .16 * np.sin(a * 2 + seed) + .10 * np.sin(a * 3 + seed * 2.3)  # 每棵树偏一点，不是正圆
    wide = np.where(u[:, 2] < 0, 1.0, 1 - taper * np.abs(u[:, 2]) ** 1.3) * side
    k = rng.uniform(.80, 1.12, lobes) * (1 - .55 * r / R)
    c = u * np.stack([R * wide * k, R * wide * k, rz * k], 1) + [0, 0, zc]
    c[:, 2] = np.maximum(c[:, 2], trunk_h + r * .5)
    squash = np.stack([np.ones(lobes), np.ones(lobes), rng.uniform(.62, .9, lobes)], 1)  # 叶团压扁，像一层层托着
    zs = np.linspace(-.1, zc + rz * .5, 8)
    for s in range(stems):
        g = s * 2 * math.pi / stems + seed
        o = np.array([math.cos(g), math.sin(g), 0]) * (0 if stems == 1 else 1)
        path = np.stack([o[0] * (.08 + .16 * zs) + .05 * np.sin(zs + seed), o[1] * (.08 + .16 * zs) + .04 * np.cos(zs * 1.3), zs], 1)
        m.tube("Bark", path, trunk_r * np.array([1.55, 1.08, 1, .9, .76, .6, .42, .2]), 12)
    for p in c[::2]:
        z0 = max(trunk_h * .8, p[2] - np.hypot(p[0], p[1]) * .9)
        s = np.array([.05 * math.sin(z0 + seed), 0, z0])
        m.tube("Bark", [s, (s + p) / 2 + [0, 0, -.12], p], [trunk_r * .42, trunk_r * .28, .02], 6)
    T, U = np.meshgrid(np.linspace(0, math.pi, 7), np.linspace(0, 2 * math.pi, 11), indexing="ij")
    S = np.dstack([np.sin(T) * np.cos(U), np.sin(T) * np.sin(U), -np.cos(T)])
    m.grid("HedgeCore", S * [R * core * .6, R * core * .6, rz * core * .7] + [0, 0, zc], S, np.dstack([U, T]))
    g = unit(rng.normal(0, 1, (n // 9, 3)))
    leaves(m, "LeafInner", rng, g * [R * core * 1.5, R * core * 1.5, rz * core * 1.6] * rng.uniform(.45, 1, (len(g), 1)) + [0, 0, zc], g * .5 + rng.normal(0, .7, g.shape), g, length * 1.4, width * 1.4)
    w = r ** 2 / (r ** 2).sum()
    N = int(n * 1.9)
    j = rng.choice(lobes, N, p=w)
    e = unit(rng.normal(0, 1, (N, 3)) + unit(c[j] - [0, 0, zc]) * .6 + [0, 0, .2])
    lump = 1 + .13 * np.sin(e[:, 0] * 6 + j) * np.sin(e[:, 1] * 5 + e[:, 2] * 6 + j * 2)
    base = c[j] + e * squash[j] * (r[j] * lump * (1.10 - .55 * rng.random(N) ** 1.6))[:, None]
    deep = np.zeros(N, int)
    for p, t, f in zip(c, r, squash):  # 埋得深的看不见，不要
        deep += (((base - p) / f) ** 2).sum(1) < (t * .62) ** 2
    ok = np.flatnonzero(deep == 0)[:n]
    base, e = base[ok], e[ok]
    out = unit(e * .6 + unit((base - [0, 0, zc]) / [R, R, rz]) * .6 + [0, 0, .15])
    leaves(m, leaf, rng, base, e * .5 + rng.normal(0, .6, e.shape) + [0, 0, .05], out, length, width, .25, .2, .5)
    return m


def magnolia(seed, R=3.3, h=8.3, n=3900):
    """广玉兰：枝条看得见，大而厚的叶子一轮一轮长在枝头，树冠高低不齐、有空隙。"""
    rng, m = np.random.default_rng(seed), Mesh()
    B, D, O = [], [], []
    top = np.array([.25 * math.sin(seed), .2 * math.cos(seed), h * .93])
    zs = np.linspace(0, 1, 9)[:, None]
    path = zs * top + np.stack([.10 * np.sin(zs[:, 0] * 7 + seed), .10 * np.sin(zs[:, 0] * 6), 0 * zs[:, 0]], 1) - [0, 0, .1]
    m.tube("Bark", path, .185 * np.array([1.4, 1.05, .9, .74, .6, .46, .33, .2, .09]), 12)
    tips = [path[-1]]
    for i in range(30):  # 大枝先平伸再上翘
        f = (i + .5) / 30
        z0, a = 1.25 + (h * .84 - 1.25) * f, i * 2.39996 + rng.normal(0, .3)
        L = R * (1.0 - .80 * f ** 1.5) * rng.uniform(.72, 1.12) * min(1, .72 + 1.6 * f)
        s = np.array([np.interp(z0, path[:, 2], path[:, 0]), np.interp(z0, path[:, 2], path[:, 1]), z0])
        d, k = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a), math.cos(a), 0])
        t = np.linspace(0, 1, 6)[:, None]
        P = s + d * L * t + k * (.10 * L * np.sin(t * 4 + i)) + np.array([0, 0, 1.0]) * L * (.12 * t + .42 * t ** 2.2)
        m.tube("Bark", P, (.075 * (L / R) + .015) * (1 - .82 * t[:, 0]), 6)
        for j in range(int(11 * L / R) + 5):
            u = rng.uniform(.30, 1.0)
            p = np.array([np.interp(u, t[:, 0], P[:, q]) for q in range(3)])
            e = unit(d * rng.uniform(.1, .9) + k * rng.normal(0, .9) + [0, 0, rng.uniform(.0, .95)])
            g = p + e * rng.uniform(.35, .85) * (.7 + .5 * L / R)
            m.tube("Bark", [p, (p + g) / 2 - [0, 0, .04], g], [.022, .015, .008], 4)
            tips.append(g)
    tips = np.array(tips)
    c = tips[rng.integers(0, len(tips), n)] + rng.normal(0, .17, (n, 3)) * [1, 1, .8]  # 每个枝头一小丛
    ax = unit(c - [0, 0, h * .42] + rng.normal(0, .5, (n, 3)) + [0, 0, 1.0])
    for w in range(9):
        a = w * 2.39996 + rng.uniform(0, 6.28, n)
        s = unit(np.cross(ax, unit(rng.normal(0, 1, (n, 3)))))
        r = np.cross(ax, s)
        q = s * np.cos(a)[:, None] + r * np.sin(a)[:, None]
        B.append(c + q * .012 + ax * (.006 * w)), D.append(q + ax * rng.uniform(.25, .95, n)[:, None]), O.append(ax)
    B, D, O = (np.concatenate(k) for k in (B, D, O))
    leaves(m, "LeafMag", rng, B, D, O, .165, .068, .22, .12, .35)
    return m


def rock(seed, r=.6):
    """景观石：一整块带棱角、横向有层理的石头，底下埋进土里。"""
    rng, m = np.random.default_rng(seed), Mesh()
    T, U = np.meshgrid(np.linspace(0, math.pi, 49), np.linspace(0, 2 * math.pi, 97), indexing="ij")
    S = np.dstack([np.sin(T) * np.cos(U), np.sin(T) * np.sin(U), -np.cos(T)])
    k = np.full(T.shape, 9.0)
    for _ in range(26):  # 用许多斜面切出棱角
        d = unit(rng.normal(0, 1, 3) * [1, 1, .8])
        k = np.minimum(k, rng.uniform(.72, 1.0) / np.maximum(S @ d, .08))
    q = S * k[..., None]
    k = k * (1 + .010 * np.sin(q[..., 2] * 30 + 2 * np.sin(q[..., 0] * 5)) + .010 * np.sin(q[..., 0] * 19 + seed) * np.sin(q[..., 1] * 17))
    P = S * k[..., None] * [r * 1.8, r * .9, r * .72] + [0, 0, r * .30]
    N = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    N *= np.where((N * S).sum(2) < 0, -1, 1)[..., None]
    N = np.where(np.linalg.norm(N, axis=2, keepdims=True) < 1e-9, S, unit(N))
    m.grid("Rock", P, N, np.dstack([U * r, T * r * 2]))
    return m


def cloud(seed, h=3.1, n=15000):
    """文昌楼前的造型树：几根弯枝各托一片修平的叶盘，最上面一片最大最平。"""
    rng, m = np.random.default_rng(seed), Mesh()
    pads = [((0, 0), h - .22, .98, .26)] + [((.80 * math.cos(g), .80 * math.sin(g)), z, q, .19)
                                            for g, z, q in ((.3, 2.25, .58), (2.3, 2.05, .62), (4.3, 2.35, .55), (5.4, 1.75, .45))]
    m.tube("Bark", [[0, 0, -.1], [.06, .02, .5], [-.03, .05, 1.0], [.05, -.02, 1.6], [0, 0, h - .35]], [.12, .095, .085, .07, .045], 10)
    w = np.array([p[2] ** 2 for p in pads])
    for (x, y), z, q, t in pads[1:]:
        m.tube("Bark", [[0, .02, z - .95], [x * .45, y * .45, z - .55], [x * .9, y * .9, z - .12]], [.055, .045, .03], 7)
    for (x, y), z, q, t in pads:
        m.cyl("HedgeCore", x, y, q * .72, z - t * .35, z + t * .35, n=14, cap=True)
    j = rng.choice(len(pads), n, p=w / w.sum())
    C = np.array([[p[0][0], p[0][1], p[1]] for p in pads])[j]
    q, t = np.array([p[2] for p in pads])[j], np.array([p[3] for p in pads])[j]
    e = unit(rng.normal(0, 1, (n, 3)))
    e = np.sign(e) * np.abs(e) ** .6  # 接近圆角扁盘
    e /= np.maximum(np.linalg.norm(e[:, :2], axis=1), np.abs(e[:, 2]))[:, None]
    wob = 1 + .07 * np.sin(np.arctan2(e[:, 1], e[:, 0]) * 5 + j)
    base = C + e * np.stack([q * wob, q * wob, t], 1) * rng.uniform(.82, 1.05, n)[:, None]
    out = unit(e * [.7, .7, 1] + [0, 0, .25])
    leaves(m, "LeafDark", rng, base, out * .6 + rng.normal(0, .6, (n, 3)), out, .062, .032, .25, .12, .5)
    return m


def palm(seed, h=5.0):
    rng, m = np.random.default_rng(seed), Mesh()
    zs = np.linspace(-.1, h, 26)
    m.tube("Bark", np.stack([.12 * (zs / h) ** 2, 0 * zs, zs], 1), .13 + .018 * (np.arange(26) % 2) + .03 * (zs > h - 1.1), 12)
    top = np.array([.12, 0, h])
    for i in range(34):
        a, e = i * 2.39996, math.radians(78 - 118 * (i / 34) ** .9)
        d = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
        end = top + d * rng.uniform(.85, 1.1)
        end[2] -= .12
        m.tube("Bark", [top, (top + end) / 2 + [0, 0, .05], end], [.02, .015, .01], 5)
        s = unit(np.cross(d, [0, 0, 1.0]))
        up = np.cross(s, d)
        t = np.radians(np.linspace(-115, 115, 34))
        dirs = d * np.cos(t)[:, None] + s * np.sin(t)[:, None] + up * .12
        leaves(m, "LeafPalm", rng, np.repeat(end[None], 34, 0), dirs, np.repeat(up[None], 34, 0), .72, .05, .5, .30, .3)
    return m


def shell(m, rng, n, pts, out, length, width, leaf="LeafHedge"):
    leaves(m, leaf, rng, pts - out * .03, out + rng.normal(0, .75, (n, 3)) + [0, 0, .25], out, length, width, .25, .1, .55)


def hedge(seed, L=1.0, W=.8, H=.75, n=5200, leaf=.036, rough=1.0, shoots=9, mat="LeafHedge"):
    """一米一段的绿篱：修剪过的平顶，但剪完又长了一阵，高低不平，冒着新枝（P0004、P0022）。"""
    rng, m = np.random.default_rng(seed), Mesh()
    from natural import noise
    face = rng.random(n) * (W + 2 * H)
    y = np.where(face < W, face - W / 2, np.where(face < W + H, -W / 2, W / 2))
    z = np.where(face < W, H, np.where(face < W + H, face - W, face - W - H))
    o = np.stack([0 * y, np.where(face < W, 0, np.sign(y)), np.where(face < W, 1.0, .15)], 1)
    x = rng.uniform(-L / 2 - .06, L / 2 + .06, n)
    b = rough * (.040 * noise(x + seed, y + z, .33, seed) + .024 * noise(x - seed, y - z, .12, seed + 1)) + rng.normal(0, .022, n) - .02
    hole = noise(x, y * 2 + z, .21, seed + 2) > .62  # 有的地方叶子稀，看得见里面的枝
    b = np.where(hole, b - .07 * rng.random(n), b)
    shell(m, rng, n, np.stack([x, y, z], 1) + unit(o) * b[:, None], unit(o), leaf, leaf * .52, mat)
    k = n // 6  # 里层
    shell(m, rng, k, np.stack([rng.uniform(-L / 2, L / 2, k), rng.uniform(-W / 2 + .10, W / 2 - .10, k), rng.uniform(H * .3, H - .09, k)], 1), unit(rng.normal(0, 1, (k, 3))), leaf, leaf * .5, mat)
    B, D = [], []
    for _ in range(shoots):  # 冒出来的新枝，嫩叶偏红
        p = np.array([rng.uniform(-L / 2, L / 2), rng.uniform(-W / 2, W / 2) * .95, H - .03])
        d, l_ = unit(np.array([rng.normal(0, .28), rng.normal(0, .28), 1.0])), rng.uniform(.05, .17)
        m.tube("Bark", [p, p + d * l_], [.0032, .0016], 4)
        for q in np.linspace(.25, 1, int(4 + l_ * 45)):
            a_ = rng.uniform(0, 6.28)
            B.append(p + d * l_ * q), D.append(np.array([math.cos(a_), math.sin(a_), .55 + .9 * q]))
    leaves(m, "LeafShoot", rng, np.array(B), np.array(D), np.array(D), leaf * 1.05, leaf * .42, .3, .12, .4)
    return m


def ball(seed, r=.7, n=6500, leaf="LeafHedge", lump=1.0, leaf_len=.055, flat=.92):
    rng, m = np.random.default_rng(seed), Mesh()
    from natural import noise
    u = unit(rng.normal(0, 1, (n, 3)))
    u[:, 2] = abs(u[:, 2]) * 1.25 - .25
    u = unit(u)
    f = lambda v: 1 + lump * (.050 * noise(v[:, 0] * 2 + seed, v[:, 1] * 2 + v[:, 2] * 1.7, 1.0, seed) + .034 * noise(v[:, 0] * 5, v[:, 1] * 5 - v[:, 2] * 4 + seed, 1.0, seed + 1))
    k = f(u) + rng.normal(0, .022, n)
    shell(m, rng, n, u * k[:, None] * [r, r, r * flat] + [0, 0, r * .42], u, leaf_len, leaf_len * .5, leaf)
    s = max(0, int(10 * (lump - 1)))
    if s:  # 没修剪干净的长枝
        v = unit(np.stack([rng.normal(0, .7, s), rng.normal(0, .7, s), np.ones(s)], 1))
        B, D = [], []
        for q in v:
            p = q * [r, r, r * flat] * .95 + [0, 0, r * .42]
            for t in np.linspace(.2, 1, 7):
                a_ = rng.uniform(0, 6.28)
                B.append(p + q * .15 * t), D.append(q + .8 * np.array([math.cos(a_), math.sin(a_), 0]))
        leaves(m, leaf, rng, np.array(B), np.array(D), np.array(D), leaf_len, leaf_len * .45, .3, .1, .4)
    j = n // 2  # 里面再衬一层叶子，缝里看到的还是叶子，不是黑芯子
    v = unit(rng.normal(0, 1, (j, 3)) + [0, 0, .25])
    shell(m, rng, j, v * (rng.uniform(.74, .90, j) * f(v))[:, None] * [r, r, r * flat] + [0, 0, r * .42], v, leaf_len * 1.15, leaf_len * .62, leaf)
    m.cyl("HedgeCore", 0, 0, r * .62, 0, r * .66, n=14)
    m.cyl("HedgeCore", 0, 0, r * .62, r * .66, r * .98 * flat / .92, n=14, r1=r * .2, cap=True)
    return m


def feather(seed, R=6.0, h=12.5, trunk_h=2.0, trunk_r=.17, stems=4, sprays=150, per=42, leaflet=.135, lean=0.0, mat="LeafFeather", fat=.40):
    """羽状复叶的大树（2023 年高三楼东侧小路近看）：几根主枝从低处分开往上撇，叶子一片片平着托在枝头，透得见天。"""
    rng, m = np.random.default_rng(seed), Mesh()
    limb = []
    for s in range(stems):
        g = s * 2 * math.pi / stems + seed + rng.normal(0, .25)
        o, k = np.array([math.cos(g), math.sin(g)]), rng.uniform(.34, .56) * R
        q = np.linspace(0, 1, 9)
        P = np.column_stack([np.outer(k * np.maximum(q - .10, 0) ** 1.15, o) + .10 * np.column_stack([np.sin(q * 7 + s), np.cos(q * 6 + s)]) * q[:, None], -.15 + q * h * rng.uniform(.74, .86)])
        P[:, 0] += lean * q
        m.tube("Bark", P, trunk_r * (1.25 - .25 * (s > 0)) * np.array([1.35, 1.0, .88, .74, .60, .46, .33, .21, .10]), 10)
        limb.append(P)
    V = np.concatenate(limb)
    i = np.arange(sprays)
    v, a = np.sqrt((i + .5) / sprays), i * 2.39996 + rng.normal(0, .3, sprays)
    dome = np.sqrt(np.maximum(1 - (v * .96) ** 2, 0))
    rr = R * v * (1 + .13 * np.sin(a * 2 + seed) + .09 * np.sin(a * 3 + seed * 1.7)) * rng.uniform(.88, 1.06, sprays)
    z = h * (.46 + .50 * dome) - np.where(rng.random(sprays) < .38, rng.uniform(.10, .30, sprays) * h, rng.uniform(0, .05, sprays) * h)
    T = np.column_stack([rr * np.cos(a) + lean, rr * np.sin(a), np.maximum(z, trunk_h + .9)])
    B, D, O = [], [], []
    for t in T:
        w = np.linalg.norm((V - t) * [1, 1, .7], axis=1) + 9 * (V[:, 2] > t[2] - .5) + 9 * (V[:, 2] < trunk_h)
        s = V[w.argmin()]
        mid = s + (t - s) * .55 + [0, 0, .10 * np.linalg.norm(t - s)] + rng.normal(0, .10, 3)
        q = np.linspace(0, 1, 6)[:, None]
        m.tube("Bark", (1 - q) ** 2 * s + 2 * q * (1 - q) * mid + q ** 2 * t, np.linspace(trunk_r * .30, .012, 6), 5)
        r = R * rng.uniform(.17, .27)
        g, k = rng.uniform(0, 2 * math.pi, per), np.sqrt(rng.random(per)) * r
        c = t + np.column_stack([k * np.cos(g), k * np.sin(g), rng.normal(0, .10, per) - .30 * (k / r) ** 2 * r * .5])
        o = unit(np.column_stack([np.cos(g), np.sin(g), rng.uniform(-.35, .10, per)]) + rng.normal(0, .35, (per, 3)) + unit(t * [1, 1, 0]) * .35)
        for c_, o_ in zip(c[::6], o[::6]):                   # 细枝
            m.tube("Bark", [t - [0, 0, .05], (t + c_) / 2, c_], [.011, .008, .004], 4)
        n = 8                                                # 一片复叶：叶轴两边各八片小叶，叶轴往下弯
        side = unit(np.cross(o, [0, 0, 1.]))
        for j in range(n):
            u = (j + 1) / n
            x = c + o * (.52 * u) - np.array([0, 0, 1.]) * (.17 * u * u)
            for sg in (-1, 1):
                B.append(x), D.append(side * sg + o * .55 + [0, 0, -.12]), O.append(unit(o * .15 + np.array([0, 0, 1.]) + (x - t) * .12))
    B, D, O = (np.concatenate(q) for q in (B, D, O))
    leaves(m, mat, rng, B, D, O, leaflet, leaflet * fat, .12, .12, .55)
    return m


def shaggy(seed, R=1.5, h=2.6, shoots=1350, needle=.12):
    """松开长的矮松：一簇簇嫩梢朝上朝外戳着，针叶四面散开，轮廓毛茸茸的（2023 年正面照）。"""
    rng, m = np.random.default_rng(seed), Mesh()
    L = 11
    g, k = np.arange(L) * 2.39996 + seed, np.sqrt((np.arange(L) + .3) / L)
    r = R * rng.uniform(.30, .46, L) * (1.12 - .35 * k)
    C = np.column_stack([R * .74 * k * np.cos(g), R * .74 * k * np.sin(g), np.maximum(h * (.21 + .60 * (1 - k ** 1.6)) + rng.normal(0, .10, L), r * .62)])
    for c, q in zip(C, r):
        s = np.array([.10 * math.cos(c[1] * 9), .10 * math.sin(c[0] * 9), -.08])
        m.tube("Bark", [s, (s + c) / 2 + [0, 0, .12], c], [.040, .026, .012], 7)
        T, U = np.meshgrid(np.linspace(0, math.pi, 7), np.linspace(0, 2 * math.pi, 11), indexing="ij")
        S = np.dstack([np.sin(T) * np.cos(U), np.sin(T) * np.sin(U), -np.cos(T)])
        m.grid("HedgeCore", S * [q * .46, q * .46, q * .42] + c, S, np.dstack([U, T]))
    j = rng.choice(L, shoots * 3, p=r ** 2 / (r ** 2).sum())
    e = unit(rng.normal(0, 1, (len(j), 3)) + [0, 0, .35])
    p = C[j] + e * (r[j] * rng.uniform(.80, 1.12, len(j)))[:, None] * [1, 1, .88]
    ok = p[:, 2] > .06
    for i, (c, q) in enumerate(zip(C, r)):
        ok &= (np.linalg.norm((p - c) / [1, 1, .88], axis=1) > q * .74) | (j == i)
    p, e = p[ok][:shoots], e[ok][:shoots]
    ax = unit(e * .8 + [0, 0, .75] + rng.normal(0, .22, e.shape))
    n = 36
    l_ = rng.uniform(.10, .26, len(p))[:, None]
    u = rng.random((len(p), n, 1))
    base = (p[:, None] + ax[:, None] * (l_[:, None] * u)).reshape(-1, 3)
    d = unit(rng.normal(0, 1, (len(p), n, 3)) + ax[:, None] * (.75 + 1.1 * u)).reshape(-1, 3)
    out = np.repeat(unit(e * .7 + [0, 0, .5]), n, 0)
    leaves(m, "LeafPineL", rng, base, d, out, needle, .0095, .25, .06, .62)
    return m


def smooth(m, rng, pts, out, length, mat="LeafClip"):
    """推子推过的表面：小叶子贴着面长，只有一点点毛刺，明暗跟着大形走。"""
    leaves(m, mat, rng, pts - out * .012, out * .42 + rng.normal(0, .62, out.shape), out, length, length * .52, .22, .06, .82)


def clipped(seed, R=.7, H=.62, n=9500, leaf=.030):
    """高三楼前修扁的球：顶是缓弧，肚子靠下，底收一点（2023 年正面照近看）。"""
    from natural import noise
    rng, m = np.random.default_rng(seed), Mesh()
    q = np.linspace(0, 1, 60)
    rr = R * np.where(q < .30, .90 + .10 * np.sin(q / .30 * math.pi / 2), np.sqrt(np.maximum(1 - ((q - .30) / .70) ** 2.3, 0)))
    zz = H * q
    ds = np.hypot(np.diff(rr), np.diff(zz))
    w = ds * (rr[1:] + rr[:-1])
    k = rng.choice(59, n, p=w / w.sum())
    t, a = rng.random(n), rng.uniform(0, 2 * math.pi, n)
    r, z = rr[k] + (rr[k + 1] - rr[k]) * t, zz[k] + (zz[k + 1] - zz[k]) * t
    dr, dz = (rr[k + 1] - rr[k]) / ds[k], (zz[k + 1] - zz[k]) / ds[k]
    out = unit(np.stack([dz * np.cos(a), dz * np.sin(a), -dr], 1))
    b = .020 * noise(np.cos(a) * 1.7 + seed, np.sin(a) * 1.7 + z * 2, .5, seed) + rng.normal(0, .009, n)
    smooth(m, rng, np.stack([r * np.cos(a), r * np.sin(a), z], 1) + out * b[:, None], out, leaf)
    T, U = np.meshgrid(q[::4], np.linspace(0, 2 * math.pi, 25), indexing="ij")
    g = np.interp(T, q, rr) * .955
    m.grid("ClipCore", np.dstack([g * np.cos(U), g * np.sin(U), T * H * .955]), np.dstack([np.cos(U), np.sin(U), T]), np.dstack([U, T]))
    return m


def cliphedge(seed, L=1.0, W=.8, H=.75, n=7600, leaf=.030):
    """高三楼前的平顶绿篱：顶和侧面都推平，棱角圆一点，只有很缓的起伏。一段一米，头尾能接。"""
    from natural import noise
    rng, m = np.random.default_rng(seed), Mesh()
    e = .07
    P = [(-W / 2, 0), (-W / 2, H - e), (-W / 2 + e * .3, H - e * .3), (-W / 2 + e, H), (W / 2 - e, H), (W / 2 - e * .3, H - e * .3), (W / 2, H - e), (W / 2, 0)]
    P = np.array(P)
    d = np.diff(P, axis=0)
    l_ = np.hypot(*d.T)
    k = rng.choice(len(d), n, p=l_ / l_.sum())
    q = P[k] + d[k] * rng.random(n)[:, None]
    o = np.stack([-d[k, 1], d[k, 0]], 1) / l_[k][:, None]
    x = rng.uniform(-L / 2 - .02, L / 2 + .02, n)
    out = np.stack([0 * x, o[:, 0], o[:, 1]], 1)
    out *= np.where((out * np.stack([0 * x, q[:, 0], q[:, 1] - H * .5], 1)).sum(1) < 0, -1, 1)[:, None]
    b = .018 * noise(q[:, 0] * 1.3 + seed, q[:, 1] * 1.3, .5, seed) + rng.normal(0, .009, n)
    smooth(m, rng, np.stack([x, q[:, 0], q[:, 1]], 1) + out * b[:, None], unit(out), leaf)
    Frame(m, (0, 0), (1, 0), (0, 1)).box("ClipCore", -L / 2, L / 2, -W / 2 + .035, W / 2 - .035, 0, H - .035, "ulr", .04)
    return m


def puff(m, rng, c, r, t, n, leaf, length, width, core="ClipCore"):
    """一团修密实的叶子：几个小圆包挤成一片云，外面一层叶、里面一个暗芯。c 圆心，r 半径，t 半厚。"""
    k = max(4, int(round(r / .16)))
    L = [(np.zeros(3), .62 * r)] + [(np.array([math.cos(a), math.sin(a), 0]) * r * rng.uniform(.52, .68) + [0, 0, rng.uniform(-.12, .10) * t], r * rng.uniform(.34, .46)) for a in np.arange(k) * 2 * math.pi / k + rng.uniform(0, 6.28)]
    w = np.array([q[1] ** 2 for q in L])
    B, O = [], []
    for (o, q), j in zip(L, (n * w / w.sum()).astype(int)):
        u = unit(rng.normal(0, 1, (j, 3)))
        z = np.where(u[:, 2] > 0, t * (.75 + .5 * q / r), t * .55)
        x = o + u * np.column_stack([np.full(j, q), np.full(j, q), z])
        hid = np.zeros(j, bool)
        for o2, q2 in L:                                     # 埋在别的圆包里的叶子不要
            if o2 is not o:
                e = (x - o2) / [q2, q2, t * (.75 + .5 * q2 / r)]
                hid |= (e * e).sum(1) < .72
        B.append((x + c)[~hid]), O.append(unit(u * [1, 1, r / max(t, .05) * .45] + [0, 0, .25])[~hid])
        T, U = np.meshgrid(np.linspace(0, math.pi, 7), np.linspace(0, 2 * math.pi, 13), indexing="ij")
        S = np.dstack([np.sin(T) * np.cos(U), np.sin(T) * np.sin(U), -np.cos(T)])
        m.grid(core, S * [q * .90, q * .90, 1] * np.where(S[..., 2:] > 0, [1, 1, t * (.75 + .5 * q / r) * .88], [1, 1, t * .45]) + o + c, S, np.dstack([U, T]))
    B, O = np.concatenate(B), np.concatenate(O)
    leaves(m, leaf, rng, B, O + rng.normal(0, .55, O.shape), O, length, width, .22, .06, .72)


def tiers(seed, h=2.4, n=34000):
    """绿篱带里修成一团团的造型松：一根弯干，几片又圆又密的云片，大小错落、挨得很近。"""
    rng, m = np.random.default_rng(seed), Mesh()
    zs = np.linspace(-.1, h * .90, 12)
    P = np.stack([.17 * np.sin(zs * 2.3 + seed), .13 * np.cos(zs * 1.9 + seed), zs], 1)
    P[:, :2] -= P[0, :2]
    m.tube("Bark", P, np.linspace(.065, .022, 12), 10)
    at = lambda z: np.array([np.interp(z, zs, P[:, 0]), np.interp(z, zs, P[:, 1]), z])  # noqa: E731
    K = [(.36, .50, .40), (.42, .46, 2.5), (.56, .44, 4.3), (.66, .40, 1.2), (.80, .36, 3.3), (.97, .34, 0)]
    for f, r, a in K:
        r, a, z = r * rng.uniform(.92, 1.10), a + seed, h * f
        o = at(z) + np.array([math.cos(a), math.sin(a), 0]) * (.0 if f > .9 else r * .72)
        m.tube("Bark", [at(z - .16), (at(z - .10) + o) / 2, o - [0, 0, .07]], [.030, .022, .014], 6)
        puff(m, rng, o, r, .15 + .10 * r, int(n * r / 2.5), "LeafPineL", .062, .010)
    return m


def disc(seed, tiers_=((1.45, .82, .20), (2.12, .60, .20)), n=17000, leaf="LeafDark"):
    """单干、修成两三层圆盘的石楠（P0023 塘边、2023 年校史馆西边）。"""
    rng, m = np.random.default_rng(seed), Mesh()
    top = tiers_[-1][0]
    zs = np.linspace(-.1, top, 9)
    P = np.column_stack([.05 * np.sin(zs * 2 + seed), .05 * np.cos(zs * 1.6 + seed), zs])
    P[:, :2] -= P[0, :2]
    m.tube("Bark", P, np.linspace(.055, .025, 9), 10)
    for z, r, t in tiers_:
        o = np.array([np.interp(z, zs, P[:, 0]), np.interp(z, zs, P[:, 1]), z])
        for a in np.arange(6) * 1.047 + rng.uniform(0, 1):
            d = np.array([math.cos(a), math.sin(a), 0])
            m.tube("Bark", [o - [0, 0, .34], o + d * r * .35 - [0, 0, .16], o + d * r * .72 - [0, 0, .04]], [.022, .015, .008], 5)
        puff(m, rng, o, r, t, int(n * r * r / sum(q[1] ** 2 for q in tiers_)), leaf, .075, .036, "HedgeCore")
    return m


def pine(seed, h=5.2, R=2.7, limbs=11, n=46000):
    """黑松：干有弯，大枝平着往外伸，枝头一层层平展的针叶（2023 年航拍校史馆北面、北池岸边）。"""
    rng, m = np.random.default_rng(seed), Mesh()
    zs = np.linspace(-.12, h * .93, 14)
    k = rng.uniform(.8, 1.3, 2)
    P = np.column_stack([.045 * h * np.sin(zs / h * 6.0 * k[0] + seed), .045 * h * np.cos(zs / h * 5.0 * k[1] + seed), zs])
    P[:, :2] -= P[0, :2]
    m.tube("Bark", P, .030 * h * (1 - .82 * np.maximum(zs, 0) / h) * np.r_[1.35, 1.12, np.ones(12)], 12)
    at = lambda z: np.array([np.interp(z, zs, P[:, 0]), np.interp(z, zs, P[:, 1]), z])  # noqa: E731
    C = []
    for i in range(limbs):
        f = (i + .5) / limbs
        z, a = h * (.36 + .56 * f), i * 2.39996 + rng.normal(0, .3)
        L = R * (1 - .62 * f ** 1.5) * rng.uniform(.72, 1.12)
        d = np.array([math.cos(a), math.sin(a), 0])
        s = np.array([-d[1], d[0], 0])
        t = np.linspace(0, 1, 7)
        Q = at(z) + d * (L * t)[:, None] + s * (.10 * L * np.sin(t * 3 + i))[:, None] + np.array([0, 0, 1.]) * (L * (.10 * t + .07 * np.sin(t * 4)))[:, None]
        m.tube("Bark", Q, .017 * h * (1 - .8 * t) * (1.05 - .5 * f), 7)
        for j in range(6):
            u = rng.uniform(.38, 1.0)
            b = Q[min(int(u * 6), 5)] + (Q[min(int(u * 6) + 1, 6)] - Q[min(int(u * 6), 5)]) * (u * 6 % 1)
            e = b + s * rng.uniform(-.34, .34) * L + d * rng.uniform(-.02, .16) * L + [0, 0, rng.uniform(.02, .16)]
            m.tube("Bark", [b, (b + e) / 2 + [0, 0, .04], e], [.016, .011, .006], 5)
            C.append((e, R * rng.uniform(.13, .22)))
    C.append((at(h * .95), R * .22))
    w = np.array([r * r for _, r in C])
    B, D, O = [], [], []
    for (e, r), j in zip(C, (n * w / w.sum()).astype(int)):
        g, q = rng.uniform(0, 6.28, j // 14 + 1), np.sqrt(rng.random(j // 14 + 1)) * r      # 一簇簇针，十四根一簇
        o = e + np.column_stack([q * np.cos(g), q * np.sin(g), .22 * r * (1 - (q / r) ** 2) + rng.normal(0, .025, len(q))])
        x = np.repeat(o, 14, 0)
        t = unit(np.repeat(unit(np.column_stack([np.cos(g) * q / r, np.sin(g) * q / r, .9 + 0 * q])), 14, 0) + rng.normal(0, .55, x.shape))
        B.append(x), D.append(t), O.append(unit(t * .4 + [0, 0, 1.]))
    B, D, O = (np.concatenate(k) for k in (B, D, O))
    leaves(m, "LeafPineL", rng, B, D, O, .125, .011, .2, .03, .7)
    return m


def redwood(seed, h=13.5, R=1.9, n=62000):
    """水杉：笔直尖塔，枝条斜着往上一层层收，羽毛一样的细叶（2023 年校史馆后面一排、P0023 秋天是砖红色）。"""
    rng, m = np.random.default_rng(seed), Mesh()
    zs = np.linspace(-.15, h, 14)
    m.tube("Bark", np.column_stack([.03 * np.sin(zs), .03 * np.cos(zs * .8), zs]), np.r_[.26, .20, .165 * (1 - np.linspace(.06, .97, 12))], 12)
    B, D, O, i = [], [], [], 0
    N = 120
    W = np.array([(1 - (j + .5) / N) ** .85 for j in range(N)])
    for j in range(N):
        f = (j + .5) / N
        z = h * (.13 + .85 * f)
        L = (R * (1 - f) ** .80 * (1 if f > .10 else .72) + .16) * rng.uniform(.70, 1.12)
        a = j * 2.39996 + rng.normal(0, .3)
        d = np.array([math.cos(a), math.sin(a), 0])
        s = np.array([-d[1], d[0], 0])
        rise = rng.uniform(.28, .52)
        T = np.linspace(0, 1, 6)
        at = lambda t: d * (L * t)[:, None] + np.array([0, 0, 1.]) * (z + L * (rise * t - .16 * t ** 2))[:, None]  # noqa: E731
        m.tube("Bark", at(T), .018 * (L / R + .3) * (1 - .8 * T) + .003, 5)
        q = max(40, int(n * W[j] / W.sum()))
        t = rng.uniform(.10, 1, q) ** .75
        w = .30 * L * np.sin(np.clip(t * 2.6 + .30, 0, math.pi)) + .05
        k = np.round(rng.uniform(-1, 1, q) * 6) / 6 + rng.normal(0, .03, q)
        B.append(at(np.clip(t + .16 * np.abs(k), 0, 1.05)) + s * (w * k)[:, None] + np.array([0, 0, 1.]) * (rng.normal(0, .035, q) - .22 * w * np.abs(k))[:, None])
        D.append(unit(d * .55 + s * np.sign(k)[:, None] * .75 + rng.normal(0, .30, (q, 3)) - [0, 0, .20])), O.append(np.broadcast_to(unit(d * .5 + [0, 0, 1.]), (q, 3)))
    B, D, O = (np.concatenate(k) for k in (B, D, O))
    leaves(m, "LeafMeta", rng, B, D, O, .115, .034, .15, .12, .6)
    return m


def grass(seed, size=1.0, n=1500, tall=1.0, lean=1.0):
    """一平方米草。草是一小丛一小丛的，长短差得多，不是均匀的地毯。"""
    rng, m = np.random.default_rng(seed), Mesh()
    c = rng.normal(0, size * .27, (max(14, n // 26), 2))
    at = c[rng.integers(0, len(c), n)] + rng.normal(0, .055, (n, 2))
    k_ = rng.random(n) < .35
    at[k_] = rng.normal(0, size * .30, (int(k_.sum()), 2))
    b = np.concatenate([at, np.full((n, 1), -.01)], 1)
    a = rng.uniform(0, 2 * math.pi, n)
    f = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    s = np.stack([-f[:, 1], f[:, 0], 0 * a], 1)
    h = (tall * (rng.gamma(5, .0135, n) + .015))[:, None]
    w, k, rid = .0035, (lean * rng.uniform(.1, .9, n)).clip(0, 1.2)[:, None], rng.integers(0, 8, n)
    return blades(m, b, f, s, h, k, w, rid)


def blades(m, b, f, s, h, k, w, rid):
    n = len(b)
    mid, tip = b + f * h * k * .35 + [0, 0, 1.0] * h * .6, b + f * h * k + [0, 0, 1.0] * h * (1 - .35 * k)
    N = np.repeat(unit(f * .35 + [0, 0, 1.0])[:, None], 3, 1)
    P = {"a": (b - s * w, 0), "b": (b + s * w, 0), "c": (mid + s * w * .8, .6), "d": (mid - s * w * .8, .6), "t": (tip, 1)}
    for t in ("abc", "acd", "dct"):
        m.tris("GrassBlade", np.stack([P[q][0] for q in t], 1), N, np.stack([np.stack([rid + .5, np.full(n, P[q][1] * 1.0)], 1) for q in t], 1))
    return m


def weed(seed, n=190):
    """一丛长起来的野草：从一个根上散开，叶子又长又弯。"""
    rng, m = np.random.default_rng(seed), Mesh()
    a = rng.uniform(0, 2 * math.pi, n)
    f = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    b = np.concatenate([rng.normal(0, .028, (n, 2)), np.full((n, 1), -.01)], 1)
    return blades(m, b, f, np.stack([-f[:, 1], f[:, 0], 0 * a], 1), rng.uniform(.10, .30, n)[:, None], rng.uniform(.3, 1.15, n)[:, None], .0052, rng.integers(0, 8, n))


def clover(seed, n=330):
    """一片贴地的阔叶杂草（酢浆草、车前这类）。"""
    rng, m = np.random.default_rng(seed), Mesh()
    r, a = .30 * np.sqrt(rng.random(n)), rng.uniform(0, 6.28, n)
    B = np.stack([r * np.cos(a) * 1.25, r * np.sin(a), rng.uniform(.012, .065, n) * (1.2 - r / .30 * .6)], 1)
    t = rng.uniform(0, 6.28, n)
    for k in range(3):
        d = np.stack([np.cos(t + k * 2.09), np.sin(t + k * 2.09), rng.uniform(-.05, .30, n)], 1)
        leaves(m, "LeafWeed", rng, B, d, np.stack([rng.normal(0, .2, n), rng.normal(0, .2, n), np.ones(n)], 1), .030, .022, .2, .1, .4)
    return m


def willow(seed, h=8.6, R=3.7, strands=330):
    """垂柳：几根斜上的大枝，枝头拱出去再成帘地垂到一人高，叶子细长、一路挂在柳条上（V0007）。"""
    rng, m = np.random.default_rng(seed), Mesh()
    zs = np.linspace(0, 1, 7)
    lean = rng.normal(0, .5, 2)
    m.tube("Bark", np.stack([lean[0] * zs ** 2, lean[1] * zs ** 2, zs * h * .52 - .15], 1), .24 * np.array([1.5, 1.1, 1, .92, .82, .72, .6]), 14)
    top = np.array([lean[0], lean[1], h * .52 - .15])
    tips = []
    for i in range(11):
        a, f = i * 2.39996 + rng.normal(0, .2), (i + .5) / 11
        L = R * (.95 - .55 * f) * rng.uniform(.85, 1.15)
        s = top * [1, 1, 1] - [0, 0, h * .14 * (1 - f)]
        t = np.linspace(0, 1, 9)[:, None]
        d = np.array([math.cos(a), math.sin(a), 0])
        P = s + d * L * t ** .9 + np.array([0, 0, 1.0]) * h * (.30 + .18 * f) * np.sin(t * 1.9) + rng.normal(0, .05, (9, 3)) * t
        m.tube("Bark", P, .13 * (1 - .8 * t[:, 0]) * (1.1 - .4 * f), 8)
        tips.append(P)
    B, D, O = [], [], []
    for i in range(strands):
        P = tips[rng.integers(len(tips))]
        u = rng.uniform(.30, 1) * 8
        j = min(int(u), 7)
        p = P[j] + (P[j + 1] - P[j]) * (u - j)
        a = rng.uniform(0, 2 * math.pi)
        o = unit(np.array([*(p[:2] - top[:2]), 0]) + .9 * np.array([math.cos(a), math.sin(a), 0]))
        out = rng.uniform(.25, 1.15)
        z1 = max(rng.uniform(.9, 2.4), p[2] - rng.uniform(2.2, 5.0))
        t = np.linspace(0, 1, 11)
        S = p + o * (out * np.sqrt(t))[:, None] + np.stack([.05 * np.sin(t * 7 + i), .05 * np.cos(t * 6 + i), .30 * np.sin(np.minimum(t * 9, math.pi)) - (p[2] - z1) * t ** 1.25], 1)
        m.tube("Twig", S, .008 * (1 - .7 * t), 3)
        L = np.linalg.norm(np.diff(S, axis=0), axis=1).sum()
        n = int(L / .042)
        v = np.sort(rng.uniform(.05, 1, n)) * 10
        k = np.minimum(v.astype(int), 9)
        q = S[k] + (S[k + 1] - S[k]) * (v - k)[:, None]
        g = unit(S[k + 1] - S[k])
        w = rng.normal(0, 1, (n, 3))
        B.append(q), D.append(unit(g * .75 + unit(w) * .62 + [0, 0, -.35])), O.append(np.repeat(unit(o + [0, 0, .3])[None], n, 0))
    B, D, O = map(np.concatenate, (B, D, O))
    leaves(m, "LeafWillow", rng, B, D, O, .155, .024, .15, .1, .55)
    return m


def umbrella(seed, h=2.95, R=1.85, strands=980, per=66):
    """垂枝槐（龙爪槐）：光杆两米，顶上疙疙瘩瘩拱出一圈枝，枝条像伞一样垂下来，羽状小叶密密挂着（2022-08 宿舍院子图文）。"""
    rng, m = np.random.default_rng(seed), Mesh()
    t = np.linspace(0, 1, 8)
    lean = rng.normal(0, .14, 2)
    tz = h * .66
    m.tube("Bark", np.stack([lean[0] * t ** 1.6 + .03 * np.sin(t * 6), lean[1] * t ** 1.6 + .025 * np.cos(t * 5), t * (tz + .15) - .15], 1), .075 * np.array([1.5, 1.12, 1, .95, .95, 1.0, 1.15, 1.35]), 12)
    top, limbs = np.array([*lean, tz]), []
    for i in range(22):
        a = i * 2.39996 + rng.normal(0, .25)
        L, up = R * rng.uniform(.55, 1.0), rng.uniform(.25, .75) * (h - tz) * 1.5
        s = np.linspace(0, 1, 9)
        w = a + .5 * np.sin(s * 3 + i) * rng.normal(0, .5)
        P = top + np.stack([np.cos(w) * L * s ** .85, np.sin(w) * L * s ** .85, up * np.sin(np.minimum(s * 2.2, math.pi)) - .55 * s ** 3], 1)
        m.tube("Bark", P, .034 * (1 - .8 * s) + .004, 7)
        limbs.append(P)
    B, D, O = [], [], []
    for i in range(strands):
        P = limbs[rng.integers(len(limbs))]
        u = rng.uniform(.12, 1) * 8
        j = min(int(u), 7)
        p = P[j] + (P[j + 1] - P[j]) * (u - j)
        a = math.atan2(p[1] - top[1], p[0] - top[0]) + rng.normal(0, .8)
        o = np.array([math.cos(a), math.sin(a), 0])
        out, drop = rng.uniform(.10, .55), rng.uniform(.25, 1.15) * (1.15 if u > 5 else .6)
        s = np.linspace(0, 1, 8)
        S = p + o * (out * np.sqrt(s))[:, None] + np.stack([.03 * np.sin(s * 6 + i), .03 * np.cos(s * 5 + i), .17 * np.sin(np.minimum(s * 7, math.pi)) - drop * s ** 1.3], 1)
        m.tube("Twig", S, .0045 * (1 - .7 * s), 3)
        n = int(per * rng.uniform(.7, 1.25))
        v = np.sort(rng.uniform(.02, 1, n)) * 7
        k = np.minimum(v.astype(int), 6)
        g = unit(S[k + 1] - S[k])
        side = unit(np.cross(g, [0, 0, 1.]) + 1e-6) * np.where(np.arange(n) % 2, 1, -1)[:, None]
        B.append(S[k] + (S[k + 1] - S[k]) * (v - k)[:, None] + rng.normal(0, .035, (n, 3)))
        D.append(unit(side * .75 + g * .45 + rng.normal(0, .30, (n, 3)))), O.append(np.repeat(unit(o + [0, 0, .7])[None], n, 0))
    B, D, O = map(np.concatenate, (B, D, O))
    leaves(m, "LeafPagoda", rng, B, D, O, .062, .026, .18, .12, .6)
    return m


def cedar(seed, h=14.0, R=5.2):
    """雪松：一层层平伸的大枝，枝梢下垂，针叶成簇长在枝条上面。"""
    rng, m = np.random.default_rng(seed), Mesh()
    zs = np.linspace(-.1, h, 12)
    m.tube("Bark", np.stack([.12 * np.sin(zs * .4), .1 * np.sin(zs * .3 + 1), zs], 1), .30 * (1 - zs / h * .93) + .01, 12)
    B, D, O = [], [], []
    for i in range(84):
        f = (int(i / 5) + .5 + rng.uniform(-.3, .3)) / 17  # 枝条分层，层与层之间透光
        z = 1.9 + (h - 2.2) * f ** .95
        L = (R * (1 - ((z - 1.0) / h) ** 1.15) + .35) * rng.uniform(.5, 1.18)
        a = i * 2.39996 + rng.normal(0, .25)
        d, s = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a), math.cos(a), 0])
        rise = .16 + .5 * f ** 3

        def at(t):
            return d * (L * t)[:, None] + np.array([0, 0, 1.0]) * (z + L * (rise * t - .36 * t ** 2.4))[:, None]
        T = np.linspace(0, 1, 7)
        m.tube("Bark", at(T), .075 * (L / R) * (1 - .85 * T) + .006, 5)
        n = int(170 + 760 * L / R)
        t = rng.uniform(.16, 1, n) ** .8
        w = .25 * L * np.sin(np.clip(t, 0, 1) * math.pi * .86 + .25) + .05
        q = rng.uniform(-1, 1, n)
        q = np.round(q * 5) / 5 + rng.normal(0, .035, n)  # 小枝一条一条的，中间透光
        B.append(at(np.clip(t + .10 * np.abs(q), 0, 1.04)) + s * (w * q)[:, None] + np.array([0, 0, 1.0]) * (rng.uniform(-.02, .07, n) - .12 * w * q * q)[:, None])
        D.append(d * .7 + s * (np.sign(q) * .5)[:, None] + rng.normal(0, .55, (n, 3)) + [0, 0, .25])
        O.append(np.broadcast_to(unit(d * .45 + [0, 0, 1.0]), (n, 3)))
    B, D, O = (np.concatenate(k) for k in (B, D, O))
    D = D + rng.normal(0, .35, D.shape)
    leaves(m, "LeafCedar", rng, B, D, O, .27, .066, .3, .30, .5)
    return m


def cherry(seed, h=5.0, R=3.0):
    """樱花树：矮主干刷白，几根大枝斜着往外撑开，花一团团贴着枝条开。花和叶子都在模型里，哪个季节显示哪一样由材质决定。"""
    rng, m = np.random.default_rng(seed), Mesh()
    zt = 1.55
    zs = np.linspace(-.12, zt, 6)
    ln = rng.normal(0, .09, 2)
    at = lambda z: np.array([ln[0] * z, ln[1] * z, z])
    r0 = .125
    m.tube("TrunkWhite", [at(z) for z in np.linspace(-.12, 1.15, 5)], r0 * np.array([1.55, 1.12, 1.02, 1, .98]) + .004, 12)
    m.tube("Bark", [at(z) for z in np.linspace(1.10, zt + .1, 3)], r0 * np.array([.98, .97, .9]), 12)
    segs = []

    def grow(p, d, L, r, lv):
        t = np.linspace(0, 1, 6)[:, None]
        side = unit(np.cross(d, [0, 0, 1.0]) + rng.normal(0, .3, 3))
        P = p + d * L * t + side * L * .09 * np.sin(t * 3.0 + rng.uniform(0, 3)) + np.array([0, 0, 1.0]) * L * (.10 if lv < 2 else -.06) * t ** 2
        P[0] = p
        m.tube("Bark", P, r * (1 - .55 * t[:, 0]), 8 if lv == 0 else 5 if lv < 3 else 3)
        if lv:
            segs.append((P, lv))
        if lv == 3:
            return
        for k in range((4, 5, 4)[lv]):
            u = rng.uniform(.35, 1.0) if k else 1.0
            q = P[min(int(u * 5), 4)] + (P[min(int(u * 5), 4) + 1] - P[min(int(u * 5), 4)]) * (u * 5 - min(int(u * 5), 4))
            nd = unit(d + unit(rng.normal(0, 1, 3) * [1, 1, .55]) * (.75 if k else .3) + [0, 0, .10])
            grow(q, nd, L * rng.uniform(.52, .72), r * (.55 if k else .5), lv + 1)
    for i in range(5):
        a = i * 2 * math.pi / 5 + rng.normal(0, .2)
        e = math.radians(rng.uniform(34, 58))
        grow(at(zt - .12 + .05 * i), np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)]), R * rng.uniform(.52, .64), r0 * .62, 0)
    B, w = [], []
    for P, lv in segs:
        L = np.linalg.norm(P[-1] - P[0])
        n = int(L * (5, 9, 15, 24)[lv])
        u = rng.uniform(.1, 1, n) * 5
        j = np.minimum(u.astype(int), 4)
        B.append(P[j] + (P[j + 1] - P[j]) * (u - j)[:, None])
    c = np.concatenate(B)
    c = c[rng.permutation(len(c))[:3600]]
    mid = np.array([0, 0, h * .55])
    k = 9  # 一团花
    q = unit(rng.normal(0, 1, (len(c) * k, 3)))
    b = np.repeat(c, k, 0) + q * (.035 + .05 * rng.random((len(q), 1)))
    leaves(m, "LeafSakura", rng, b, q + rng.normal(0, .5, q.shape), unit(q + unit(b - mid) * .8 + [0, 0, .3]), .066, .062, .22, .05, .75)
    n = 13000
    b = c[rng.integers(0, len(c), n)] + rng.normal(0, .06, (n, 3))
    o = unit(b - mid + [0, 0, .8])
    leaves(m, "LeafCherry", rng, b, rng.normal(0, .6, (n, 3)) + o * .6 + [0, 0, -.35], o, .105, .052, .22, .2, .5)
    return m


def petals(seed, n=120):
    """一片落在地上的花瓣，只有春天显示。"""
    rng, m = np.random.default_rng(seed), Mesh()
    r, a, t = .95 * np.sqrt(rng.random(n)), rng.uniform(0, 6.28, n), rng.uniform(0, 6.28, n)
    B = np.stack([r * np.cos(a), r * np.sin(a), rng.uniform(.002, .010, n)], 1)
    leaves(m, "LeafSakura", rng, B, np.stack([np.cos(t), np.sin(t), rng.uniform(0, .25, n)], 1), np.stack([rng.normal(0, .15, n), rng.normal(0, .15, n), np.ones(n)], 1), .026, .022, .3, .1, .3)
    return m


def ivy(seed, w=1.0, h=.8, n=420):
    """挂在石墙上的一片爬藤：从墙顶或石缝里长出来往下垂，边上稀、中间密（V0006、V0007）。墙在 x=0，朝 +x。"""
    rng, m = np.random.default_rng(seed), Mesh()
    B = []
    for _ in range(15):
        y, z, p = rng.normal(0, w * .18), rng.normal(0, .06), []
        d = rng.normal(0, .55)
        for t in np.linspace(0, 1, 9):
            p.append((.018 + .02 * rng.random(), y + d * w * .5 * t + .03 * math.sin(t * 9 + y * 20), z - h * rng.uniform(.96, 1.0) * t * (.55 + .45 * abs(math.cos(y * 7)))))
        m.tube("Bark", p, .003, 3)
        p = np.array(p)
        k = n // 15
        u = rng.uniform(0, 8, k)
        i = np.minimum(u.astype(int), 7)
        B.append(p[i] + (p[i + 1] - p[i]) * (u - i)[:, None] + np.stack([rng.uniform(.005, .05, k), rng.normal(0, .045, k), rng.normal(0, .04, k)], 1))
    B = np.concatenate(B)
    k = len(B)
    leaves(m, "LeafIvy", rng, B, np.stack([rng.uniform(.05, .5, k), rng.normal(0, .5, k), rng.uniform(-1.1, -.2, k)], 1), np.stack([np.ones(k), rng.normal(0, .3, k), rng.uniform(0, .6, k)], 1), .085, .070, .3, .12, .4)
    return m


def waterweed(seed, n=520):
    """水边长成一片的水草：叶子又绿又挤，中间高、外圈贴着水（V0007）。"""
    rng, m = np.random.default_rng(seed), Mesh()
    r, a = .72 * np.sqrt(rng.random(n)), rng.uniform(0, 6.28, n)
    B = np.stack([r * np.cos(a), r * np.sin(a), (.02 + .24 * rng.random(n) * (1 - r / .72) ** .6)], 1)
    t = rng.uniform(0, 6.28, n)
    leaves(m, "LeafWeed", rng, B, np.stack([np.cos(t), np.sin(t), rng.uniform(.05, .9, n)], 1), np.stack([rng.normal(0, .3, n), rng.normal(0, .3, n), np.ones(n)], 1), .115, .036, .3, .16, .35)
    return m


def litter(seed, n=26, mats=("LeafDry", "LeafDryB")):
    """一小片落叶：平躺、翘边、互相不挨着。"""
    rng, m = np.random.default_rng(seed), Mesh()
    r, a = .62 * np.sqrt(rng.random(n)), rng.uniform(0, 6.28, n)
    B = np.stack([r * np.cos(a), r * np.sin(a), rng.uniform(.002, .014, n)], 1)
    t = rng.uniform(0, 6.28, n)
    D = np.stack([np.cos(t), np.sin(t), rng.uniform(.0, .22, n)], 1)
    O = np.stack([rng.normal(0, .18, n), rng.normal(0, .18, n), np.ones(n)], 1)
    k = n * 2 // 3
    leaves(m, mats[0], rng, B[:k], D[:k], O[:k], .13, .055, .30, .10, .3), leaves(m, mats[1], rng, B[k:], D[k:], O[k:], .10, .05, .25, .08, .3)
    return m


def root(seed, r=.2):
    """树干和地面接上的那一段：树根鼓出来、拱进土里，周围一圈踩秃的土、落叶、贴着树干长高的草。r 是树干半径。"""
    rng, m = np.random.default_rng(seed), Mesh()
    U = np.linspace(0, 2 * math.pi, 41)
    z = np.array([.62, .42, .26, .14, .06, .0, -.05])
    out = np.array([1.0, 1.05, 1.16, 1.36, 1.70, 2.25, 3.0])
    k, ph = int(rng.integers(5, 8)), rng.uniform(0, 6.28)
    lobe = .5 + .5 * np.cos(k * U + ph + .5 * np.sin(2 * U + ph))
    R = r * (1 + (out - 1)[:, None] * (.30 + .95 * lobe[None] ** 1.6))
    P = np.dstack([R * np.cos(U), R * np.sin(U), np.broadcast_to(z[:, None], R.shape)])
    du, dv = np.gradient(P, axis=1), np.gradient(P, axis=0)
    N = np.cross(dv, du)
    N /= np.linalg.norm(N, axis=2, keepdims=True) + 1e-9
    N *= np.sign((N[..., :2] * P[..., :2]).sum(2, keepdims=True) + 1e-9)
    m.grid("Bark", P, N, np.dstack([np.broadcast_to(U * r * 1.4, R.shape), np.broadcast_to(-z[:, None], R.shape)]))
    for i in range(k):  # 露出地面的粗根，弯着扎下去
        a = (2 * math.pi * i - ph) / k + rng.normal(0, .15)
        L, t = r * rng.uniform(3.2, 6.5), np.linspace(0, 1, 9)
        b = a + rng.normal(0, .45) * t
        p = np.stack([np.cos(b) * (r * 1.3 + L * t), np.sin(b) * (r * 1.3 + L * t), .055 * np.cos(t * 1.9) * (1 + .5 * np.sin(t * 9 + i)) - .05 * t], 1)
        m.tube("Bark", p, r * (.34 * (1 - .8 * t) + .03), 8)
    q, U2 = np.linspace(0, 1, 7), np.linspace(0, 2 * math.pi, 37)
    e = 1.05 * (1 + .16 * np.sin(2 * U2 + seed) + .10 * np.sin(5 * U2 + seed * 2) + .05 * np.sin(11 * U2))
    X, Y = q[:, None] * e * np.cos(U2), q[:, None] * e * np.sin(U2)
    Z = .050 * (1 - q[:, None] ** 2.2) + .010 * np.sin(X * 17 + seed) * np.cos(Y * 15) - .055 * q[:, None] ** 5
    m.grid("SoilDry" if seed % 2 else "Silt", np.dstack([X, Y, Z]), np.broadcast_to([0., 0, 1], X.shape + (3,)).copy(), np.dstack([Y, -X]))
    n = 26
    d, a = rng.uniform(.25, 1.1, n), rng.uniform(0, 6.28, n)
    t = rng.uniform(0, 6.28, n)
    B = np.stack([d * np.cos(a), d * np.sin(a), .055 - .045 * d + rng.uniform(.0, .012, n)], 1)
    leaves(m, "LeafDry", rng, B, np.stack([np.cos(t), np.sin(t), rng.uniform(0, .25, n)], 1), np.stack([rng.normal(0, .2, n), rng.normal(0, .2, n), np.ones(n)], 1), .13, .055, .3, .1, .3)
    n = 900  # 草：外圈密，贴着树干割不到的几丛长得高
    c = rng.uniform(0, 6.28, 26)
    a = c[rng.integers(0, 26, n)] + rng.normal(0, .10, n)
    d = np.where(rng.random(n) < .24, r * rng.uniform(1.3, 2.2, n), rng.normal(.98, .13, n))
    f = rng.uniform(0, 6.28, n)
    F_ = np.stack([np.cos(f), np.sin(f), 0 * f], 1)
    hh = np.where(d < r * 2.3, rng.uniform(.10, .26, n), rng.uniform(.05, .13, n))
    return blades(m, np.stack([d * np.cos(a), d * np.sin(a), np.full(n, .0)], 1), F_, np.stack([-F_[:, 1], F_[:, 0], 0 * f], 1), hh[:, None], rng.uniform(.1, .9, n)[:, None], .004, rng.integers(0, 8, n))


def lotus(seed, leaves_=9, flowers=2, R=1.0):
    """一丛荷花：贴水的浮叶和挺出水面的立叶，叶面像浅碗、边缘起伏；花、花苞、莲蓬。水面高度是 0。"""
    rng, m = np.random.default_rng(seed), Mesh()

    def pad(x, y, z, r, tilt, yaw, cup, rid):
        T, Q = np.meshgrid(np.linspace(0, 2 * math.pi, 61), np.array([0, .08, .25, .48, .70, .88, 1.0]), indexing="xy")
        ph, k = rng.uniform(0, 6.3), int(rng.integers(4, 8))
        q = Q * (1 + .035 * np.sin(k * T + ph) * Q)
        X, Y = r * q * np.cos(T), r * q * np.sin(T)
        Z = r * (cup * q ** 2 - .10 * np.exp(-(q / .10) ** 2) + .075 * np.sin(k * T + ph) * q ** 3 + .026 * np.sin((k + 2) * T + 2 * ph) * q ** 4 - .10 * cup * np.maximum(q - .85, 0) / .15)
        P = np.dstack([X, Y, Z])
        c, s_ = math.cos(tilt), math.sin(tilt)
        P = np.dstack([P[..., 0] * c + P[..., 2] * s_, P[..., 1], -P[..., 0] * s_ + P[..., 2] * c])
        c, s_ = math.cos(yaw), math.sin(yaw)
        P = np.dstack([P[..., 0] * c - P[..., 1] * s_ + x, P[..., 0] * s_ + P[..., 1] * c + y, P[..., 2] + z])
        n = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
        n[0] = n[1]
        n = unit(n * np.sign(n[..., 2:].mean()))
        m.grid("LeafLotus", P, n, np.dstack([rid + .5 + .47 * Q * np.cos(T), .5 + .47 * Q * np.sin(T)]))

    for i in range(leaves_):
        a, d = rng.uniform(0, 2 * math.pi), R * math.sqrt(rng.random())
        x, y, r, rid = d * math.cos(a), d * math.sin(a), rng.uniform(.15, .37), int(rng.integers(0, 8))
        up = rng.random() < .62
        z = rng.uniform(.18, .95) if up else rng.uniform(.006, .02)
        pad(x, y, z, r, rng.uniform(.05, .42) if up else 0, rng.uniform(0, 6.3), rng.uniform(.10, .42) if up else .03, rid)
        if up:
            lean = rng.normal(0, .10, 2)
            m.tube("LotusStem", [(x + lean[0], y + lean[1], -.5), (x + lean[0] * .4, y + lean[1] * .4, z * .5), (x, y, z - .08 * r)], .0065, 5)
    for i in range(flowers):
        a, d = rng.uniform(0, 2 * math.pi), R * math.sqrt(rng.random()) * .85
        x, y, z, kind = d * math.cos(a), d * math.sin(a), rng.uniform(.75, 1.25), rng.random()
        m.tube("LotusStem", [(x + .06, y, -.5), (x + .02, y, z * .5), (x, y, z)], .006, 7)
        if kind > .82:           # 莲蓬
            m.cyl("LotusStem", x, y, .012, z, z + .07, r1=.05, n=18), m.poly("LotusPod", [(x + .05 * math.cos(q), y + .05 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 19)[:-1]], z + .068)
            for q in [(0, 0)] + [(.029, w) for w in np.linspace(0, 2 * math.pi, 8)[:-1]]:       # 莲子
                m.cyl("LotusStem", x + q[0] * math.cos(q[1]), y + q[0] * math.sin(q[1]), .0075, z + .066, z + .073, r1=.005, n=8, cap=True)
            continue
        op = rng.uniform(.80, 1.12) if kind < .6 else 0     # 开的、苞
        u, v = np.meshgrid(np.linspace(-1, 1, 7), np.linspace(0, 1, 9), indexing="xy")
        for ring, (n, L, w) in enumerate(((8, .130, .078), (8, .120, .070), (6, .098, .056)) if op else ((4, .112, 0), (4, .106, 0))):
            for j in range(n):
                t = 2 * math.pi * (j + .5 * ring) / n + rng.normal(0, .08)
                if op:           # 瓣是勺子形：根部往外倒，尖上又收回来，整朵像只碗
                    th = op * (1 - .27 * ring) * rng.uniform(.88, 1.12) * (1.28 - .72 * v)
                    st = L * rng.uniform(.93, 1.05) / 8
                    rr = np.vstack([np.zeros((1, 7)), np.cumsum(np.sin(th[1:]) * st, 0)]) + .012
                    hh = np.vstack([np.zeros((1, 7)), np.cumsum(np.cos(th[1:]) * st, 0)])
                    ww = w / 2 * np.sin(math.pi * np.clip(v ** .85 * .93 + .07, 0, 1)) ** .75
                    lift = .34 * w * u ** 2 * np.sin(math.pi * np.clip(v * .9 + .05, 0, 1))
                    rr, hh, side = rr - lift * np.cos(th), hh + lift * np.sin(th), u * ww
                    P = np.dstack([x + rr * math.cos(t) - side * math.sin(t), y + rr * math.sin(t) + side * math.cos(t), z + .01 + hh])
                else:            # 苞：几瓣裹成一个尖头的蛋
                    rr = (.031 - .003 * ring + .0012 * np.abs(u)) * np.sin(math.pi * np.clip(v * .90 + .10, 0, 1)) ** .8 + .001
                    a_ = t + u * (1.05 - .35 * v ** 3) + .35 * v
                    P = np.dstack([x + rr * np.cos(a_), y + rr * np.sin(a_), z + L * v])
                nn = unit(np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)) + [0, 0, 1e-6])
                if op:
                    nn = nn * np.where(nn[..., 2:] < 0, -1, 1)
                else:
                    o = P - [x, y, z + .05]
                    nn = nn * np.where((nn * o).sum(2, keepdims=True) < 0, -1, 1)
                m.grid("LotusPetal", P, nn, np.dstack([int(rng.integers(0, 8)) + .5 + .42 * u, .1 + .85 * v]))
        if op:                   # 花心：嫩黄莲蓬、一圈花蕊
            m.cyl("LotusCore", x, y, .008, z + .012, z + .045, r1=.021, n=14, cap=True)
            for q in rng.uniform(0, 2 * math.pi, 34):
                h = rng.uniform(.028, .044)
                e = rng.uniform(.8, 1.2)
                m.tube("LotusCore", [(x + .010 * math.cos(q), y + .010 * math.sin(q), z + .012), (x + .030 * e * math.cos(q), y + .030 * e * math.sin(q), z + h), (x + .034 * e * math.cos(q), y + .034 * e * math.sin(q), z + h + .008)], [.0009, .0009, .0022], 4)
    return m


JOBS = {
    "LotusA": lambda: lotus(601), "LotusB": lambda: lotus(602, 11, 1), "LotusC": lambda: lotus(603, 7, 0),
    "RootA": lambda: root(81), "RootB": lambda: root(82), "RootC": lambda: root(83), "RootD": lambda: root(84),
    "MatA": lambda: hedge(91, 1.0, 1.0, .34, 4600, .034, 1.5, 30, "LeafMat"), "MatB": lambda: hedge(92, 1.0, 1.0, .34, 4200, .038, 2.1, 44, "LeafMat"), "MatC": lambda: hedge(93, 1.0, 1.0, .32, 3500, .036, 2.5, 20, "LeafMat"),
    "UmbA": lambda: umbrella(271), "UmbB": lambda: umbrella(272, 2.7, 2.1, 1080), "UmbC": lambda: umbrella(273, 3.2, 1.6, 860),
    "WillowA": lambda: willow(51), "WillowB": lambda: willow(52, 7.8, 3.4, 300),
    "Cedar": lambda: cedar(21), "TreeF": lambda: crown(22, 1.62, 3.55, 1.45, .075, 27000, .10, .05, "LeafDark", 46, taper=.2, core=.42),
    "TreeA": lambda: crown(1, 2.6, 8.0, 1.5, .17, taper=.58), "TreeB": lambda: crown(2, 2.5, 8.2, 2.0, .16, 36000, .15, .07, lobes=56),
    "TreeC": lambda: crown(3, 2.8, 7.0, 1.5, .17, 44000, lobes=70, taper=.48), "TreeD": lambda: crown(4, 2.6, 7.8, 2.0, .15, 44000, .125, .06, "LeafLight", 60),
    "TreeE": lambda: crown(5, 1.75, 4.2, .9, .07, 24000, .09, .045, "LeafLight", 40, 3), "Palm": lambda: palm(6),
    "HedgeA": lambda: hedge(7), "HedgeB": lambda: hedge(8), "BallA": lambda: ball(9), "BallB": lambda: ball(10, .55, 4500, "LeafRed"),
    "TreeM": lambda: magnolia(23), "TreeP": lambda: crown(24, 2.0, 8.6, 1.3, .16, 52000, .17, .024, "LeafPine", 58, taper=.55, core=.30),
    "IvyA": lambda: ivy(71), "IvyB": lambda: ivy(72, 1.6, 1.2, 640), "WaterWeed": lambda: waterweed(73),
    "FallA": lambda: litter(35, 95, ("LeafFallen", "LeafFallenB")), "FallB": lambda: litter(36, 60, ("LeafFallenB", "LeafFallen")),
    "FallG": lambda: litter(37, 130, ("LeafFallenG", "LeafFallenG")), "FallR": lambda: litter(38, 150, ("LeafFallenB", "LeafFallenB")),
    "LitterA": lambda: litter(31), "LitterB": lambda: litter(32, 15),
    "CherryA": lambda: cherry(61), "CherryB": lambda: cherry(62, 4.7, 2.8), "CherryC": lambda: cherry(63, 5.3, 3.2), "PetalA": lambda: petals(33), "PetalB": lambda: petals(34, 60),
    "RockA": lambda: rock(13), "RockB": lambda: rock(14, .42),
    "GrassA": lambda: grass(11), "GrassB": lambda: grass(12, lean=1.5), "GrassC": lambda: grass(15, 1.05, 620, .72), "WeedA": lambda: weed(16), "WeedB": lambda: clover(17),
    "HedgeC": lambda: hedge(18, L=1.0, n=4300, rough=1.7), "HedgeD": lambda: hedge(19, L=1.1, n=3900, leaf=.052, rough=1.35), "HedgeE": lambda: hedge(20, L=1.0, n=3900, leaf=.052, rough=1.5, shoots=46), "HedgeF": lambda: hedge(25, L=1.1, n=4100, leaf=.050, rough=1.9, shoots=26),
    "BallC": lambda: ball(26, .72, 5200, lump=2.2, leaf_len=.066), "BallD": lambda: ball(27, .66, 5600, "LeafGold", lump=1.2, leaf_len=.040), "BallE": lambda: ball(28, .60, 4300, "LeafRed", lump=2.4, leaf_len=.060), "BallG": lambda: ball(29, .70, 4300, lump=3.4, leaf_len=.075, flat=.80),
    # 高三楼前：修过又长开的大桂花、半圆绿地里的矮松
    "Osmanthus": lambda: crown(101, 1.12, 2.35, .14, .05, 21000, .085, .040, "LeafDark", 46, 4, taper=.16, core=.50), "OsmanthusB": lambda: crown(102, 1.05, 2.15, .12, .05, 19000, .080, .038, "LeafDark", 38, 5, taper=.10, core=.50),
    "PineBush": lambda: crown(103, 1.15, 2.3, .22, .06, 30000, .125, .014, "LeafPine", 34, 4, taper=.42, core=.34), "PineBushB": lambda: crown(104, 1.25, 1.9, .18, .06, 28000, .13, .014, "LeafPine", 30, 4, taper=.36, core=.34),
    # 高三楼前：推平的圆球、绿篱；松开长的大矮松、造型松；紫叶李
    "ClipA": lambda: clipped(201), "ClipB": lambda: clipped(202, .74, .66), "ClipC": lambda: clipped(203, .66, .70), "ClipH": lambda: cliphedge(211), "ClipI": lambda: cliphedge(212),
    "PineC": lambda: shaggy(221), "PineD": lambda: shaggy(222, 1.45, 2.0, 1150),
    "FeatherA": lambda: feather(251), "FeatherB": lambda: feather(252, 3.6, 8.2, 2.2, .13, 2, 88, 38, .118, .5),
    "RoundA": lambda: crown(261, 2.25, 4.9, .75, .09, 46000, .105, .048, "LeafDark", 74, 3, taper=.22, core=.50), "RoundB": lambda: crown(262, 2.05, 5.4, 1.0, .09, 44000, .10, .046, "LeafRound", 70, 2, taper=.38, core=.48),
    # 怀仁北路的香樟（抖音图文第 21 张）：叶子细、冠圆实，一团团叠着，底下露一截光树干
    "CampA": lambda: crown(301, 2.95, 7.5, 1.95, .14, 80000, .108, .047, "LeafCamph", 120, 1, taper=.30, core=.50), "CampB": lambda: crown(302, 3.05, 6.8, 1.8, .15, 78000, .104, .046, "LeafCamph", 104, 1, taper=.16, core=.52), "CampC": lambda: crown(303, 2.7, 8.3, 2.1, .14, 80000, .110, .048, "LeafCamph", 126, 1, taper=.46, core=.46),
    "PineT": lambda: tiers(231), "PineU": lambda: tiers(232, 1.9, 30000),
    # 荷塘、校史馆、北池：两层圆盘的石楠、黑松、水杉
    "DiscA": lambda: disc(271), "DiscB": lambda: disc(272, ((1.05, .74, .19), (1.62, .60, .18), (2.15, .42, .17)), 19000), "PineE": lambda: pine(281), "PineF": lambda: pine(282, 6.4, 2.5, 13), "GinkoA": lambda: feather(295, 1.9, 8.2, 2.6, .085, 1, 74, 30, .085, 0, "LeafGinkgo", .85), "GinkoB": lambda: feather(296, 3.0, 10.6, 2.8, .15, 1, 120, 38, .095, 0, "LeafGinkgo", .85), "MetaA": lambda: redwood(291), "MetaB": lambda: redwood(292, 11.8, 1.7, 52000),
    "TreeR": lambda: crown(241, 1.75, 4.6, 1.15, .075, 24000, .085, .042, "LeafPlum", 44, 2, taper=.42, core=.30),
    "CherryD": lambda: cherry(64, 5.6, 2.7), "CherryE": lambda: cherry(65, 4.3, 3.1), "CherryF": lambda: cherry(66, 5.0, 3.4),
}


def build(k):
    m = JOBS[k]()
    m.save(OUT / f"SM_{k}.glb")
    return k, m.count(), sorted(m.d)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(build, sys.argv[1:] or JOBS):
            print(*r)
