"""用 Fab 扫描的枝叶零件搭树：这里算枝干骨架和每个零件的位置，虚幻里由 import_detail.kit() 合并成一个模型。

树形按 2025-07 南门原图：主路两边是广玉兰（分层、不规则、开白花）。雪松枝条平展、枝梢下垂、顶不尖。
叶子借用枇杷树的扫描件（Fab 没有免费的广玉兰），和广玉兰的大革质叶接近，不是同一种。
用法：python tools/gen/kit.py [名字…]，输出 generated/meshes/SM_Kit<名>.glb（枝干）和 generated/kit/<名>.json（零件：名字 → [位置, 生长方向, 朝上方向, 大小]，米）。
"""
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from meshkit import Mesh

GEN = Path(__file__).resolve().parents[2] / "generated"
Z = np.array([0, 0, 1.0])


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


class Kit:
    def __init__(self):
        self.m, self.p = Mesh(), {}

    def add(self, part, at, d, up, s):
        d = unit(np.asarray(d, float))
        up = np.asarray(up, float) - d * float(np.dot(up, d))
        self.p.setdefault(part, []).append([*np.round(at, 3).tolist(), *np.round(d, 3).tolist(), *np.round(unit(up), 3).tolist(), round(float(s), 3)])


def at(P, u):
    t = np.linspace(0, 1, len(P))
    return np.array([np.interp(u, t, P[:, i]) for i in range(3)])


def flower(m, c, d, r=.10):
    """广玉兰的白花：两圈勺形花瓣。"""
    d = unit(d)
    a = unit(np.cross(d, [.3, .5, .81]))
    b = np.cross(d, a)
    for ring, n, open_ in ((0, 5, .95), (1, 4, .45)):
        for i in range(n):
            v = 2 * math.pi * (i + .5 * ring) / n
            o, t = a * math.cos(v) + b * math.sin(v), -a * math.sin(v) + b * math.cos(v)
            g = []
            for u in np.linspace(0, 1, 5):
                w = .62 * r * math.sin(math.pi * min(1, .12 + u * .80)) ** .7
                q = c + o * r * open_ * math.sin(u * 1.5) + d * r * (1.15 - .5 * open_) * u ** 1.4
                g.append([q + t * w * s + d * w * .35 * abs(s) for s in (-1, 0, 1)])
            g = np.array(g)
            nr = np.broadcast_to(unit(d * .7 + o * .4), g.shape)
            m.grid("Petal", g, nr, np.zeros((5, 3, 2)))


BROAD = (("Branch_Japanese_Medlar_01", .28), ("Branch_Japanese_Medlar_02", .28), ("Branch_Japanese_Medlar_Up_01", .18), ("Branch_Japanese_Medlar_Up_02", .26))


def broad(seed, R, h, trunk=1.7, limbs=17, leaf=.95, per=9.5, narrow=0.0, flowers=0, tr=.15, core=.56):
    """常绿阔叶树：主干分出大枝，大枝再分小枝，每个枝头一簇扫描叶。大枝长短差得多，轮廓才不圆。"""
    rng, k = np.random.default_rng(seed), Kit()
    m = k.m
    zs = np.linspace(0, 1, 9)
    path = np.stack([.30 * np.sin(zs * 2.2 + seed) * zs + .05 * np.sin(zs * 9), .26 * np.cos(zs * 1.9 + seed) * zs, zs * h * .90 - .1], 1)
    m.tube("Bark", path, tr * np.array([1.45, 1.06, .95, .82, .68, .52, .38, .24, .10]), 14)
    names, w = zip(*BROAD)
    tips = []
    for i in range(limbs):
        f = (i + .4) / limbs
        z0, a = trunk + (h * .80 - trunk) * f ** 1.05, i * 2.39996 + rng.normal(0, .35)
        prof = (.62 + 1.5 * f) if f < .25 else 1.0 - (.74 - .25 * narrow) * ((f - .25) / .75) ** 1.35
        L = R * min(1, prof) * rng.uniform(.66, 1.14)
        s = np.array([np.interp(z0, path[:, 2], path[:, 0]), np.interp(z0, path[:, 2], path[:, 1]), z0])
        d = np.array([math.cos(a), math.sin(a), 0])
        q = np.array([-d[1], d[0], 0])
        t = np.linspace(0, 1, 7)[:, None]
        rise = .18 + .75 * f + .5 * narrow
        P = s + d * L * t + q * (.13 * L * np.sin(t * 3.6 + i)) + Z * L * (rise * .45 * t + rise * .55 * t ** 2 - .16 * np.sin(t * 3.1) * (f < .4))
        m.tube("Bark", P, (tr * .44 * (L / R) + .012) * (1 - .80 * t[:, 0]), 8)
        for j in range(int(1.4 * per * L / R) + 5):
            u = min(1.0, rng.uniform(.22, 1.08))
            p = at(P, u)
            e = unit(d * rng.uniform(.2, .9) + q * rng.normal(0, .85) + Z * rng.uniform(-.12, .85))
            g = p + e * rng.uniform(.30, .80) * (.6 + .5 * L / R) * max(leaf, .8)
            m.tube("Bark", [p, (p + g) / 2 - Z * .03, g], [.020, .014, .010], 5)
            tips.append((g, unit(e * .75 + Z * .55)))
    for g in (path[-1], path[-2] + [.15, .1, 0], path[-3] + [-.2, .15, 0]):
        tips.append((g, Z + rng.normal(0, .15, 3)))
    for g, e in tips:
        k.add(names[rng.choice(len(names), p=w)], g - e * .12, e + rng.normal(0, .16, 3), rng.normal(0, 1, 3), leaf * rng.uniform(.80, 1.22))
    # 树心：照枝头的外形往里缩，坑坑洼洼，近黑的深绿。真树从外面看不穿（V0001:44、589）
    o = np.array([g for g, _ in tips])
    c0 = np.array([o[:, 0].mean(), o[:, 1].mean(), trunk + (h - trunk) * .45])
    v = o - c0
    T, U = np.meshgrid(np.linspace(-1.35, 1.5, 25), np.linspace(0, 2 * math.pi, 49), indexing="ij")
    S = np.dstack([np.cos(T) * np.cos(U), np.cos(T) * np.sin(U), np.sin(T)])
    L_ = np.linalg.norm(v, axis=1)
    cs = np.einsum("ijk,nk->ijn", S, v / L_[:, None])
    w_ = np.exp((cs - 1) * 16) + 1e-9
    rad = (w_ * L_).sum(2) / w_.sum(2)
    lump = 1 + .13 * np.sin(3 * U + seed) * np.cos(4 * T) + .12 * np.sin(7 * U + 6 * T) + .10 * np.sin(13 * U - 9 * T + seed) + rng.uniform(-.09, .09, U.shape) * np.sin(U / 2) ** .5
    lump *= 1 + np.random.default_rng(seed + 900).uniform(-.20, .20, U.shape) * (np.abs(T) < 1.3)  # 揉皱，不然叶缝里露出光滑的圆球
    lump[:, -1] = lump[:, 0]
    core *= .62
    k.m.grid("HedgeCore", c0 + S * (rad * core * lump)[..., None], S, np.dstack([U, T]))
    # 树心外面再裹一层层乱长的暗叶子：从叶缝往里看是更深处的叶子，不是一个黑球
    import plants
    n = int(5200 * (R / 3.2) ** 2)
    i, j = rng.integers(0, 24, n), rng.integers(0, 48, n)
    i = np.where(rng.random(n) > np.cos(T[i, 0]) + .12, rng.integers(5, 17, n), i)
    q = S[i, j] + rng.normal(0, .07, (n, 3))
    base = c0 + q * (rad[i, j] * rng.uniform(core * 1.02, .84, n))[:, None]
    dd = q * rng.uniform(-.2, 1.0, (n, 1)) + rng.normal(0, .75, (n, 3)) + Z * .1
    plants.leaves(k.m, "LeafInner", rng, base, dd, q, .20 * max(leaf, .6), .085 * max(leaf, .6), .25, .15, .45)
    r = np.linalg.norm((o - [0, 0, h * .5]) / [R, R, h * .5], axis=1)
    for i in np.argsort(-r + rng.uniform(0, .5, len(r)))[:flowers]:
        g, e = tips[i]
        flower(m, g + e * .30 * leaf + rng.normal(0, .02, 3), e + Z * .5, rng.uniform(.085, .115))
    return k


def mound(seed, a=2.75, b=2.35, h=1.95, n=760):
    """修成馒头形的大灌木：枝叶一簇簇朝外，表面高低不平。"""
    rng, k = np.random.default_rng(seed), Kit()
    T, U = np.meshgrid(np.linspace(0, math.pi / 2, 9), np.linspace(0, 2 * math.pi, 25), indexing="ij")
    S = np.dstack([np.cos(T) * np.cos(U), np.cos(T) * np.sin(U), np.sin(T)])
    k.m.grid("HedgeCore", S * [a * .80, b * .80, h * .80], S, np.dstack([U, T]))
    names, w = zip(*BROAD)
    for i in range(n):
        z = ((i + .5) / n) ** .9
        t, q = i * 2.39996 + rng.normal(0, .15), math.sqrt(1 - z * z)
        o = np.array([q * math.cos(t), q * math.sin(t), z])
        lump = 1 + .05 * math.sin(3 * t + 5 * z + seed) + rng.normal(0, .025)
        nr = unit(o / [a, b, h])
        k.add(names[rng.choice(len(names), p=w)], o * [a, b, h] * lump * .84, nr + [0, 0, .35] + rng.normal(0, .28, 3), rng.normal(0, 1, 3), rng.uniform(.30, .44))
    return k


HANG = ("Twig_Himalayan_Cedar_Hang_03", "Twig_Himalayan_Cedar_Hang_04", "Twig_Himalayan_Cedar_Tip_03", "Twig_Himalayan_Cedar_Tip_07", "Twig_Himalayan_Cedar_Tip_09", "Twig_Himalayan_Cedar_Side_02")


def cedar(seed, h, R, limbs=34, lean=(.5, .2)):
    """老雪松（2025-07 原图）：大枝平伸得很长，梢头往下弯，小枝像帘子一样垂着；层和层之间透光，顶上几枝也很长，所以顶是平的、歪的。

    零件用满精度的扫描小枝，不合并，由 import_detail.cedars() 当实例摆。
    """
    rng, k = np.random.default_rng(seed), Kit()
    m = k.m
    zs = np.linspace(0, 1, 11)
    path = np.stack([lean[0] * zs ** 2.5 + .06 * np.sin(zs * 8), lean[1] * zs ** 2.5 + .05 * np.cos(zs * 7), zs * h * .95 - .1], 1)
    m.tube("Bark", path, .24 * (1 - .88 * zs) + .02, 16)
    tier = (np.arange(9) + rng.uniform(.2, .8, 9)) / 9
    for i in range(limbs):
        f = (i + .5) / limbs
        f = f * .45 + .55 * tier[np.argmin(abs(tier - f))]
        z0, a = 1.2 + (h - 1.5) * f, i * 2.39996 + rng.normal(0, .35)
        L = R * (1.0 - .52 * f ** 1.5) * rng.uniform(.62, 1.15)
        s = np.array([np.interp(z0, path[:, 2], path[:, 0]), np.interp(z0, path[:, 2], path[:, 1]), z0])
        d = np.array([math.cos(a), math.sin(a), 0])
        q = np.array([-d[1], d[0], 0])
        t = np.linspace(0, 1, 9)
        z = L * ((rng.uniform(.10, .24) + .16 * f) * np.sin(t * 2.2) - .20 * t ** 3.2)
        P = s + d * (L * t)[:, None] + q * (.08 * L * np.sin(t * 3 + i))[:, None] + Z * z[:, None]
        m.tube("Bark", P, (.012 + .0085 * L) * (1 - .88 * t) + .004, 8)
        n = int(L / .17)
        for j in range(n):
            u = .14 + .86 * (j + .5) / n
            p, sg = at(P, u), 1 if j % 2 else -1
            tan = unit(at(P, min(1, u + .05)) - at(P, u - .05))
            l2 = min(1.25, .25 * L) * (1.15 - .75 * abs(u - .45)) * rng.uniform(.7, 1.15)
            e = unit(tan * rng.uniform(.45, .8) + q * sg)
            tt = np.linspace(0, 1, 5)
            B = p + e * (l2 * tt)[:, None] - Z * (.26 * l2 * tt ** 2.2)[:, None]
            m.tube("Bark", B, .009 * (1 - .75 * tt) + .003, 5)
            c = max(2, round(l2 / .19))
            for x in range(c):
                v = (x + .7) / c
                g = at(B, min(v, 1))
                k.add(HANG[rng.integers(6)], g, unit(e * .8 + tan * .5 * rng.normal(0, 1) - Z * rng.uniform(.10, .55)), Z + rng.normal(0, .2, 3), rng.uniform(1.5, 2.1))
                if rng.random() < .75:  # 垂下来的
                    k.add(HANG[rng.integers(2)], g, unit(e * .3 + rng.normal(0, .2, 3) - Z), e + rng.normal(0, .2, 3), rng.uniform(1.4, 2.0))
        for x in range(4):
            k.add(HANG[x % 3], P[-1] - unit(P[-1] - P[-2]) * .15 * x, unit(d + q * (.45 * (x - 1.5)) - Z * .55), Z, rng.uniform(1.3, 1.7))
    return k


JOBS = {
    "CedarA": lambda: cedar(41, 12.0, 6.3, 42, (.9, -.5)), "CedarB": lambda: cedar(42, 10.4, 6.0, 38, (-.5, .7)),
    "Mound": lambda: mound(36),
    # 广玉兰：主路两边。叶子缩到真实大小（二十厘米上下），枝头加密
    "TreeA": lambda: broad(31, 3.3, 8.0, 1.7, 26, .74, 25, 0, 5), "TreeC": lambda: broad(32, 3.5, 7.2, 1.5, 25, .76, 26, 0, 4),
    "TreeG": lambda: broad(51, 3.7, 7.5, 1.4, 23, .78, 26, 0, 3, .16), "TreeH": lambda: broad(58, 2.9, 8.6, 1.9, 27, .72, 24, .25, 4, .14),
    # 叶子小一些、更密更高的常绿树
    "TreeB": lambda: broad(33, 2.8, 8.9, 1.8, 28, .60, 27, .55, 0, .17), "TreeD": lambda: broad(34, 2.9, 7.9, 1.7, 26, .60, 28, .3, 0, .15),
    # 香樟：路边、操场边最多的那种，冠圆而散，叶子小、黄绿发亮（V0001:301）
    "TreeI": lambda: broad(71, 3.4, 7.6, 1.9, 24, .50, 27, .1, 0, .16), "TreeJ": lambda: broad(77, 3.0, 8.4, 2.1, 25, .50, 28, .3, 0, .15),
    # 桂花：矮、密、多干
    "TreeE": lambda: broad(35, 2.0, 4.3, .65, 22, .50, 27, .35, 0, .08),
}


def build(n):
    k = JOBS[n]()
    k.m.save(GEN / "meshes" / f"SM_Kit{n}.glb")
    (GEN / "kit").mkdir(exist_ok=True)
    (GEN / "kit" / f"{n}.json").write_text(json.dumps(k.p))
    return n, k.m.count(), {a.split("_", 1)[1][-12:]: len(b) for a, b in k.p.items()}, sum(map(len, k.p.values()))


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(build, sys.argv[1:] or JOBS):
            print(*r)
