"""查贴在地面上的薄层（补丁、裂缝、泥印、标线、换过的砖）有没有被地面埋住，或离地面太近会闪。

用法：python tools/check_overlay.py NorthSite [底层材质,逗号] [底层还要算上的模型…]。每个薄层三角形取中心，和正下方底层面的高度比；小于 1 毫米算有问题。
"""
import sys

import numpy as np

from check_zfight import DIR, load

BASE = "Asphalt,SlabWalk,Court,PaverRed"


def main(name, base=BASE, *more):
    base, S = base.split(","), .25
    T = dict(load(DIR / f"SM_{name}.glb"))
    B = np.concatenate([t for q in (name, *more) for b, t in load(DIR / f"SM_{q}.glb") if b in base])
    n = np.cross(B[:, 1] - B[:, 0], B[:, 2] - B[:, 0])
    B = B[(np.abs(n[:, 2]) > .7 * np.linalg.norm(n, axis=1)) & (np.abs(n[:, 2]) > 1e-8)]
    lo, hi = np.floor(B[..., :2].min(1) / S).astype(int), np.floor(B[..., :2].max(1) / S).astype(int)
    grid = {}
    for i, (a, b) in enumerate(zip(lo, hi)):
        for x in range(a[0], b[0] + 1):
            for y in range(a[1], b[1] + 1):
                grid.setdefault((x, y), []).append(i)
    for mat, t in sorted(T.items()):
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        L = np.linalg.norm(n, axis=1)
        t = t[(np.abs(n[:, 2]) > .9 * L) & (L > 1e-6) & (t[..., 2].max(1) < .5)]
        if mat in base or not len(t):
            continue
        ar = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
        d = np.full(len(t), np.nan)
        for i, p in enumerate(t.mean(1)):
            k = grid.get((int(np.floor(p[0] / S)), int(np.floor(p[1] / S))))
            if not k:
                continue
            q = B[k]
            u, v, w = q[:, 1, :2] - q[:, 0, :2], q[:, 2, :2] - q[:, 0, :2], p[:2] - q[:, 0, :2]
            D = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
            a, b = (w[:, 0] * v[:, 1] - w[:, 1] * v[:, 0]) / D, (u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]) / D
            ok = (a > -1e-6) & (b > -1e-6) & (a + b < 1 + 1e-6)
            if ok.any():
                d[i] = p[2] - (q[:, 0, 2] + a * (q[:, 1, 2] - q[:, 0, 2]) + b * (q[:, 2, 2] - q[:, 0, 2]))[ok].max()
        g = np.isfinite(d) & (d > -.05) & (d < .05)
        if g.any():
            bad = g & (d < .001)
            print("%-13s 有底 %6.1f 平米  离地(毫米) 最低 %5.1f 中位 %4.1f  有问题 %5.1f%%" % (mat, ar[g].sum(), d[g].min() * 1e3, np.median(d[g]) * 1e3, 100 * ar[bad].sum() / ar[g].sum()))


if __name__ == "__main__":
    main(*sys.argv[1:])
