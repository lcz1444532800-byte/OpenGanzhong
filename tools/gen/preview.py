"""不开虚幻先看模型：把 glb 当点云画出来，背面朝外的画成洋红色（虚幻里会是透明的洞）。只看形状，不看质感。

用法：python tools/gen/preview.py 输出.jpg "x,y,z,俯仰,朝向,视角" SM名 [SM名…]。坐标、朝向和 ref_views.py 一样：x 北、y 东、朝向 0 北 90 东。
"""
import ast
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools")]
from check_zfight import DIR, load  # noqa: E402

W, H = 1280, 720


def colours():
    src, out = (ROOT / "tools" / "import_detail.py").read_text(encoding="utf-8"), {}
    for name in ("SURFACES", "PAINTS"):
        d = ast.literal_eval(re.search(r"^%s = (\{.*?^\})" % name, src, re.S | re.M).group(1))
        for k, v in d.items():
            if name == "PAINTS":
                out[k] = np.array(v[0])
                continue
            f = ROOT / "generated" / "textures" / f"T_{v[0]}_D.png"
            key = "avg:" + v[0]
            if key not in out:
                a = cv2.imread(str(f), cv2.IMREAD_REDUCED_COLOR_8)
                out[key] = ((a[..., ::-1].reshape(-1, 3) / 255.) ** 2.2).mean(0) if a is not None else np.full(3, .4)
            out[k] = out[key] * v[4]
    return out


def shot(names, cam):
    x, y, z, pitch, yaw, fov = cam
    p, q = math.radians(pitch), math.radians(yaw)
    fwd = np.array([math.cos(p) * math.cos(q), math.cos(p) * math.sin(q), math.sin(p)])
    right = np.array([-math.sin(q), math.cos(q), 0])
    up = np.cross(right, fwd) * -1 if np.cross(right, fwd)[2] < 0 else np.cross(right, fwd)
    f, C, rng = W / 2 / math.tan(math.radians(fov) / 2), colours(), np.random.default_rng(0)
    sun = np.array([-.45, .35, .82])
    buf, img = np.full(W * H, np.inf), np.zeros((W * H, 3), np.float32) + [.62, .72, .85]
    for name in names:
        for mat, t in load(DIR / f"SM_{name}.glb"):
            n = np.cross(t[:, 2] - t[:, 0], t[:, 1] - t[:, 0])  # 读进来时换过轴，绕向是反的
            ar = np.linalg.norm(n, axis=1)
            ok = ar > 1e-9
            t, n, ar = t[ok], n[ok] / ar[ok, None], ar[ok] / 2
            c = t.mean(1) - [x, y, z]
            d = np.maximum((c * fwd).sum(1), .3)
            rad = np.linalg.norm(t - t.mean(1, keepdims=True), axis=2).max(1)
            ang = np.abs((c * right).sum(1)) / d
            k = ((c * fwd).sum(1) > -rad) & (ang * f < W * .75 + rad / d * f)
            t, n, ar, c, d = t[k], n[k], ar[k], c[k], d[k]
            if not len(t):
                continue
            face = -(n * c).sum(1) / np.linalg.norm(c, axis=1)
            near = np.maximum(d - rad[k], .8)
            cnt = np.minimum((ar * np.abs(face) * (f / near) ** 2 * 2.6).astype(int) + 2, 260000)
            if cnt.sum() > 2.5e7:  # 近处一大片面时少撒点，不然一张要一分多钟
                cnt = (cnt * (2.5e7 / cnt.sum())).astype(int) + 1
            i = np.repeat(np.arange(len(t)), cnt)
            for part in np.array_split(i, max(1, len(i) // 3000000 + 1)):
                a, b = rng.random((2, len(part)))
                m = a + b > 1
                a[m], b[m] = 1 - a[m], 1 - b[m]
                P = t[part, 0] + (t[part, 1] - t[part, 0]) * a[:, None] + (t[part, 2] - t[part, 0]) * b[:, None] - [x, y, z]
                dz = P @ fwd
                g = dz > .15
                P, dz, j = P[g], dz[g], part[g]
                u, v = (W / 2 + f * (P @ right) / dz).astype(int), (H / 2 - f * (P @ up) / dz).astype(int)
                g = (u >= 0) & (u < W) & (v >= 0) & (v < H)
                px, dz, j = (v[g] * W + u[g]), dz[g], j[g]
                o = np.lexsort((dz, px))
                px, dz, j = px[o], dz[o], j[o]
                first = np.r_[True, px[1:] != px[:-1]] if len(px) else np.zeros(0, bool)
                px, dz, j = px[first], dz[first], j[first]
                g = dz < buf[px]
                px, dz, j = px[g], dz[g], j[g]
                buf[px] = dz
                col = C.get(mat, np.array([.4, .4, .4])) * (.35 + .75 * np.clip(n[j] @ sun, 0, 1))[:, None]
                two = mat in ("ChainLink", "NetDark") or mat.startswith("Sign")
                img[px] = np.where((face[j] < 0)[:, None] & (not two), [.9, 0, .9], col)
    return (np.clip(img.reshape(H, W, 3)[..., ::-1], 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


if __name__ == "__main__":
    cv2.imwrite(sys.argv[1], shot(sys.argv[3:], tuple(map(float, sys.argv[2].split(",")))))
