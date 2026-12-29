"""把南区剩下的空草地补上起伏和草：先算出楼、路、球场、河占了哪些地方，剩下的才铺，离它们越近越矮。

要在其他脚本都跑完之后再跑。用法：python tools/gen/groves.py，输出 SM_Groves.glb 和 instances_Groves.json。
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "gen")]
import campus_layout as c  # noqa: E402
import natural as nt  # noqa: E402
from check_zfight import load  # noqa: E402
from meshkit import Mesh  # noqa: E402

X0, X1, Y0, Y1, S = -78.0, 128.0, -112.0, 106.0, .2
rng = np.random.default_rng(131)
A = np.radians(3.0)


def loc(p):
    x, y = (1524 - p[1]) * c.CM_PER_PX / 100, (p[0] - 500) * c.CM_PER_PX / 100
    return x * np.cos(A) + y * np.sin(A), -x * np.sin(A) + y * np.cos(A)


def used():
    W, H = int((X1 - X0) / S), int((Y1 - Y0) / S)
    im = np.zeros((H, W), np.uint8)
    px = lambda q: np.round((np.asarray(q, float) - [X0, Y0]) / S * 16).astype(np.int32)
    for n in ("SouthSite", "RiverGarden", "SmallHall", "TeachCentre", "TeachRows", "Wenyan", "Wensheng", "GateSouth", "River"):
        for _, t in load(ROOT / "generated" / "meshes" / f"SM_{n}.glb"):
            if not (n.startswith(("Teach", "Wen")) or n == "SmallHall"):  # 楼要连屋顶一起算，屋里不长草
                t = t[t[..., 2].min(1) < 1.2]
            t = t[t[..., 2].max(1) > -.05]
            for q in px(t[..., :2]):
                cv2.fillConvexPoly(im, q, 1, shift=4)
    for poly in [s[2] for s in c.SURFACES if s[0] != "Road_HuairenS" and not s[0].endswith("_Field")] + [c.RIVER]:
        cv2.fillPoly(im, [px([loc(p) for p in poly])], 1, shift=4)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.distanceTransform(1 - cv2.dilate(im, k), cv2.DIST_L2, 5) * S, im


D, im = used()


def away(x, y):
    """离最近的硬地有多远；被占的地方是负的。"""
    i, j = ((np.asarray(y, float) - Y0) / S).astype(int).clip(0, D.shape[0] - 1), ((np.asarray(x, float) - X0) / S).astype(int).clip(0, D.shape[1] - 1)
    return np.where(D[i, j] > 0, D[i, j] - .05, -1.0)


if __name__ == "__main__":
    m, INST = Mesh(), {}

    def put(kind, x, y, z=0.0, yaw=None, s=1.0):
        INST.setdefault(kind, []).append((x, y, z, rng.uniform(0, 360) if yaw is None else yaw, s))
    if "--map" in sys.argv:
        cv2.imwrite(str(ROOT / "generated" / "groves.png"), np.rot90(np.where(D > 0, 200, 40).astype(np.uint8)))
    for x0, x1, y0, y1, d in ((-78, 128, -60, -43.5, .9), (-78, 128, -20, 27, .9), (-78, 24, 27, 101, .55), (24, 128, 27, 106, .8), (60, 128, -110, -60, .75)):
        nt.lawn(m, put, rng, x0, x1, y0, y1, .065, dens=d, away=away, cell=.62, weeds=.12)
    nt.warp(m, tall=False)
    m.save(ROOT / "generated" / "meshes" / "SM_Groves.glb")
    out = nt.dump(ROOT / "generated" / "instances_Groves.json", INST, 137, nt.relief)
    print("Groves", m.count(), {k: len(v) for k, v in out.items()})
