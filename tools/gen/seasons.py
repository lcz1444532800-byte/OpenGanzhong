"""四季：树底下的落叶（银杏金黄、水杉锈红、樱树和柳树橙黄），天上飘的花瓣、树叶、雪花。

要在其他会写 instances*.json 的脚本之后跑。用法：python tools/gen/seasons.py
→ instances_Seasons.json、SM_AirPetal / AirLeaf / AirSnow.glb、petal_areas.json
飘的东西不用粒子系统：一盒子小片永远围着镜头，位置在材质里算（import_detail.py 的 M_Air），不占内存，联机时各看各的。
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "gen")]
from meshkit import Mesh  # noqa: E402

GEN = ROOT / "generated"
# 树种：(落什么叶, 冠幅半径米, 一棵树底下几片落叶毯)
DROP = {**{"Cherry" + k: ("Fall", 2.7, 20) for k in "ABCDEF"}, "GinkoA": ("FallG", 2.2, 30), "GinkoB": ("FallG", 3.2, 44), "MetaA": ("FallR", 1.8, 15), "MetaB": ("FallR", 1.7, 13), "UmbA": ("Fall", 1.9, 6), "UmbB": ("Fall", 2.1, 6), "UmbC": ("Fall", 1.7, 5), "WillowA": ("Fall", 3.6, 14), "WillowB": ("Fall", 3.4, 13), "FeatherA": ("Fall", 3.0, 16), "FeatherB": ("Fall", 2.6, 14), "TreeR": ("Fall", 1.6, 6)}
BOX = (18.0, 18.0, 10.0)                                 # 围着镜头的盒子，米；和 M_Air 里一致


def air(name, n, seed):
    """n 个小方片。中心落在整厘米格子的正中，四角只差 1 毫米：材质里取整就知道中心，差值就知道是哪个角。"""
    rng, m = np.random.default_rng(seed), Mesh()
    c = np.floor(rng.random((n, 3)) * np.array(BOX) * 100) + .5
    k = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) * .1
    p = np.repeat(c[:, None], 4, 1)
    p[..., 0] += k[:, 0]
    p[..., 1] += k[:, 1]
    uv = np.broadcast_to((k / .2 + .5)[None], (n, 4, 2))
    q = [0, 1, 2, 0, 2, 3]
    m.tris(name, p[:, q].reshape(-1, 3, 3) / 100, np.broadcast_to([0, 0, 1.], (n * 2, 3, 3)).copy(), uv[:, q].reshape(-1, 3, 2).copy())
    m.save(GEN / "meshes" / f"SM_{name}.glb")
    return name, m.count()


if __name__ == "__main__":
    rng, out, cherry = np.random.default_rng(515), {}, []
    for f in sorted(GEN.glob("instances*.json")):
        if f.name == "instances_Seasons.json":
            continue
        for k, v in json.loads(f.read_text()).items():
            if k not in DROP:
                continue
            kind, R, n = DROP[k]
            for x, y, z, yaw, s, *_ in v:
                s = float(np.mean(s))
                if k.startswith("Cherry"):
                    cherry.append((x, y))
                lee = rng.uniform(0, 6.28)                # 风把落叶往一边赶，不是正圆
                for _i in range(round(n * s)):
                    r, a = R * s * 1.25 * math.sqrt(rng.random()), rng.uniform(0, 6.28)
                    px, py = r * math.cos(a) + .5 * math.cos(lee) * r, r * math.sin(a) + .5 * math.sin(lee) * r
                    name = kind if kind != "Fall" else ("FallA" if rng.random() < .6 else "FallB")
                    out.setdefault(name, []).append([round(x + px * 100, 1), round(y + py * 100, 1), round(max(z, -4) + rng.uniform(4.5, 7.5), 1), round(float(rng.uniform(0, 360)), 1), [round(float(rng.uniform(.7, 1.35)), 3)] * 2 + [1.0], 0, 0])
    (GEN / "instances_Seasons.json").write_text(json.dumps(out))
    boxes, left = [], [np.array(p) for p in cherry]       # 有樱花树的几片地方，花瓣只在那儿飘
    while left:
        g, left = [left[0]], left[1:]
        grew = True
        while grew:
            near = [p for p in left if min(np.abs(p - q).max() for q in g) < 1400]
            grew = bool(near)
            ids = {id(p) for p in near}
            g, left = g + near, [p for p in left if id(p) not in ids]
        g = np.array(g)
        boxes.append([len(g), *(g.min(0) - 600).round().tolist(), *(g.max(0) + 600).round().tolist()])
    boxes.sort(reverse=True)
    (GEN / "petal_areas.json").write_text(json.dumps(boxes[:4]))
    print({k: len(v) for k, v in out.items()}, boxes)
    print(air("AirPetal", 1500, 1), air("AirLeaf", 260, 2), air("AirSnow", 5200, 3))
