"""树干和景观石的碰撞：植物是成批摆的实例，本身不挡人；这里按摆放位置生成看不见的圆柱。

用法：python tools/gen/trunks.py（改过植物位置就重跑），输出 SM_Trunks.glb，世界坐标。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import campus_layout as c
from meshkit import Mesh

GEN = Path(__file__).resolve().parents[2] / "generated"
SIZE = {**{"Cherry" + k: (.15, 1.6) for k in "ABCDEF"}, "TreeG": (.20, 2.4), "TreeH": (.20, 2.4), "TreeA": (.20, 2.4), "TreeB": (.19, 2.4), "TreeC": (.20, 2.4), "TreeD": (.18, 2.4), "TreeE": (.24, 2.0), "TreeF": (.14, 2.0),
        "TreeM": (.20, 1.6), "TreeP": (.19, 2.4), "UmbA": (.10, 1.9), "UmbB": (.10, 1.8), "UmbC": (.10, 2.1), "WillowA": (.26, 2.6), "WillowB": (.24, 2.6), "GinkoA": (.10, 2.6), "GinkoB": (.17, 2.8), "DeodarB": (.24, 3.0), "DeodarC": (.20, 3.0), "Palm": (.17, 3.0), "Cedar": (.36, 3.0), "CedarA": (.26, 3.0), "CedarB": (.26, 3.0), "Mound": (2.1, 1.3), "RockA": (.62, .95), "RockB": (.44, .66)}  # 半径、高（米）
m, n = Mesh(), 0
for f in sorted(GEN.glob("instances*.json")):
    for k, v in json.loads(f.read_text()).items():
        if k in SIZE:
            r, h = SIZE[k]
            for x, y, z, _, s, *_t in v:
                s = sum(s[:2]) / 2 if isinstance(s, list) else s
                m.cyl("Bark", x / 100, y / 100, r * s, z / 100 - .3, z / 100 + h * s, n=8, cap=True)
                n += 1
# 校外是虚空：地面四边立起看不见的墙，翻出校门也不会掉下去
q = [(x / 100, y / 100) for x, y in c.to_world(c.GROUND)]
cx, cy = sum(p[0] for p in q) / len(q), sum(p[1] for p in q) / len(q)
q = [(x - .4 * (1 if x > cx else -1), y - .4 * (1 if y > cy else -1)) for x, y in q]
for (x0, y0), (x1, y1) in zip(q, q[1:] + q[:1]):
    nx, ny = y1 - y0, x0 - x1
    for sg in (1, -1):
        m.quad("Bark", (x0, y0, -1), (x1, y1, -1), (x1, y1, 30), (x0, y0, 30), (nx * sg, ny * sg, 0))
m.save(GEN / "meshes" / "SM_Trunks.glb")
print(n, m.count())
