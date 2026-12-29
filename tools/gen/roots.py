"""树脚和屋顶的杂草：读所有植物位置，给每棵长在土里的树配一个树根（SM_RootA～D），屋顶女儿墙内侧零星长草（V0001:44、584）。

要在其他会写 instances*.json 的脚本之后跑。用法：python tools/gen/roots.py → instances_Roots.json。
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "gen")]
import campus_layout as c  # noqa: E402

GEN = ROOT / "generated"
R = {**{"Tree" + k: .17 for k in "ABCDGH"}, "TreeE": .15, "TreeM": .2, "TreeP": .17, "UmbA": .09, "UmbB": .09, "UmbC": .09, "WillowA": .26, "WillowB": .24, "GinkoA": .10, "GinkoB": .17, "CedarA": .26, "CedarB": .26, **{"Cherry" + k: .145 for k in "ABCDEF"}}  # 树干半径（米）

if __name__ == "__main__":
    rng, out, n = np.random.default_rng(909), {}, 0
    for f in sorted(GEN.glob("instances*.json")):
        if f.name == "instances_Roots.json":
            continue
        for k, v in json.loads(f.read_text()).items():
            if k not in R:
                continue
            for x, y, z, yaw, s, *t in v:
                s3 = s if isinstance(s, list) else [s] * 3
                q = R[k] * (s3[0] + s3[1]) / 2 / .2
                if k == "TreeE" and s3[0] < .7:  # 花坛里的灌木用不着
                    continue
                out.setdefault("Root" + "ABCD"[int(rng.integers(4))], []).append([x, y, z, round(float(rng.uniform(0, 360)), 1), [round(q * float(rng.uniform(.92, 1.15)), 3), round(q * float(rng.uniform(.92, 1.15)), 3), round(q * (.55 if k[0] == "C" and k[1] == "h" else 1) * float(rng.uniform(.85, 1.2)), 3)], round((t or [0])[0] * .5, 1), round((t or [0, 0])[-1] * .5, 1)])
                n += 1
    from south_court import B0, FH, ROWS
    a, (ox, oy) = math.radians(3.0), c.to_world([(500, 1524)])[0]
    zt = B0 + 4 * FH + .62
    for blocks in ROWS.values():
        for y0, y1, xs, xn in blocks:
            for x_ in (xs + .45, xn - .45):
                for y in np.arange(y0 + .4, y1 - .3, .55):
                    if math.sin(y * .7 + x_) + rng.normal(0, .6) > .75:
                        x, y_ = x_ + rng.normal(0, .12), y + rng.normal(0, .2)
                        g = float(rng.uniform(1.6, 4.2))
                        out.setdefault("WeedA", []).append([round(ox + (x * math.cos(a) - y_ * math.sin(a)) * 100, 1), round(oy + (x * math.sin(a) + y_ * math.cos(a)) * 100, 1), round(zt * 100, 1), round(float(rng.uniform(0, 360)), 1), [round(g, 2)] * 3, 0, 0])
    (GEN / "instances_Roots.json").write_text(json.dumps(out))
    print("树脚", n, {k: len(v) for k, v in out.items()})
