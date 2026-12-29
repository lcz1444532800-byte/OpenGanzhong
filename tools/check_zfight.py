"""找叠在同一高度、材质不同的面：两层面抢着显示，走近时画面会闪。

用法：python tools/check_zfight.py [SM 名…]（默认检查所有本地坐标的场景模型）。按 12 厘米一格取样，相距 2 毫米以内算重叠
（路面上的油印、补丁故意一层比一层高 3.6 毫米，不算）。
"""
import json
import math
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

DIR = Path(__file__).resolve().parents[1] / "generated" / "meshes"
STEP, TOL = .12, .002


def load(p):
    d = p.read_bytes()
    n = struct.unpack("<I", d[12:16])[0]
    js, blob = json.loads(d[20:20 + n]), d[28 + n:]

    def arr(i):
        a = js["accessors"][i]
        v = js["bufferViews"][a["bufferView"]]
        k = {"VEC3": 3, "VEC2": 2, "SCALAR": 1}[a["type"]]
        return np.frombuffer(blob, "<f4" if a["componentType"] == 5126 else "<u4", a["count"] * k, v["byteOffset"]).reshape(-1, k)
    for q in js["meshes"][0]["primitives"]:
        pos = arr(q["attributes"]["POSITION"])[:, [0, 2, 1]].astype(float)
        yield js["materials"][q["material"]]["name"], pos[arr(q["indices"]).ravel()].reshape(-1, 3, 3)


def main(names):
    cell = defaultdict(dict)
    for name in names:
        for mat, t in load(DIR / f"SM_{name}.glb"):
            n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            ar = np.linalg.norm(n, axis=1)
            ok = ar > .01
            t, n = t[ok], n[ok] / ar[ok][:, None]
            ax = abs(n).argmax(1)
            for a in range(3):  # 只看正对坐标轴的面，斜面极少重叠
                k = (ax == a) & (abs(n).max(1) > .999)
                uv = [i for i in range(3) if i != a]
                for q, nn in zip(t[k], n[k]):
                    lo, hi = np.ceil(q[:, uv].min(0) / STEP), np.floor(q[:, uv].max(0) / STEP)
                    if (hi < lo).any() or (hi - lo).prod() > 4e6:
                        continue
                    I, J = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
                    P = np.stack([I.ravel(), J.ravel()], 1)
                    A, B, C = q[:, uv]
                    M = np.array([B - A, C - A]).T
                    w = np.linalg.solve(M, (P * STEP + 1e-4 - A).T)
                    ins = (w[0] > 1e-3) & (w[1] > 1e-3) & (w.sum(0) < 1 - 1e-3)
                    h = float(q[0, a])
                    d = math.floor(h / TOL)
                    for i, j in P[ins].astype(int):
                        cell[(a, bool(nn[a] > 0), d, i, j)][name + ":" + mat] = h
    hit, where = Counter(), {}
    for k, v in cell.items():
        near, own = cell.get((k[0], k[1], k[2] + 1, k[3], k[4])) or {}, v
        v = set(own) | {n for n, h in near.items() if any(abs(h - g) < TOL and n != q for q, g in own.items())}
        if len({s.split(":")[1] for s in v}) > 1:
            key = " + ".join(sorted(v)) + ["  朝x", "  朝y", "  朝上下"][k[0]]
            hit[key] += 1
            where.setdefault(key, []).append((k[2] * TOL, k[3] * STEP, k[4] * STEP, "xyz"[k[0]]))
    for key, n in hit.most_common(40):
        w = np.array([p[:3] for p in where[key]])
        print("%7.1f 平米  %s  位置 %.2f，范围 %s～%s" % (n * STEP ** 2, key, np.median(w[:, 0]), w[:, 1:].min(0).round(1).tolist(), w[:, 1:].max(0).round(1).tolist()))
    print("重叠种类", len(hit))


if __name__ == "__main__":
    main(sys.argv[1:] or [p.stem[3:] for p in sorted(DIR.glob("SM_*.glb")) if p.stem[3:] in ("TeachCentre", "TeachRows", "Wenyan", "Wensheng", "SouthSite", "Wenchang", "GateSouth", "River", "RiverRails", "SmallHall", "Gym", "Canteen", "NorthSite")])
