"""把模型里的透明玻璃拆成单独一个 SM_<名>Glass.glb；材质超过 60 种的，把面最少的几种拆成 SM_<名>More.glb。

Nanite 不认透明材质：一栋楼里只要混了一块透明玻璃，整栋楼都会退回老式画法（几十万个面逐个画阴影，
刚进游戏就冒「非 Nanite 标记工作队列溢出」）。Nanite 一个模型最多 64 种材质，超了也一样退回。
meshkit 存模型时自动调用；也能单独对已有的模型跑：
python tools/gen/splitglass.py G3 NorthMisc
"""
import json
import os
import struct
import sys

CLEAR = ("ClearGlass", "HallGlass", "CanopyGlass")      # 和 import_detail.CLEARS 一致
MOST = 60
SIZE = {5126: 4, 5125: 4, 5123: 2}
NUM = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _read(path):
    b = open(path, "rb").read()
    n = struct.unpack("<I", b[12:16])[0]
    return json.loads(b[20:20 + n]), b[28 + n:]


def _write(path, js, blob, pick, keep):
    out, views, acc, prims, mats = bytearray(), [], [], [], []

    def take(i):
        a = dict(js["accessors"][i])
        v = dict(js["bufferViews"][a["bufferView"]])
        k = a["count"] * NUM[a["type"]] * SIZE[a["componentType"]]
        s = v["byteOffset"] + a.get("byteOffset", 0)
        v["byteOffset"], v["byteLength"] = len(out), k
        out.extend(blob[s:s + k]), out.extend(b"\0" * (-len(out) % 4))
        a["bufferView"] = len(views)
        a.pop("byteOffset", None)
        views.append(v), acc.append(a)
        return len(acc) - 1
    for p in js["meshes"][0]["primitives"]:
        n = js["materials"][p["material"]]["name"]
        if (n in pick) == keep:
            prims.append({"attributes": {k: take(v) for k, v in p["attributes"].items()}, "indices": take(p["indices"]), "material": len(mats)})
            mats.append({"name": n})
    j = {**js, "meshes": [{"primitives": prims}], "materials": mats, "accessors": acc, "bufferViews": views, "buffers": [{"byteLength": len(out)}]}
    j = json.dumps(j).encode()
    j += b" " * (-len(j) % 4)
    with open(path + ".tmp", "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(j) + len(out)))
        f.write(struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(out), 0x004E4942) + out)
    os.replace(path + ".tmp", path)
    return [m["name"] for m in mats], sum(acc[p["indices"]]["count"] for p in prims) // 3


def _cut(path, pick, tail):
    js, blob = _read(path)
    k = [m["name"] in pick for m in js["materials"]]
    if not any(k) or all(k):
        return []
    g = _write(path[:-4] + tail + ".glb", js, blob, pick, True)
    s = _write(path, js, blob, pick, False)
    return ["%s 拆出 %d 种 %d 面，剩下 %d 种 %d 面" % (tail, len(g[0]), g[1], len(s[0]), s[1])]


def split(path):
    log = _cut(path, CLEAR, "Glass")
    js, _ = _read(path)
    n = {}
    for p in js["meshes"][0]["primitives"]:
        k = js["materials"][p["material"]]["name"]
        n[k] = n.get(k, 0) + js["accessors"][p["indices"]]["count"]
    if len(n) > MOST:
        log += _cut(path, set(sorted(n, key=n.get)[:len(n) - MOST + 8]), "More")
    return "；".join(log)


if __name__ == "__main__":
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "generated", "meshes")
    for n in sys.argv[1:]:
        print(n, split(os.path.join(d, "SM_%s.glb" % n)))
