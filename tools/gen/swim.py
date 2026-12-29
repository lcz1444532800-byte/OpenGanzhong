"""算蛙泳循环动作：每个关键帧先定四肢朝哪，再换算成骨骼的局部旋转，写 generated/swim.json，由 tools/swim.py 导进编辑器。

骨架参考姿势来自 generated/refpose.json（tools/swim.py 的 dump_ref() 写的）。角色朝 +y，左手边是 +x，z 朝上。
"""
import json
from pathlib import Path

import numpy as np

GEN = Path(__file__).resolve().parents[2] / "generated"
REF = {k: v for k, v in json.load(open(GEN / "refpose.json")).items()}
PAR = {"pelvis": "root", "neck_01": "spine_05", "neck_02": "neck_01", "head": "neck_02"}
for i in range(1, 6):
    PAR["spine_%02d" % i] = "pelvis" if i == 1 else "spine_%02d" % (i - 1)
for s in "lr":
    PAR.update({f"clavicle_{s}": "spine_05", f"upperarm_{s}": f"clavicle_{s}", f"lowerarm_{s}": f"upperarm_{s}", f"hand_{s}": f"lowerarm_{s}",
                f"thigh_{s}": "pelvis", f"calf_{s}": f"thigh_{s}", f"foot_{s}": f"calf_{s}"})
ORDER = ["pelvis"] + ["spine_%02d" % i for i in range(1, 6)] + ["neck_01", "neck_02", "head"] + [f"{b}_{s}" for s in "lr" for b in ("clavicle", "upperarm", "lowerarm", "hand", "thigh", "calf", "foot")]
FRAMES, FPS, TILT, PZ = 48, 30, -76, 110.0


def mat(q):
    x, y, z, w = np.array(q) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat(m):
    k = np.array([[m[0, 0] - m[1, 1] - m[2, 2], 0, 0, 0], [m[1, 0] + m[0, 1], m[1, 1] - m[0, 0] - m[2, 2], 0, 0], [m[2, 0] + m[0, 2], m[2, 1] + m[1, 2], m[2, 2] - m[0, 0] - m[1, 1], 0], [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], np.trace(m)]]) / 3
    w, v = np.linalg.eigh(k)
    return v[:, np.argmax(w)]


def rx(d):
    a = np.radians(d)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def turn(a, b):
    """把方向 a 转到 b 的最小旋转。"""
    a, b = np.array(a, float) / np.linalg.norm(a), np.array(b, float) / np.linalg.norm(b)
    v, c = np.cross(a, b), a @ b
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c + 1e-9)


# 直立时的方向（左边一侧；右边 x 取反）：上臂、前臂、大腿、小腿
KEYS = [(.00, (.16, .20, 1), (.02, .10, 1), (.09, .02, -1), (.05, -.04, -1)),
        (.14, (.45, .22, .9), (.40, .20, .9), (.09, .02, -1), (.05, -.04, -1)),
        (.32, (.95, .30, .35), (.62, .62, .35), (.12, .06, -1), (.08, -.15, -1)),
        (.46, (.70, .55, -.30), (-.35, .85, .55), (.28, .35, -.9), (.18, -.60, -.75)),
        (.60, (.30, .85, .35), (-.12, .45, 1), (.62, .60, -.65), (.30, -.92, -.10)),
        (.72, (.18, .50, .95), (-.02, .20, 1), (.66, .30, -.80), (.72, -.30, -.70)),
        (.84, (.16, .22, 1), (.02, .10, 1), (.20, .05, -1), (.14, -.05, -1)),
        (1.0, (.16, .20, 1), (.02, .10, 1), (.09, .02, -1), (.05, -.04, -1))]


def at(t, i):
    T = np.array([k[0] for k in KEYS])
    P = np.array([k[i] for k in KEYS], float)
    j = min(np.searchsorted(T, t, "right") - 1, len(T) - 2)
    u = (t - T[j]) / (T[j + 1] - T[j])
    u = u * u * (3 - 2 * u)
    return P[j] * (1 - u) + P[j + 1] * u


pos = lambda b: np.array(REF[b]["w"][:3])
G0 = {b: mat(REF[b]["w"][3:]) for b in ORDER + ["root"]}
out = {b: {"p": [], "q": []} for b in ORDER}
for f in range(FRAMES + 1):
    t = f / FRAMES
    tilt = rx(TILT + 7 * np.sin(2 * np.pi * (t - .22)))  # 划水时上身抬一点
    G = {"root": G0["root"]}
    for b in ORDER:
        if b == "pelvis":
            G[b] = tilt @ G0[b]
        elif b in ("neck_01", "neck_02", "head"):
            k = {"neck_01": 20, "neck_02": 40, "head": 56}[b]
            G[b] = tilt @ rx(k) @ G0[b]
        elif b[:-2] in ("upperarm", "lowerarm", "thigh", "calf"):
            s, sg = b[-1], 1 if b[-1] == "l" else -1
            i, ch = {"upperarm": (1, "lowerarm_"), "lowerarm": (2, "hand_"), "thigh": (3, "calf_"), "calf": (4, "foot_")}[b[:-2]]
            d = at(t, i) * [sg, 1, 1]
            G[b] = tilt @ turn(pos(ch + s) - pos(b), d) @ G0[b]
        elif b.startswith("foot"):
            G[b] = G["calf_" + b[-1]] @ G0["calf_" + b[-1]].T @ (tilt.T @ tilt) @ rx(-38 * (1 - np.clip((t - .42) / .1, 0, 1) * np.clip((.80 - t) / .08, 0, 1))) @ G0[b]  # 绷脚背，蹬腿时勾脚
        else:
            G[b] = G[PAR[b]] @ G0[PAR[b]].T @ G0[b]
        p = REF[b]["l"][:3] if b != "pelvis" else [0, -6 + 4 * np.sin(2 * np.pi * (t - .30)), PZ + 3.5 * np.sin(2 * np.pi * (t - .22))]
        q = quat(G[PAR[b]].T @ G[b])
        if out[b]["q"] and np.dot(out[b]["q"][-1], q) < 0:
            q = -q
        out[b]["p"].append([round(float(v), 4) for v in p]), out[b]["q"].append([round(float(v), 6) for v in q])
# 脚部贴地算法用的参考骨骼要跟着真脚走，否则脚会被拽回河底
W = {b: [] for b in ORDER}
for f in range(FRAMES + 1):
    T = {"root": (np.zeros(3), G0["root"])}
    for b in ORDER:
        p0, r0 = T[PAR[b]]
        T[b] = (p0 + r0 @ np.array(out[b]["p"][f]), r0 @ mat(out[b]["q"][f]))
        W[b].append(T[b][0])
    for s in "lr":
        k = out.setdefault("ik_foot_" + s, {"p": [], "q": []})
        q = quat(T["foot_" + s][1])
        k["p"].append([round(float(v), 4) for v in T["foot_" + s][0]]), k["q"].append([round(float(v), 6) for v in (-q if k["q"] and np.dot(k["q"][-1], q) < 0 else q)])
for b in ("pelvis", "spine_05", "head", "hand_l", "hand_r", "foot_l", "foot_r"):
    w = np.array(W[b])
    print("%-9s 前后 %5.0f～%4.0f  左右 %4.0f～%4.0f  高 %4.0f～%4.0f" % (b, w[:, 1].min(), w[:, 1].max(), w[:, 0].min(), w[:, 0].max(), w[:, 2].min(), w[:, 2].max()))
json.dump({"frames": FRAMES, "fps": FPS, "bones": out}, open(GEN / "swim.json", "w"))
print("swim", len(out), "bones", FRAMES + 1, "keys")
