"""坐船的动作：划桨循环、两种坐着的样子。写 generated/row.json，由 tools/boat.py 导进编辑器。python tools/gen/row.py [预览图.jpg]

人物坐标：x 是左手边、y 朝前、z 朝上，厘米，原点在两脚之间的地面。划船的人背对船头坐，船坐标换成人物坐标：x = 船y，y = 坐处x - 船x，z = 船z - 坐处z。
桨的角度只由 stroke(t) 决定，蓝图里的桨用同一条公式，所以手和桨柄始终对得上。
"""
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "character"))
import rig  # noqa: E402

N = 48                                                  # 一圈的帧数
SEAT, LOCK, GRIP, HIP = 20.0, (-18.0, 65.5, 43.0), 65.0, 10.0      # 坐板高；桨架（船坐标）；手握在桨架里侧多远；划船的人屁股在船坐标的 x
FLOOR = -11.5                                           # 踏板高
B = [(n, p) for n, p, _ in rig.BONES]
PAR = dict(B)
P0 = dict(zip([n for n, _ in B], rig.POS[:, [0, 2, 1]] * rig.U * 100))
G0 = dict(zip([n for n, _ in B], rig.orient()))


def stroke(t):
    """t：0 是入水（手伸到最前），0.5 是出水。返回桨前后摆的角度、桨叶往下压的角度（度）。"""
    a = 2 * math.pi * t
    return 10 + 19 * math.cos(a), 12.7 + 4.2 * min(max(1.7 * math.sin(a + .22), -1), 1)


def rot(axis, d):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    a = math.radians(d)
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)  # noqa: E731
rx = lambda d: rot((1, 0, 0), d)  # noqa: E731


def base(a, b):
    """a 是主方向，b 是大概的侧向；返回正交的三根轴。"""
    a = unit(a)
    c = unit(np.cross(a, b))
    return np.stack([a, np.cross(c, a), c], 1)


def ik(root, goal, l1, l2, pole):
    """两节骨头够到 goal；pole：关节往哪边拐。返回中间关节的位置。"""
    d = goal - root
    L = min(np.linalg.norm(d), (l1 + l2) * .998)
    d = unit(d)
    a = (l1 ** 2 - l2 ** 2 + L ** 2) / (2 * L)
    q = np.asarray(pole, float)
    q = unit(q - d * (q @ d))
    return root + d * a + q * math.sqrt(max(l1 ** 2 - a ** 2, 0)), root + d * L


def pose(hands, feet, lean, head, hip, twist=0.0, reach=0.0):
    """hands：左右手 (手腕位置, 手掌朝哪, 拇指一侧朝哪, 握多紧)；feet：左右脚踝位置和脚尖抬多少。返回每根骨头的世界旋转增量和位置。"""
    D, P = {}, {}
    spine = {"pelvis": .30, "spine_01": .45, "spine_02": .6, "spine_03": .75, "spine_04": .9, "spine_05": 1.0}

    def put(n, d):
        p = PAR[n]
        D[n] = d
        P[n] = P0[n].copy() if p is None else P[p] + D[p] @ (P0[n] - P0[p])
    for n, p in B:
        if p is None or n.startswith("ik_"):
            put(n, np.eye(3))
        elif n == "pelvis":
            put(n, rx(-lean * spine[n]))
            P[n] = np.array([0, 0, 0.0]) + hip
        elif n in spine:
            put(n, rot((0, 0, 1), twist * spine[n]) @ rx(-lean * spine[n]))
        elif n in ("neck_01", "neck_02", "head"):
            k = {"neck_01": .55, "neck_02": .3, "head": 0}[n]
            put(n, rx(-lean * k - head * (1 - k)))
        elif n[:-2] == "clavicle":
            put(n, rot((0, 0, 1), (reach if n[-1] == "l" else -reach)) @ D[p])
        elif n[:-2] in ("upperarm", "thigh"):
            s, arm = n[-1], n.startswith("upperarm")
            q = 0 if s == "l" else 1
            sg = 1 - 2 * q
            put(n, D[p])
            mid, end = (f"lowerarm_{s}", f"hand_{s}") if arm else (f"calf_{s}", f"foot_{s}")
            goal = np.asarray(hands[q][0] if arm else feet[q][0], float)
            l1, l2 = np.linalg.norm(P0[mid] - P0[n]), np.linalg.norm(P0[end] - P0[mid])
            m, e = ik(P[n], goal, l1, l2, (sg * .55, -.35, -1) if arm else (sg * .10, .3, 1))
            # 骨头除了指向，还要管住绕自己转：手臂的内侧、膝盖都有固定的朝向
            side0, side1 = (np.array([0, 1.0, 0]), None) if arm else (np.array([1.0, 0, 0]), np.array([1.0, 0, 0]))
            if arm:
                side1 = unit(np.cross(np.cross(m - P[n], e - m), m - P[n]) + 1e-6)        # 肘窝那一面朝前臂弯过去的方向
            D[n] = base(m - P[n], side1) @ base(P0[mid] - P0[n], side0).T
            D["_" + n] = base(e - m, side1 if not arm else unit(np.cross(np.cross(m - P[n], e - m), e - m) + 1e-6)) @ base(P0[end] - P0[mid], side0).T
        elif n[:-2] in ("lowerarm", "calf"):
            put(n, D["_" + p])
        elif n[:-2] == "hand":
            s = n[-1]
            q = 0 if s == "l" else 1
            _, to, thumb, _ = hands[q]
            put(n, base(to, thumb) @ base(P0[f"middle_01_{s}"] - P0[n], P0[f"index_01_{s}"] - P0[f"pinky_01_{s}"]).T)
            # 小臂跟着手腕转一半，免得手腕拧成麻花
            f = f"lowerarm_{s}"
            ax = unit(P[n] - P[f])
            r = D[n] @ D[f].T
            a = 2 * math.atan2(np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) @ ax, 1 + np.trace(r))
            D[f] = rot(ax, math.degrees((a + math.pi) % (2 * math.pi) - math.pi) * .5) @ D[f]
        elif n.split("_")[0] in ("index", "middle", "ring", "pinky", "thumb"):
            s, i = n[-1], int(n.split("_")[1])
            q = 0 if s == "l" else 1
            curl = hands[q][3]
            across = D[f"hand_{s}"] @ unit(P0[f"index_01_{s}"] - P0[f"pinky_01_{s}"]) * (1 if s == "l" else -1)
            if n.startswith("thumb"):
                along = D[f"hand_{s}"] @ unit(P0[f"middle_01_{s}"] - P0[f"hand_{s}"]) * (1 if s == "l" else -1)
                put(n, rot(along, -curl * (.42, .35, .30)[i - 1]) @ rot(across, curl * (.05, .15, .2)[i - 1]) @ D[p])
            else:
                put(n, rot(across, curl * (.80, 1.0, .75)[i - 1]) @ D[p])
        elif n[:-2] == "foot":
            s = n[-1]
            q = 0 if s == "l" else 1
            put(n, rot((0, 0, 1), (-6, 6)[q]) @ rx(feet[q][1]))
        elif n.startswith("skirt"):
            put(n, D[p])                                 # 先跟着骨盆，后面 drape() 再铺
        else:
            put(n, D[p])
    return D, P


NS = 12
SK = np.array([[P0[f"skirt_{j:02d}_{i}"] for i in (1, 2, 3)] for j in range(NS)])
SK = np.concatenate([SK, SK[:, 2:] + (SK[:, 2:] - SK[:, 1:2]) * .82], 1)          # 每条裙片四个点：腰、两节、下摆
SK0 = SK - P0["pelvis"]


def drape(F, edge=-15.0):
    """把裙子铺好：前面几片顺着大腿面铺到膝盖，两边的搭在大腿外侧，后面的落在坐板上、过了板边往下垂。edge：坐板后边沿。直接改 F 里裙子的骨头。"""
    L = np.linalg.norm(np.diff(SK, axis=1), axis=2)
    for D, P in F:
        a = (P["thigh_l"] + P["thigh_r"]) / 2
        b = (P["calf_l"] + P["calf_r"]) / 2
        d = unit((b - a) * [0, 1, 1])
        up = np.array([0, -d[2], d[1]])
        n, x0, x1 = np.linalg.norm(b - a), P["thigh_l"][0], P["calf_l"][0]
        pin = P["pelvis"] + SK0[:, 0] @ D["pelvis"].T
        X = np.zeros((NS, 4, 3))
        for j in range(NS):
            k = min(j, NS - j)                           # 0 正前，3 正侧，6 正后
            sg = 1 if j < 6 else -1
            X[j, 0] = pin[j]
            wave = 1.1 * math.sin(j * 2.4)
            for i in range(1, 4):
                s = L[j, :i].sum()
                e = min(s / 11, 1)                       # 从腰到贴住腿，要走十一厘米
                if k <= 3:
                    u = ((pin[j] - a) @ d + s * (.98, .97, .90, .66)[k]) / n
                    ax = x0 + (x1 - x0) * min(max(u, 0), 1)
                    r = 9.6 - 1.6 * min(max(u, 0), 1) - max(u - 1, 0) * 26
                    x = (0, ax * .92, ax + r * .80, ax + r * 1.12 + 2.5)[k]
                    h = (r - 1.6, r + .7, r * .66, -r * .55)[k] + .5 * wave
                    t = a + d * (u * n) + up * h
                    x = abs(pin[j][0]) * (1 - e) + x * e
                    h0 = (pin[j] - a) @ up
                    t = t + up * (h0 - h) * (1 - e) ** 2
                    X[j, i] = [sg * x if k else 0, t[1], max(t[2], 1.0)]
                else:
                    o = {4: (.86, -.34), 5: (.52, -.80), 6: (0, -1.0)}[k]
                    out = (5.5, 15.5, 23.0)[i - 1] + wave
                    y = pin[j][1] + o[1] * out
                    z = (6.2, 1.3, 1.0)[i - 1]
                    if y < edge:                         # 过了坐板后边，往下垂
                        z = min(z, 1.0 - (edge - y) * 1.5)
                    X[j, i] = [pin[j][0] + (sg * o[0] * out if k < 6 else 0), y, z]
            for i in range(1, 4):                        # 骨头长度不变
                X[j, i] = X[j, i - 1] + unit(X[j, i] - X[j, i - 1]) * L[j, i - 1]
        for j in range(NS):
            t0, t = SK[(j + 1) % NS] - SK[j - 1], X[(j + 1) % NS] - X[j - 1]
            for i in (1, 2, 3):
                m = f"skirt_{j:02d}_{i}"
                D[m] = base(X[j, i] - X[j, i - 1], t[i - 1] + t[i]) @ base(SK[j, i] - SK[j, i - 1], t0[i - 1] + t0[i]).T
                P[m] = X[j, i - 1].copy()
    return F


hipz = 9.0
ankle = P0["foot_l"][2]


def oar_hands(t):
    th, ph = (math.radians(v) for v in stroke(t))
    out = []
    for sg in (1, -1):                                   # 船的 +y 一侧是她的左手
        d = np.array([math.sin(th) * math.cos(ph), sg * math.cos(th) * math.cos(ph), -math.sin(ph)])      # 从桨架往外
        g = np.array([LOCK[0], sg * LOCK[1], LOCK[2]]) - GRIP * d
        me = lambda v: np.array([v[1], -v[0], v[2]])  # noqa: E731
        g, d = me(g) + [0, HIP, -SEAT], me(d)
        thumb = -d
        f = np.array([0, 1.0, -.16 + .10 * math.sin(2 * math.pi * t)])
        f = unit(f - d * (f @ d))
        up = np.array([0, 0, 1.0])
        wrist = g - f * 8.2 + up * 2.6
        out.append((wrist, f, thumb, 82))
    return out


def frames(kind):
    return drape(list(poses(kind)), -6.5 if kind == "Row" else -15.0)


def poses(kind):
    for k in range(N + 1):
        t = k / N
        c, s = math.cos(2 * math.pi * t), math.sin(2 * math.pi * t)
        b = math.sin(2 * math.pi * t)
        if kind == "Row":
            lean = 9 + 21 * math.cos(2 * math.pi * t - .25)              # 入水时往前够，拉到底往后仰
            yield pose(oar_hands(t), [((sg * 9.5, 50, FLOOR - SEAT + ankle + 1.5), 14 + 3 * s) for sg in (1, -1)], lean, 4 - 4 * c, np.array([0, .0, hipz]), 0, 6 + 14 * c)
        elif kind == "SitA":                                             # 坐在船尾，手撑着坐板边
            hands = [(np.array([sg * 23.5, 3.5, 5.0]), (sg * .10, .55, -.84), (-sg * .8, .5, .25), 30) for sg in (1, -1)]
            yield pose(hands, [((sg * 8.5, 33, FLOOR - SEAT + ankle), 0) for sg in (1, -1)], 3 + .8 * b, 1.5 * c, np.array([0, 0, hipz]), 1.2 * s)
        else:                                                            # 坐在船头，手放在腿上
            hands = [(np.array([sg * 9.5, 21, 24.0 + .3 * b]), (-sg * .25, 1, -.12), (-sg * 1, -.2, .1), 14) for sg in (1, -1)]
            yield pose(hands, [((sg * 7.5 + 2, 35 - 5 * sg, FLOOR - SEAT + ankle), 0) for sg in (1, -1)], 5 + .8 * b, -2 + 1.5 * c, np.array([0, 0, hipz]), 2 * s)


if __name__ == "__main__":
    out, ALLF = {}, {}
    for kind in ("Row", "SitA", "SitB"):
        d = {n: {"p": [], "q": []} for n, _ in B}
        ALLF[kind] = frames(kind)
        for D, P in ALLF[kind]:
            for n, p in B:
                g, gp = D[n] @ G0[n], (D[p] @ G0[p] if p else np.eye(3))
                l = gp.T @ (P[n] - (P[p] if p else 0))
                q = rig.m2q(gp.T @ g)
                if d[n]["q"] and np.dot(d[n]["q"][-1], q) < 0:
                    q = -q
                d[n]["p"].append([round(float(v), 4) for v in l]), d[n]["q"].append([round(float(v), 6) for v in q])
        out[kind] = {"frames": N, "fps": 30, "bones": d}
    json.dump(out, open(ROOT / "generated" / "row.json", "w"))
    print("row.json", {k: len(v["bones"]) for k, v in out.items()})
    if len(sys.argv) > 1:                                # 用真的人物部件蒙皮出图检查
        import cv2
        from core import Mesh, render
        ms = pickle.load(open(rig.GEN / "parts.pkl", "rb"))
        SW, names = rig.SW, [n for n, _ in B]
        W = [rig.weights(m) for m in ms]

        def bar(a, b, r, col):
            """一根棍子，厘米，人物坐标。"""
            a, b = np.asarray(a, float), np.asarray(b, float)
            R = base(b - a, (0, .3, 1))
            v = np.array([p + r * (math.cos(q) * R[:, 1] + math.sin(q) * R[:, 2]) for p in (a, b) for q in np.linspace(0, 2 * math.pi, 9)[:-1]])
            i = np.array([[j, (j + 1) % 8, j + 8] for j in range(8)] + [[(j + 1) % 8, (j + 1) % 8 + 8, j + 8] for j in range(8)])
            m = Mesh("bar", v[:, [0, 2, 1]] / rig.U / 100, np.full((16, 2), .5), i, two=True)
            m.tex = np.full((4, 4, 3), col, np.uint8)
            return m
        rows = []
        for kind, ts in (("Row", (0, 12, 24, 36)), ("SitA", (0,)), ("SitB", (0,))):
            F = ALLF[kind]
            for t in ts:
                D, P = F[t]
                Rs = np.stack([SW @ D[n] @ SW for n in names])
                tr = np.stack([P[n][[0, 2, 1]] / rig.U / 100 for n in names])
                q = []
                for m, w in zip(ms, W):
                    k = np.argsort(-w, 1)[:, :4]
                    v = np.take_along_axis(w, k, 1)
                    v /= v.sum(1, keepdims=True)
                    X, Nn = np.zeros_like(m.P), np.zeros_like(m.P)
                    for a in range(4):
                        b = k[:, a]
                        X += v[:, a:a + 1] * (np.einsum("nij,nj->ni", Rs[b], m.P - rig.POS[b]) + tr[b])
                        Nn += v[:, a:a + 1] * np.einsum("nij,nj->ni", Rs[b], m.N)
                    o = Mesh(m.name, X, m.T, m.I, two=m.two, mode=m.mode, N=Nn)
                    o.tex = m.tex
                    q.append(o)
                if kind == "Row":
                    th, ph = (math.radians(v) for v in stroke(t / N))
                    for sg in (1, -1):
                        d = np.array([math.sin(th) * math.cos(ph), sg * math.cos(th) * math.cos(ph), -math.sin(ph)])
                        o = np.array([LOCK[0], sg * LOCK[1], LOCK[2]])
                        me = lambda v: np.array([v[1], HIP - v[0], v[2] - SEAT])  # noqa: E731
                        q.append(bar(me(o - 72 * d), me(o + 60 * d), 1.6, (60, 110, 160)))
                q.append(bar((-55, 0, -1.6), (55, 0, -1.6), 1.6, (120, 160, 190)))
                q.append(bar((-25, 45, FLOOR - SEAT - 1), (25, 45, FLOOR - SEAT - 1), 1, (120, 160, 190)))
                rows.append(np.hstack([render(q, az, el, (0, 150, 150), 860, (520, 620)) for az, el in ((90, 5), (35, 18), (0, 10))]))
        im = np.vstack([np.hstack(rows[i:i + 2]) for i in range(0, len(rows), 2)])
        cv2.imwrite(sys.argv[1], im)
