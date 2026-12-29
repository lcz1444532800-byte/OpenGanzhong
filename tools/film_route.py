"""在探路得到的格子图（generated/walk_grid.json，见 generated/ed/scan.py）上找路：离墙远一点、不踩水、拐弯圆滑。

用法：python tools/film_route.py 生成 generated/film_route.json 和一张俯视图 generated/video/route.png。LEGS 里写每一段的必经点。
"""
import heapq
import json
import math
import os

import cv2
import numpy as np

GEN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "generated")
X0, Y0 = -130, -150          # 米


def grid():
    g = json.load(open(GEN + "/walk_grid.json"))
    H = np.full((1700, 660), np.nan, np.float32)
    B = np.ones(H.shape, bool)
    for k, (z, b) in g.items():
        i, j = map(int, k.split(","))
        i, j = i - 2 * X0, j - 2 * Y0
        if 0 <= i < H.shape[0] and 0 <= j < H.shape[1]:
            H[i, j], B[i, j] = z, b or z < -45      # 低于 -45 厘米的是水
    return H, B


def plan(H, B, D, a, b, step=42):
    """A*。a、b 是米。"""
    q = lambda p: (round((p[0] - X0) * 2), round((p[1] - Y0) * 2))   # noqa: E731

    def free(c):
        if not B[c]:
            return c
        r = [(abs(i) + abs(j), (c[0] + i, c[1] + j)) for i in range(-8, 9) for j in range(-8, 9) if not B[c[0] + i, c[1] + j]]
        return min(r)[1] if r else None
    s, t = free(q(a)), free(q(b))
    if not s or not t:
        return None, "起点或终点站不了人 %s %s" % (a if not s else "", b if not t else "")
    dist, prev, heap = {s: 0}, {}, [(0, s)]
    while heap:
        f, c = heapq.heappop(heap)
        if c == t:
            break
        if f - math.hypot(c[0] - t[0], c[1] - t[1]) > dist[c] + 1e-6:
            continue
        for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            n = (c[0] + i, c[1] + j)
            if B[n] or abs(H[n] - H[c]) > step or (i and j and (B[c[0] + i, c[1]] or B[c[0], c[1] + j])):
                continue
            w = math.hypot(i, j) * (1 + 6 * max(0, 1 - D[n] / 5) ** 2)
            if dist[c] + w < dist.get(n, 1e9):
                dist[n], prev[n] = dist[c] + w, c
                heapq.heappush(heap, (dist[n] + math.hypot(n[0] - t[0], n[1] - t[1]), n))
    if t not in dist:
        r = np.array([c for c in dist])
        k = r[np.argmin(np.hypot(*(r - np.array(t)).T))]
        return None, "走不通：最近只能到 (%.1f, %.1f)" % (k[0] / 2 + X0, k[1] / 2 + Y0)
    out = [t]
    while out[-1] != s:
        out.append(prev[out[-1]])
    return np.array(out[::-1], float) / 2 + (X0, Y0), ""


def smooth(P):
    P = np.asarray(P, float)
    for _ in range(14):
        P[1:-1] = P[1:-1] * .5 + (P[:-2] + P[2:]) * .25
    return P


def solve(legs):
    H, B = grid()
    D = cv2.distanceTransform((~B).astype(np.uint8), cv2.DIST_L2, 5)
    out, S = {}, 3
    im = np.where(np.isnan(H), 60, 200).astype(np.uint8)
    im[B & ~np.isnan(H)] = 110
    im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    im[(H < -45)] = (190, 150, 90)
    im = cv2.resize(im.transpose(1, 0, 2), None, fx=S / 2 * 1.0, fy=S / 2 * 1.0, interpolation=cv2.INTER_NEAREST)
    at = lambda p: (int((p[0] - X0) * S), int((p[1] - Y0) * S))   # noqa: E731
    for name, pts in legs.items():
        P, bad = [np.array([pts[0][:2]], float)], ""
        for a, b in zip(pts, pts[1:]):
            if len(b) > 2:                      # 第三个数：直着走，不找路（桥、台阶、要跳过去的地方）
                P.append(np.linspace(a[:2], b[:2], 2 + int(math.dist(a[:2], b[:2]))))
                continue
            r, why = plan(H, B, D, a[:2], b[:2])
            if r is None:
                bad = "%s→%s %s" % (a, b, why)
                break
            P.append(r)
        P = np.vstack(P)
        P = smooth(P[np.r_[True, np.hypot(*np.diff(P, axis=0).T) > .01]])
        L = float(np.hypot(*np.diff(P, axis=0).T).sum())
        print(name, "%.0f 米" % L, bad)
        out[name] = [[round(float(x), 2), round(float(y), 2)] for x, y in P]
        cv2.polylines(im, [np.array([at(p) for p in P])], False, (0, 0, 230), 2)
        cv2.putText(im, name, at(P[len(P) // 2]), 0, .6, (0, 120, 0), 2)
    for x in range(-100, 720, 50):
        cv2.putText(im, str(x), at((x, -148)), 0, .5, (0, 0, 255), 1)
        cv2.line(im, at((x, -146)), at((x, -140)), (0, 0, 255), 1)
    json.dump(out, open(GEN + "/film_route.json", "w"))
    cv2.imwrite(GEN + "/video/route.png", im)
    return out


LEGS = {
    "gate": [(661, 18.4), (595, 18)],
    "dock": [(571, -66), (571.2, -96, 1), (571.6, -104.4, 1)],
    "g3": [(500, -116), (492, -88), (483, -62), (470, -57)],
    "wenyuan": [(461, -70), (449, -73, 1), (436, -68, 1), (431, -56, 1), (431, -8, 1)],
    "lotus": [(424, 34), (413, 40.5), (369, 40.5, 1)],
    "history": [(356, 66), (361, 84), (364, 96)],
    "shops": [(351, -30), (347, -52), (351, -61), (386, -62, 1)],
    "canteen": [(332, -62), (292, -62), (286, -70)],
    "dorm": [(281, -44), (279, -30), (279, 28)],
    "gym": [(262, -58), (204, -58)],
    "wenchang": [(176, -48), (152, -34), (150, -31), (154, -31, 1)],
    "bridge": [(152, -29), (120, -25)],
    "bridge2": [(120, -25), (96, -26)],
    "plank": [(105.5, -9), (111, -9), (114.3, -9.4), (114.2, -4.4)],
    "tech": [(160, -18), (163, 14), (150, 30), (129, 28)],
    "gallery": [(129, 28), (105, 26.2, 1), (99, 25)],
    "stone": [(84, 62), (84, 20)],
    "stone2": [(84, 20), (84, -8)],
    "hall": [(74, -16), (60, -6), (60, 3), (51.5, 6), (51.5, 24), (51.5, 36), (42, 45)],
    "court": [(-6.3, 56), (-6.3, 22)],
    "court2": [(-6.3, 30), (-6.3, 5), (-6.3, -12)],
    "plaza": [(-6.3, -12), (-14, -29), (-40, -31)],
    "south": [(-26, -36), (-50, -36.5), (-70, -38), (-84, -40.2), (-93, -40.2, 1), (-106, -33)],
}
if __name__ == "__main__":
    solve(LEGS)
