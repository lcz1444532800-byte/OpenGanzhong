"""保存模型时自动拆开叠面：两种材质的面贴在一起（相距不到 2 毫米、朝同一边），走近会闪，就把其中一层往外挪到差 3 毫米以上。

谁挪：本来就在外面的那层；分不出里外时挪面积小的（多半是贴在大面上的牌子、印子、包边）。连在一起的一小片一起挪，不会裂开。
"""
import math
from collections import defaultdict

import numpy as np

STEP, TOL, GAP = .12, .0021, .0032


def _faces(d):
    """正对坐标轴、够大的三角形：(材质, 第几个, 顶点, 轴, 朝向, 高度)。"""
    out = {}
    for mat, (p, n) in d.items():
        t = p.reshape(-1, 3, 3)
        c = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        ar = np.linalg.norm(c, axis=1)
        c = c * np.where((c * n.reshape(-1, 3, 3).sum(1)).sum(1) < 0, -1, 1)[:, None]
        ax = abs(c).argmax(1)
        flat = (abs(c).max(1) > .999 * ar) & (ar > 1e-9)
        out[mat] = (t, ar / 2, ax, np.take_along_axis(c, ax[:, None], 1)[:, 0] > 0, flat)
    return out


def _once(d):
    F, cell = _faces(d), defaultdict(dict)
    for mat, (t, ar, ax, up, flat) in F.items():
        for i in np.flatnonzero(flat & (ar > .005)):
            a = ax[i]
            uv = [k for k in range(3) if k != a]
            q = t[i][:, uv]
            lo, hi = np.ceil(q.min(0) / STEP), np.floor(q.max(0) / STEP)
            if (hi < lo).any() or (hi - lo + 1).prod() > 4e6:
                continue
            I, J = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
            P = np.stack([I.ravel(), J.ravel()], 1)
            M = np.array([q[1] - q[0], q[2] - q[0]]).T
            w = np.linalg.solve(M, (P * STEP + 1e-4 - q[0]).T)
            h = float(t[i][0, a])
            for x, y in P[(w[0] > 1e-3) & (w[1] > 1e-3) & (w.sum(0) < 1 - 1e-3)].astype(int):
                cell[(a, bool(up[i]), math.floor(h / TOL), x, y)][mat] = (h, i)
    area = {m: float(v[1].sum()) for m, v in F.items()}
    move = defaultdict(dict)
    for k, v in cell.items():
        near = cell.get((k[0], k[1], k[2] + 1, k[3], k[4]), {})
        for A, (h, i) in v.items():
            for B, (g, j) in list(near.items()) + [(m, x) for m, x in v.items() if m > A]:
                if A == B or abs(h - g) >= TOL:
                    continue
                out = (g - h) * (1 if k[1] else -1)               # B 比 A 往外多少
                if abs(out) < .0004:
                    out = 0
                b = out > 0 or (out == 0 and area[B] <= area[A])
                m, x = (B, j) if b else (A, i)
                move[m][x] = max(move[m].get(x, 0), GAP - abs(out))
    n = 0
    for mat, who in move.items():
        t, ar, ax, up, flat = F[mat]
        at = defaultdict(list)                                    # 同一平面上顶点挨着的三角形
        key = [(int(a), bool(u), round(float(q[0, a]) / .0005)) for q, a, u in zip(t, ax, up)] if len(t) < 200000 else None
        if key is not None:
            sel = np.flatnonzero(flat)
            R = np.round(t, 3)
            for i in sel:
                for v in R[i]:
                    at[(key[i], *v)].append(i)
        done = {}
        for i, s in who.items():
            if i in done:
                continue
            seen, todo, S = {i}, [i], float(ar[i])
            while todo and key is not None and S < 30:
                x = todo.pop()
                for v in R[x]:
                    for y in at[(key[x], *v)]:
                        if y not in seen:
                            seen.add(y), todo.append(y)
                            S += float(ar[y])
            for y in (seen if S < 30 else {i}):
                done[y] = max(done.get(y, 0), s)
        p = d[mat][0].reshape(-1, 3, 3)
        for i, s in done.items():
            p[i, :, ax[i]] += s if up[i] else -s
        n += len(done)
    return n


def run(d, times=9):
    """d：{材质: [顶点数组, 法线数组]}，顶点就地改。返回每一遍挪了多少个三角形。"""
    log = []
    for _ in range(times):
        log.append(_once(d))
        if not log[-1]:
            break
    return log
