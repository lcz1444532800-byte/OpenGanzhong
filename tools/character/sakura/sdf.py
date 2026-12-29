"""距离场捏形状：一堆胶囊、椭球平滑地融在一起，再抽成网格。手就是这么捏的。"""
import numpy as np

from kit import Mesh, unit


def capsule(P, a, b, ra, rb, sq=(1, 1, 1)):
    """两头半径不同的胶囊。sq：把空间压扁（各轴缩放）。"""
    s = np.asarray(sq, float)
    P, a, b = P / s, np.asarray(a, float) / s, np.asarray(b, float) / s
    d = b - a
    t = np.clip(((P - a) @ d) / max(d @ d, 1e-9), 0, 1)
    return (np.linalg.norm(P - a - t[..., None] * d, axis=-1) - (ra + (rb - ra) * t)) * s.min()


def smin(a, b, k):
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def nets(f, lo, hi, h, mat, C=None, proj=3, **k):
    """表面网：每个跨过表面的小格子放一个点，再投影到表面上。"""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.ceil((hi - lo) / h).astype(int) + 1
    ax = [lo[i] + h * np.arange(n[i]) for i in range(3)]
    G = np.stack(np.meshgrid(*ax, indexing='ij'), -1)
    V = f(G.reshape(-1, 3)).reshape(n)
    S = V < 0
    c = [S[i:n[0] - 1 + i, j:n[1] - 1 + j, l:n[2] - 1 + l] for i in (0, 1) for j in (0, 1) for l in (0, 1)]
    s = sum(x.astype(int) for x in c)
    A = (s > 0) & (s < 8)
    idx = -np.ones(A.shape, int)
    idx[A] = np.arange(A.sum())
    ii = np.argwhere(A)
    P = np.zeros((len(ii), 3))
    W = np.zeros(len(ii))
    cor = [(i, j, l) for i in (0, 1) for j in (0, 1) for l in (0, 1)]
    for p in range(8):
        for q in range(p + 1, 8):
            d = np.subtract(cor[q], cor[p])
            if np.abs(d).sum() != 1:
                continue
            a = V[tuple((ii + cor[p]).T)]
            b = V[tuple((ii + cor[q]).T)]
            m = (a < 0) != (b < 0)
            t = np.where(m, a / np.where(m, a - b, 1), 0)
            P[m] += (ii + np.array(cor[p]) + t[:, None] * d)[m]
            W[m] += 1
    P = lo + h * P / W[:, None]
    I = []
    for x in range(3):
        y, z = (x + 1) % 3, (x + 2) % 3
        e = np.eye(3, dtype=int)
        a = S[tuple(slice(0, n[i] - (i == x)) for i in range(3))]
        b = S[tuple(slice(1 if i == x else 0, n[i]) for i in range(3))]
        g = np.argwhere(a != b)
        g = g[(g[:, y] > 0) & (g[:, z] > 0) & (g[:, y] < n[y] - 1) & (g[:, z] < n[z] - 1)]
        at = lambda o: idx[tuple((g - o).T)]
        q = np.stack([at(e[y] + e[z]), at(e[z]), at(0 * e[x]), at(e[y])], 1)
        fl = ~a[tuple(g.T)]
        q[fl] = q[fl][:, ::-1]
        q = q[(q >= 0).all(1)]
        I += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
    I = np.concatenate(I)

    def grad(Q, e=.05 * h):
        return np.stack([f(Q + e * u) - f(Q - e * u) for u in np.eye(3)], 1) / (2 * e)
    for _ in range(proj):
        g = grad(P)
        P = P - g * (f(P) / np.maximum((g * g).sum(1), .05))[:, None]
    N = unit(grad(P, .2 * h))
    return Mesh(mat, P, I, None, C, N=N, **k)
