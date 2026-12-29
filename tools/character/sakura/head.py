"""头、脸、脖子、耳朵。轮廓从 03-Face.png 的正面、侧面量出来。"""
import cv2
import numpy as np

import face_paint as fp
from kit import GEN, K, LEAN, Mesh, grid, hx, hy, hz, mirror, pch, smooth, spline, unit

yy = lambda rows: hy(np.array(rows, float))
# 正脸半宽（行, 半宽像素）
W0 = pch(yy([44, 47, 56, 70, 90, 115, 150, 200, 250, 300, 335, 360, 380, 400, 420, 440, 460, 480, 490, 500, 505, 509, 510.5]),
         np.array([1, 30, 60, 86, 109, 126, 139, 147, 149, 150, 150, 146, 138, 128.5, 119, 106.5, 90, 65, 49, 29, 17, 5, 1]) / K)
PW = pch(yy([44, 150, 340, 400, 440, 480, 510.5]), [2.1, 2.45, 3.05, 2.75, 2.45, 2.2, 2.05])      # 横截面有多方：眼睛那段正面偏平
# 侧脸：基准（去掉鼻子嘴唇）、实际轮廓、后缘、最宽处
_b = [(44, 1900), (47, 1928), (56, 1962), (70, 1992), (90, 2016), (115, 2036), (150, 2053), (200, 2064), (250, 2067), (285, 2065), (310, 2061), (335, 2058.5), (355, 2060), (380, 2065), (405, 2069), (430, 2070), (450, 2067), (470, 2062), (485, 2058), (497, 2053), (505, 2047), (510.5, 2030)]
_p = [(320, 2060), (335, 2058.5), (345, 2059.5), (355, 2064.5), (365, 2074), (372, 2085), (377, 2094), (381, 2098), (386, 2098), (393, 2094.5), (401, 2090), (412, 2085.5), (420, 2083.2), (428, 2083), (434, 2080.5), (438.5, 2075), (441.5, 2070.5), (445, 2071), (450, 2071.5), (456, 2070), (463, 2066.5), (472, 2062)]
_k = [(44, 1870), (47, 1842), (56, 1800), (70, 1760), (90, 1722), (115, 1690), (150, 1662), (200, 1645), (250, 1642), (300, 1652), (340, 1672), (370, 1702), (395, 1748), (415, 1810), (435, 1868), (450, 1892), (470, 1916), (490, 1945), (500, 1966), (507, 1995), (510.5, 2020)]
_m = [(44, 1885), (90, 1870), (150, 1862), (250, 1862), (350, 1880), (400, 1895), (420, 1910), (440, 1934), (460, 1958), (480, 1980), (495, 2000), (510.5, 2026)]
cv = lambda q: pch(yy([a for a, _ in q]), hz([b for _, b in q]))
Zb, Zp, Zk, Zm = cv(_b), cv(_p), cv(_k), cv(_m)
TOP, BOT = hy(44), hy(510.5)
# 脖子：前、后、半宽
NF = pch(yy([440, 480, 502, 520, 540, 570, 600, 660]), hz([1950, 1966, 1972, 1966, 1960, 1953, 1950, 1950]))
NB = pch(yy([380, 440, 500, 540, 570, 600, 660]), hz([1800, 1822, 1838, 1838, 1834, 1826, 1816]))
NW = pch(yy([400, 480, 510, 540, 570, 600, 640, 660]), np.array([63, 62, 60, 60, 61.5, 66, 78, 88]) / K)
NECK_END = hy(640)


def f_face(x, y, z):
    q = np.clip(y, BOT + .02, TOP - .02)
    W, m = np.maximum(W0(q), .3), Zm(q)
    D = np.maximum(np.where(z > m, Zb(q) - m, m - Zk(q)), .3)
    p = np.where(z > m, PW(q), 2.05)
    r = ((np.abs(x) / W) ** p + (np.abs(z - m) / D) ** p) ** (1 / p)
    d = (r - 1) * np.minimum(W, D)
    o = np.maximum(y - TOP, BOT - y)
    return np.where(o > 0, np.maximum(d, o), d)


def f_neck(x, y, z):
    a, b = NF(y), NB(y)
    r = ((np.abs(x) / NW(y)) ** 2.05 + (np.abs(z - (a + b) / 2) / ((a - b) / 2)) ** 2.05) ** (1 / 2.05)
    return np.maximum((r - 1) * np.minimum(NW(y), (a - b) / 2), y - hy(400))


def f_head(P, k=2.6):
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    a, b = f_face(x, y, z), f_neck(x, y, z)
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def march(f, O, D, far=110., n=64):
    t = np.linspace(0, far, n)
    ins = np.stack([f(O + D * q) < 0 for q in t])
    last = np.where(ins.any(0), n - 1 - np.argmax(ins[::-1], 0), 0)
    lo, hi = t[last], t[np.minimum(last + 1, n - 1)]
    for _ in range(16):
        m = (lo + hi) / 2
        s = f(O + D * m[..., None]) < 0
        lo, hi = np.where(s, m, lo), np.where(s, hi, m)
    return O + D * ((lo + hi) / 2)[..., None]


def features(P):
    """鼻子、嘴唇、眼窝：沿 z 加上去，只动正面。"""
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    px, py = x * K + 417, 510 - (y - 836) * K
    front = smooth(Zm(np.clip(y, BOT, TOP)) + 6, Zm(np.clip(y, BOT, TOP)) + 22, z)
    d = Zp(y) - Zb(y)
    d = np.where((py > 318) & (py < 474), d, 0)
    sg = np.interp(py, [330, 350, 366, 378, 392, 404, 420, 436, 446, 456, 470], [7, 8, 9.5, 11, 13, 12, 14, 24, 26, 20, 16])
    z = z + d * np.exp(-(np.abs(px - 417) / sg) ** 2 / 2 * 1.15) * front
    # 眼窝：眼珠那块凹进去，上眼睑鼓一点
    for s in (-1, 1):
        ex, ey = (px - 417) * s + 417, py
        r = np.hypot((ex - 499) / 35, (ey - 336) / 25)
        z = z - 6.0 / K * (1 - smooth(.70, 1.12, r)) * front
        z = z + 2.4 / K * np.exp(-((ex - 500) / 34) ** 2 - ((ey - 298) / 8) ** 2) * front
        z = z + 1.2 / K * np.exp(-((ex - 499) / 34) ** 2 - ((ey - 372) / 8) ** 2) * front
    Q = P.copy()
    Q[..., 2] = z
    return Q


def head():
    n, m = 241, 200
    s = np.linspace(-1, 1, n)
    th = np.pi * (.55 * s + .45 * s ** 3)
    c = np.cos(th)
    C0 = np.array([0, hy(340), hz(1890)])
    end = np.radians(-(52 + 14 * c))
    v = np.linspace(0, 1, m)[:, None]
    ph = np.pi / 2 + (end[None] - np.pi / 2) * (v + .12 * np.sin(2 * np.pi * v) / np.pi)
    D = np.stack([np.cos(ph) * np.sin(th), np.sin(ph), np.cos(ph) * np.cos(th)], -1)
    H = march(f_head, np.broadcast_to(C0, D.shape), D)
    J = H[-1]
    q = np.linspace(0, 1, 33)[1:, None]
    y = J[None, :, 1] * (1 - q) + NECK_END * q
    zc = (NF(y) + NB(y)) / 2
    d0 = np.stack([J[:, 0], J[:, 2] - (NF(J[:, 1]) + NB(J[:, 1])) / 2], -1)
    d1 = np.stack([np.sin(th), np.cos(th)], -1) * 20
    dd = unit(d0[None] * (1 - q[..., None]) + d1[None] * q[..., None])
    N2 = march(f_head, np.stack([0 * y, y, zc], -1), np.stack([dd[..., 0], 0 * y, dd[..., 1]], -1), far=60)
    P0 = np.concatenate([H, N2])
    P = features(P0)
    # 贴图：正面平行投影；脖子和背后用一块干净的肤色
    # 贴图：正面平行投影；转到侧后方以后继续往两边铺（那里只有干净的肤色）
    N = grid('Skin', P0).N.reshape(P.shape)
    yc = np.clip(P[..., 1], BOT, TOP)
    behind = np.maximum(Zm(yc) - P[..., 2], 0)
    behind[m:] = np.maximum(P[m:, :, 2] * 0, 0)
    X = np.sign(P[..., 0]) * np.minimum(np.where(behind > 0, W0(yc) * K + behind * K * .6, np.abs(P[..., 0]) * K), 200)
    row = np.clip(510 - (P[..., 1] - 836) * K, 160, 555)
    row[m:] = np.maximum(row[m:], 500)
    T = fp.uv(417 + X, row)
    # 颜色：下巴底下和脖子有粉色的影子
    C = np.ones(P.shape)
    under = smooth(.45, .9, -N[..., 1]) * smooth(470, 498, 510 - (P[..., 1] - 836) * K)
    sh = np.array([.985, .855, .855])
    C = C * (1 - under[..., None]) + sh * under[..., None]
    ny = 510 - (P[..., 1] - 836) * K
    nk = np.zeros(P.shape[:2]); nk[m - 1:] = 1
    a = nk * (1 - smooth(512, 540, ny - 22 * (1 - (P[..., 0] * K / 60) ** 2)))
    C = C * (1 - a[..., None]) + sh * a[..., None]
    # 头发底下的头皮染成发色，缝里不露肉
    scalp = np.maximum.reduce([1 - smooth(120, 160, ny), (1 - smooth(hz(1885), hz(1925), P[..., 2])) * (1 - smooth(300, 345, ny)), (1 - smooth(hz(1940), hz(1980), P[..., 2])) * (1 - smooth(230, 270, ny))])
    scalp[m:] = 0
    C = C * (1 - scalp[..., None]) + np.array([.55, .42, .72]) * scalp[..., None]
    # 法线：用没有鼻子眼窝的光滑面，脸上不会有脏影子
    Nf = grid('Skin', P).N.reshape(P.shape)
    f = smooth(.25, .7, N[..., 2])[..., None]
    N = unit(Nf * (1 - .82 * f) + N * .82 * f)
    N[:, 0] = N[:, -1] = unit(N[:, 0] + N[:, -1])
    return grid('Skin', P, T, C, N=N.reshape(-1, 3), part='Head')


def lash_cards(face):
    """上睫毛往外翘出来的一层：侧面看得到睫毛。"""
    out = []
    for s in (-1, 1):
        top = spline([(454, 312), (468, 303), (482, 296), (496, 293), (510, 293.5), (523, 297), (536, 304), (549, 314), (560, 326), (566, 333)], 60)
        bot = spline([(464, 324), (474, 315), (485, 310), (497, 308), (508, 310), (518, 315), (527, 322), (534, 330), (539, 337), (540, 344)], 60)
        t = np.linspace(-.35, 1.35, 12)[:, None, None]
        q = bot[None] * (1 - t) + top[None] * t
        x = hx(417 + (q[..., 0] - 417) * s)
        y = hy(q[..., 1])
        z = surf_z(x, y)
        n = np.stack([x * .012 * 1.0, 0 * x + .18, 0 * x + 1], -1)
        n[..., 0] = np.sign(x) * smooth(12, 46, np.abs(x)) * .95
        lift = (.9 + 3.6 * np.clip(t[..., 0], 0, 1.4) ** 1.4 + 2.2 * smooth(30, 47, np.abs(x)))
        # 平移之后正面看位置不能变，所以只推深度，左右上下的量从贴图里扣回来
        P = np.stack([x, y, z], -1) + unit(n) * lift[..., None]
        uv = fp.uv(P[..., 0] * K + 417, 510 - (P[..., 1] - 836) * K)
        out.append(grid('Lash', P, uv, flip=s > 0, part='Head'))
    return out


_cache = {}


def surf_z(x, y):
    """脸正面在 (x, y) 处的深度。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    sh = np.broadcast(x, y).shape
    x, y = np.broadcast_to(x, sh).ravel(), np.broadcast_to(y, sh).ravel()
    q = np.clip(y, BOT + .1, TOP - .1)
    W, m = W0(q), Zm(q)
    u = np.clip(np.abs(x) / W, 0, .999)
    z = m + (Zb(q) - m) * (1 - u ** PW(q)) ** (1 / PW(q))
    return features(np.stack([x, y, z], -1))[:, 2].reshape(sh)


def ear():
    """右侧面看到的耳朵轮廓（z 像素, 行）。"""
    o = spline([(1884, 352), (1872, 343), (1856, 340), (1840, 345), (1829, 358), (1823, 376), (1824, 394), (1833, 409), (1848, 421), (1862, 431), (1874, 434), (1884, 428)], 72)
    c = np.array([1864., 388.])
    r = np.linspace(0, 1, 26)[:, None, None]
    q = c + (o[None] - c) * r
    zz, y = hz(q[..., 0]), hy(q[..., 1])
    back = (1886 - q[..., 0]) / 62
    base = W0(y) - 1.2
    rim = np.exp(-((r[..., 0] - .90) / .085) ** 2) * 3.0
    anti = np.exp(-((r[..., 0] - .58) / .10) ** 2) * 1.6 * smooth(.15, .5, back)
    bowl = -2.4 * np.exp(-(r[..., 0] / .42) ** 2)
    t = np.clip(back, 0, 1)
    x = base * (1 - t) + t * np.maximum(base + 3.5, 148 / K) + 3.2 * np.sin(np.pi * t) + (rim + anti + bowl) * smooth(0, .25, t) * .8
    P = np.stack([-x, y, zz], -1)
    a = np.exp(-(r[..., 0] / .5) ** 2) * .8 + .6 * np.exp(-((r[..., 0] - .75) / .07) ** 2) * smooth(.2, .5, back)
    C = np.ones(3) * (1 - a[..., None]) + np.array([.97, .77, .77]) * a[..., None]
    B = P.copy()
    B[..., 0] += 2.6 * (1 - r[..., 0] ** 4) + 1.2
    T = np.broadcast_to(fp.uv(417, 215), P.shape[:2] + (2,))
    f, b = grid('Skin', P, T, C, part='Head'), grid('Skin', B, T, np.array([.98, .86, .86]), flip=True, part='Head')
    if (f.N[:, 0].mean()) > 0:
        f.flip()
    if (b.N[:, 0].mean()) < 0:
        b.flip()
    q = [f, b]
    return q + [mirror(m) for m in q]


def build():
    h = head()
    return [h] + lash_cards(h) + ear()


def textures():
    f = cv2.imread(str(GEN / 'tex/Face.png'))[..., ::-1]
    op = cv2.imread(str(GEN / 'tex/FaceBase.png'), cv2.IMREAD_UNCHANGED)[..., 3] / 255.
    g = f.astype(np.float32) / 255
    a = smooth(.66, .44, g[..., 1]) if False else 1 - smooth(.44, .66, g[..., 1])      # 只留深色的睫毛
    a = a * (1 - cv2.dilate((op > .02).astype(np.uint8), np.ones((9, 9), np.uint8)))
    X0, Y0, S = fp.X0, fp.Y0, fp.S
    m = np.zeros(a.shape, np.uint8)
    for s in (0, 1):
        box = np.array([(450, 280), (572, 280), (572, 360), (440, 360)], float)
        if s:
            box[:, 0] = 834 - box[:, 0]
        cv2.fillPoly(m, [np.round((box - (X0, Y0)) * S).astype(np.int32)], 1)
    return {'Skin': f, 'Lash': np.dstack([f, (a * m * 255).astype(np.uint8)])}
