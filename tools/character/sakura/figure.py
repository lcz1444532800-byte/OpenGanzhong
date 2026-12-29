"""腿（白色连裤袜）、脚、手。衣服底下不做身体。"""
import numpy as np

import face_paint as fp
from kit import Mesh, grid, mirror, mixc, pch, rgb, rot, smooth, spline, tube, unit
from sdf import capsule, nets, smin

HY = lambda y: 1006. - np.asarray(y, float)                       # 02 图的行 → 高度
# 左腿（画面右边）：行 → 宽、中心 x、前后厚、中心 z
_R = [560, 600, 640, 660, 680, 700, 720, 740, 760, 780, 800, 820, 840, 860, 880, 900, 920, 935]
LW = pch(HY(_R), [66, 58, 49, 47, 45, 45.5, 45, 48.5, 50, 48, 44, 39, 34.5, 30, 27, 26, 27, 28.5])
LX = pch(HY(_R), [34, 36, 38, 38.5, 39, 40.5, 44, 47, 48.5, 49.5, 50, 50, 50, 50, 50, 50, 50, 50])
LD = pch(HY(_R), [74, 66, 58, 55, 52, 51, 50, 51, 52, 50, 47, 43, 39, 35.5, 33, 32.5, 34, 37])
LZ = pch(HY(_R), [0, 1, 2, 2.5, 3, 3, 0, -5, -9, -12, -14, -16, -18, -19.5, -21, -21.5, -21, -20])
HIP, KNEE, ANKLE = np.array([34., 470, 0]), np.array([39.5, 306, 1]), np.array([50., 86, -21])
SOCK, SOCKD = rgb('f8edf1'), rgb('e6cfd8')


def leg():
    y = np.linspace(HY(560), HY(932), 90)
    th = np.linspace(0, 2 * np.pi, 41)
    c, s = np.cos(th)[None], np.sin(th)[None]
    w, d, x, z = (f(y)[:, None] for f in (LW, LD, LX, LZ))
    # 小腿肚在后面偏外，胫骨在前面收窄，膝盖有一点圆
    yy = y[:, None]
    calf = np.exp(-((yy - HY(765)) / 42) ** 2)
    kn = np.exp(-((yy - HY(700)) / 15) ** 2)
    X = x + w / 2 * c * (1 - .10 * calf * np.clip(s, 0, 1))
    Z = z + d / 2 * s * (1 + .05 * calf * np.clip(-s, 0, 1)) + 1.4 * kn * np.clip(s, 0, 1) ** 3 - 1.2 * kn * np.clip(-s, 0, 1)
    P = np.stack([X, yy + 0 * X, Z], -1)
    # 往下接脚：沿脚背往前弯到鞋尖
    foot = []
    for t in np.linspace(0, 1, 26)[1:]:
        cen = spline([(50, HY(932), -20), (50.5, 58, -14), (51.5, 41, 3), (52.5, 27, 26), (53, 18, 48), (53, 15, 60)])(t)
        tilt = np.radians(np.interp(t, [0, .3, .6, 1], [0, 38, 68, 88]))
        a, b = np.interp(t, [0, .3, .6, .85, 1], [14.2, 14.5, 16, 14, 3]), np.interp(t, [0, .3, .6, .85, 1], [18.5, 16.5, 11.5, 8.5, 3])
        foot.append(cen + np.stack([a * c[0], b * s[0] * np.sin(tilt), b * s[0] * np.cos(tilt)], -1))
    P = np.concatenate([P, np.array(foot)])
    # 肉色从膝盖、腿肚子透一点出来，边上深
    n = len(P)
    h = P[..., 1]
    pinkish = .30 * np.exp(-((h - HY(700)) / 26) ** 2) * np.clip(np.sin(th), 0, 1) ** 1.5 + .16 * np.clip(np.abs(np.cos(th)), 0, 1) ** 3
    C = mixc(SOCK, rgb('f1cfd2'), pinkish)
    m = grid('Sock', P, None, C, part='Leg', flip=True)
    if (m.N[:, 0] * (m.P[:, 0] - 45)).mean() < 0:
        m.flip()
    return [m, mirror(m)]


# ------------------------------------------------ 手：手腕在原点，y 朝指尖，x 朝大拇指，z 朝手背
def _finger(mcp, L, splay, curl, r):
    p = [np.array(mcp, float)]
    a = 0
    for l, c in zip(np.array(L) * 1.10, curl):
        a += np.radians(c)
        s = np.radians(splay)
        p.append(p[-1] + l * np.array([np.sin(s) * np.cos(a), np.cos(s) * np.cos(a), -np.sin(a)]))
    return p, r


FINGERS = {
    'index': _finger((12.2, 34, .6), (20.5, 12.5, 9.5), 3, (10, 13, 8), (4.7, 4.0, 3.5, 2.7)),
    'middle': _finger((2.6, 37.5, 1.6), (22, 14, 10), -1, (13, 16, 9), (4.8, 4.1, 3.6, 2.8)),
    'ring': _finger((-7, 35.5, 1.0), (20, 13, 9.5), -5, (17, 19, 11), (4.6, 3.9, 3.4, 2.7)),
    'pinky': _finger((-15.4, 30, -.6), (15.5, 9.5, 8), -11, (21, 20, 12), (4.0, 3.4, 3.0, 2.3)),
    'thumb': ([np.array(q, float) for q in ((8.5, 7, -4.5), (18, 21, -8), (24, 32.5, -10.5), (27.5, 42, -12))], (6.4, 4.9, 4.2, 3.0))}


def f_hand(P):
    d = capsule(P, (0, -46, 0), (0, 2, 0), 10.8, 11.2, (1.12, 1, .78))
    for n in ('index', 'middle', 'ring', 'pinky'):
        p, r = FINGERS[n]
        x = {'index': 6, 'middle': 2, 'ring': -3, 'pinky': -7}[n]
        d = smin(d, capsule(P, (x, -2, 0), p[0] - (0, 5.5, 1.0), 6.6, 5.2, (1.05, 1, .92)), 5)
    p, r = FINGERS['thumb']
    d = smin(d, capsule(P, p[0], p[1], 6.6, 5.0), 6)
    d = smin(d, capsule(P, (-9, 8, -3), (-13, 24, -3), 5.8, 4.6), 5)                 # 小指那侧的肉
    for n, (p, r) in FINGERS.items():
        c = spline(np.array(p), 9)
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.array(p), axis=0), axis=1))]
        rr = np.interp(np.linspace(0, L[-1], 9), L, r)
        e = np.min([capsule(P, c[i], c[i + 1], rr[i], rr[i + 1]) for i in range(8)], 0)
        d = smin(d, e, 1.6 if n != 'thumb' else 3.0)
    return d


def hand():
    m = nets(f_hand, (-29, -40, -52), (37, 102, 15), .84, 'Skin', part='Hand')
    P = m.P
    base = np.ones(3)
    C = np.broadcast_to(base, P.shape).copy()
    # 指尖、关节、手心发粉
    pk = .22 * (1 - smooth(-.6, .1, m.N[:, 2]))
    for n, (p, r) in FINGERS.items():
        pk = np.maximum(pk, .42 * np.exp(-(np.linalg.norm(P - p[3], axis=1) / 7.5) ** 2))
        for q in p[1:3]:
            pk = np.maximum(pk, .30 * np.exp(-(np.linalg.norm(P - q - (0, 0, 3), axis=1) / 4) ** 2))
        pk = np.maximum(pk, .24 * np.exp(-(np.linalg.norm(P - p[0] - (0, 0, 5), axis=1) / 5) ** 2))
    C = mixc(base, np.array([1, .76, .76]), pk)
    # 指甲
    for n, (p, r) in FINGERS.items():
        t = unit(p[3] - p[2])
        up = np.array([0, 0, 1.]) if n != 'thumb' else unit(np.array([.55, -.15, .8]))
        up = unit(up - t * (up @ t))
        sd = np.cross(t, up)
        q = P - p[3]
        a, b, c = q @ t, q @ sd, q @ up
        l = np.linalg.norm(p[3] - p[2])
        w = r[3] * .82
        e = ((a - r[3] * .1) / (l * .46)) ** 2 + (b / w) ** 2
        k = (1 - smooth(.72, 1.0, e)) * (c > .2)
        C = mixc(C, np.array([1.0, .78, .84]), k * .95)
        C = mixc(C, np.array([1.0, .95, .95]), k * np.exp(-((b + w * .3) / .8) ** 2) * .6)
        rim = np.exp(-((e - 1.0) / .22) ** 2) * (c > .2)
        C = mixc(C, np.array([.86, .52, .56]), rim * .55)
    m.C = C
    m.T = np.broadcast_to(fp.uv(417, 215), (len(P), 2)).copy()
    return m


# 手臂：照 02 正面图。x、行、z
SHO, ELB, WRI = np.array([68., HY(213), -1]), np.array([113., HY(345), -4]), np.array([186., HY(461), 6])


def hand_frame():
    d = unit(np.array([52., -70., 6]))
    n = unit(np.array([.62, .46, .62]))
    n = unit(n - d * (n @ d))
    x = np.cross(d, n)                                             # 大拇指朝前、朝身体
    if x[2] < 0:
        x = -x
    return np.stack([x, d, n], 1)


def hands():
    m = hand()
    F = hand_frame()
    if np.linalg.det(F) < 0:
        m.I = m.I[:, ::-1].copy()
    m.P = m.P @ F.T + WRI
    m.N = unit(m.N @ F.T)
    return [m, mirror(m)]


def finger_joints():
    """世界坐标下的手指关节，绑骨头用。"""
    F = hand_frame()
    return {n: [F @ q + WRI for q in p] for n, (p, _) in FINGERS.items()}


def build():
    return leg() + hands()
