"""玛丽珍鞋：照 06-Hands-Shoes.png 的侧面、俯视、正面。局部坐标 z 从鞋跟 0 到鞋尖 120，y 高，x 宽。"""
import cv2
import numpy as np

from figure import ANKLE
from kit import Mesh, grid, mirror, mixc, pch, rgb, smooth, spline, tube, unit
from trim import GOLD

S = .25
zz = lambda p: (np.asarray(p, float) - 515) * S
hh = lambda p: (950 - np.asarray(p, float)) * S
H_UP = 420                                                      # 鞋面贴图高
PLUM, PLUMD, PLUML = rgb('6a2c70'), rgb('3f1748'), rgb('8d4a94')
SOLE = pch(zz([515, 600, 650, 700, 760, 830, 920, 995]), hh([846, 858, 872, 896, 930, 938, 931, 915]))
UNDER = pch(zz([515, 600, 650, 700, 750, 830, 930, 995]), hh([862, 872, 884, 908, 940, 953, 949, 930]))
OPEN = pch(zz([545, 600, 680, 740, 800, 845, 880]), hh([704, 735, 776, 810, 836, 839, 833]))


def _closed(half, n):
    """右半边的点（从鞋尖到鞋跟）→ 一整圈光滑曲线，等弧长。"""
    from scipy.interpolate import CubicSpline
    h = np.array(half, float)
    q = np.concatenate([h, h[-2:0:-1] * (-1, 1), h[:1]])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1) ** .5)]
    f = CubicSpline(d, q, bc_type='periodic')
    k = np.linspace(0, d[len(h) - 1], n // 2 + 1)
    one = f(np.linspace(0, d[len(h) - 1], 400))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(one, axis=0), axis=1))]
    r = np.stack([np.interp(np.linspace(0, s[-1], n // 2 + 1), s, one[:, i]) for i in (0, 1)], 1)
    return np.concatenate([r, r[-2::-1] * (-1, 1)])


FOOT = pch([14, 26, 36, 46, 56, 68, 80, 92, 104], [62, 70, 71, 64.5, 56, 46, 37, 29, 21])          # 脚背


def band(C, out, h, t, off):
    """包边：贴在鞋帮外面的一圈金条，上下边倒圆。"""
    a = np.linspace(-np.pi / 2, np.pi / 2, 9)
    P = C[None] + out[None] * (off + t * np.cos(a) ** .6)[:, None, None] + np.array([0, 1, 0]) * (h * np.sin(a))[:, None, None]
    P = np.concatenate([C[None] + np.array([0, h, 0]) * -1 + out[None] * -1, P, C[None] + np.array([0, h, 0]) - out[None]])
    m = grid('Gold', P, None, GOLD, part='Foot')
    return m.flip() if (m.N * np.tile(out, (11, 1))).sum(1).mean() < 0 else m


def instep():
    """脚背：白袜子包着，从脚踝顺下来伸进鞋里。"""
    z = np.linspace(14, 104, 40)[:, None]
    a = np.linspace(-np.pi / 2, np.pi / 2, 33)[None]
    w = np.interp(z, [14, 40, 70, 104], [11.5, 13.2, 14.4, 12])
    t = FOOT(z)
    P = np.stack(np.broadcast_arrays(w * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .9, 22 + (t - 22) * np.abs(np.cos(a)) ** .62, z), -1)
    m = grid('Sock', P, None, np.array([.985, .95, .965]), part='Foot')
    return m.flip() if m.N[:, 1].mean() < 0 else m


def paint(w=1400):
    """漆皮：06 图侧面 + 俯视的笔触铺到鞋面上。"""
    import art
    t, A, B = loops()
    up = shoe()[0]
    n = len(t)
    v, u = np.meshgrid(np.linspace(25, 0, H_UP), np.linspace(0, n - 1, w), indexing='ij')
    at = lambda a: cv2.remap(a.reshape(26, n, 3).astype(np.float32), u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)
    P, N = at(up.P), at(up.N)
    im = art.src('06-Hands-Shoes.png')
    lab = cv2.cvtColor(im, cv2.COLOR_RGB2HSV).astype(int)
    plum = (lab[..., 0] > 135) & (lab[..., 0] < 165) & (lab[..., 1] > 90) & (lab[..., 2] < 235)

    def view(x0, y0, x1, y1, extra):
        k = cv2.morphologyEx(plum[y0:y1, x0:x1].astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        for q in extra:
            cv2.fillPoly(k, [np.array(q, np.int32) - (x0, y0)], 0)
        k = cv2.erode(k, np.ones((5, 5), np.uint8)) > 0
        return art.crisp(art.fill(im[y0:y1, x0:x1], k, 'near', 5.), 3)
    side = view(500, 690, 1010, 962, [[(585, 720), (715, 700), (760, 690), (752, 740), (715, 790), (712, 835), (610, 840), (585, 780)], [(500, 846), (650, 862), (700, 884), (770, 920), (1010, 905), (1010, 962), (500, 962)]])
    top = view(1190, 570, 1370, 1005, [[(1175, 685), (1370, 685), (1370, 790), (1175, 790)]])
    s = lambda a, X, Y: cv2.remap(a, ((X + .5) * 3 - .5).astype(np.float32), ((Y + .5) * 3 - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    cs = s(side, 515 + P[..., 2] / S - 500, 950 - P[..., 1] / S - 690)
    ct = s(top, 1278 + P[..., 0] * 3.25 - 1190, 580 + P[..., 2] * 3.47 - 570)
    k = smooth(.35, .75, N[..., 1] + .75 * N[..., 2]) * smooth(62, 80, P[..., 2])
    return np.clip(cs * (1 - k[..., None]) + ct * k[..., None], 0, 255).astype(np.uint8)


def loops(n=96):
    t = np.linspace(0, 2 * np.pi, n + 1)
    o = _closed([(0, 120), (11, 117.5), (19.5, 109), (24, 95), (23.6, 78), (20.5, 56), (18.8, 36), (18.2, 18), (13.5, 4.5), (0, 0)], n)
    i = _closed([(0, 92), (8, 90.5), (13.6, 84), (16.2, 71), (16.4, 50), (15.4, 28), (11.6, 14), (0, 8.5)], n)
    sh = lambda z: 1.8 * smooth(50, 105, z)                        # 往里偏一点：左右脚不对称
    return t, np.stack([o[:, 0] - sh(o[:, 1]), SOLE(o[:, 1]), o[:, 1]], 1), np.stack([i[:, 0] - sh(i[:, 1]), OPEN(i[:, 1]), i[:, 1]], 1)


def shoe():
    t, A, B = loops()
    n = len(t)
    c = np.cos(t)
    out = unit(np.stack([np.gradient(A[:, 2]), 0 * t, -np.gradient(A[:, 0])], 1))
    out[0] = out[-1] = (0, 0, 1)
    out *= np.sign((out * (A - A.mean(0)))[:, [0, 2]].sum(1))[:, None]
    toe = smooth(72, 104, A[:, 2])
    # 贝塞尔放样：鞋底边 → 往外鼓 → 鞋口
    c1 = A + out * (1.8 + 1.2 * toe)[:, None]
    c1[:, 1] = A[:, 1] + (B[:, 1] - A[:, 1]) * (.42 * (1 - toe) + .66 * toe)
    c2 = B * .45 + A * .55
    c2[:, 1] = B[:, 1] * (.72 * (1 - toe) + 1.03 * toe) + A[:, 1] * (.28 * (1 - toe) - .03 * toe)
    c2[:, [0, 2]] += out[:, [0, 2]] * (1.0 * (1 - toe) + 4.6 * toe)[:, None]
    v = np.linspace(0, 1, 26)[:, None, None]
    P = (1 - v) ** 3 * A + 3 * v * (1 - v) ** 2 * c1 + 3 * v * v * (1 - v) * c2 + v ** 3 * B
    k = np.linspace(0, 1, 26)[:, None] * np.ones(n)
    up = grid('ShoeA', P, np.stack([np.broadcast_to(np.linspace(0, 1, n), k.shape), 1 - k], -1), None, part='Foot')
    if (up.N * (up.P - np.array([0, 20, 60]))).sum(1).mean() < 0:
        up.flip()
    q = [up]
    # 鞋里：浅肉色
    v9 = np.linspace(0, 1, 9)[:, None, None]
    R = B[None] * (1 - v9) + np.stack([B[:, 0] * .84, np.maximum(SOLE(B[:, 2]) + 5, 6), 9 + (B[:, 2] - 8) * .95], 1)[None] * v9
    lin = grid('Sock', R, None, mixc(rgb('f6ebe8'), rgb('cdb3b8'), v9[..., 0] * np.ones(n)), part='Foot')
    if (lin.N * (lin.P - np.array([0, 20, 50]))).sum(1).mean() > 0:
        lin.flip()
    q.append(lin)
    # 鞋底：前掌薄底
    U = A.copy()
    U[:, 1] = UNDER(A[:, 2])
    out2 = out * (1.1 + 1.2 * toe)[:, None]
    E = np.stack([A + out2, U + out2 * 1.0, U * np.array([.6, 1, 1]) + np.array([0, 0, 0]), U * np.array([0, 1, 1])])
    m = grid('Shoe', E, None, PLUMD * .9, part='Foot')
    if m.N[len(t):2 * len(t)].mean(0)[1] > 0:
        m.flip()
    q.append(m)
    # 粗跟
    zk = np.array([zz(527), zz(648)])
    a = np.linspace(0, 2 * np.pi, 49)
    sq = lambda e: np.sign(e) * np.abs(e) ** .45
    hk = np.linspace(0, 1, 8)[:, None]
    zc, rz = (zk[0] + zk[1]) / 2, (zk[1] - zk[0]) / 2
    X = (15.4 + 2.0 * hk) * sq(np.sin(a))[None]
    Z = zc + rz * (1 + .03 * hk) * sq(np.cos(a))[None]
    Z = np.where(Z < zc, zc + (Z - zc) * (1 - .25 * (np.abs(X) / 17) ** 3), Z)
    top = UNDER(Z) + 3
    Y = top * hk + 0
    P = np.stack([X, Y, Z], -1)
    P = np.concatenate([P[:1] * np.array([0, 1, 0]) + np.array([0, 0, zc]), P])
    m = grid('Shoe', P, None, mixc(PLUMD, PLUM, np.r_[0, hk[:, 0]][:, None] * np.ones(49) * .7), part='Foot')
    if (m.N[60:] * (m.P[60:] - np.array([0, 10, zc]))).sum(1).mean() < 0:
        m.flip()
    q.append(m)
    lp = np.stack([15.5 * sq(np.sin(a)), np.full(49, 4.6), zc + rz * sq(np.cos(a))], 1)
    q.append(band(lp, unit((lp - np.array([0, 4.6, zc])) * np.array([1, 0, .9])), 1.5, .7, .1))
    # 金边：沿鞋底一圈、沿鞋口一圈
    q.append(band(A + np.array([0, .4, 0]) + out * (1.2 * toe)[:, None], out, 1.5, .9, 1.0))
    q.append(tube('Gold', B + np.array([0, .5, 0]), 1.25, 12, up=(0, 1, 0), caps=False, C0=GOLD, part='Foot'))
    # 搭带：贴着脚背
    z0 = 51.
    w = 17.4
    c0 = spline([(-w - .8, 34, z0 - 1), (-w - .8, 43, z0), (-12.5, 52.5, z0 + 2.5), (0, FOOT(z0 + 3) + 2.0, z0 + 4), (12.5, 52.5, z0 + 2.5), (w + .8, 43, z0), (w + .8, 34, z0 - 1)], 48)
    nrm = unit(c0 - np.array([0, 36, z0 - 6]))
    tt = unit(np.gradient(c0, axis=0))
    bb = unit(np.cross(tt, nrm))
    prof = np.array([(-1, 0), (-.9, .75), (-.55, 1), (.55, 1), (.9, .75), (1, 0), (.8, -.6), (-.8, -.6), (-1, 0)])
    P = c0[:, None] + bb[:, None] * prof[None, :, :1] * 3.9 + nrm[:, None] * prof[None, :, 1:] * .95
    C = np.where((np.abs(prof[:, 0]) > .8)[None, :, None], PLUMD, mixc(PLUM, PLUML, .8 * np.exp(-((np.arange(48) - 24) / 7) ** 2))[:, None])
    m = grid('Shoe', P, None, np.broadcast_to(C, P.shape), part='Foot')
    if (m.N * (m.P - np.array([0, 38, z0]))).sum(1).mean() < 0:
        m.flip()
    q.append(m)
    return q


def build():
    L = shoe()
    L.append(instep())
    # 外侧的粉色小蝴蝶结：06 图裁下来（左脚外侧是 +x）
    import art
    from kit import basis
    E = art.Sheet('Art6', '06-Hands-Shoes.png', BOX)
    hsv = cv2.cvtColor(E.raw, cv2.COLOR_RGB2HSV).astype(int)
    yy, xx = np.mgrid[BOX[1]:BOX[3], BOX[0]:BOX[2]]
    mk = art.big_mask(((hsv[..., 0] > 160) & (hsv[..., 2] > 150) & (hsv[..., 1] > 24)) | (((xx - 654) / 10) ** 2 + ((yy - 763) / 17) ** 2 < 1), 3)
    r = art.relief(E, mk, 2., 9.)
    at = lambda p: np.stack([-(p[:, 0] - 654) * .27, -(p[:, 1] - 764) * .27], 1)
    dome = lambda dt, w: np.sqrt(np.clip(1 - (1 - np.minimum(dt / w, 1)) ** 2, 0, 1))
    b = art.emblem(E, mk, at, lambda p, dt: 1.0 + 2.6 * dome(dt, 14) + 1.0 * r(p) - .010 * ((p[:, 0] - 654) * .27) ** 2, 2.5, .3, 'Foot')
    for m in b:
        m.xf(basis((.97, .10, .20)), (20.2, 45, 36))
    L += b
    for m in L:
        m.xf(None, (ANKLE[0], 0, ANKLE[2] - 28))
    return L + [mirror(m) for m in L]


BOX = (586, 706, 716, 838)


def textures():
    import art
    return {'ShoeA': paint(), 'Art6': art.Sheet('Art6', '06-Hands-Shoes.png', BOX, 4).finish()}
