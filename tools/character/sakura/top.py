"""上衣、腰封、领口大蝴蝶结、袖子、腰带蝴蝶、飘带、金链、发饰。照 04-Dress.png、07-Accessories.png。"""
import numpy as np
from scipy.spatial import cKDTree

import head as H
from kit import (Mesh, basis, ellipsoid, frames, grid, hy, hz, mirror, mixc, pch, rgb, rng, rot, smooth, spline, tube, unit)
from skirt import AX, DP, HY, LEAF, PX, S, ZC, pendant
from trim import AMY, AMYL, GOLD, GOLDD, GOLDL, SAK, SAKD, SAKL, bow, crystal, gem, leaf, petal_surface, sakura, star

CREAM, CREAMD, LILACW = rgb('fcf3f3'), rgb('dcc6d0'), rgb('efe6f5')
BERRY, BERRYD, BERRYL = rgb('cb3a86'), rgb('8c1c5c'), rgb('f283b8')
SASH, SASHD, SASHL = rgb('ee64a8'), rgb('b3347b'), rgb('ffb0d5')
G2 = mixc(GOLD, GOLDL, .40)
TH = np.linspace(-np.pi, np.pi, 121)


def ring(hw, hd, y, zc, p=2.2, th=TH):
    """一圈超椭圆。各量可以是 (行, 1) 的数组。"""
    c, s = np.cos(th), np.sin(th)
    f = lambda v: np.sign(v) * np.abs(v) ** (2 / p)
    return np.stack(np.broadcast_arrays(hw * f(s), y, zc + hd * f(c)), -1)


def fix(m, c=(0, None, 0)):
    """法线朝外。"""
    d = m.P - np.array([c[0], 0, c[2]])
    d[:, 1] = 0
    return m.flip() if (m.N * d).sum(1).mean() < 0 else m


# ------------------------------------------------ 躯干
ROWS = np.array([195, 198, 204, 212, 224, 240, 258, 276, 292, 303, 312.])
_hw, _hd, _zc = pch(ROWS, [22, 40, 57, 61, 59.5, 56, 54, 53.5, 51, 45.5, 42]), pch(ROWS, [17, 21, 25.5, 29, 32.5, 35.5, 36.5, 36, 35.5, 33.5, 32]), pch(ROWS, [-1, -1, 0, 1, 2.2, 3.4, 3.8, 3.6, 3.2, 3.0, 3.0])


def torso_at(th, y):
    """衬衫表面 (θ, 行) → 点。"""
    P = ring(_hw(y), _hd(y), HY(y), _zc(y), 2.25, th)
    k = np.cos(th) ** 2 * (1 - smooth(204, 236, y))
    P[..., 1] -= 5 * k
    return P


def blouse():
    y = np.r_[np.linspace(195, 212, 12), np.linspace(214, 312, 46)][:, None]
    th = np.linspace(-np.pi, np.pi, 361)
    P = torso_at(th, y)
    # 细褶：下面收进腰封、上面收在领口，中间鼓
    n = 30
    w = np.sin(n * th + 1.1 * np.sin(3 * th)) * (.55 + .45 * np.sin(5 * th + 1))
    a = (.35 + 1.0 * smooth(262, 292, y) * (1 - smooth(294, 300, y)) + .5 * (1 - smooth(200, 226, y)))
    front = np.exp(-(th / .24) ** 2)
    d = unit(P - np.stack([0 * P[..., 0], P[..., 1], 0 * P[..., 2] + ZC], -1))
    P = P + d * (a * w * (1 - front) + 3.2 * smooth(272, 290, y) * (1 - smooth(293, 300, y)))[..., None]
    k = np.clip(.5 + .5 * w, 0, 1) * (1 - front) + front
    C = mixc(CREAMD, CREAM, .35 + .65 * k)
    C = mixc(C, rgb('e9ccd3'), .30 * smooth(290, 306, y) + 0 * k)
    q = [fix(grid('Satin', P, np.stack(np.broadcast_arrays(th[None] * 1.5, y / 100), -1), C, part='Chest'))]
    # 前襟：一条门襟、两边金线、三颗金扣，两侧竖着的蕾丝褶
    yy = np.linspace(203, 306, 40)
    fr = lambda x, y, o: torso_at(np.arcsin(np.clip(x / _hw(y), -1, 1) * np.abs(x / _hw(y)) ** .125), y) + np.array([0, 0, o])
    u = np.linspace(-7.2, 7.2, 7)
    Pk = np.stack([[fr(a, b, 1.5 - .02 * a * a) for a in u] for b in yy])
    q.append(fix(grid('Satin', Pk, None, mixc(CREAM, CREAMD, .35 * (np.abs(u) > 6))[None] * np.ones((40, 1, 1)), part='Chest')))
    for x in (-6.6, 6.6):
        q.append(tube('Gold', np.array([fr(x, b, 1.5) for b in yy]), .42, 6, C0=G2, part='Chest'))
    for b in (262, 276, 290):
        p = fr(0, b, 1.6)
        q += [gem(p, 3.4, 3.4, G2, 0, 2.2, 'Gold', 'Chest'), ellipsoid('Gold', p + (0, 0, 1.9), (1.5, 1.5, .9), GOLDL, 5, part='Chest')]
    for s in (-1, 1):
        for x0, w, sc in ((11.0, 7.0, .45),):
            t = np.linspace(0, 1, 90)
            b = 203 + (298 - 203) * t
            ph = t * 2 * np.pi * 12 + x0
            v = np.linspace(0, 1, 6)
            P = np.stack([[fr(s * (x0 - 4 + w * vv + 1.4 * vv * np.sin(p)), bb - 2.5 * vv * np.cos(p), 1.4 + 2.6 * vv * (1 + .8 * np.sin(p)) * sc) for vv in v] for bb, p in zip(b, ph)])
            kk = np.clip(.55 + .45 * np.sin(ph), 0, 1)[:, None] * np.ones(6)
            T = np.stack([np.broadcast_to((t * 2.3)[:, None], kk.shape), np.broadcast_to(.62 + .36 * v[None], kk.shape)], -1)
            m = grid('Lace', P, T, mixc(rgb('e3ccd6'), np.ones(3), kk), part='Chest')
            if m.N[:, 2].mean() < 0:
                m.flip()
            q.append(m)
    return q


def collar():
    """蕾丝立领：两层扇贝边，前面开个小 V；后面两颗金扣。"""
    q = []
    th = np.linspace(-np.pi, np.pi, 289)
    y = np.linspace(HY(201), HY(172.5), 18)[:, None]
    v = np.linspace(0, 1, 18)[:, None]
    f, b, w = H.NF(y), H.NB(y), H.NW(y)
    sc = np.abs(np.sin(8 * th)) ** .6
    fl = 1.2 + 5.5 * (1 - v) ** 2.2 + 4.2 * smooth(.62, 1, v) ** 1.3 + .9 * np.sin(16 * th) * smooth(.6, 1, v)
    yy = y + (sc * 4.2 - 3.4) * smooth(.75, 1, v) - 5.5 * np.exp(-(th / .16) ** 2) * smooth(.45, 1, v)
    P = ring(w + fl, (f - b) / 2 + fl, yy, (f + b) / 2, 2.1, th)
    T = np.stack(np.broadcast_arrays(th[None] / np.pi * 2 + .125, .36 + .60 * v), -1)
    C = mixc(rgb('ead6dd'), np.ones(3), smooth(0, .3, v) * (.75 + .25 * sc))
    q.append(fix(grid('Lace', P, T, C, part='Collar')))
    # 领子底下那圈往外翻的荷叶边
    v = np.linspace(0, 1, 9)[:, None]
    y0 = HY(196)
    f, b, w = H.NF(y0), H.NB(y0), H.NW(y0)
    fl = 4.5 + 9 * v
    P = ring(w + fl, (f - b) / 2 + fl, y0 + 2.2 - 8.0 * v ** 1.4 - 1.6 * sc * v + 1.2 * np.sin(24 * th) * v, (f + b) / 2, 2.1, th)
    q.append(fix(grid('Lace', P, np.stack(np.broadcast_arrays(th[None] / np.pi * 2 + .125, .60 + .37 * v), -1), mixc(rgb('dfcad3'), np.ones(3), smooth(0, .7, v) + 0 * th), part='Collar')))
    for r in (178, 193):
        yb = HY(r)
        q.append(gem((0, 0, 0), 2.7, 2.7, G2, 0, 1.8, 'Gold', 'Collar').xf(rot((0, 1, 0), 180), (0, yb, float(H.NB(yb)) - 3.2 - (3.2 if r > 190 else 0))))
    return q


# ------------------------------------------------ 腰封
CW, CZ = pch([299, 303, 320, 336, 350, 358], [49, 48.5, 45.2, 44.2, 45.2, 47]), 3.0


def corset_at(th, y, o=0.):
    w = CW(y) + o
    return ring(w, CW(y) * .79 + o, HY(y), CZ, 2.2, th)


def corset():
    y = np.linspace(299.5, 358, 26)[:, None]
    th = np.linspace(-np.pi, np.pi, 145)
    P = corset_at(th, y)
    k = .5 + .5 * np.sin(12 * th)
    P = P + unit(P - np.stack([0 * P[..., 0], P[..., 1], 0 * P[..., 2] + CZ], -1)) * (.55 * np.exp(-((np.sin(6 * th)) / .16) ** 2) * smooth(300, 308, y))[..., None]
    c = .74 + .26 * (1 - np.exp(-((np.sin(6 * th)) / .22) ** 2)) * smooth(301, 316, y)
    q = [fix(grid('Sky', P, np.stack(np.broadcast_arrays(th[None] * 45 / 200 + .31, y / 200 + .13), -1), np.stack([c, c * .98, c], -1), part='Waist'))]
    top = np.concatenate([corset_at(th, 299.5, o)[None] for o in (0., -2.5, -6.)])
    q.append(grid('Sky', top, None, np.array([.6, .55, .65]), part='Waist'))
    for r, w in ((299.8, .85), (306.5, .75), (351.5, .75)):
        q.append(tube('Gold', corset_at(th, r, .35), w, 7, up=(0, 1, 0), C0=G2, caps=False, part='Waist'))
    at = lambda x, y, o=.4: corset_at(np.array(np.sign(x) * np.arcsin(min(abs(x) / float(CW(y)), .99) ** 1.1)), y, o)
    nrm = lambda x, y: unit(at(x, y, 3) - at(x, y, 0))

    def pin(m, x, y, o=.4, back=False):
        p, n = at(x, y, o), nrm(x, y)
        m.xf(basis(n), p)
        m.part = 'Waist'
        if back:
            m.P[:, 2] = 2 * CZ - m.P[:, 2]
            m.N[:, 2] *= -1
            m.I = m.I[:, ::-1].copy()
        q.append(m)

    def flat8(r, col):
        k = np.arange(16)
        rr = np.where(k % 4 == 0, r, np.where(k % 4 == 2, r * .62, r * .26))
        a = np.pi / 2 + 2 * np.pi * k / 16
        V = np.concatenate([np.stack([rr * np.cos(a), rr * np.sin(a), 0 * a], 1), [[0, 0, r * .24]]])
        m = Mesh('Gold', V, np.stack([k, (k + 1) % 16, 0 * k + 16], 1), None, col).flat()
        m.C = np.repeat(np.where((np.arange(16) % 2 == 0)[:, None], mixc(col, GOLDL, .7), mixc(col, GOLDD, .30)), 3, 0)
        return m
    # 正面两排八角星，小珠子竖着串起来；背面门襟三颗扣，两边几颗星
    for x in (-11.5, 11.5):
        for r in (317, 338):
            pin(flat8(8.8, G2), x, r)
        for r in (308.6, 326.4, 328.6, 347):
            pin(ellipsoid('Gold', (0, 0, .5), (1.05, 1.3, .9), GOLDL, 4), x, r)
    for x, r, s in ((29, 314, 4.6), (29, 337, 5.4), (39, 326, 3.8)):
        for sg in (-1, 1):
            pin(flat8(s, G2), sg * x, r)
    u = np.linspace(-5.4, 5.4, 7)
    yy = np.linspace(300, 357.5, 20)
    Pk = np.stack([[at(a, b, 1.6 if abs(a) < 5.3 else .2) for a in u] for b in yy])
    Pk[..., 2] = 2 * CZ - Pk[..., 2]
    m = grid('Sky', Pk, np.stack(np.meshgrid(u / 200, yy / 200), -1), np.array([.86, .82, .9]), part='Waist')
    q.append(m if m.N[:, 2].mean() < 0 else m.flip())
    for r in (309, 328, 347):
        pin(gem((0, 0, 0), 2.9, 2.9, G2, 0, 2.0, 'Gold'), 0, r, 1.6, True)
    for x, r, s in ((20, 315, 7), (20, 339, 5.5), (33, 319, 4), (34, 340, 5)):
        for sg in (-1, 1):
            pin(flat8(s, G2), sg * x, r, .4, True)
    return q


# ------------------------------------------------ 领口大蝴蝶结
def big_bow():
    q = []
    o = np.array([0, HY(220.), float(_zc(222) + _hd(222)) + 7.5])
    b = bow(97, 40, BERRY, BERRYD, light=BERRYL, knot=True, depth=11, folds=6, part='Chest', n=40, k=25, droop=.03)
    # 两条尾巴：外角、内尖照图量
    for s in (-1, 1):
        t = np.linspace(0, 1, 30)[:, None]
        outer = spline([(-3, 2), (-16, -9), (-33, -25), (-49, -41)], 30)
        inner = spline([(2, -3), (-4, -22), (-12, -48), (-21, -74)], 30)
        u = np.linspace(0, 1, 17)[None]
        XY = outer[:, None] * (1 - u[..., None]) + inner[:, None] * u[..., None]
        XY[..., 1] += 6.0 * np.sin(np.pi * u) * t ** 6 * 1.0
        fd = np.sin(u * np.pi * 3.2 + 2.0 * t + .6)
        z = 1.5 + 4.2 * np.sin(np.pi * np.clip(t * 1.05, 0, 1)) + 1.5 * fd * (.35 + .65 * t) - 3.0 * t
        yr = 220 - XY[..., 1]
        zf = _zc(yr) + _hd(yr) * np.clip(1 - np.abs(XY[..., 0] / _hw(yr)) ** 2.25, 0, 1) ** (1 / 2.25)
        P = np.stack([-s * XY[..., 0], XY[..., 1], zf - o[2] + 7.0 + 4.5 * smooth(262, 284, yr) + .60 * z], -1)
        C = mixc(BERRY, BERRYD, np.clip(.85 * (1 - smooth(0, .4, t)) + .40 * np.clip(-fd, 0, 1), 0, 1))
        C = mixc(C, BERRYL, np.clip(.42 * np.clip(fd, 0, 1) * smooth(.1, .5, t) + .75 * (smooth(.93, 1, u) + smooth(.93, 1, 1 - u)) * t + .75 * smooth(.95, 1, t), 0, .85))
        m = grid('Satin', P, None, C, part='Chest')
        if m.N[:, 2].mean() < 0:
            m.flip()
        b.append(m)
        # 金线卷草
        tr = cKDTree(P[..., :2].reshape(-1, 2))
        lay = lambda c, h=.5: np.c_[c, P.reshape(-1, 3)[tr.query(c)[1], 2] + h]
        for path in ([(-20, -66), (-23, -55), (-28, -48), (-35, -45)], [(-23, -55), (-20, -46), (-25, -38)], [(-28, -47), (-33, -51), (-30, -55)], [(-35, -45), (-33, -38), (-27, -36)]):
            c = spline(np.array(path, float) * (-s if False else 1), 26)
            c[:, 0] *= -s
            b.append(tube('Gold', lay(c), np.linspace(.75, .3, 26), 6, C0=G2, part='Chest'))
        for x, y, a, l in ((-22, -58, 40, 7), (-22, -52, -50, 6.5), (-31, -45, 20, 7.5), (-33, -46, 110, 6), (-23, -42, 30, 6), (-29, -50, 150, 6), (-31, -38, 40, 6)):
            for g in leaf(l, l * .42, LEAF, .15, .08, mat='Gold', part='Chest'):
                g.xf(rot((0, 0, 1), a if s > 0 else -a), lay(np.array([[x * -s, y]], float), .6)[0])
                b.append(g)
    # 胸针
    z = 10.5
    b.append(gem((0, 1, z), 8.0, 10.8, AMY, 11, 4.5, part='Chest'))
    a = np.linspace(0, 2 * np.pi, 61)
    for r, w in ((0, 1.15), (3.0, .6)):
        b.append(tube('Gold', np.stack([(8.2 + r) * np.cos(a), 1 + (11.0 + r) * np.sin(a), np.full(61, z - .2 - r * .35)], 1), w, 8, C0=G2, caps=False, part='Chest'))
    for t in np.linspace(0, 2 * np.pi, 17)[:-1]:
        c = np.array([10.4 * np.cos(t), 1 + 13.2 * np.sin(t), z - 1])
        lp = np.linspace(0, 2 * np.pi, 13)
        b.append(tube('Gold', c + np.stack([2.0 * np.cos(lp), 2.0 * np.sin(lp), 0 * lp], 1), .62, 5, C0=G2, caps=False, part='Chest'))
        b.append(ellipsoid('Gold', c + (0, 0, .4), (.95, .95, .95), GOLDL, 4, part='Chest'))
    b.append(gem((0, 1, z - 1.6), 10.5, 13.4, mixc(GOLD, GOLDD, .35), 0, 1.4, 'Gold', 'Chest'))
    for m in pendant((0, -13.5, z - .5), 2.0, 1.6, 8.6, 17, part='Chest'):
        b.append(m)
    for m in b:
        if m.P[:, 1].max() > -25 or np.abs(m.P[:, 0]).max() > 46:       # 蝴蝶结顺着胸口往两边弯，不是一块平板
            m.P[:, 2] -= .0075 * m.P[:, 0] ** 2 * smooth(-60, -20, m.P[:, 1])
            m.wrapN = None
        m.xf(rot((1, 0, 0), 4), o)
    return b


# ------------------------------------------------ 袖子（她的左臂，x > 0；右臂镜像）
A0, BAND, CUFF, CEND = np.array([45., HY(214), 0]), np.array([94., HY(281), -2]), np.array([170., HY(432), 3]), np.array([188., HY(463), 7])


def sleeve(C, R, n, folds, col, ph=0., sag=None, seg=96, gather=(1., 1.), arm=0., mat='Gauze', part='Sleeve', lap=.0):
    """沿曲线的鼓袖：R(t) 半径，folds 褶数，两头收褶，sag 往下坠多少。"""
    c = spline(C, n)
    t = np.linspace(0, 1, n)
    tt, a, b = frames(c, up=(0, 0, 1))                             # a 在正面图平面里，b 朝前后
    th = np.linspace(0, 2 * np.pi, seg + 1)
    r = R(t)[:, None]
    ends = gather[0] * np.exp(-(t / .16) ** 2) + gather[1] * np.exp(-((1 - t) / .16) ** 2)
    w = np.sin(folds * th + ph + 1.3 * np.sin(2 * th)) * (.6 + .4 * np.sin(3 * th + ph))
    big = np.sin(5 * th[None] + 4 * t[:, None] + ph) * .5 + np.sin(3 * th[None] - 5 * t[:, None] + 2 * ph) * .5
    rr = r * (1 + .10 * ends[:, None] * w + .035 * big * np.sin(np.pi * t)[:, None])
    d = np.cos(th)[None, :, None] * a[:, None] + np.sin(th)[None, :, None] * b[:, None]
    P = c[:, None] + rr[..., None] * d
    if sag is not None:
        P = P + np.array([-.55, -1., 0]) * (sag(t)[:, None] * np.clip(-d[..., 1] * .9 - d[..., 0] * .5, 0, 1) ** 1.2)[..., None]
    k = np.clip(.5 + .5 * w, 0, 1)
    st = np.sin(9 * th[None] + 5 * t[:, None] + 1.6 * np.sin(2 * th[None] + 3 * t[:, None]) + ph) * .5 + .5
    sh = np.clip(ends[:, None] * (1 - k) * .85 + .55 * np.clip(-big, 0, 1) + .08 * (1 - np.abs(big)) + .55 * st ** 6, 0, 1)
    C1 = mixc(col[0], col[1], sh)
    if arm:                                                        # 纱底下透出来的手臂
        C1 = mixc(C1, rgb('f0c8c8'), arm * np.interp(t, [0, .25, .6, .9, 1], [.9, 1, .75, .45, .2])[:, None] * np.abs(np.sin(th + .25))[None] ** 2.2)
    m = grid(mat, P, np.stack(np.broadcast_arrays(th[None] / 2, t[:, None] * 2), -1), C1, part=part)
    m.wrapN = None
    if (m.N * (m.P - np.repeat(c, seg + 1, 0))).sum(1).mean() < 0:
        m.flip()
    return m, P, c


def frill(c, d, r0, r1, L, scal, waves, T0=.45, col=(rgb('dfcad5'), rgb('ffffff')), part='Sleeve', tilt=0., nv=12, nu=216, ph=0.):
    """套在胳膊上的蕾丝喇叭边：从 c 沿 d 张开。"""
    d = unit(np.asarray(d, float))
    x = unit(np.cross(d, (0, 0, 1.)))
    z = np.cross(x, d)
    th = np.linspace(0, 2 * np.pi, nu + 1)
    v = np.linspace(0, 1, nv)[:, None]
    sc = np.abs(np.sin(scal * th / 2)) ** .55
    r = r0 + (r1 - r0) * v ** 1.2 + 1.3 * np.sin(waves * th + ph) * v
    l = L * v * (1 + .10 * np.sin(waves * th + ph + 1)) - 3.6 * (1 - sc) * v ** 3
    P = np.asarray(c, float) + (r * np.cos(th))[..., None] * x + (r * np.sin(th))[..., None] * z + (l + tilt * np.cos(th) * v)[..., None] * d
    T = np.stack(np.broadcast_arrays(th[None] * scal / (2 * np.pi) / 4 + .125, T0 + (.985 - T0) * v), -1)
    C = mixc(col[0], col[1], np.clip(smooth(0, .5, v) * (.7 + .3 * np.sin(waves * th + ph)), 0, 1))
    m = grid('Lace', P, T, C, part=part)
    if (m.N * (m.P - (np.asarray(c) + d * L / 2))).sum(1).mean() < 0:
        m.flip()
    edge = P[-1]
    return m, edge


def surf(m, side=1):
    """袖子表面的查找：正面图上的 (x, 高) → 前面（side=-1 后面）那层的点和法线。"""
    f = m.N[:, 2] * side > .12
    t = cKDTree(m.P[f][:, :2])

    def g(xy, off=0.):
        xy = np.atleast_2d(np.asarray(xy, float))
        dd, i = t.query(xy, k=6)
        w = 1 / (dd + .3)
        w /= w.sum(1, keepdims=True)
        P = (m.P[f][i] * w[..., None]).sum(1)
        N = unit((m.N[f][i] * w[..., None]).sum(1))
        P[:, :2] = xy
        return P + N * off, N
    return g


def drape(ms, at, spin, ff, side, off=.6, s=1.):
    """把平放的小件（XY 平面，朝 +Z）贴到袖子上：每个顶点各自找布面。"""
    R = rot((0, 0, 1), spin)
    for m in ms:
        L = m.P @ R.T * s
        P, N = ff(L[:, :2] + np.asarray(at, float))
        m.P = P + N * (L[:, 2:3] + off)
        if side < 0:
            m.I = m.I[:, ::-1].copy()
        m.wrapN = None
        m.N = kit_normals(m)
    return ms


def kit_normals(m):
    n = np.zeros_like(m.P)
    a, b, c = (m.P[m.I[:, i]] for i in range(3))
    f = np.cross(b - a, c - a)
    for i in range(3):
        np.add.at(n, m.I[:, i], f)
    return unit(n)


def arm():
    W = (rgb('fdf6f8'), rgb('cdb6d0'))
    q = []
    puff, P1, _ = sleeve([A0, (62, HY(223), 0), (80, HY(250), -1), BAND], pch([0, .10, .30, .60, .85, 1], [19, 25, 32, 35.5, 29.5, 18.5]), 46, 13, W, ph=.5, sag=lambda t: 5 * np.exp(-((t - .72) / .2) ** 2), gather=(1.2, 1.2), part='UpperArm')
    q.append(puff)
    lo, P2, c2 = sleeve([BAND + (1, 2, 0), (109, HY(312), -3), (133, HY(360), -1), (155, HY(402), 1), CUFF], pch([0, .18, .45, .72, .88, 1], [17.5, 21, 28.5, 35.5, 32, 12.8]), 72, 12, W, ph=2.1,
                        sag=lambda t: 15 * np.exp(-((t - .86) / .16) ** 2), gather=(.8, 1.3), arm=.80, part='LowerArm')
    q.append(lo)
    d1 = unit(CUFF - BAND)
    # 袖箍：金带 + 蕾丝荷叶边 + 金花结
    m, e = frill(BAND, d1 + (.05, 0, 0), 18.8, 29, 25, 11, 6, .50, part='UpperArm', ph=1.)
    q += [m, tube('Gold', e, .5, 5, C0=G2, caps=False, part='UpperArm')]
    a = np.linspace(0, 2 * np.pi, 61)
    x = unit(np.cross(d1, (0, 0, 1.)))
    z = np.cross(x, d1)
    band = lambda c, r, zf=1.0: np.asarray(c) + r * np.cos(a)[:, None] * x + r * zf * np.sin(a)[:, None] * z
    for o, w in ((-1.6, 1.15), (1.6, 1.15)):
        q.append(tube('Gold', band(BAND + d1 * o, 19.6), w, 7, up=d1, C0=G2, caps=False, part='UpperArm'))
    # 金花结：结压在袖箍上，百合叶顺着泡泡袖往上长
    for fz in (1, -1):
        o = BAND + (0, 0, fz * 20.8)
        g = bow(21, 10, G2, GOLDD, light=GOLDL, knot=False, depth=2.6, mat='Gold', n=14, k=7, tails=[(-8, -17, 3.4), (6.5, -19, 3.4)])
        g += [ellipsoid('Gold', (0, 0, 2.2), (2.7, 3.2, 2.2), GOLDL, 7)]
        for f in g:
            f.part = 'UpperArm'
            q.append(f.xf(basis((.18, .12, fz * 1.0)), o))
        ff = surf(puff, fz)
        sp = -28
        up = np.array([np.sin(np.radians(28)), np.cos(np.radians(28))])
        rt = np.array([up[1], -up[0]])
        for x, y, a, l in ((0, 15, 0, 15), (0, 5, 0, 13), (-3, 5, 36, 14), (3, 5, -36, 14), (-6, 3, 68, 11), (6, 3, -68, 11), (-1.5, 13, 30, 9), (1.5, 13, -30, 9)):
            for f in drape(leaf(l, l * .36, LEAF, .16, .05, mat='Gold', part='UpperArm'), BAND[:2] + rt * x + up * y, sp + a, ff, fz):
                q.append(f)
    # 肩头一圈蕾丝
    m, e = frill(A0 + (7, -1, 0), (.90, -.42, 0), 21.5, 28.5, 6, 14, 11, .62, part='Chest')
    q.append(m)
    # 喇叭袖口：两圈金边、椭圆紫宝石
    d2 = unit(CEND - CUFF)
    x2 = unit(np.cross(d2, (0, 0, 1.)))
    z2 = np.cross(x2, d2)
    ea = np.linspace(0, 2 * np.pi, 97)
    v = np.linspace(0, 1, 14)[:, None]
    L = 38
    sc = np.abs(np.sin(4 * ea)) ** .6
    r = 14.6 + 8.6 * v ** 1.7
    l = L * v - 4.0 * (1 - sc) * v ** 4
    zf = .86
    P = CUFF - d2 * 2 + (r * np.cos(ea))[..., None] * x2 + (zf * r * np.sin(ea))[..., None] * z2 + (l + 0 * ea)[..., None] * d2
    C = mixc(rgb('fffaf6'), rgb('e2cdd6'), .30 * smooth(.55, 0, v) if False else .30 * (1 - smooth(0, .5, v)) + .12 * np.sin(ea * 5) ** 2)
    m = grid('Satin', P, None, C, part='Cuff')
    if (m.N * (m.P - (CUFF + d2 * 15))).sum(1).mean() < 0:
        m.flip()
    q.append(m)
    # 里衬
    m = m.copy().flip()
    m.P -= .8 * -m.N
    m.C = m.C * np.array([.80, .68, .76])
    q.append(m)
    lp = lambda t, o: CUFF - d2 * 2 + ((14.6 + 8.6 * t ** 1.7 + o) * np.cos(ea))[:, None] * x2 + (zf * (14.6 + 8.6 * t ** 1.7 + o) * np.sin(ea))[:, None] * z2
    q += [tube('Gold', lp(0, .6) + d2 * .5, 1.35, 8, up=d2, C0=G2, caps=False, part='Cuff'), tube('Gold', lp(.06, .4) + d2 * 3.6, .6, 6, up=d2, C0=G2, caps=False, part='Cuff'),
          tube('Gold', P[-1], .75, 6, C0=G2, caps=False, part='Cuff')]
    zz = 30 - 6.5 * np.abs(np.sin(2 * ea)) ** .7
    q.append(tube('Gold', CUFF - d2 * 2 + ((14.6 + 8.6 * (zz / L) ** 1.7 + .4) * np.cos(ea))[:, None] * x2 + (zf * (14.6 + 8.6 * (zz / L) ** 1.7 + .4) * np.sin(ea))[:, None] * z2 + zz[:, None] * d2, .62, 6, C0=G2, caps=False, part='Cuff'))
    # 紫宝石镶在手背那侧
    n = unit(np.array([.62, .46, .62]))
    n = unit(n - d2 * (n @ d2))
    o = CUFF + d2 * 9 + n * 15.4
    g = [gem((0, 0, 0), 3.4, 4.6, AMY, 9, 2.2), gem((0, 0, -.7), 4.6, 5.8, G2, 0, .9, 'Gold')]
    la = np.linspace(0, 2 * np.pi, 33)
    g.append(tube('Gold', np.stack([3.7 * np.cos(la), 4.9 * np.sin(la), 0 * la + .1], 1), .6, 6, C0=G2, caps=False))
    for f in g:
        f.part = 'Cuff'
        q.append(f.xf(basis(n, up=-d2), o))
    # 袖子刺绣：金枝 + 两朵樱花，前后都有
    for fz in (1, -1):
        ff = surf(lo, fz)
        c = spline([(172, HY(426)), (170, HY(408)), (160, HY(396)), (142, HY(392)), (124, HY(383)), (111, HY(368)), (106, HY(350))], 70)
        Pv, Nv = ff(c, .8)
        q.append(tube('Gold', Pv, np.linspace(1.15, .45, 70), 6, C0=G2, part='LowerArm'))
        for tt, sd, l in ((.03, 1, 13), (.09, -1, 14), (.17, 1, 14), (.25, -1, 12), (.33, 1, 10), (.62, 1, 11), (.70, -1, 12), (.79, 1, 12), (.87, -1, 11), (.94, 1, 9), (.99, 0, 11)):
            i = int(tt * 68) + 1
            dd = c[min(i + 1, 69)] - c[i - 1]
            q += drape(leaf(l, l * .46, LEAF, .18, .12, mat='Gold', part='LowerArm'), c[i], np.degrees(np.arctan2(dd[1], dd[0])) - 90 + sd * 46, ff, fz)
        for k, (cx, cy, r, sd) in enumerate(((152, 395, 13.5, 11), (125, 386, 13, 12))):
            q += drape(sakura((0, 0, 0), r, seed=sd, n=6, m=6, part='LowerArm'), (cx, HY(cy)), 20 + 40 * k, ff, fz, off=1.6)
    return q


# ------------------------------------------------ 腰带、蝴蝶、飘带、金链
def ribbon(c, N, w, roll, part, th=.45, C=(SASH, SASHD, SASHL), v=13, seed=0):
    """一条扁缎带：正面亮、背面深，靠翻转角一宽一窄。roll 每点翻转角（度）。"""
    n = len(c)
    t = unit(np.gradient(c, axis=0))
    b = unit(N - t * (N * t).sum(1, keepdims=True))
    a = np.cross(b, t)
    r = np.radians(np.broadcast_to(roll, (n,)))[:, None]
    a, b = a * np.cos(r) + b * np.sin(r), b * np.cos(r) - a * np.sin(r)
    u = np.linspace(-1, 1, v)
    w = np.broadcast_to(w, (n,))
    s = np.linspace(0, 1, n)
    f = np.sin(u[None] * 4.2 + s[:, None] * 13 + seed) * (.55 + .45 * np.sin(s * 23 + seed))[:, None]
    P = c[:, None] + a[:, None] * (w[:, None] * u[None] / 2)[..., None] + b[:, None] * (.06 * w[:, None] * f)[..., None]
    fr = np.sin(r)                                                  # 翻过去的那段：一边进暗，一边迎光
    C1 = mixc(C[0], C[1], np.clip(.60 * np.clip(-f, 0, 1) ** .8 + .85 * np.clip(-fr, 0, 1) ** 1.3, 0, 1))
    C1 = mixc(C1, C[2], np.clip(.55 * np.clip(f, 0, 1) ** 1.5 + .65 * np.clip(fr, 0, 1) ** 1.3 + .85 * smooth(.88, .97, np.abs(u))[None], 0, .9))
    m = grid('Satin', P, None, C1, part=part)
    if (m.N * np.repeat(b, v, 0)).sum(1).mean() < 0:
        m.flip()
    k = m.copy().flip()
    k.P += np.repeat(-b, v, 0) * th
    k.C = mixc(k.C, C[1], .55)
    return [m, k]


def butterfly(W, body=True, part='Waist'):
    """腰上的紫蝴蝶扣：07 图左下。局部坐标以身子为中心。"""
    s = W / 206.
    o = np.array([208., 728.])
    T = lambda p: (np.array(p, float) - o) * (s, -s)
    FW = [(212, 712), (196, 690), (172, 671), (140, 661), (112, 661), (117, 688), (131, 716), (150, 737), (180, 742), (204, 733)]
    HW = [(206, 736), (178, 742), (150, 754), (139, 774), (144, 792), (166, 795), (188, 783), (204, 762)]
    q = []
    for out, root, veins, c in ((FW, (205, 722), [[(165, 690), (125, 672)], [(165, 705), (128, 696)], [(168, 720), (140, 722)]], (rgb('8c5fd6'), rgb('c79bf2'), rgb('e6b4f6'))),
                                (HW, (202, 744), [[(172, 757), (146, 772)], [(182, 765), (162, 788)]], (rgb('a572e4'), rgb('d69af4'), rgb('f7b9ee')))):
        for sg in (-1, 1):
            from skirt import _wing
            P3 = lambda c, h: np.stack([-sg * c[:, 0], -c[:, 1], np.asarray(h) + 0 * c[:, 0] + .16 * np.abs(c[:, 0])], 1)
            y = lambda p: np.array(p, float) @ np.diag([1., 1.]) - o
            w = _wing(P3, y(out) * s, y([root])[0] * s, [y(v) * s for v in veins], 0., c, W * .024, h=W / 36, vein=W / 58)
            for m in w:
                m.part = part
            q += w
    for m in q:                                                    # 朝 +Z
        if m.mat == 'Wing' and m.N[:, 2].mean() < 0:
            m.flip()
    back = [m.copy().flip() for m in q if m.mat == 'Wing']
    for m in back:
        m.P[:, 2] -= .5
    q += back
    if body:
        q += [gem((0, 0, 2.0), W * .055, W * .115, AMY, 8, W * .06, part=part), gem((0, 0, 1.2), W * .078, W * .145, G2, 0, W * .03, 'Gold', part), ellipsoid('Gold', (0, W * .16, 1.8), (W * .032,) * 3, GOLDL, 5, part=part)]
    return q


BC = (-29., 351.)                                                  # 蝴蝶的位置（x, 行）


def skirt_pt(x, y, lift):
    """正面图 (x, 行) → 裙面外 lift 的点和法线；超出裙子轮廓就贴着侧面往下垂。"""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    a = AX(y) + lift
    s = np.clip(x / a, -.93, .93)
    th = np.arcsin(s)
    P = np.stack([x, HY(y), ZC + a * DP(y) * np.cos(th)], -1)
    N = unit(np.stack([np.sin(th), .25 + 0 * th, np.cos(th)], -1))
    return P, N


def sash():
    q = []
    th = np.linspace(-np.pi, np.pi, 181)
    yc = 359 + 7.5 * np.sin(th)
    v = np.linspace(-1, 1, 15)[:, None]
    f = np.sin(v * 5 + 1.2 * np.sin(2 * th) + th)
    y = yc + v * (9.0 + 1.0 * np.sin(3 * th))
    P = ring(np.maximum(CW(np.minimum(y, 358)), AX(y)) + 3.6 + 1.1 * f + 1.5 * (1 - v ** 2), (np.maximum(CW(np.minimum(y, 358)), AX(y))) * .80 + 3.6 + 1.1 * f + 1.5 * (1 - v ** 2), HY(y), CZ, 2.15, th)
    C = mixc(mixc(SASH, SASHD, .55 * np.clip(-f, 0, 1) + .25 * smooth(.75, 1, v)), SASHL, np.clip(.6 * np.clip(f, 0, 1) + .5 * (smooth(.9, 1, np.abs(v))), 0, .85))
    q.append(fix(grid('Satin', P, None, C, part='Waist')))
    # 背后的蝴蝶结环，藏在蝴蝶后面
    n = unit(np.array([-.48, .06, .87]))
    o = np.array([BC[0] - 4, HY(BC[1]), ZC + 34.])
    b = bow(74, 31, SASH, SASHD, light=SASHL, knot=True, depth=9, folds=5, part='Waist', n=34, k=21, droop=.10, seed=4)
    for m in b:
        q.append(m.xf(basis(n) @ rot((0, 0, 1), 9), o))
    for m in butterfly(60):
        q.append(m.xf(basis(n) @ rot((0, 0, 1), -4), o + n * 13))
    # 两条长飘带：04 图里的走向
    A = [(330, 332), (342, 366), (346, 398), (330, 436), (302, 482), (290, 528), (244, 568), (182, 598), (122, 638), (84, 690), (72, 742), (84, 796), (103, 840), (108, 884), (104, 926)]
    B = [(322, 330), (308, 366), (280, 424), (284, 466), (236, 494), (184, 520), (166, 560), (186, 596), (158, 636), (112, 682), (86, 738), (90, 800), (78, 850), (86, 895), (102, 927)]
    for k, (p, r, l) in enumerate(((A, [0, 8, 30, -58, -20, 40, 72, 10, -55, -70, 0, 60, 70, -10, 0], 27), (B, [0, -10, -55, 5, 58, 30, -35, -72, 5, 62, 20, -60, -70, 10, 0], 23))):
        x, y = PX(*np.array(p, float).T)
        c = spline(np.stack([x, y], 1), 110)
        s = np.linspace(0, 1, 110)
        P, N = skirt_pt(c[:, 0], c[:, 1], np.interp(s, [0, .1, .3, 1], [13, 15, 26 - 6 * k, 26 - 6 * k]))
        free = smooth(618, 660, c[:, 1])                           # 裙边以下自由垂
        P[:, 2] = P[:, 2] * (1 - free) + (30 + 9 * np.sin(s * 14 + k)) * free
        P = np.stack([np.convolve(np.pad(P[:, i], 4, 'edge'), np.ones(9) / 9, 'valid') for i in range(3)], 1)
        rr = spline(np.array(r, float)[:, None], 110, )[:, 0] if False else np.interp(s, np.linspace(0, 1, len(r)), r)
        rr = np.convolve(np.pad(rr, 6, 'edge'), np.ones(13) / 13, 'valid')
        w = l * np.interp(s, [0, .08, .85, .97, 1], [.55, 1, 1, .5, .16])
        q += ribbon(P, N, w, rr, 'Ribbon', seed=k * 2)
        end = P[-1]
    q += pendant(end + (0, 1, 0), 3, 7.5, 14, 33, face=(-.5, 0, .87), part='Ribbon')
    # 金星扣和两道金链
    st, sn = skirt_pt(42., 366., 10)
    for r, dy in ((8.0, 0), (6.0, -14)):
        q.append(star((0, 0, 0), r, 5, .45, 3.0, G2, part='Waist').xf(basis(sn), st + (dy * -.12, dy, 0) + sn * 1.5))
    x0, y0, x1, y1 = -19., 380., 41., 370.
    for low in (398., 418.):
        t = np.linspace(0, 1, 60)
        x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t + (low - (y0 + y1) / 2) * (1 - (2 * t - 1) ** 2)
        P, N = skirt_pt(x, y, 9)
        q += chain(P, N, 'Skirt')
    for x, y, l in ((-22., 379., 14), (47., 382., 36), (51., 384., 24)):
        P, N = skirt_pt(np.full(12, x) + np.linspace(0, .06 * l, 12) * (x > 0), np.linspace(y, y + l, 12), 10)
        q += chain(P, N, 'Skirt', 3.6)
        q += pendant(P[-1], 1.5, 4.2, 8, 17, face=N[-1])
    P, N = skirt_pt(np.linspace(-78, -86, 24), np.linspace(446, 488, 24), 15)
    q += chain(P, N, 'Skirt', 4.5) + pendant(P[-1], 2, 5.2, 9, 19, face=N[-1])
    return q


def chain(P, N, part, gap=3.0):
    """珠链：细金线上串椭圆珠。"""
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    n = max(int(L[-1] / gap), 2)
    c = np.stack([np.interp(np.linspace(0, L[-1], n), L, P[:, i]) for i in range(3)], 1)
    q = [tube('Gold', c, .45, 5, C0=G2, part=part)]
    d = unit(np.gradient(c, axis=0))
    for i in range(n):
        k = 1.25 if i % 3 == 0 else .95
        e = ellipsoid('Gold', (0, 0, 0), (1.0 * k, 1.35 * k, 1.0 * k), GOLDL if i % 3 == 0 else G2, 4, part=part)
        q.append(e.xf(basis((d[i][2], 0, 1) if abs(d[i][1]) > .9 else np.cross(d[i], (0, 1, 0)), up=d[i]), c[i]))
    return q


# ------------------------------------------------ 发饰（她的右边，x < 0）
def bud(L, col=(SAKL, SAK, SAKD)):
    """花苞：三片裹着的花瓣 + 花萼 + 小梗。根在原点，朝 +Y。"""
    q = []
    for i in range(4):
        v, u = np.meshgrid(np.linspace(0, 1, 9), np.linspace(-1, 1, 7), indexing='ij')
        r = L * .27 * np.sin(np.pi * np.clip(v * .93 + .05, 0, 1)) ** .75
        a = u * 1.15 + i * np.pi / 2 + v * .7
        P = np.stack([r * np.sin(a) * (1 + .03 * i), v * L, r * np.cos(a) * (1 + .03 * i)], -1)
        C = mixc(mixc(col[2], col[1], smooth(0, .5, v)), col[0], .6 * smooth(.4, 1, v))
        C = mixc(C, col[2], .7 * smooth(.8, 1, np.abs(u)))
        q.append(fix(grid('Petal', P, None, C, part='Hairpin')))
    q.append(ellipsoid('Petal', (0, L * .06, 0), (L * .17, L * .17, L * .17), rgb('a08a58'), 6, part='Hairpin'))
    for a in (0, 120, 240):
        for m in leaf(L * .42, L * .16, (rgb('c9b87a'), rgb('8d7d4a')), .2, -.25, part='Hairpin'):
            m.P[:, 2] += L * .15
            q.append(m.xf(rot((0, 1, 0), a)))
    return q


def hairpin():
    from skirt import _wing
    s = .205
    o = np.array([412., 230.])
    X = lambda x, y, z=0.: np.array([(x - o[0]) * s, -(y - o[1]) * s, z])
    q = []
    gold = mixc(GOLD, GOLDL, .3)
    # 镂空大翅膀 ×2 + 小下翅
    LW = [(430, 160), (420, 120), (392, 82), (352, 48), (300, 24), (252, 22), (240, 42), (262, 88), (284, 124), (300, 158), (340, 176), (390, 176)]
    RW = [(432, 150), (436, 100), (456, 58), (492, 24), (536, 12), (547, 28), (540, 62), (520, 98), (486, 134), (452, 156)]
    DW = [(400, 176), (360, 178), (322, 196), (302, 228), (308, 262), (336, 278), (366, 264), (390, 226)]
    cols = (rgb('e8d4f4'), rgb('c79ce4'), rgb('9d6cc8'))
    for out, root, veins, tilt, z in ((LW, (424, 152), [[(360, 92), (262, 36)], [(360, 110), (278, 74)], [(360, 128), (292, 108)], [(364, 148), (306, 142)], [(372, 164), (330, 168)]], (16, 12), 0.),
                                      (RW, (438, 144), [[(462, 90), (528, 24)], [(474, 100), (534, 50)], [(480, 116), (524, 84)]], (-20, 14), 1.), (DW, (394, 184), [[(352, 196), (312, 226)], [(360, 214), (318, 256)], [(372, 226), (348, 270)]], (12, -8), 0.)):
        P3 = lambda c, h: np.stack([c[:, 0] * s, -c[:, 1] * s, z + np.asarray(h) + 0 * c[:, 0]], 1)
        g = _wing(P3, np.array(out, float) - o, np.array(root, float) - o, [np.array(v, float) - o for v in veins], 0., cols, 1.35, h=9., vein=1.15)
        for m in g:
            if m.mat == 'Wing' and m.N[:, 2].mean() < 0:
                m.flip()
        k = [m.copy().flip() for m in g if m.mat == 'Wing']
        for m in k:
            m.P[:, 2] -= .4
        R = rot((0, 1, 0), tilt[0]) @ rot((1, 0, 0), tilt[1])
        c = X(*root, z)
        for m in g + k:
            m.P = (m.P - c) @ R.T + c
            m.N = m.N @ R.T
            m.part = 'Hairpin'
            q.append(m)
    # 花、叶、花苞、小枝
    for x, y, r, z, sd, tx, ty in ((412, 230, 80, 7, 21, 0, 0), (487, 153, 68, 4, 22, 14, -10), (296, 218, 54, 1.5, 23, -22, 4)):
        for m in sakura((0, 0, 0), r * s, seed=sd, part='Hairpin', n=9, m=9):
            q.append(m.xf(rot((0, 1, 0), tx) @ rot((1, 0, 0), ty) @ rot((0, 0, 1), sd * 31), X(x, y, z)))
    for x, y, a, l in ((372, 288, 150, 62), (440, 295, 195, 62), (520, 225, 235, 52), (540, 185, 262, 50), (530, 122, 300, 48), (478, 262, 220, 50), (350, 262, 130, 45), (455, 205, 250, 40)):
        for m in leaf(l * s, l * s * .5, (rgb('b8a86c'), rgb('6e6a44')), .22, .15, part='Hairpin'):
            q.append(m.xf(rot((0, 0, 1), a), X(x, y, .5)))
    for x, y, a, l in ((248, 194, 78, 56), (170, 280, 105, 56), (300, 282, 98, 58), (505, 215, 238, 50), (530, 118, 308, 46), (366, 290, 178, 58), (232, 252, 135, 30)):
        for m in bud(l * s):
            q.append(m.xf(rot((0, 0, 1), a) @ rot((1, 0, 0), 14), X(x, y, 2.5)))
    for p in ([(320, 225), (275, 210), (246, 194)], [(320, 228), (240, 246), (172, 280)], [(340, 262), (310, 276), (298, 282)], [(250, 243), (236, 248), (230, 254)]):
        q.append(tube('Gold', np.array([X(*a, 1.0) for a in p]), .55, 6, C0=rgb('b59655'), part='Hairpin'))
    # 垂链：环、星、水晶
    la = np.linspace(0, 2 * np.pi, 21)
    for y, r in ((318, 13), (346, 11), (452, 12)):
        c = X(397, y, 3)
        q.append(tube('Gold', c + np.stack([r * s * .8 * np.cos(la), r * s * np.sin(la), 0 * la], 1), .62, 6, C0=G2, caps=False, part='Dangle'))
    q.append(star(X(397, 400, 3), 41 * s, 5, .45, 2.2, G2, part='Dangle'))
    q.append(crystal(X(397, 462, 3), 58 * s, 106 * s, part='Dangle'))
    e = np.array([X(397, 458, 3), X(428, 500, 3), X(397, 571, 3), X(366, 500, 3), X(397, 458, 3)])
    q.append(tube('Gold', e, .6, 6, C0=G2, caps=False, part='Dangle'))
    n = unit(np.array([-.70, .13, .70]))
    for m in q:
        m.xf(basis(n), PIN)
    return q


PIN = np.array([-77., 929., 8.])


def build():
    a = arm()
    return blouse() + collar() + corset() + big_bow() + a + [mirror(m) for m in a] + sash() + hairpin()
