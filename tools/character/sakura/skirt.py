"""裙子：照 04-Dress.png。前后、左右基本对称：先做前半边，再翻到后面。
行号用 02 图的（腰封下沿 357、最外层尖 626、蕾丝边 664），θ 从正前方起，往她左手边为正。"""
import numpy as np

from kit import Mesh, ellipsoid, frames, grid, mixc, pch, rgb, rng, rot, smooth, spline, tube, unit
from trim import AMY, GOLD, GOLDD, GOLDL, SAK, SAKD, SAKL, crystal, gem, leaf, sakura, star

HY = lambda y: 1006. - np.asarray(y, float)
ZC = 3.0
AX = pch([340, 357, 370, 385, 400, 430, 456, 480, 515, 550, 575, 609, 640, 662, 700], [45, 46, 55, 67, 80, 106, 127, 147, 171, 186, 193, 194, 191, 188, 183])
DP = pch([340, 357, 400, 500, 640], [.79, .79, .84, .88, .88])
PX = lambda px, py: ((np.asarray(px, float) - 391) * .595, 302 + (np.asarray(py, float) - 237) * .587)      # 04 正面图 → (x, 行)
D2 = np.degrees


def wave(th, n, ph):
    """波浪的相位：疏密不匀，不是一圈等距的齿轮。"""
    return n * th + ph + 1.15 * np.sin(2 * th + ph) + .75 * np.sin(5 * th + 2 * ph)


def pleats(th):
    """腰头往下放射的细褶：几种粗细混着，-1~1。"""
    return (.55 * np.sin(23 * th + 1.2 * np.sin(3 * th)) + .40 * np.sin(38 * th + 1.7 * np.sin(4 * th + 1)) + .30 * np.sin(61 * th + 2 * np.sin(2 * th)))


def S(th, y, lift=0., A=0., n=22, ph=0., B=0., C=.8, g=0., pleat=1.0):
    """裙子表面：基准锥面 + 抬高 + 波浪。th 弧度，y 行号，g 波浪开到几成（下摆 1）。B > .5 时靠近下摆翻折成 Ω 形。"""
    th, y, g = np.broadcast_arrays(np.asarray(th, float), np.asarray(y, float), np.asarray(g, float))
    t = wave(th, n, ph)
    a = AX(y) + lift * smooth(357, 470, y) + A * g * np.sin(t) + pleat * 1.5 * pleats(th) * smooth(357, 374, y) * (1 - smooth(400, 530, y))
    q = th - B * g ** 3 * np.sin(2 * t) / n
    yy = y + C * A * g * g * np.sin(t)
    b = a * DP(y)
    return np.stack([a * np.sin(q), HY(yy), ZC + b * np.cos(q)], -1)


def valley(th, n, ph, g):
    """0 = 褶谷，1 = 褶峰。上半截是细褶，往下变成大波浪。"""
    return (.5 + .5 * np.sin(wave(th, n, ph))) * g + (.62 + .38 * np.clip(pleats(th), -1, 1)) * (1 - g)


def fold(q):
    """|θ|（度）折到 0~90：前后对称。"""
    q = np.abs((np.asarray(q, float) + 180) % 360 - 180)
    return np.where(q > 90, 180 - q, q)


def tier(hem, lift, n, A, B, cols, nu=720, nv=30, top=440, ph=0., mat='Satin', part='Skirt'):
    """一圈荷叶边。cols = (谷, 中, 峰, 边)"""
    th = np.linspace(-np.pi, np.pi, nu + 1)
    end = hem(fold(D2(th)))
    v = np.linspace(0, 1, nv)[:, None] ** .8
    y = top + (end[None] - top) * v
    g = smooth(.10, 1.0, v) ** 1.1
    P = S(th[None], y, lift, A * (1 + .25 * np.sin(4 * th + 1.7 * ph)), n, ph, B, C=1.55, g=g, pleat=0)
    k = .5 + .5 * np.sin(wave(th[None], n, ph)) * (.35 + .65 * g)
    C = np.where(k[..., None] < .5, mixc(cols[0], cols[1], k * 2), mixc(cols[1], cols[2], k * 2 - 1))
    # 每道褶两侧往里收暗，峰上一道亮光，靠近下摆更透亮
    t = wave(th[None], n, ph)
    C = mixc(C, cols[0], np.clip(.55 * (1 - smooth(.15, .7, v)) + .30 * np.exp(-((np.cos(t) + .95) / .35) ** 2) * g, 0, 1))
    C = mixc(C, cols[3], .55 * np.exp(-((np.sin(t - .45) - 1) / .10) ** 2) * smooth(.35, .8, v))
    C = mixc(C, cols[3], .65 * smooth(.955, .985, v) + 0 * k)
    T = np.stack([np.broadcast_to(th[None] * 4, y.shape), v + 0 * y], -1)
    return grid(mat, P, T, C, part=part), P


def lace_tier(hem, lift, n, A, B, seed, nu=1080, nv=26, scal=56, tint=1.0, top=520):
    """蕾丝衬裙：下缘扇贝形，跟贴图里的花瓣边对齐。"""
    th = np.linspace(-np.pi, np.pi, nu + 1)
    ph = seed * 1.7
    sc = np.abs(np.sin(scal * (th + np.pi) / 2)) ** .55            # 每个扇贝：两头高中间低
    end = hem(fold(D2(th))) - 8.5 * (1 - sc)
    v = np.linspace(0, 1, nv)[:, None]
    y = top + (end[None] - top) * v
    g = smooth(.1, 1, v)
    P = S(th[None], y, lift, A, n, ph, B, C=.3, g=g, pleat=0)
    k = valley(th[None], n, ph, g)
    C = mixc(rgb('ecdce2'), rgb('fffdfc'), k ** .7) * tint
    T = np.stack([np.broadcast_to(scal * (th[None] + np.pi) / (2 * np.pi) / 4 + .125, y.shape), .985 - (end[None] - y) / 78 - (1 - sc[None]) * .115], -1)
    T[..., 1] = np.clip(T[..., 1], .02, .985)
    return grid('Lace', P, T, C, part='Skirt')


# ------------------------------------------------ 星空外裙：几片大花瓣
class Panel:
    def __init__(self, th0, th1, hem, lift, n=24, A=5., ph=0., B=.60, C=.95, top=357, sm=0., inner=True):
        self.inner = inner
        self.a, self.b, self.hem, self.top = np.radians(th0), np.radians(th1), hem, top
        self.kw = dict(lift=lift, A=A, n=n, ph=ph, B=B, C=C)
        self.n, self.ph, self.sm = n, ph, sm

    def g(self, th, y):
        """波浪开到几成：越靠下摆越大；花瓣两头短的地方收住。"""
        e = self.hem(D2(th))
        return smooth(.42, 1.0, (np.asarray(y, float) - self.top) / np.maximum(e - self.top, 8)) ** 1.15 * smooth(20, 170, e - self.top) * (1 - self.sm)

    def at(self, th, y, off=0.):
        P = S(th, y, g=self.g(th, y), **self.kw)
        if np.any(off):
            P = P + self.normal(th, y) * np.asarray(off)[..., None]
        return P

    def normal(self, th, y, smooth_=False):
        e = 1e-3
        kw = dict(self.kw, A=0, pleat=0) if smooth_ else self.kw
        th, y = np.asarray(th, float), np.asarray(y, float)
        f = lambda a, b: S(a, b, g=self.g(a, b), **kw)
        du, dv = f(th + e, y) - f(th - e, y), f(th, y + .3) - f(th, y - .3)
        return unit(np.cross(dv, du))

    def xy(self, x, y):
        """正面图上的 (x, 行) → θ"""
        r = AX(y) + self.kw['lift']
        return np.arcsin(np.clip(np.asarray(x) / r, -.985, .985))

    def mesh(self, nu=260, nv=56):
        th = np.linspace(self.a, self.b, nu + 1)
        end = self.hem(D2(th))
        v = np.linspace(0, 1, nv)[:, None] ** .9
        y = self.top + (end[None] - self.top) * v
        P = self.at(th[None], y)
        k = valley(th[None], self.n, self.ph, self.g(th[None], y))
        c = (.60 + .40 * k ** .8)
        c = c * (.80 + .20 * smooth(.02, .30, v))
        C = np.stack([c, c * .97, c], -1)
        C = mixc(C, np.ones(3), .45 * smooth(.88, 1, v) * k)
        T = np.stack([np.broadcast_to(th[None] * 160 / 200, y.shape), y / 200], -1)
        q = [grid('Sky', P, T, C, part='Skirt')]
        e = P[-1] + self.normal(th, end) * .35
        L = np.linalg.norm(np.diff(e, axis=0), axis=1).sum()
        e = spline(e, int(L / 1.7))
        q.append(tube('Gold', e, 1.45, 8, up=(0, 1, 0), C0=mixc(GOLD, GOLDL, .45), part='Skirt'))
        if not self.inner:
            return q
        # 里面再走一道细金线
        i = self.at(th, np.maximum(end - 5.5, self.top + 2), .30)
        q.append(tube('Gold', spline(i, int(L / 2.4)), .42, 6, up=(0, 1, 0), C0=GOLD, part='Skirt'))
        return q


def frame_at(p, th, y, spin=0.):
    """表面上的坐标架：x 沿裙子往右，y 往上，z 朝外。"""
    n = p.normal(th, y, True)
    up = unit(p.at(th, y - 2.) - p.at(th, y + 2.))
    x = unit(np.cross(up, n))
    up = np.cross(n, x)
    return np.stack([x, up, n], 1) @ rot((0, 0, 1), spin)


def put(ms, p, th, y, off=1.0, spin=0., s=1.0, clear=0.):
    """clear = 半径：抬到周围的褶子之上，免得花瓣插进布里。"""
    R = frame_at(p, th, y, spin)
    if clear:
        a = np.linspace(0, 2 * np.pi, 17)
        rr = clear * np.array([[.45], [.9]])
        o = p.at(th, y)
        h = (p.at(th + rr * np.cos(a) / float(AX(y)), y + rr * np.sin(a)) - o) @ R[:, 2]
        off = off + .85 * max(float(h.max()), 0)
    o = p.at(th, y, off)
    for m in ms:
        m.part = 'Skirt'
        m.xf(R, o, s)
    return ms


def flower(p, x, y, r, seed=0, tip=8):
    th = p.xy(x, y)
    return put(sakura((0, 0, 0), r, seed=seed, n=6 if r > 9 else 5, m=5, thick=r > 9), p, th, y, 1.0 + r * .06, spin=tip, clear=r)


LEAF = (rgb('ffe3a4'), rgb('d9a95c'))


def vine(p, pts, w=.75, leaves=(), curl=()):
    """贴着裙面走的金藤：pts 是正面图 (x, 行)；leaves = [(沿线位置, 哪边, 长)]"""
    c = spline(np.array(pts, float), 60)
    th = p.xy(c[:, 0], c[:, 1])
    P = p.at(th, c[:, 1], np.full(60, .55))
    t = np.linspace(0, 1, 60)
    q = [tube('Gold', P, w * (1 - .55 * t), 6, C0=GOLD, part='Skirt')]
    for f, sd, l in leaves:
        i = int(np.clip(f * 59, 1, 58))
        d = c[i + 1] - c[i - 1]
        a = np.degrees(np.arctan2(-d[1], d[0])) - 90 + sd * 48      # 叶子朝前岔开
        g = leaf(l, l * .46, LEAF, .18, .10, mat='Gold')
        q += put(g, p, th[i], c[i, 1], .7, spin=a)
    return q


def _cells(o, root, veins):
    """翅膀里的格子：相邻两条脉之间一个圆头水滴形。o 从根部起绕一圈，root 在 o[0] 附近。"""
    tip = int(np.argmax(o[:, 1]))
    path = lambda c, k=24: spline(np.asarray(c, float), k)
    A = path(o[:tip + 1][::max(1, tip // 8)])
    B = path(np.vstack([o[tip:], o[:1]])[::-1][::max(1, (len(o) - tip) // 8)])
    cur = [A] + [path(np.vstack([[root], w])) for w in veins] + [B]
    out = []
    for i in range(len(cur) - 1):
        c, d = cur[i], cur[i + 1]
        e = .93 if 0 < i < len(cur) - 2 else .90
        k = [int(23 * t) for t in (.30, .46, .66, .82)]
        ins = lambda x, y, j: x[j] * .86 + y[j] * .14
        j = int(23 * e)
        q = [ins(c, d, i2) for i2 in k] + [(c[j] + d[j]) / 2] + [ins(d, c, i2) for i2 in k[::-1]] + [(c[2] + d[2]) / 2]
        out.append(spline(np.array(q + q[:1]), 48))
    return out


def _wing(P3, outline, root, veins, off, cols, rim, h=2.6, k=1.0, vein=1.0):
    from matplotlib.path import Path as _P
    from scipy.spatial import Delaunay, cKDTree
    o = spline(np.vstack([outline, outline[:1]]), 121)[:-1]
    lo, hi = o.min(0), o.max(0)
    g = np.stack(np.meshgrid(np.arange(lo[0], hi[0], h), np.arange(lo[1], hi[1], h)), -1).reshape(-1, 2)
    g[:, 0] += (np.round((g[:, 1] - lo[1]) / h) % 2) * h / 2
    g = g[_P(o).contains_points(g) & (cKDTree(o).query(g)[0] > h * .55)]
    V = np.concatenate([o, g])
    F = Delaunay(V).simplices
    F = F[_P(o).contains_points(V[F].mean(1))]
    v = (V[:, 1] - lo[1]) / (hi[1] - lo[1])
    C = np.where(v[:, None] < .5, mixc(cols[0], cols[1], smooth(0, .5, v)), mixc(cols[1], cols[2], smooth(.45, 1, v)))
    cells = _cells(o, root, veins)
    inside = np.zeros(len(V), bool)
    for c in cells:
        inside |= _P(c).contains_points(V)
    C = np.where(inside[:, None], mixc(C, np.ones(3), .10), C * np.array([.88, .74, .92]))
    m = Mesh('Wing', P3(V, off), F, V / 110, C, part='Skirt')
    if (m.N * (m.P - np.array([0, 0, ZC])))[:, [0, 2]].sum(1).mean() < 0:
        m.flip()
    gold = mixc(GOLD, GOLDL, .35)
    q = [m, tube('Gold', P3(np.vstack([o, o[:1]]), off + .5), rim, 8, C0=gold, caps=False, part='Skirt')]
    for c in cells:
        q.append(tube('Gold', P3(c, off + .6), .72 * vein, 6, C0=gold, caps=False, part='Skirt'))
    return q


def wing(p, outline, root, veins, off, cols=(rgb('9a63ee'), rgb('d285f6'), rgb('ffa6e6')), rim=1.45, vein=1.0):
    """彩玻璃翅膀：outline 是正面图上的闭合轮廓 (x, 行)，从根部起。金边、金格子、紫到粉的渐变底。"""
    return _wing(lambda c, h: p.at(p.xy(c[:, 0], c[:, 1]), c[:, 1], np.full(len(c), h)), outline, root, veins, off, cols, rim, vein=vein)


def sparkle(p, x, y, r, seed=0):
    """八角星芒：平贴在布上的金星。"""
    k = np.arange(16)
    rr = np.where(k % 4 == 0, r, np.where(k % 4 == 2, r * .42, r * .15))
    a = np.pi / 2 + 2 * np.pi * k / 16
    V = np.concatenate([np.stack([rr * np.cos(a), rr * np.sin(a), 0 * a], 1), [[0, 0, r * .07]]])
    m = Mesh('Gold', V, np.stack([k, (k + 1) % 16, 0 * k + 16], 1), None, mixc(GOLDL, np.ones(3), .35), part='Skirt').flat()
    return put([m], p, p.xy(x, y), y, .5)


def pendant(o, drop=5, st=5.5, w=9, h=19, face=(0, 0, 1), part='Skirt'):
    """星星 + 菱形水晶的坠子，挂在 o 下面。"""
    from kit import basis
    o = np.asarray(o, float)
    R = basis(face)
    q = [tube('Gold', np.array([[0, 1.5, 0], [0, -drop * .5, 0], [0, -drop, 0]]), .7, 6, C0=GOLD, part=part), star((0, -drop - st * .7, 0), st, part=part),
         ellipsoid('Gold', (0, -drop - st * 1.75, 0), (1.3, 1.3, 1.3), GOLDL, 4, part=part), crystal((0, -drop - st * 1.75 - 1, 0), w, h, part=part)]
    # 水晶包一圈金边
    y0 = -drop - st * 1.75 - 1
    e = np.array([[0, y0 + .6, 0], [w / 2 + .3, y0 - h * .36, 0], [0, y0 - h - .8, 0], [-w / 2 - .3, y0 - h * .36, 0], [0, y0 + .6, 0]])
    q.append(tube('Gold', e, .55, 5, C0=GOLD, caps=False, part=part))
    return [m.xf(R, o) for m in q]


def flipz(ms):
    out = []
    for m in ms:
        q = m.copy()
        q.P[:, 2] = 2 * ZC - q.P[:, 2]
        q.N[:, 2] *= -1
        q.I = q.I[:, ::-1].copy()
        out.append(q)
    return out


def front_half():
    """正面两片大花瓣、中间的翅膀、刺绣。做好翻到背面再用一次。"""
    hl = pch([-95, -78, -62, -50, -40, -32, -28, -18, -11, -5, -1.2, 0], [600, 607, 617, 627, 603, 580, 561, 545, 521, 492, 452, 408])
    hr = pch([0, 1.2, 6, 11, 21, 29, 35, 47, 57, 68, 80, 95], [408, 455, 470, 486, 509, 522, 560, 578, 611, 600, 597, 596])
    L = Panel(-95, 0, hl, 4.0, n=17, A=6.5, ph=.9)
    R = Panel(0, 95, hr, 6.0, n=17, A=6.5, ph=2.4)
    q = L.mesh() + R.mesh()
    f = lambda px, py: PX(px, py)
    # 中缝那片翅膀
    W = Panel(-40, 40, hl, 11.0, n=10, A=1.2, ph=0, B=0, sm=1.)
    o = [f(*a) for a in ((408, 486), (384, 528), (352, 575), (331, 622), (342, 648), (362, 660), (375, 672), (390, 657), (415, 632), (431, 592), (430, 548), (418, 508))]
    v = [[f(396, 520), f(368, 580), f(346, 640)], [f(400, 530), f(388, 590), f(368, 660)], [f(405, 540), f(406, 590), f(392, 652)], [f(409, 530), f(420, 575), f(416, 628)]]
    q += wing(W, np.array(o), f(405, 492), v, .3)
    t = W.at(W.xy(*f(375, 672)), f(375, 672)[1], .8)
    q += pendant(t, 4, 5.0, 9.5, 20)
    # 左边那片的刺绣
    fl = lambda P, px, py, r, s: flower(P, *f(px, py), r, s, tip=s * 23 % 40 - 20)
    q += vine(L, [f(*a) for a in ((206, 700), (218, 668), (250, 640), (292, 612), (330, 582), (352, 552), (372, 526), (356, 522))], .8, [(.10, 1, 9), (.18, -1, 8), (.32, 1, 9), (.42, -1, 10), (.62, 1, 11), (.74, -1, 10), (.86, 1, 8)])
    q += vine(L, [f(*a) for a in ((250, 640), (240, 660), (252, 672), (262, 660))], .55, [(.5, 1, 6)])
    q += fl(L, 293, 613, 13.5, 1) + fl(L, 313, 573, 8, 2) + fl(L, 228, 650, 8, 3)
    q += vine(L, [f(*a) for a in ((152, 745), (170, 728), (196, 716), (212, 700))], .6, [(.35, 1, 7), (.65, -1, 7), (.9, 1, 6)])
    q += fl(L, 141, 722, 9.5, 4)
    q += sparkle(L, *f(354, 477), 15) + sparkle(L, *f(300, 520), 6) + sparkle(L, *f(262, 595), 5) + sparkle(L, *f(330, 425), 5)
    # 左边藏着一片翅膀
    W2 = Panel(-95, 0, hl, 12., n=17, A=0, ph=.9, sm=1.)
    o = [f(*a) for a in ((200, 600), (170, 628), (140, 668), (134, 698), (156, 706), (182, 690), (200, 660), (206, 628))]
    v = [[f(170, 650), f(146, 695)], [f(182, 655), f(168, 700)], [f(194, 650), f(190, 680)]]
    q += wing(W2, np.array(o), f(200, 606), v, .2, rim=1.0)
    th = np.radians(-50)
    q += pendant(L.at(th, 628., .5), 4, 5.5, 11, 24, face=(-.75, 0, .66))
    # 右边那片
    q += vine(R, [f(*a) for a in ((470, 420), (478, 470), (492, 515), (520, 560), (548, 600), (562, 640), (590, 668), (625, 690), (668, 720))], .85,
              [(.05, 1, 6), (.12, -1, 6), (.24, -1, 11), (.30, 1, 9), (.40, 1, 12), (.46, -1, 10), (.58, -1, 9), (.66, 1, 8), (.76, -1, 9), (.84, 1, 8), (.93, -1, 7), (.97, 1, 6)])
    q += vine(R, [f(*a) for a in ((492, 515), (472, 500), (452, 488))], .6, [(.5, 1, 8), (.7, -1, 7)])
    q += fl(R, 495, 533, 14.5, 5) + fl(R, 451, 490, 8, 6) + fl(R, 556, 592, 7, 7) + fl(R, 563, 613, 9, 8) + fl(R, 612, 655, 12, 9) + fl(R, 631, 686, 7.5, 10)
    q += sparkle(R, *f(430, 400), 6) + sparkle(R, *f(520, 470), 6) + sparkle(R, *f(455, 555), 5)
    return q


def side(s):
    """侧面叠着的尖叶片：四片，位置、长短、歪的方向都不一样；花和金藤沿着边成组。"""
    q = []
    u = np.array([-1, -.8, -.6, -.4, -.2, -.07, 0, .07, .2, .4, .6, .8, 1])
    h0 = np.array([0, .34, .56, .73, .87, .965, 1, .965, .87, .73, .56, .34, 0])
    # (中心, 半宽, 尖往哪歪, 上缘, 尖, 抬高, 相位)
    spec = [(97, 44, 9, 430, 607, 9.0, .3), (70, 31, -7, 392, 566, 14.0, 1.9), (116, 32, 8, 385, 545, 15.5, 4.4), (90, 27, -4, 372, 487, 21.0, 3.4)]
    for k, (c, w, tip, y0, y1, lift, ph) in enumerate(spec):
        d = u * w + tip * (1 - np.abs(u))
        f = pch(d, y0 + (y1 - y0) * h0)
        hem = lambda a, f=f, c=c, w=w: f(np.clip(s * ((np.asarray(a, float) + 180) % 360 - 180) - c, -w, w))
        a, b = sorted((s * (c - w), s * (c + w)))
        p = Panel(a, b, hem, lift, n=17, A=5.0 - .5 * k, ph=ph * s, inner=k < 2)
        p.xy = lambda x, y: np.asarray(x, float)
        q += p.mesh(170, 40)
        # 沿着一条边走的金藤 + 花
        sd = (1, -1, 1, -1)[k]
        v = np.linspace(.12, .80, 6)
        path = [(np.radians(s * (c + np.interp(sd * (1 - x), u, d))), y0 + (y1 - y0) * np.interp(1 - x, np.abs(u[:7])[::-1], h0[:7][::-1]) - 15 - 5 * np.sin(5 * x + k)) for x in v]
        q += _vine_th(p, path, .7, [(.08, 1, 7), (.2, -1, 8), (.34, 1, 9), (.5, -1, 8), (.63, 1, 8), (.78, -1, 7), (.92, 1, 6)], s)
        for j, (x, r) in enumerate(((.62, 10.5 - k), (.80, 7.0), (.22, 6.5))):
            i = np.interp(x, np.linspace(0, 1, 6), np.arange(6))
            th, y = (np.interp(i, np.arange(6), [t[m] for t in path]) for m in (0, 1))
            q += put(sakura((0, 0, 0), r, seed=k * 7 + j, n=5, m=5, thick=False), p, th, y - 1.5, 1.4, spin=31 * k + 17 * j, clear=r)
        for x, dy, r in ((-.32, 62, 7.5), (.25, 78, 5.0), (.05, 44, 5.5)):
            q += sparkle(p, np.radians(s * (c + x * w)), y1 - dy * (y1 - y0) / 180, r)
    # 从叶片缝里露出来的翅膀：前后各一大一小
    for c, y, sz, e in ((50, 446, 1.0, 1), (131, 452, .92, -1), (63, 520, .80, 1)):
        w = Panel(-180, 180, lambda a: 620 + 0 * np.asarray(a), 13.0, n=17, A=0, sm=1.)
        loc = np.array([(.02, 0), (-.13, 28), (-.19, 60), (-.13, 88), (0, 97), (.12, 84), (.15, 52), (.10, 22)])
        T = lambda L: np.stack([np.radians(s * c) + s * e * (np.asarray(L)[:, 0] * .95 * sz + np.asarray(L)[:, 1] * .0030 * sz), y + np.asarray(L)[:, 1] * .86 * sz], 1)
        v = [T([(-.06, 30), (-.13, 62)]), T([(-.02, 34), (-.05, 72)]), T([(.03, 32), (.05, 70)]), T([(.07, 24), (.11, 48)])]
        q += _wing_th(w, T(loc), T([(.02, 4)])[0], v)
    return q


def _vine_th(p, pts, w, leaves, s):
    c = spline(np.array(pts, float), 50)
    P = p.at(c[:, 0], c[:, 1], np.full(50, .7))
    q = [tube('Gold', P, w * (1 - .5 * np.linspace(0, 1, 50)), 6, C0=GOLD, part='Skirt')]
    for f, sd, l in leaves:
        i = int(np.clip(f * 49, 1, 48))
        d = (c[i + 1] - c[i - 1]) * (170, 1)
        a = np.degrees(np.arctan2(-d[1], d[0])) - 90 + sd * 48
        q += put(leaf(l, l * .46, LEAF, .18, .10, mat='Gold'), p, c[i, 0], c[i, 1], .9, spin=a)
    return q


def _wing_th(p, o, root, veins):
    """坐标直接就是 (θ, 行) 的翅膀。"""
    k = np.array([170., 1.])
    return _wing(lambda c, h: p.at(c[:, 0] / 170, c[:, 1], np.full(len(c), h)), o * k, np.asarray(root) * k, [np.array(v) * k for v in veins], 0., (rgb('9a63ee'), rgb('d285f6'), rgb('ffa6e6')), 1.1, 3.2, vein=.8)


def bloomers():
    """里面的白色灯笼裤：保证任何动作都得体。"""
    q = []
    th = np.linspace(0, 2 * np.pi, 41)
    y = np.linspace(352, 500, 20)
    a = np.interp(y, [352, 380, 440, 500], [42, 50, 60, 62])[:, None]
    P = np.stack([a * np.sin(th)[None], HY(y)[:, None] + 0 * th[None], ZC - 2 + a * .72 * np.cos(th)[None]], -1)
    q.append(grid('Satin', P, None, rgb('f3e6ea'), part='Pelvis'))
    for s in (-1, 1):
        y = np.linspace(462, 632, 26)[:, None]
        r = np.interp(y, [462, 520, 590, 618, 626, 632], [33, 36, 37, 34, 29, 33])
        f = 1 + .05 * np.sin(14 * th)[None] * smooth(520, 600, y)
        P = np.stack([s * 35 + r * f * np.sin(th)[None], HY(y) + 0 * th[None], 1 + r * f * 1.02 * np.cos(th)[None]], -1)
        q.append(grid('Satin', P, None, rgb('f3e6ea'), part='Bloomer'))
    return q


def build():
    q = []
    A = (rgb('a82c72'), rgb('dc5a9c'), rgb('f083b8'), rgb('ffb3d6'))
    B = (rgb('cc4c90'), rgb('ec76b2'), rgb('f79fcb'), rgb('ffcfe4'))
    C = (rgb('e07fb2'), rgb('f8b2d5'), rgb('ffd9ea'), rgb('fff0f6'))
    q.append(tier(pch([0, 10, 25, 45, 70, 90], [505, 530, 560, 590, 606, 610]), -9, 16, 7.0, .50, A, ph=.4)[0])
    q.append(tier(pch([0, 15, 40, 70, 90], [580, 582, 602, 618, 622]), -18, 17, 7.5, .52, B, ph=1.5)[0])
    q.append(tier(pch([0, 5, 14, 40, 70, 90], [636, 625, 614, 624, 634, 636]), -27, 16, 8.0, .52, C, ph=2.8)[0])
    q.append(lace_tier(pch([0, 40, 90], [655, 655, 656]), -37, 26, 4.5, .5, 1))
    q.append(lace_tier(pch([0, 40, 90], [664, 664, 664]), -44, 24, 4.0, .4, 2, tint=.94))
    f = front_half()
    q += f + flipz(f)
    q += side(1) + side(-1)
    return q + bloomers()
