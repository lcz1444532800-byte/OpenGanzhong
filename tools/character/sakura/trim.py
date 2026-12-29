"""小零件：蝴蝶结、宝石、星星、樱花、叶子、金线、蝴蝶、吊坠。都朝 +Z，上是 +Y。"""
import numpy as np

from kit import Mesh, ellipsoid, frames, grid, merge, mixc, pch, rgb, rot, smooth, spline, tube, unit

GOLD, GOLDL, GOLDD = rgb('eeb95c'), rgb('ffe9ae'), rgb('a86a2c')
AMY, AMYL, AMYD = rgb('a558e0'), rgb('ead0ff'), rgb('5a249c')
SAK, SAKL, SAKD = rgb('ffc3da'), rgb('ffeef5'), rgb('f07fae')


def gem(c, rx, ry, col=AMY, facets=9, h=None, mat='Gem', part='Trim'):
    """椭圆宝石：台面 + 两圈切面。facets=0 就是光滑的圆扣。"""
    h = h or min(rx, ry) * .62
    if not facets:
        r, t = np.meshgrid(np.linspace(0, 1, 7), np.linspace(0, 2 * np.pi, 25), indexing='ij')
        P = np.stack([rx * np.sin(r * np.pi / 2) * np.cos(t), ry * np.sin(r * np.pi / 2) * np.sin(t), h * np.cos(r * np.pi / 2)], -1)
        m = grid(mat, P + np.asarray(c, float), None, col, part=part)
        return m if m.N[:, 2].mean() > 0 else m.flip()
    n = facets
    ring = lambda k, z, o: np.stack([rx * k * np.cos(2 * np.pi * (np.arange(n) + o) / n + np.pi / 2), ry * k * np.sin(2 * np.pi * (np.arange(n) + o) / n + np.pi / 2), np.full(n, h * z)], 1)
    a, b, d = ring(1, 0, 0), ring(.84, .62, .5), ring(.50, 1, 0)
    V = np.concatenate([a, b, d, [[0, 0, h * 1.0]]])
    j = np.arange(n)
    k = (j + 1) % n
    I = np.concatenate([np.stack([j, k, n + j], 1), np.stack([n + j, k, n + k], 1), np.stack([n + j, n + k, 2 * n + k], 1), np.stack([n + j, 2 * n + k, 2 * n + j], 1), np.stack([2 * n + j, 2 * n + k, np.full(n, 3 * n)], 1)])
    m = Mesh(mat, V + np.asarray(c, float), I, None, col, part=part).flat()
    if m.N[:, 2].mean() < 0:
        m.flip()
    # 每个切面深浅不一：下半亮、上半深，中间一条白光
    f = m.P.reshape(-1, 3, 3).mean(1) - np.asarray(c, float)
    u, v = f[:, 0] / rx, f[:, 1] / ry
    r = np.sin(np.arange(len(f)) * 12.9898) * 43758.5453 % 1
    k = np.clip(.45 - .45 * v + .55 * (r - .5) - .2 * (u + v < -.7), 0, 1)
    lt, dk = mixc(col, np.ones(3), .72), np.asarray(col) * .52
    cc = np.where((k < .5)[:, None], mixc(dk, col, k * 2), mixc(col, lt, k * 2 - 1))
    cc = np.where(((u + .25) ** 2 + (v - .30) ** 2 < .06)[:, None], [1, .97, 1], cc)
    m.C = np.repeat(cc, 3, 0)
    return m


def crystal(c, w, h, col=AMY, n=6, part='Trim'):
    """菱形水晶坠：上短下长的双锥。顶在 c。"""
    a = 2 * np.pi * (np.arange(n) + .5) / n
    r = np.stack([w / 2 * np.cos(a), np.full(n, -h * .36), w / 2 * np.sin(a)], 1)
    V = np.concatenate([[[0, 0, 0]], r, [[0, -h, 0]]]) + np.asarray(c, float)
    j = np.arange(n) + 1
    k = j % n + 1
    I = np.concatenate([np.stack([0 * j, k, j], 1), np.stack([j, k, 0 * j + n + 1], 1)])
    m = Mesh('Gem', V, I, None, col, part=part).flat()
    ce = np.asarray(c, float) - (0, h * .4, 0)
    if (m.N * (m.P - ce)).sum() < 0:
        m.flip()
    t = np.array([.95, .25, .7, .15, .85, .45, .30, .80, .1, 1.0, .35, .65])[:2 * n] if n == 6 else np.linspace(0, 1, 2 * n)
    lt = mixc(col, np.ones(3), .78)
    dk = np.asarray(col) * .72
    m.C = np.repeat(np.where((t < .5)[:, None], mixc(dk, col, t * 2), mixc(col, lt, t * 2 - 1)), 3, 0)
    return m


def star(c, r, n=5, inner=.42, h=None, col=GOLD, rot0=0., part='Trim'):
    """立体的星：每个角中间有脊，一半亮一半暗。"""
    h = h or r * .30
    a = np.pi / 2 + np.radians(rot0) + np.pi * np.arange(2 * n) / n
    q = np.where(np.arange(2 * n) % 2 == 0, r, r * inner)
    V = np.concatenate([np.stack([q * np.cos(a), q * np.sin(a), np.zeros(2 * n)], 1), [[0, 0, h], [0, 0, -h * .5]]]) + np.asarray(c, float)
    j = np.arange(2 * n)
    k = (j + 1) % (2 * n)
    m = Mesh('Gold', V, np.concatenate([np.stack([j, k, 0 * j + 2 * n], 1), np.stack([k, j, 0 * j + 2 * n + 1], 1)]), None, col, part=part).flat()
    s = np.r_[j % 2 == 0, j % 2 == 0]
    m.C = np.repeat(np.where(s[:, None], mixc(col, GOLDL, .75), mixc(col, GOLDD, .42)), 3, 0)
    return m


def petal_surface(L, W, notch=.10, cup=.22, n=9, m=9, curl=.0):
    """一片花瓣：根在原点，朝 +Y，尖端有缺口。返回 (n, m, 3) 和 v（0 根 1 尖）。"""
    v, u = np.meshgrid(np.linspace(0, 1, n), np.linspace(-1, 1, m), indexing='ij')
    w = W / 2 * np.interp(v, [0, .15, .4, .7, .88, 1], [.10, .42, .86, 1.0, .82, .52])
    top = 1 - notch * np.exp(-(u / .22) ** 2) * v ** 6 - .10 * u * u * v ** 4
    x = u * w
    y = v * L * top
    z = cup * L * (v ** 1.6) * .55 + cup * W * u * u * (.25 + .6 * v) - curl * L * v ** 3
    return np.stack([x, y, z], -1), v, u


def sakura(c, r, col=(SAKL, SAK, SAKD), seed=0, tilt=.0, center=True, part='Trim', n=7, m=7, thick=True):
    """樱花：五瓣，根部深粉，中间一把金色花蕊。"""
    g = np.random.default_rng(seed)
    q = []
    for i in range(5):
        P, v, u = petal_surface(r * 1.02, r * 1.02, notch=.13, cup=g.uniform(.16, .30), n=n, m=m, curl=g.uniform(0, .08))
        P = P + np.array([0, r * .05, 0])
        C = mixc(mixc(col[2], col[1], smooth(.0, .42, v)), col[0], smooth(.38, 1.0, v) * (.75 + .25 * np.abs(u)))
        C = mixc(C, col[2], .35 * np.exp(-(u / .10) ** 2) * (1 - v) + .30 * smooth(.88, 1, np.abs(u)) + .25 * smooth(.93, 1, v))
        R = rot((0, 0, 1), i * 72 + g.normal(0, 3)) @ rot((1, 0, 0), g.normal(0, 5))
        f = grid('Petal', P @ R.T, None, C, part=part)
        if f.N[:, 2].mean() < 0:
            f.flip()
        f.P[:, 2] += .012 * r * i
        q.append(f)
        if thick:
            b = f.copy().flip()
            b.P[:, 2] -= .03 * r
            b.C = b.C * np.array([.97, .86, .92])
            q.append(b)
    if center:
        q.append(ellipsoid('Gold', (0, 0, r * .10), (r * .11, r * .11, r * .08), GOLD, 5, part=part))
        for i in range(9):
            a = 2 * np.pi * i / 9 + g.normal(0, .12)
            l = r * g.uniform(.26, .42)
            e = np.array([l * np.cos(a), l * np.sin(a), r * .24])
            q.append(tube('Petal', np.array([[0, 0, r * .08], e * (.55, .55, .75), e]), r * .012, 4, C0=rgb('ffd9e6'), part=part))
            q.append(ellipsoid('Gold', e, r * .045, GOLDL, 4, part=part))
    f = merge(q, 'Petal', part) if False else q
    for x in f:
        x.P += np.asarray(c, float)
    return f


def leaf(L, W, col=(rgb('b9b07a'), rgb('6f7a4c')), fold=.25, bend=.2, mat='Petal', part='Trim'):
    v, u = np.meshgrid(np.linspace(0, 1, 9), np.linspace(-1, 1, 5), indexing='ij')
    w = W / 2 * np.sin(np.pi * np.clip(v, 0, 1) ** .8) ** .9
    P = np.stack([u * w, v * L, fold * W * np.abs(u) * np.sin(np.pi * v) + bend * L * np.sin(np.pi * v * .6)], -1)
    C = mixc(mixc(col[1], col[0], .35 + .5 * v), col[1] * .6, .6 * np.exp(-(u / .12) ** 2) + .5 * smooth(.85, 1, np.abs(u)))
    m = grid(mat, P, None, C, part=part)
    if m.N[:, 2].mean() < 0:
        m.flip()
    b = m.copy().flip()
    b.P[:, 2] -= .02 * W
    b.C = b.C * .8
    return [m, b]


def bow(W, H, col, dark, tails=(), light=None, knot=True, depth=None, folds=5, part='Trim', mat='Satin', n=26, k=15, droop=.10, seed=1):
    """鼓起来的蝴蝶结：每边一个环，中间捏紧，褶子从结上放射出去。tails = [(末端 x, 末端 y, 宽)]"""
    g = np.random.default_rng(seed)
    D = depth or H * .42
    light = mixc(col, np.ones(3), .45) if light is None else light
    q = []
    for s in (-1, 1):
        a = np.linspace(0, 1, n)[:, None]                          # 绕环一圈：前面出去、后面回来
        v = np.linspace(-1, 1, k)[None]
        r = np.sin(np.pi * a) ** .62
        x = W / 2 * r
        z = D * np.sin(2 * np.pi * a) * (.75 + .25 * r) * .9 + .06 * W * r
        h = H / 2 * (.24 + .76 * smooth(.05, .85, r)) * (1 + .06 * np.sin(np.pi * a))
        rip = np.sin(v * np.pi * folds / 2 + s * .6 + a * 2) * (1 - r) ** .8 * smooth(.0, .15, r) + .35 * np.sin(v * np.pi * (folds + 1) / 2 + a * 5) * (1 - r)
        y = v * h - droop * H * r ** 2 + .06 * H * np.sin(a * np.pi * 2) + .05 * H * r * np.abs(v) * v
        z = z + rip * H * .085 - .10 * H * np.abs(v) ** 3 * np.sign(np.sin(2 * np.pi * a)) * r
        x = x * (1 - .10 * v * v) + 0 * v
        P = np.stack([s * x, y + 0 * x, z + 0 * x], -1)
        inside = smooth(.50, .60, a)
        C = mixc(col, dark, np.clip(.75 * (1 - smooth(.0, .55, r)) + .30 * np.clip(-rip, 0, 1) + .55 * inside, 0, 1) + 0 * v)
        C = mixc(C, light, np.clip(.55 * np.clip(rip, 0, 1) + .55 * np.exp(-((r - .72 - .12 * v) / .10) ** 2) * (1 - inside), 0, 1))
        C = mixc(C, light, .55 * smooth(.90, 1, np.abs(v)) * (1 - inside) * r)
        q.append(grid(mat, P, None, C, part=part))
    if knot:
        t = np.linspace(0, 2 * np.pi, 21)[:, None]
        v = np.linspace(-1, 1, 7)[None]
        w = W * .075 * (1 + .18 * v * v)
        P = np.stack([w * np.cos(t), v * H * .20 + 0 * t, w * 1.0 * np.sin(t) + .03 * W], -1)
        C = mixc(mixc(dark, col, .5 + .5 * np.sin(t)), light, .4 * np.exp(-((t - 1.9) / .35) ** 2) + 0 * v)
        q.append(grid(mat, P, None, C, part=part))
    for i, (tx, ty, tw) in enumerate(tails):
        m = 24
        L = np.hypot(tx, ty)
        C0 = spline([(0, 0, -.5), (tx * .35, ty * .32, D * .55), (tx * .75, ty * .68, D * .35), (tx, ty, D * .15 + g.normal(0, .5))], m)
        t = np.linspace(0, 1, m)
        d = unit(np.gradient(C0, axis=0))
        sd = unit(np.cross(d, np.array([0, 0, 1.])))
        nn = np.cross(sd, d)
        v = np.linspace(-1, 1, 9)
        w = tw / 2 * (.35 + .65 * smooth(0, .5, t))
        ex = np.zeros((m, 9))
        ex[-1] = -.22 * tw * (1 - np.abs(v)) * 1.3                # 燕尾
        P = C0[:, None] + sd[:, None] * (w[:, None] * v[None])[..., None] + nn[:, None] * (.10 * tw * np.sin(v[None] * 3 + t[:, None] * 5 + i))[..., None] + d[:, None] * ex[..., None]
        sh = np.clip(.8 * (1 - smooth(0, .45, t))[:, None] + .25 * np.sin(v[None] * 3 + t[:, None] * 5 + i + 1.5), 0, 1)
        C = mixc(col, dark, sh)
        C = mixc(C, light, .45 * smooth(.8, 1, np.abs(v))[None] + .30 * np.exp(-((t[:, None] - .62) / .15) ** 2) * (v[None] < .3))
        q.append(grid(mat, P, None, C, part=part))
    return q
