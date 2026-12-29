"""布料贴图：星空、蕾丝、缎面、纱。都能四方连续平铺。"""
import cv2
import numpy as np

from kit import GEN, rgb, rng, smooth
from paint import Canvas


def _wrap(c, fn, pts_r):
    """画在边上的东西绕到对面去再画一遍。"""
    x, y, r = pts_r
    for dx in (-c.w, 0, c.w):
        for dy in (-c.h, 0, c.h):
            if -r < x + dx < c.w + r and -r < y + dy < c.h + r:
                fn(x + dx, y + dy)


def _star(c, x, y, r, col, thin=.10, n=4, a=1.0, rot=0., alt=.45):
    k = np.arange(4 * n if n == 4 else 2 * n)
    if n == 4:                                                     # 四长四短的八角星芒
        rr = np.where(k % 4 == 0, r, np.where(k % 4 == 2, r * alt, r * thin * 1.6))
        t = np.pi / 2 + 2 * np.pi * k / 16 + rot
    else:
        rr = np.where(k % 2 == 0, r, r * .42)
        t = np.pi / 2 + np.pi * k / n + rot
    c.poly(np.stack([x + rr * np.cos(t), y - rr * np.sin(t)], 1), col, a)


def noise(n, k, r):
    g = r.normal(0, 1, (k, k)).astype(np.float32)
    g = np.pad(g, 2, 'wrap')
    m = cv2.resize(g, None, fx=n / k, fy=n / k, interpolation=cv2.INTER_CUBIC)
    e = int(2 * n / k)
    return m[e:e + n, e:e + n]


def sky(n=2048, seed=5):
    """深紫星空：一张 = 200 u 见方。"""
    r = rng(seed)
    c = Canvas(0, 0, 1, n, n, (0, 0, 0))
    f = noise(n, 4, r) * .5 + noise(n, 9, r) * .3 + noise(n, 24, r) * .15
    f = smooth(-1.1, 1.3, f)[..., None]
    c.im = (rgb('63358a') * (1 - f) + rgb('9c63bd') * f).astype(np.float32)
    c.im *= (1 + .03 * noise(n, 512, r))[..., None].astype(np.float32)
    for _ in range(620):
        x, y, s = r.uniform(0, n), r.uniform(0, n), r.choice([1.6, 2.3, 3.4, 4.6], p=[.5, .3, .15, .05])
        col = [(1, .93, 1), (.92, .78, 1), (1, .86, .75)][r.integers(3)]
        _wrap(c, lambda a, b: c.ell((a, b), (s, s), col, r.uniform(.45, 1)), (x, y, 8))
    for _ in range(34):
        x, y, s = r.uniform(0, n), r.uniform(0, n), r.uniform(12, 24)
        _wrap(c, lambda a, b: (c.ell((a, b), (s * .5, s * .5), (.85, .6, 1), .35, s * .2), _star(c, a, b, s, (1, .92, .98), .09)), (x, y, 40))
    # 星座：几颗金星，细线连着
    for _ in range(9):
        p = np.array([r.uniform(.1, .9) * n, r.uniform(.1, .9) * n])
        ang = r.uniform(0, 6.28)
        q = [p]
        for _ in range(r.integers(2, 5)):
            ang += r.normal(0, .8)
            q.append(q[-1] + r.uniform(70, 150) * np.array([np.cos(ang), np.sin(ang)]))
        for a, b in zip(q[:-1], q[1:]):
            _wrap(c, lambda x, y: c.stroke([(x, y), tuple(np.array([x, y]) + b - a)], 2.0, (.93, .74, .62), .75, n=2), (a[0], a[1], 200))
        for a in q:
            _wrap(c, lambda x, y: _star(c, x, y, r.uniform(11, 19), rgb('ffdf9c'), .11), (a[0], a[1], 30))
    return (np.clip(c.im, 0, 1) * 255).astype(np.uint8)


def lace(n=2048):
    """蕾丝：横向一张 = 4 个花瓣边，纵向从上（布）到下（花边）。白线压在灰粉底上，不透明。"""
    c = Canvas(0, 0, 1, n, n, rgb('ead9df'))
    W, base = rgb('fffaf8'), n / 4
    # 网眼底
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    k = 2 * np.pi * 48 / n
    net = np.maximum(np.abs(np.sin((x + y) * k / 2)), np.abs(np.sin((x - y) * k / 2)))
    net = smooth(.90, .985, net)
    top = 1 - smooth(.20 * n, .34 * n, y)                        # 上面是实布
    a = np.clip(net * .62 + top * .85, 0, 1)[..., None]
    c.im = (c.im * (1 - a) + W * a).astype(np.float32)
    r = rng(2)

    def rose(cx, cy, s, m=5, rot=0.):
        for i in range(m):
            t = 2 * np.pi * i / m + rot
            d = np.array([np.sin(t), -np.cos(t)])
            e = np.array([d[1], -d[0]])
            p = [np.array([cx, cy]) + d * s * u + e * s * w for u, w in ((.12, 0), (.45, .30), (.85, .30), (.93, .10), (.86, 0), (.93, -.10), (.85, -.30), (.45, -.30))]
            c.poly(p, W, 1, curve=True)
            c.poly([np.array([cx, cy]) + d * s * u + e * s * w for u, w in ((.35, 0), (.55, .13), (.74, 0), (.55, -.13))], rgb('dfc8d0'), .9, curve=True)
        c.ell((cx, cy), (s * .16, s * .16), W)
        c.ell((cx, cy), (s * .08, s * .08), rgb('cdb3bd'))

    def leaf(x, y, l, a):
        d = np.array([np.sin(a), -np.cos(a)])
        e = np.array([d[1], -d[0]])
        q = np.array([x, y])
        c.poly([q, q + d * l * .4 + e * l * .22, q + d * l, q + d * l * .4 - e * l * .22], W, 1, curve=True)
        c.stroke([q, q + d * l * .5, q + d * l * .9], [2, 3, 1], rgb('d6bfc8'), .9)
    for i in range(-1, 5):
        x0 = (i + .5) * base
        rose(x0, .70 * n, 158)
        rose(x0 + base / 2, .50 * n, 128, 5, .6)
        rose(x0, .345 * n, 74, 5, .3)
        for s in (-1, 1):
            c.stroke([(x0 + s * 30, .36 * n), (x0 + s * 110, .43 * n), (x0 + s * 150, .54 * n), (x0 + s * 90, .60 * n), (x0 + s * 40, .56 * n)], [6, 10, 12, 9, 5], W)
            for u, v, l, g in ((95, .41, 62, .9), (150, .50, 66, 2.1), (110, .60, 60, 3.4), (185, .63, 70, 2.6), (60, .48, 46, .2)):
                leaf(x0 + s * u, v * n, l, s * g)
            c.stroke([(x0 + s * 130, .66 * n), (x0 + s * 200, .72 * n), (x0 + s * 205, .82 * n)], [5, 9, 6], W)
        # 扇贝边：两道弧、一排小洞
        t = np.linspace(0, np.pi, 40)
        for rr, w in ((.98, 26), (.80, 13), (.66, 9)):
            c.stroke(np.stack([x0 - base / 2 * rr * np.cos(t), .80 * n + .185 * n * rr * np.sin(t)], 1), w, W, n=120)
        for u in np.linspace(.12, np.pi - .12, 11):
            c.ell((x0 - base / 2 * .89 * np.cos(u), .80 * n + .185 * n * .89 * np.sin(u)), (11, 11), W)
            c.ell((x0 - base / 2 * .89 * np.cos(u), .80 * n + .185 * n * .89 * np.sin(u)), (5.5, 5.5), rgb('c9aeb9'))
    return (np.clip(c.im, 0, 1) * 255).astype(np.uint8)


def satin(n=1024, seed=8):
    """缎面：几乎白，带极细的横竖丝光。颜色走顶点。"""
    r = rng(seed)
    x = sum(a * np.sin(2 * np.pi * (np.arange(n) / n * f + r.uniform())) for f, a in ((7, .5), (17, .6), (41, .6), (97, .5), (211, .4)))
    y = sum(a * np.sin(2 * np.pi * (np.arange(n) / n * f + r.uniform())) for f, a in ((230, .6), (333, .5)))
    v = .955 + .012 * x[None] + .008 * y[:, None] + .02 * noise(n, 6, r)
    return np.repeat((np.clip(v, 0, 1) * 255).astype(np.uint8)[..., None], 3, 2)


def glitter(n=1024, seed=9):
    """彩玻璃翅膀：几乎白，撒亮片和小星芒。"""
    r = rng(seed)
    c = Canvas(0, 0, 1, n, n, (.90, .88, .93))
    c.im *= (1 + .05 * noise(n, 8, r))[..., None].astype(np.float32)
    for _ in range(420):
        s = r.choice([1.5, 2.4, 3.6, 5.5], p=[.45, .3, .17, .08])
        _wrap(c, lambda a, b: c.ell((a, b), (s, s), (1, 1, 1), r.uniform(.5, 1)), (r.uniform(0, n), r.uniform(0, n), 8))
    for _ in range(26):
        s = r.uniform(12, 26)
        _wrap(c, lambda a, b: _star(c, a, b, s, (1, 1, 1), .09), (r.uniform(0, n), r.uniform(0, n), 30))
    return (np.clip(c.im, 0, 1) * 255).astype(np.uint8)


def textures():
    return {'Sky': sky(), 'Lace': lace(), 'Satin': satin(), 'Wing': glitter()}


if __name__ == '__main__':
    for k, v in textures().items():
        cv2.imwrite(str(GEN / f'tex/{k}.png'), v[..., ::-1])
    t = [cv2.resize(cv2.imread(str(GEN / f'tex/{k}.png')), (640, 640), interpolation=cv2.INTER_AREA) for k in ('Sky', 'Lace', 'Wing')]
    cv2.imwrite(str(GEN / 't_fab.png'), np.hstack(t))
