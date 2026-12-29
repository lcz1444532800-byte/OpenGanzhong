"""做旧：路面的坑洼、补丁、裂缝、井盖、泥印，墙上的水痕、返黄、掉砖、剥皮。每一处形状都是随机长出来的，不重样。

依据：校庆片 V0001:302（小路被黄泥染过）、V0001:511（路口沥青深浅不匀、食堂落水管旁瓷砖发黄、挑檐底受潮剥皮）、P0001、P0004（主路）。
"""
import math
import re

import numpy as np

import natural as nt
import worn
from meshkit import Mesh

ROAD = ("Asphalt", "AsphaltPatch", "AsphaltDust", "AsphaltDark", "Tar", "LineWhite", "LineYellow", "Silt", "SoilDry")


def _ribbon(m, mat, p, w, z):
    """沿折线的细长条，宽度逐点给。"""
    t = np.gradient(p, axis=0)
    o = np.stack([-t[:, 1], t[:, 0]], 1) / (np.linalg.norm(t, axis=1)[:, None] + 1e-9) * np.broadcast_to(w, len(p))[:, None]
    g = np.stack([np.column_stack([p + o, np.full(len(p), z)]), np.column_stack([p - o, np.full(len(p), z)])])
    m.grid(mat, g, np.broadcast_to([0., 0, 1], g.shape).copy(), g[..., [1, 0]] * [1, -1])


def crack(m, rng, x, y, a, L, z, ok=lambda x, y: True, branch=.5, w=.0085):
    """弯弯曲曲的裂缝，半路会分叉；有的后来灌过沥青，更黑更宽。"""
    a0, p = a, [np.array([x, y], float)]
    for _ in range(max(4, int(L / .15))):
        a += rng.normal(0, .30) - .12 * (a - a0)
        q = p[-1] + .15 * np.array([math.cos(a), math.sin(a)])
        if not ok(*q):
            break
        p.append(q)
    if len(p) < 5:
        return
    p = np.array(p)
    k = np.linspace(0, 1, len(p))
    _ribbon(m, "Tar", p, np.clip(w * (1 + .8 * nt.noise(k * L, 0 * k + x, .9, 71)) * np.minimum(1, 5 * (1 - k) + .15), .0015, None), z)
    if branch and rng.random() < branch and L > 1.2:
        i = int(rng.integers(3, len(p) - 1))
        crack(m, rng, *p[i], a0 + rng.choice((-1, 1)) * rng.uniform(.6, 1.2), L * rng.uniform(.3, .55), z, ok, branch * .7, w * .75)


def patch(m, rng, x, y, lx, ly, z, yaw=0.0):
    """挖开又补上的一块：四边不直，边上灌一圈沥青。"""
    c, s = math.cos(yaw), math.sin(yaw)
    q = np.array([(u * lx / 2, v * ly / 2) for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) + rng.normal(0, .06, (4, 2))
    k = np.stack([x + q[:, 0] * c - q[:, 1] * s, y + q[:, 0] * s + q[:, 1] * c], 1)
    m.quad("AsphaltPatch", *[(*v, z) for v in k], (0, 0, 1))
    for a, b in zip(k, np.roll(k, -1, 0)):
        t = np.linspace(0, 1, max(4, int(np.linalg.norm(b - a) / .14)))[:, None]
        _ribbon(m, "Tar", a * (1 - t) + b * t + rng.normal(0, .009, (len(t), 2)), rng.uniform(.010, .020, len(t)), z + .0012)


def stain(m, rng, mat, x, y, r, z, sq=1.0, yaw=0.0, n=64, crumbs=True):
    """路上一大片边缘毛糙的印子（泥、油、水渍）。边外再散一圈小碎斑，不然像剪纸贴上去的。"""
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    k = r * np.clip(1 + sum(rng.uniform(.06, .30) / i ** .6 * np.sin(i * a + rng.uniform(0, 6)) for i in (2, 3, 5, 8, 13)) + rng.normal(0, .075, n), .2, None)
    u, v = k * np.cos(a), sq * k * np.sin(a)
    p = np.stack([x + u * math.cos(yaw) - v * math.sin(yaw), y + u * math.sin(yaw) + v * math.cos(yaw)], 1)
    for i in range(n):
        t = np.array([[(x, y, z), (*p[i], z), (*p[(i + 1) % n], z)]])
        m.tris(mat, t, np.full((1, 3, 3), [0, 0, 1.]), t[..., [1, 0]] * [1, -1])
    for _ in range(int(16 + 22 * min(r, 1.5)) if crumbs else 0):  # 碎斑
        i, s = int(rng.integers(n)), r * rng.uniform(.015, .075)
        o = p[i] + (p[i] - [x, y]) * rng.exponential(.10) + rng.normal(0, .03 * r, 2)
        w = np.sort(rng.uniform(0, 2 * math.pi, 5))[::1]
        q = np.column_stack([o + s * np.stack([np.cos(w), np.sin(w)], 1) * rng.uniform(.5, 1.2, (5, 1)), np.full(5, z)])
        t = np.stack([np.stack([np.array([*o, z]), q[j], q[(j + 1) % 5]]) for j in range(5) if (w[(j + 1) % 5] - w[j]) % (2 * math.pi) < math.pi])
        m.tris(mat, t, np.full(t.shape, [0, 0, 1.]), t[..., [1, 0]] * [1, -1])


def manhole(m, rng, F, x, y, z, square=False):
    """井盖：四周一圈后补的水泥，盖子比路面略低。"""
    nt.blob(m, rng, "Mortar", x, y, rng.uniform(.52, .68), z + .003, 26)
    if square:
        w = .38
        F.box("Rust", x - w, x + w, y - w, y + w, z - .05, z + .0085, "u"), F.box("Dark", x - w + .03, x + w - .03, y - w + .03, y + w - .03, z - .05, z + .0150, "u")
        for i in np.arange(-.30, .31, .10):
            F.box("Rust", x - .31, x + .31, y + i - .012, y + i + .012, z, z + .0205, "u", 0)
        return
    m.cyl("Rust", x, y, .36, z - .05, z + .0085, n=36, cap=True), m.cyl("Dark", x, y, .33, z - .05, z + .0150, n=36, cap=True)
    for k in range(-4, 5):
        L = math.sqrt(max(.30 ** 2 - (k * .065) ** 2, 0))
        F.box("Rust", x - L, x + L, y + k * .065 - .011, y + k * .065 + .011, z, z + .0205, "u", 0)


class Dents:
    """路面的坑和塌陷。先登记，最后一次压到路面上，标线和裂缝会跟着一起凹下去。"""

    def __init__(self):
        self.q = []

    def sink(self, rng, x, y, r, d):
        """大片缓缓塌下去一两厘米。"""
        self.q.append((x, y, r, d, rng.uniform(0, 6), rng.uniform(0, 6), 1.0))

    def hole(self, m, rng, x, y, r, z, ok=lambda x, y: True):
        """坑：边沿陡，底下露石子和土，四周放射状裂缝，碎渣散在旁边。"""
        self.q.append((x, y, r, rng.uniform(.022, .034), rng.uniform(0, 6), rng.uniform(0, 6), .38))
        stain(m, rng, "AsphaltDark", x, y, r * 1.12, z + .0062), stain(m, rng, "Silt", x, y, r * .66, z + .0084, crumbs=False)
        for i in range(int(rng.integers(3, 6))):
            a = rng.uniform(0, 6.28)
            crack(m, rng, x + r * .95 * math.cos(a), y + r * .95 * math.sin(a), a + rng.normal(0, .4), rng.uniform(.5, 1.6), z + .0076, ok, .4)
        for _ in range(int(26 * r / .4)):
            a, q, s = rng.uniform(0, 6.28), r * rng.uniform(.1, 1.7) ** 1.0, rng.uniform(.006, .017)
            px, py = x + q * math.cos(a), y + q * math.sin(a)
            h = z + float(self(px, py))
            m.cyl("StoneGrey2" if rng.random() < .6 else "Tar", px, py, s, h + .002, h + .006 + s * rng.uniform(.6, 1.1), n=5, r1=s * .55, cap=True)

    def __call__(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        z = np.zeros(np.broadcast(x, y).shape)
        for cx, cy, r, d, p, q, s in self.q:
            t = np.arctan2(y - cy, x - cx)
            rho = np.hypot(x - cx, y - cy) / (r * (1 + .16 * np.sin(2 * t + p) + .10 * np.sin(5 * t + q)))
            z -= d * nt.fade(1 - rho, 0, s)
        return z

    def press(self, m):
        """只细分坑附近的三角形，再压下去。"""
        if not self.q:
            return
        Q = np.array([q[:3] for q in self.q])
        for mat in [k for k in ROAD if k in m.d]:
            p, n, u = (np.concatenate([q[i] for q in m.d[mat]]).reshape(-1, 3, d) for i, d in ((0, 3), (1, 3), (2, 2)))
            lo, hi = p[..., :2].min(1), p[..., :2].max(1)
            near = np.zeros(len(p), bool)
            for x, y, r in Q:
                near |= (lo[:, 0] < x + 1.4 * r) & (hi[:, 0] > x - 1.4 * r) & (lo[:, 1] < y + 1.4 * r) & (hi[:, 1] > y - 1.4 * r)
            near &= p[..., 2].max(1) < .11
            keep, todo = [(p[~near], n[~near], u[~near])], (p[near], n[near], u[near])
            for _ in range(24):  # 靠近坑的继续劈，远的就停
                if not len(todo[0]):
                    break
                a, b, c = todo
                e = np.linalg.norm(a[:, [1, 2, 0]] - a, axis=2)
                lo, hi = a[..., :2].min(1), a[..., :2].max(1)
                lim = np.full(len(a), 99.0)
                for x, y, r in Q:
                    hit = (lo[:, 0] < x + 1.3 * r) & (hi[:, 0] > x - 1.3 * r) & (lo[:, 1] < y + 1.3 * r) & (hi[:, 1] > y - 1.3 * r)
                    lim[hit] = np.minimum(lim[hit], np.clip(r * .22, .07, .45))
                big = e.max(1) > lim
                keep.append((a[~big], b[~big], c[~big]))
                a, b, c, k = a[big], b[big], c[big], e[big].argmax(1)
                if not len(a):
                    break
                r, i, j, l = np.arange(len(a)), k, (k + 1) % 3, (k + 2) % 3
                mid = [(v[r, i] + v[r, j]) / 2 for v in (a, b, c)]
                todo = [np.concatenate([np.stack([v[r, i], w, v[r, l]], 1), np.stack([w, v[r, j], v[r, l]], 1)]) for v, w in zip((a, b, c), mid)]
            p, n, u = (np.concatenate([k[i] for k in keep]).astype(np.float32) for i in range(3))
            z, e = self(p[..., 0], p[..., 1]), .02
            ln = np.linalg.norm(n, axis=2, keepdims=True)
            n /= np.maximum(ln, 1e-9)
            f = (z != 0) & (n[..., 2] > .9)
            n[..., 0][f] -= ((self(p[..., 0] + e, p[..., 1]) - z) / e)[f]
            n[..., 1][f] -= ((self(p[..., 0], p[..., 1] + e) - z) / e)[f]
            n *= ln / (np.linalg.norm(n, axis=2, keepdims=True) + 1e-9)
            p[..., 2] += z
            m.d[mat] = [(p.reshape(-1, 3), n.reshape(-1, 3), u.reshape(-1, 2))]


# ---------------------------------------------------------------- 墙
SIZEOF = dict((a, (b, c)) for a, b, c in re.findall(r'"(\w+)": \("(\w+)", ([\d.]+)', worn._blk))
FAINT = {"GymWhite": .45, "GymGrey": .45, "Panel": .4, "PanelH": .4}      # 2021 年以后的两栋楼，水痕淡


def clean(mat):
    """脏色材质对应的干净色：同一张贴图、同样大小，去掉末尾的 D 或 S。没有就返回 None。"""
    b = mat[:-1]
    return b if mat[-1:] in "DS" and b in SIZEOF and SIZEOF[b] == SIZEOF.get(mat) else None


def soft(F, mat, S, Z, o, W, down=False):
    """一片边缘化开的水渍：S、Z、W 都是 (行, 列)，W 是 0～1 的轻重。材质和墙是同一种，W=0 的地方看不出接缝。"""
    W = np.clip(W * FAINT.get(mat, 1.0), 0, 1)
    P = np.array([[F.pt(s, z, o) if down else F.pt(s, o, z) for s, z in zip(a, b)] for a, b in zip(S, Z)], float)
    n = np.broadcast_to(np.array([0, 0, -1.] if down else F.vec(0, 1, 0), float), P.shape)
    t = np.array([-F.o[1], F.o[0]])
    uv = np.stack([P[..., 1], -P[..., 0]], -1) if down else np.stack([P[..., :2] @ t, -P[..., 2]], -1)
    F.m.grid(mat, P, worn.wash(n, W), uv)


def leaky(F, s, z, thr=.30):
    """这块墙是不是真漏水（0 = 不漏）。按世界位置长成一片一片的：大部分墙是干净的，少数几处聚着几道，免得到处均匀地撒。"""
    p = F.pt(s, 0, z)
    a = p[0] + .83 * p[1]
    g = float(nt.noise(a, z * 1.7 + 37, 5.3, 911) * .75 + nt.noise(a, z * 2.3, 1.9, 912) * .45)
    return min(1.0, max(0.0, (g - thr) * 2.6))


def run(F, rng, mat, s, z, w, L, o, taper=.35, k=1.0, thr=.30):
    """从 z 往下淌的一道水痕：由几股粗细长短不一的细流并成，上重下轻，边是化开的。thr 越小越容易有；-9 是一定有（落水管、泄水口底下）。"""
    g = leaky(F, s, z, thr)
    if g < .05:
        return
    base = clean(mat)
    if thr > -5:      # 每一处的宽窄、长短、深浅都各是各的
        L, w, k = min(L * rng.lognormal(-.1, .5) * (.6 + g), L * 1.25), w * rng.lognormal(0, .45), k * (.35 + .65 * g)
    k *= .75
    if base is None:
        n = max(5, int(L / .16))
        t = np.linspace(0, 1, n)
        c = s + np.cumsum(rng.normal(0, .010, n)) + .02 * np.sin(t * rng.uniform(4, 9) + rng.uniform(0, 6))
        h = w / 2 * np.clip((1 - (1 - taper) * t) * (1 + rng.normal(0, .16, n)), .1, None) * np.minimum(1, 6 * (1 - t) + .05)
        for i in range(n - 1):
            F.m.quad(mat, *[F.pt(a, o, b) for a, b in ((c[i] - h[i], z - L * t[i]), (c[i] + h[i], z - L * t[i]), (c[i + 1] + h[i + 1], z - L * t[i + 1]), (c[i + 1] - h[i + 1], z - L * t[i + 1]))], F.vec(0, 1, 0))
        return
    nc, nr = int(np.clip(round(w / .028) + 4, 5, 13)), int(np.clip(round(L / .24) + 2, 4, 11))
    t = np.linspace(0, 1, nr)[:, None] ** 1.15
    u = np.linspace(-1, 1, nc)[None]
    amp, far = rng.uniform(.45, 1, nc) * np.clip((1 - np.abs(u[0])) * 2.6, 0, 1), rng.uniform(.45, 1.05, nc)
    drift = np.cumsum(rng.normal(0, .004, (nr, 1)), 0)
    S = s + drift + u * (w * .62) * (1 - .22 * t)
    W = amp * np.clip(1 - t / far, 0, 1) ** .75 * (1 + rng.normal(0, .10, (nr, nc)))
    W[0] = np.maximum(W[0], .9 * amp)
    W[:, [0, -1]] = 0
    W[-1] = 0
    soft(F, base, S, np.broadcast_to(z - L * t, S.shape), o, W * k * rng.uniform(.62, 1.0))


def damp(F, rng, mat, s, z, r, o, sq=1.0, n=26, down=False, k=.7):
    """一片潮斑或剥皮。down=True 是朝下的面（挑檐底），这时 z 当成 o 方向。"""
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    q = r * np.clip(1 + sum(rng.uniform(.08, .30) / i ** .6 * np.sin(i * a + rng.uniform(0, 6)) for i in (2, 3, 5, 8)) + rng.normal(0, .05, n), .2, None)
    base = clean(mat)
    if base:
        a, q = np.r_[a, a[:1]], np.r_[q, q[:1]]
        g = np.array([.02, .45, .78, 1.12])[:, None] * q
        W = np.array([.85, .75, .55, 0])[:, None] * np.ones_like(g) * np.r_[(v := rng.uniform(.6, 1, n)), v[:1]] * k
        soft(F, base, s + g * np.cos(a), z + sq * g * np.sin(a), o, W, down)
        return
    P = [(s + v * math.cos(b), z + sq * v * math.sin(b)) for v, b in zip(q, a)]
    f = (lambda p: F.pt(p[0], p[1], o)) if down else (lambda p: F.pt(p[0], o, p[1]))
    nr = (0, 0, -1) if down else F.vec(0, 1, 0)
    for p, v in zip(P, P[1:] + P[:1]):
        F.m.tris(mat, np.array([[f((s, z)), f(p), f(v)]]), np.full((1, 3, 3), nr, float), np.array([[_uv(F, *c, down) for c in ((s, z), p, v)]]))


def _uv(F, s, z, down):
    p = F.pt(s, z if down else 0, 0)
    if down:
        return (p[1], -p[0])
    t = np.array([-F.o[1], F.o[0]])
    return (float(np.dot(p[:2], t)), -z)


def tiles(F, rng, mat, s, z, n, o, size=.1, hit=None):
    """按砖缝成片掉的、后来换过的方砖：从一块往旁边长。hit(s, z) 说明那里是不是实墙。"""
    t = np.array([-F.o[1], F.o[0]])
    base, sg = float(np.dot(F.p0, t)), float(np.dot(F.a, t))
    cell, todo = set(), [(math.floor((base + sg * s) / size), math.floor(z / size))]
    while todo and len(cell) < n:
        c = todo.pop(int(rng.integers(len(todo))))
        if c in cell:
            continue
        a, b = sorted(((c[0] * size - base) / sg, ((c[0] + 1) * size - base) / sg))
        if hit and not (hit(a, c[1] * size) and hit(b, (c[1] + 1) * size)):
            continue
        cell.add(c)
        F.face(mat, a, b, c[1] * size, (c[1] + 1) * size, o)
        todo += [(c[0] + i, c[1] + j) for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1)) if rng.random() < .6]


def split_wall(F, rng, s, z, a, L, o, ok, w=.0026, mat="Tar", branch=.35):
    """墙上的裂缝：细、折来折去，偶尔分叉。a 是走向（0 朝 s 正方向，pi/2 朝上）。"""
    a0, p = a, [(s, z)]
    for _ in range(max(4, int(L / .07))):
        a += rng.normal(0, .38) - .16 * (a - a0)
        q = (p[-1][0] + .07 * math.cos(a), p[-1][1] + .07 * math.sin(a))
        if not ok(*q):
            break
        p.append(q)
    n = len(p)
    if n < 6:
        return
    for i in range(n - 1):
        (u0, v0), (u1, v1) = p[i], p[i + 1]
        d = math.hypot(u1 - u0, v1 - v0)
        k0, k1 = (w * (1 - .85 * j / n) for j in (i, i + 1))
        nx, nz = -(v1 - v0) / d, (u1 - u0) / d
        F.m.quad(mat, F.pt(u0 - nx * k0, o, v0 - nz * k0), F.pt(u1 - nx * k1, o, v1 - nz * k1), F.pt(u1 + nx * k1, o, v1 + nz * k1), F.pt(u0 + nx * k0, o, v0 + nz * k0), F.vec(0, 1, 0))
    if rng.random() < branch and n > 12:
        i = int(rng.integers(4, n - 4))
        split_wall(F, rng, *p[i], a0 + rng.choice((-1, 1)) * rng.uniform(.5, 1.1), L * .4, o, ok, w * .7, mat, 0)


def weather(F, rng, s0, s1, z0, z1, holes, o, dark, new=None, bare=None, k=1.0, top=True, foot=True, cracks=True, wet=None):
    """一面抹灰或涂料墙的旧：窗台两角和压顶淌下来的水痕、窗角的斜裂缝、后来补刷的一块、剥皮、墙根返潮。
    holes 是 (s0, s1, z0, z1)；dark、new、bare 是同一种墙的脏色、补刷色和露出来的底子；k 是掉皮、开裂、补刷的轻重，wet 是水痕的轻重（默认比 k 重：老楼主要是脏，不是破）。"""
    if s1 - s0 < .35:
        return
    wet = 1.4 * k if wet is None else wet

    def solid(s, z):
        return s0 + .02 < s < s1 - .02 and z0 < z < z1 and not any(q[0] - .03 < s < q[1] + .03 and q[2] - .03 < z < q[3] + .03 for q in holes)

    def room(s, z, w):
        L = 0
        while L < 6 and solid(s - w / 2 - .03, z - L - .05) and solid(s + w / 2 + .03, z - L - .05):
            L += .1
        return L
    for q in holes:
        for s in (q[0] + rng.uniform(-.02, .1), q[1] - rng.uniform(-.02, .1), *rng.uniform(q[0] + .2, max(q[0] + .21, q[1] - .2), 2)):
            if rng.random() < .55 * wet:
                w = rng.uniform(.03, .14)
                L = min(room(s, q[2] - .05, w), rng.gamma(2.0, .36) + .15)
                if L > .25:
                    run(F, rng, dark, s, q[2] - .03, w, L, o + .0065)
        if cracks and rng.random() < .16 * k:   # 窗角斜着裂开，最常见
            sx, up = rng.choice((0, 1)), rng.choice((0, 1))
            a = math.radians(rng.uniform(35, 60))
            split_wall(F, rng, q[sx] + (.035 if sx else -.035), q[2 + up] + (.035 if up else -.035), (a if up else -a) if sx else (math.pi - a if up else math.pi + a), rng.uniform(.4, 1.5), o + .0165, solid)
    if top:
        for s in np.arange(s0 + .2, s1 - .1, .42):
            s += rng.uniform(-.2, .2)
            if rng.random() < .42 * wet:
                w = rng.uniform(.04, .30)
                L = min(room(s, z1 - .02, w), rng.gamma(1.6, .5) + .12)
                if L > .25:
                    run(F, rng, dark, s, z1 - .004, w, L, o + .0065)
    A = (s1 - s0) * (z1 - z0)
    if new:
        for _ in range(rng.poisson(A / 55 * k)):   # 滚筒补刷：近似方块，边毛
            w, h = rng.uniform(.4, 1.5), rng.uniform(.3, 1.2)
            s, z = rng.uniform(s0, s1), rng.uniform(z0, z1)
            if all(solid(s + i * w / 2, z + j * h / 2) for i in (-1.05, 0, 1.05) for j in (-1.05, 0, 1.05)):
                n = 12
                e = lambda: rng.normal(0, .012, n)  # noqa: E731
                a, b = z - h / 2 + np.linspace(0, h, n), None
                l, r = s - w / 2 + e(), s + w / 2 + e()
                for i in range(n - 1):
                    F.m.quad(new, F.pt(l[i], o + .0065, a[i]), F.pt(r[i], o + .0065, a[i]), F.pt(r[i + 1], o + .0065, a[i + 1]), F.pt(l[i + 1], o + .0065, a[i + 1]), F.vec(0, 1, 0))
    if bare:
        for _ in range(rng.poisson(A / 48 * k)):   # 起皮掉了，多在下半截
            s, z, r = rng.uniform(s0, s1), z0 + (z1 - z0) * rng.beta(.7, 1.7), rng.uniform(.05, .26)
            if all(solid(s + 1.5 * r * i, z + 1.5 * r * j) for i in (-1, 0, 1) for j in (-1, 0, 1)):
                damp(F, rng, dark, s, z, r * 1.25, o + .0100, rng.uniform(.6, 1.4)), damp(F, rng, bare, s, z, r, o + .0130, rng.uniform(.6, 1.4))
    if foot:
        for _ in range(rng.poisson((s1 - s0) / 1.7 * wet)):   # 墙根返潮：贴着地往上洇
            s, r = rng.uniform(s0, s1), rng.uniform(.16, .55)
            if leaky(F, s, z0, .1) and solid(s - r * 1.35, z0 + .06) and solid(s + r * 1.35, z0 + .06) and solid(s - r, z0 + r) and solid(s + r, z0 + r):
                h = r * rng.uniform(.5, 1.1)
                t = np.linspace(s - r * 1.3, s + r * 1.3, 15)
                y = z0 + np.maximum(h * np.sin(np.linspace(0, math.pi, 15)) ** .6 * (1 + rng.normal(0, .16, 15)), .004)
                if clean(dark):
                    e = np.minimum(1, 5 * (1 - np.abs(np.linspace(-1, 1, 15))))
                    soft(F, clean(dark), np.stack([t] * 4), z0 + .002 + (y - z0) * np.array([0, .4, .8, 1.25])[:, None], o + .0065, np.array([.85, .7, .45, 0])[:, None] * e * rng.uniform(.6, 1, 15))
                    continue
                for i in range(14):
                    F.m.quad(dark, F.pt(t[i], o + .0065, z0 + .002), F.pt(t[i + 1], o + .0065, z0 + .002), F.pt(t[i + 1], o + .0065, y[i + 1]), F.pt(t[i], o + .0065, y[i]), F.vec(0, 1, 0))
    if cracks:
        for _ in range(rng.poisson(A / 90 * k)):
            s, z = rng.uniform(s0, s1), rng.uniform(z0, z1)
            if solid(s, z):
                split_wall(F, rng, s, z, rng.choice((0, math.pi / 2, 1.0, 2.2)) + rng.normal(0, .2), rng.uniform(.8, 3.2), o + .0165, solid)


def square_wall(F, rng, s0, s1, z0, z1, holes, o, mats=("SquareTileD", "SquareTileN", "Mortar"), size=.11, k=1.0):
    """方砖墙的旧：窗台两角和压顶往下的水痕、成片掉砖和换过的砖、墙根返潮。mats 是脏的、新换的、露出来的灰底；size 是砖连缝多大；k 轻重。"""
    dark, new, bare = mats

    def solid(s, z):
        return s0 + .02 < s < s1 - .02 and z0 < z < z1 and not any(q[0] - .02 < s < q[1] + .02 and q[2] - .02 < z < q[3] + .02 for q in holes)

    def room(s, z, w):  # 从这儿往下多长都是实墙
        L = 0
        while solid(s - w / 2 - .03, z - L - .05) and solid(s + w / 2 + .03, z - L - .05):
            L += .1
        return L
    if s1 - s0 < .4:
        return
    for q in holes:
        for s in (q[0] + .07, q[1] - .07, *rng.uniform(q[0] + .3, max(q[0] + .31, q[1] - .3), 1)):
            if rng.random() < .62 * k:
                w = rng.uniform(.04, .15)
                L = min(room(s, q[2] - .03, w), rng.gamma(2.2, .38) + .2)
                if L > .3:
                    run(F, rng, dark, s, q[2] - .012, w, L, o + .0065)
    for s in np.arange(s0 + .3, s1 - .2, .55):  # 顶上淌下来的，长短差很多
        s += rng.uniform(-.25, .25)
        if rng.random() < .40 * k:
            w = rng.uniform(.05, .26)
            L = min(room(s, z1 - .02, w), rng.gamma(1.7, .55) + .15)
            if L > .3:
                run(F, rng, dark, s, z1 - .004, w, L, o + .0065)
    A = (s1 - s0) * (z1 - z0)
    for _ in range(rng.poisson(A / 26 * k)):   # 后来换过的砖：比旧的白
        tiles(F, rng, new, rng.uniform(s0, s1), rng.uniform(z0, z1), int(rng.integers(1, 14)), o + .0090, size, solid)
    for _ in range(rng.poisson(A / 34 * k)):   # 掉了砖，露出灰底
        tiles(F, rng, bare, rng.uniform(s0, s1), z0 + (z1 - z0) * rng.beta(.8, 1.4), int(rng.integers(1, 8)), o + .0125, size, solid)
    for _ in range(rng.poisson((s1 - s0) / 5 * k)):  # 墙根返潮发黄
        s, r = rng.uniform(s0, s1), rng.uniform(.12, .34)
        if z0 < 1.2 and solid(s - r * 1.3, z0 + .05) and solid(s + r * 1.3, z0 + .05) and solid(s, z0 + 1.3 * r) and solid(s - r, z0 + r) and solid(s + r, z0 + r):
            damp(F, rng, dark, s, z0 + .55 * r, r, o + .0040, .5)


def pane(m, rng, a, b, z0, z1, n, mats=("GlassDark", "GlassDark", "GlassDark", "GlassDarkB"), tilt=.007):
    """一块幕墙玻璃：每块装得都略有点歪，映出来的天和树是一块块错开的；不贴「屋里」的图，那样一眼看出重复。"""
    n = np.asarray(n, float) + rng.normal(0, tilt, 3)
    m.quad(str(mats[int(rng.integers(len(mats)))]), (*a[:2], z0), (*b[:2], z0), (*b[:2], z1), (*a[:2], z1), n)
