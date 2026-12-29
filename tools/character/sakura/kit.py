"""照 Sakura 参考图从零建人物：公共工具。
单位 u = 02-Turnaround.png 的 1 像素（1 u = 0.17 厘米，她高 170 厘米）。X 向画面右（她的左手边），Y 向上（鞋底 0），Z 向前。
头部另有一套 03-Face.png 的像素坐标：hx / hy / hz 换过来。"""
import ctypes
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator, make_interp_spline

ROOT = Path(__file__).resolve().parents[3]
REF = ROOT / 'reference/character/sakura'
GEN = ROOT / 'generated/sakura'
U = .170                                    # 厘米 / u
CX, FOOT, SZ = 303.0, 1006.0, 763.0         # 02 图：正面中线、鞋底那行、侧面 z=0 那列
K = 3.165                                   # 03 图一个 u 有几像素
LEAN = 14.0                                 # 参考侧面整个上身前倾，站不稳；上身往后收这么多
hx = lambda p: (np.asarray(p, float) - 417) / K
hy = lambda p: 836 + (510 - np.asarray(p, float)) / K
hz = lambda p: (np.asarray(p, float) - 2098) / K + 78 - LEAN
_lib = ctypes.CDLL(str(ROOT / 'generated/sakura/raster.dll'))
rng = np.random.default_rng


def smooth(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def pch(xs, ys):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    o = np.argsort(xs)
    f = PchipInterpolator(xs[o], ys[o], axis=0)
    return lambda x: f(np.clip(x, xs.min(), xs.max()))


def spline(pts, n=None, ts=None):
    """过点的光滑曲线。给 n 就返回等弧长的 n 个点，不给就返回函数。"""
    pts = np.asarray(pts, float)
    if ts is None:
        d = np.linalg.norm(np.diff(pts, axis=0), axis=1) ** .5
        ts = np.concatenate([[0], np.cumsum(d)]) / d.sum()
    f = make_interp_spline(ts, pts, k=min(3, len(pts) - 1))
    if n is None:
        return lambda t: f(np.clip(t, 0, 1))
    q = f(np.linspace(0, 1, max(200, n * 6)))
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    return np.stack([np.interp(np.linspace(0, s[-1], n), s, q[:, i]) for i in range(q.shape[1])], 1)


def rgb(h):
    h = h.lstrip('#')
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) / 255.


def mixc(a, b, t):
    t = np.asarray(t, float)[..., None]
    return np.asarray(a) * (1 - t) + np.asarray(b) * t


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


# ------------------------------------------------ 网格
def normals(P, I):
    f = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]])
    N = np.stack([np.bincount(I.ravel(), np.repeat(f[:, k], 3), len(P)) for k in range(3)], 1)
    return unit(N)


class Mesh:
    """mat 材质组；C 顶点颜色（sRGB 0~1）；part 部件名（决定跟哪根骨头）。"""

    def __init__(self, mat, P, I, T=None, C=None, N=None, part='', weld=True):
        self.mat, self.part = mat, part or mat
        self.P, self.I = np.asarray(P, float).reshape(-1, 3), np.asarray(I, int).reshape(-1, 3)
        n = len(self.P)
        self.T = np.zeros((n, 2)) if T is None else np.asarray(T, float).reshape(-1, 2)
        C = np.ones(3) if C is None else np.asarray(C, float)
        self.C = np.broadcast_to(C.reshape(-1, 3), (n, 3)).copy()
        self.N = N if N is not None else (self.weld_normals() if weld else normals(self.P, self.I))

    def weld_normals(self):
        N = np.zeros_like(self.P)
        f = np.cross(self.P[self.I[:, 1]] - self.P[self.I[:, 0]], self.P[self.I[:, 2]] - self.P[self.I[:, 0]])
        _, inv = np.unique(np.round(self.P, 3), axis=0, return_inverse=True)
        inv = inv.ravel()
        ii = inv[self.I].ravel()
        s = np.stack([np.bincount(ii, np.repeat(f[:, k], 3), inv.max() + 1) for k in range(3)], 1)
        return unit(s)[inv]

    def flat(self):
        """每个面单独的法线：宝石、星星用。"""
        P, T, C = self.P[self.I].reshape(-1, 3), self.T[self.I].reshape(-1, 2), self.C[self.I].reshape(-1, 3)
        I = np.arange(len(P)).reshape(-1, 3)
        return Mesh(self.mat, P, I, T, C, N=np.repeat(unit(np.cross(P[1::3] - P[::3], P[2::3] - P[::3])), 3, 0), part=self.part)

    def xf(self, R=None, t=(0, 0, 0), s=1.0):
        R = np.eye(3) if R is None else np.asarray(R, float)
        self.P = (self.P * s) @ R.T + np.asarray(t, float)
        self.N = unit(self.N @ R.T)
        return self

    def copy(self):
        return Mesh(self.mat, self.P.copy(), self.I.copy(), self.T.copy(), self.C.copy(), self.N.copy(), self.part)

    def flip(self):
        self.I, self.N = self.I[:, ::-1].copy(), -self.N
        return self


def mirror(m):
    q = m.copy()
    q.P[:, 0] *= -1
    q.N[:, 0] *= -1
    q.I = q.I[:, ::-1].copy()
    return q


def merge(ms, mat=None, part=None):
    n = np.cumsum([0] + [len(m.P) for m in ms])
    return Mesh(mat or ms[0].mat, np.concatenate([m.P for m in ms]), np.concatenate([m.I + k for m, k in zip(ms, n)]), np.concatenate([m.T for m in ms]),
                np.concatenate([m.C for m in ms]), np.concatenate([m.N for m in ms]), part or ms[0].part)


def grid(mat, P, T=None, C=None, flip=False, wrap=False, **k):
    r, c = P.shape[:2]
    if T is None:
        T = np.stack(np.meshgrid(np.linspace(0, 1, c), np.linspace(0, 1, r)), -1)
    q = np.arange(r * c).reshape(r, c)
    a, b, d, e = q[:-1, :-1].ravel(), q[:-1, 1:].ravel(), q[1:, :-1].ravel(), q[1:, 1:].ravel()
    I = np.concatenate([np.stack([a, d, b], 1), np.stack([b, d, e], 1)])
    if flip:
        I = I[:, ::-1]
    A = P.reshape(-1, 3)
    ar = np.linalg.norm(np.cross(A[I[:, 1]] - A[I[:, 0]], A[I[:, 2]] - A[I[:, 0]]), axis=1)
    return Mesh(mat, A, I[ar > 1e-9], T.reshape(-1, 2), None if C is None else np.broadcast_to(C, P.shape).reshape(-1, 3), **k)


def frames(C, up=(0, 0, 1)):
    """沿曲线平行搬运的坐标架：切线 t、侧向 a、法向 b。"""
    t = unit(np.gradient(C, axis=0))
    up = np.asarray(up, float)
    if up.ndim == 2:
        a = unit(np.cross(up, t))
        return t, a, np.cross(t, a)
    a = np.cross(up, t[0])
    if np.linalg.norm(a) < 1e-3:
        a = np.cross((1, 0, 0), t[0])
    A = [unit(a)]
    for i in range(1, len(t)):
        q = A[-1] - t[i] * (A[-1] @ t[i])
        A.append(unit(q))
    A = np.array(A)
    return t, A, np.cross(t, A)


def tube(mat, C, R, seg=8, up=(0, 0, 1), caps=True, closed=False, C0=None, vs=1.0, flatten=1.0, **k):
    """沿曲线的管子。R 半径（常数或每点），flatten 是法向压扁。"""
    C = np.asarray(C, float)
    n = len(C)
    R = np.broadcast_to(np.asarray(R, float), (n,))
    t, a, b = frames(np.vstack([C[-2], C, C[1]])[0:] if closed else C, up)
    if closed:
        t, a, b = t[1:-1], a[1:-1], b[1:-1]
    th = np.linspace(0, 2 * np.pi, seg + 1)
    P = C[:, None] + R[:, None, None] * (np.cos(th)[None, :, None] * a[:, None] + flatten * np.sin(th)[None, :, None] * b[:, None])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
    T = np.stack(np.broadcast_arrays(np.linspace(0, 1, seg + 1)[None], (s / vs)[:, None]), -1)
    if caps and not closed:
        P = np.concatenate([np.repeat(C[None, :1], seg + 1, 1), P, np.repeat(C[None, -1:], seg + 1, 1)])
        T = np.concatenate([T[:1], T, T[-1:]])
        if C0 is not None and np.ndim(C0) == 2:
            C0 = np.concatenate([C0[:1], C0, C0[-1:]])
    col = None if C0 is None else (np.broadcast_to(np.asarray(C0)[:, None], P.shape) if np.ndim(C0) == 2 else np.asarray(C0))
    return grid(mat, P, T, col, **k)


def ellipsoid(mat, c, r, C=None, n=12, **k):
    v, u = np.meshgrid(np.linspace(0, np.pi, n + 1), np.linspace(0, 2 * np.pi, 2 * n + 1), indexing='ij')
    q = np.stack([np.sin(v) * np.cos(u), np.cos(v), -np.sin(v) * np.sin(u)], -1)
    return grid(mat, q * r + np.asarray(c, float), None, C, **k)


def rot(axis, deg):
    a, x = np.radians(deg), unit(np.asarray(axis, float))
    k = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def basis(n, up=(0, 1, 0)):
    """把正面朝 +Z、上朝 +Y 的小件转到朝 n。"""
    n = unit(np.asarray(n, float))
    x = np.cross(up, n)
    x = unit(x) if np.linalg.norm(x) > 1e-3 else np.array([1., 0, 0])
    return np.stack([x, np.cross(n, x), n], 1)


# ------------------------------------------------ 光栅
def raster(W, H, S, F, zb, fid, pid, bc, part, uv=None, alpha=None, cut=128):
    S, F = np.ascontiguousarray(S, np.float32), np.ascontiguousarray(F, np.int32)
    p = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    if alpha is not None:
        uv, alpha = np.ascontiguousarray(uv, np.float32), np.ascontiguousarray(alpha, np.uint8)
        _lib.raster(W, H, len(F), p(S), p(F), p(uv), p(alpha), alpha.shape[1], alpha.shape[0], cut, part, p(zb), p(fid), p(pid), p(bc))
    else:
        _lib.raster(W, H, len(F), p(S), p(F), None, None, 0, 0, 0, part, p(zb), p(fid), p(pid), p(bc))


def buffers(W, H):
    return np.full((H, W), -1e9, np.float32), np.full((H, W), -1, np.int32), np.zeros((H, W), np.int32), np.zeros((H, W, 2), np.float32)


def cam(az, el):
    a, e = np.radians(az), np.radians(el)
    f = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    r = np.array([np.cos(a), 0, -np.sin(a)])
    return f, r, np.cross(f, r)


def bil(im, uv):
    """双线性取贴图，0~1 坐标，行 0 在上；返回 0~1。uv 超出时平铺。"""
    h, w = im.shape[:2]
    x, y = (uv[..., 0] % 1) * w - .5, (uv[..., 1] % 1) * h - .5
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    g = lambda j, i: im[(y0 + j) % h, (x0 + i) % w].astype(np.float32)
    return ((g(0, 0) * (1 - fx) + g(0, 1) * fx) * (1 - fy) + (g(1, 0) * (1 - fx) + g(1, 1) * fx) * fy) / 255


SPEC = {'Gold': (.42, 14), 'Gem': (.9, 24), 'Shoe': (.55, 30), 'Satin': (.12, 10), 'Hair': (.0, 10), 'Eye': (0, 1)}
TWO = {'Gauze', 'Hair', 'Cloth', 'Satin', 'Lace', 'Sky', 'Wing', 'Lash'} | {a + b for a in ('Art', 'Bod', 'Out', 'Dark', 'Lite', 'Lace') for b in 'FB7'} | {'HairA', 'HairB', 'HairF', 'HairS', 'BodS', 'BodT', 'Liner', 'Art6'}
ART = {a + b for a in ('Art', 'Bod', 'Out', 'Dark', 'Lite', 'Lace') for b in 'FB7'} | {'HairA', 'HairB', 'HairF', 'HairS', 'BodS', 'BodT', 'Liner', 'Art6', 'ShoeA'}                       # 直接用原画笔触的布：明暗已经画在上面，只再加很轻的光影


def render(ms, tex, az=0, el=0, center=(0, 500, 0), vis=1010, size=(600, 1010), ss=2, line=1.0, bg=255, clay=False):
    """近似赛璐璐：贴图 × 顶点色 × 柔和明暗，外加轮廓线。tex = {材质: 图（RGB 或 RGBA，0~255）}"""
    W, H = size[0] * ss, size[1] * ss
    f, r, u = cam(az, el)
    s = H / vis
    zb, fid, pid, bc = buffers(W, H)
    FS = []
    for k, m in enumerate(ms):
        Q = m.P - np.asarray(center, float)
        S = np.stack([W / 2 + Q @ r * s, H / 2 - Q @ u * s, Q @ f], 1)
        t = tex.get(m.mat)
        al = t[..., 3] if t is not None and t.shape[2] == 4 else None
        F = m.I
        if m.mat not in TWO:
            A = S[F]
            F = F[(A[:, 1, 0] - A[:, 0, 0]) * (A[:, 2, 1] - A[:, 0, 1]) - (A[:, 2, 0] - A[:, 0, 0]) * (A[:, 1, 1] - A[:, 0, 1]) < 0]
        raster(W, H, S, F, zb, fid, pid, bc, k + 1, m.T % 1.0 if al is not None and m.T.max() <= 1 else m.T, al)
        FS.append(F)
    out = np.full((H, W, 3), bg / 255, np.float32)
    nz = np.zeros((H, W, 3), np.float32)
    L = unit(f * .62 + u * .70 - r * .35)
    Hv = unit(L + f)
    for k, m in enumerate(ms):
        ys, xs = np.nonzero(pid == k + 1)
        if not len(ys):
            continue
        tri = FS[k][fid[ys, xs]]
        w1, w2 = bc[ys, xs, :1], bc[ys, xs, 1:]
        mix = lambda A: A[tri[:, 0]] * (1 - w1 - w2) + A[tri[:, 1]] * w1 + A[tri[:, 2]] * w2
        N = unit(mix(m.N))
        if m.mat in TWO:
            N = np.where((N @ f)[:, None] < 0, -N, N)
        nz[ys, xs] = N
        d = np.clip(N @ L * .5 + .5, 0, 1)
        if clay:
            out[ys, xs] = np.array([.76, .75, .78]) * (.30 + .75 * d[:, None] ** 1.5)
            continue
        c = mix(m.C)
        t = tex.get(m.mat)
        if t is not None:
            c = c * bil(t[..., :3], mix(m.T))
        sh = smooth(.30, .62, d)[:, None]
        c = c * ((np.array([.88, .78, .92]) if m.mat == 'Hair' else np.array([.88, .82, .92]) if m.mat in ART else np.array([.97, .84, .85]) if m.mat == 'Skin' else np.array([.80, .74, .86])) * (1 - sh) + sh)
        a, p = SPEC.get(m.mat, (0, 1))
        if a:
            c = c + a * (np.clip(N @ Hv, 0, 1) ** p)[:, None] * (.35 + .65 * c)
        out[ys, xs] = c
    out = np.clip(out, 0, 1)
    if line:
        z = np.where(fid < 0, -60, zb)
        k = np.ones((3, 3), np.uint8)
        zg = z - cv2.erode(z, k)
        crease = np.linalg.norm(nz - cv2.blur(nz, (3, 3)), axis=2)
        e = np.clip(smooth(1.8, 5, zg) * .75 + smooth(.22, .5, crease) * .25, 0, 1) * line
        thin = np.isin(pid, [k + 1 for k, m in enumerate(ms) if m.mat == 'Hair'])
        e = np.where(thin, e * .55, e)
        wisp = np.isin(pid, [k + 1 for k, m in enumerate(ms) if m.mat in ('HairB', 'HairS')]).astype(np.uint8)          # 散开的薄发片：侧过来只剩一条线，不描边
        e = np.where(cv2.dilate(wisp, k) > 0, e * .12, e)
        e = np.where(cv2.dilate((fid >= 0).astype(np.uint8), k) > 0, e, 0)[..., None]
        base = cv2.erode(out, k)
        out = out * (1 - e) + base * np.array([.50, .36, .48]) * e
    out = (out * 255).astype(np.uint8)
    return cv2.resize(out, size, interpolation=cv2.INTER_AREA) if ss > 1 else out


def save(p, im):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), im[..., ::-1])


def ref(name, x0, y0, x1, y1, size=None):
    """参考图裁一块（RGB）；超出图边补白。"""
    a = cv2.imread(str(REF / name))[..., ::-1]
    h, w = a.shape[:2]
    o = np.full((y1 - y0, x1 - x0, 3), 255, np.uint8)
    X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    o[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] = a[Y0:Y1, X0:X1]
    return cv2.resize(o, size, interpolation=cv2.INTER_LANCZOS4 if size[0] > o.shape[1] else cv2.INTER_AREA) if size else o


def ao(ms, tex, n=64, res=900, bias=2.2, span=1100, center=(0, 500, 0), spread=1.0):
    """每个顶点能看到多少天：从 n 个方向打正交深度图，数没被挡住的次数。返回每个 mesh 一个 0~1 数组。"""
    g = np.pi * (3 - 5 ** .5)
    acc = [np.zeros(len(m.P)) for m in ms]
    tot = [np.zeros(len(m.P)) for m in ms]
    for i in range(n):
        y = 1 - (i + .5) / n * 1.75                                    # 天上多、地下少
        q = (1 - y * y) ** .5
        d = np.array([np.cos(g * i) * q, y, np.sin(g * i) * q])
        x = unit(np.cross((0, 1, 0) if abs(y) < .95 else (1, 0, 0), d))
        v = np.cross(d, x)
        zb, fid, pid, bc = buffers(res, res)
        SS = []
        for k, m in enumerate(ms):
            Q = m.P - np.asarray(center, float)
            S = np.stack([res / 2 + Q @ x * res / span, res / 2 - Q @ v * res / span, Q @ d], 1)
            t = tex.get(m.mat)
            raster(res, res, S, m.I, zb, fid, pid, bc, 1, m.T, t[..., 3] if t is not None and t.shape[2] == 4 else None)
            SS.append(S)
        w0 = .5 + .5 * max(y, -.3)
        for k, m in enumerate(ms):
            S = SS[k]
            c = m.N @ d
            if m.mat in TWO:
                c = np.abs(c)
            c = np.clip(c, 0, 1) * w0
            xi, yi = np.clip(S[:, 0].astype(int), 0, res - 1), np.clip(S[:, 1].astype(int), 0, res - 1)
            acc[k] += c * np.clip(1 - (zb[yi, xi] - S[:, 2] - bias) / bias, 0, 1)
            tot[k] += c
    return [a / np.maximum(t, 1e-6) for a, t in zip(acc, tot)]


def relax(m, a, n=30):
    """顶点数值沿网格抹匀，去掉遮蔽的麻点。"""
    from scipy.sparse import coo_matrix, diags
    _, inv = np.unique(np.round(m.P, 3), axis=0, return_inverse=True)
    inv = inv.ravel()
    k = inv.max() + 1
    cnt = np.bincount(inv, minlength=k)
    v = np.bincount(inv, a, k) / cnt
    e = inv[np.concatenate([m.I[:, [0, 1]], m.I[:, [1, 2]], m.I[:, [2, 0]]])]
    A = coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (k, k)).tocsr()
    A = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(n):
        v = .35 * v + .65 * (A @ v)
    return v[inv]


SHADE = {'Hair': ((.88, .75, .92), .02, .34, 6), 'Skin': ((.90, .72, .76), .05, .55, 60), 'Satin': ((.82, .60, .74), .03, .42, 10), 'Lace': ((.93, .85, .89), .03, .40, 10),
         'Sky': ((.60, .50, .68), .05, .50, 10), 'Gauze': ((.88, .78, .88), .03, .42, 10), 'Sock': ((.86, .74, .82), .05, .5, 20), 'Gold': ((.80, .62, .56), .02, .35, 0), 'Petal': ((.88, .62, .74), .02, .40, 2), 'Wing': ((.80, .68, .90), .02, .4, 0), 'Gem': ((.8, .7, .9), .02, .3, 0)}


def bake(ms, tex, n=48, res=800):
    """把遮蔽乘进顶点颜色：阴影带颜色，不发灰。"""
    for m, a in zip(ms, ao(ms, tex, n, res)):
        c, lo, hi, it = ((.90, .80, .90), .02, .32, 4) if m.mat in ART else SHADE.get(m.mat, ((.62, .52, .68), .08, .60, 10))
        a = smooth(lo, hi, relax(m, a, it) if it else a)[:, None]
        m.C = m.C * (np.array(c) * (1 - a) + a)
    return ms


def compact(ms):
    """同材质同部件的并成一个，画起来快。"""
    d = {}
    for m in ms:
        d.setdefault((m.mat, m.part), []).append(m)
    return [merge(v, k[0], k[1]) for k, v in d.items()]
