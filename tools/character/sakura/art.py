"""照原画裁衣服：04-Dress 正反面、07-Accessories 的笔触直接当布料，轮廓沿墨线裁，每层布分开、各有前后距离。
坐标：原画像素 (px,py)。04 正面中心 x=391、背面中心 x=1146，1 像素 = .595 u。"""
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.spatial import Delaunay

from kit import GEN, REF, Mesh, smooth

UP = 3
HY = lambda y: 1006. - np.asarray(y, float)
SX, SY = .595, .587
ROW = lambda py: 302 + (np.asarray(py, float) - 237) * SY
PY = lambda row: 237 + (np.asarray(row, float) - 302) / SY
CX = {'F': 391., 'B': 1146.}
_src = {}


def src(f):
    if f not in _src:
        _src[f] = cv2.imread(str(REF / f))[..., ::-1].copy()
    return _src[f]


def crisp(im, up=UP):
    """放大后把线条收紧：不糊、也不起白边。"""
    a = cv2.resize(im, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC).astype(np.float32)
    k = np.ones((3, 3), np.uint8)
    for _ in range(3):
        g = cv2.GaussianBlur(a, (0, 0), 1.3)
        a = np.clip(a + .75 * (a - g), cv2.erode(a, k), cv2.dilate(a, k))
    return np.clip(a, 0, 255).astype(np.uint8)


class Sheet:
    """一张布料图：原画的一块（box = x0,y0,x1,y1），放大 up 倍。mat 就是材质名。"""

    def __init__(self, mat, f, box, up=UP):
        self.mat, self.f, self.box, self.up = mat, f, box, up
        x0, y0, x1, y1 = box
        self.raw = src(f)[y0:y1, x0:x1].copy()
        self.h, self.w = self.raw.shape[:2]
        self.im = None

    def uv(self, p):
        p = np.asarray(p, float)
        return np.stack([(p[..., 0] - self.box[0]) / self.w, (p[..., 1] - self.box[1]) / self.h], -1)

    def loc(self, p):
        return np.asarray(p, float) - self.box[:2]

    def poly(self, pts, snap=0, closed=True):
        """多边形 → 本图大小的遮罩。snap>0：每一点在法线方向 ±snap 像素里找最黑的墨线贴上去。"""
        q = self.loc(pts)
        if snap:
            q = trace(self.raw, q, snap, closed)
        m = np.zeros((self.h * 4, self.w * 4), np.uint8)
        cv2.fillPoly(m, [np.round(q * 4 + 1.5).astype(np.int32)], 255)
        return cv2.resize(m, (self.w, self.h), interpolation=cv2.INTER_AREA) > 127

    def finish(self):
        if self.im is None:
            self.im = crisp(self.raw, self.up)
        return self.im


def dense(q, step=1.0, closed=True):
    q = np.asarray(q, float)
    if closed:
        q = np.vstack([q, q[:1]])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    s = np.arange(0, d[-1], step)
    return np.stack([np.interp(s, d, q[:, i]) for i in (0, 1)], 1)


def trace(im, q, r=4, closed=True, push=.6):
    """粗描的折线 → 贴着墨线走的细折线（动态规划，偏移量连续）。"""
    q = dense(q, 1.0, closed)
    g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), .8)
    ink = cv2.GaussianBlur(g, (0, 0), 3.5) - g                                       # 比周围暗多少
    k = 5
    t = np.roll(q, -k, 0) - np.roll(q, k, 0) if closed else np.gradient(q, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    a = np.sum(q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1))
    n = np.stack([t[:, 1], -t[:, 0]], 1) * (1 if a > 0 else -1)                       # 朝外
    o = np.arange(-r, r + .01, .5)
    X = q[:, None] + o[None, :, None] * n[:, None]
    c = -np.clip(map_coordinates(ink, [X[..., 1], X[..., 0]], order=1, mode='nearest'), 0, 40) + .25 * np.abs(o)[None]
    D, B = c.copy(), np.zeros(c.shape, int)
    for i in range(1, len(q)):
        s = np.stack([np.r_[np.full(j, 1e9), D[i - 1][:len(o) - j]] if j >= 0 else np.r_[D[i - 1][-j:], np.full(-j, 1e9)] for j in (-1, 0, 1)]) + np.array([3., 0, 3.])[:, None]
        b = s.argmin(0)
        B[i] = np.arange(len(o)) - (b - 1)
        D[i] = c[i] + s[b, np.arange(len(o))]
    j = np.zeros(len(q), int)
    j[-1] = D[-1].argmin()
    for i in range(len(q) - 1, 0, -1):
        j[i - 1] = B[i][j[i]]
    e = np.convolve(np.r_[o[j][-3:], o[j], o[j][:3]] if closed else np.pad(o[j], 3, mode='edge'), np.ones(7) / 7, 'valid')
    return q + (e + push)[:, None] * n


def paper(im, thr=243):
    """跟图边连着的白纸。"""
    w = (im.min(2) >= thr).astype(np.uint8)
    w = cv2.morphologyEx(w, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab = cv2.connectedComponents(w, connectivity=4)
    e = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1], np.nonzero(np.bincount(lab.ravel()) > 400)[0]])      # 胳膊和身子之间那块也是纸
    return np.isin(lab, e[e > 0])


def fill(im, known, mode='near', soft=3.0, dim=None, src=None):
    """看不见的地方补出来：near = 就近（再抹顺），up = 竖着往上接（褶子能连上），smooth = 大片渐变。"""
    a = im.astype(np.float32)
    k0 = cv2.erode(known.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    k = k0 if src is None else k0 & src
    if mode == 'smooth':
        w, acc, s = k.astype(np.float32), None, 5.
        out, got = a * k[..., None], k.astype(np.float32)
        while got.min() < .5 and s < 200:
            ww = cv2.GaussianBlur(w, (0, 0), s * .8, None, s * 1.6)
            bb = cv2.GaussianBlur(a * w[..., None], (0, 0), s * .8, None, s * 1.6) / np.maximum(ww, 1e-6)[..., None]
            u = (got < .5) & (ww > .06)
            out[u] = bb[u]
            got[u] = 1
            s *= 1.5
        b = out
    else:
        d = (1., 1.) if mode == 'near' else (.04, 1.)
        i = distance_transform_edt(~k, sampling=d if mode == 'near' else (.12, 1.), return_distances=False, return_indices=True)
        b = a[i[0], i[1]]
        g = cv2.GaussianBlur(b, (0, 0), soft, None, soft * (1 if mode == 'near' else 4))
        b = g
    k = k0
    m = k[..., None].astype(np.float32)
    if dim is not None:
        dist = distance_transform_edt(~k)
        b = b * (1 - (1 - np.array(dim, np.float32)) * smooth(0, 26, dist)[..., None])
    return np.clip(a * m + b * (1 - m), 0, 255).astype(np.uint8)


def contour(mask, up=4, blur=2.2, shrink=.0, step=1.2):
    """遮罩 → 光滑轮廓（可能有好几圈，外圈和洞都要），单位是遮罩像素。"""
    b = cv2.resize(mask.astype(np.float32), None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR)
    b = cv2.GaussianBlur(b, (0, 0), blur)
    cs, hi = cv2.findContours((b > .5 + shrink).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        c = c[:, 0].astype(float)
        if len(c) < 24:
            continue
        for _ in range(3):
            c = (np.roll(c, 1, 0) + 2 * c + np.roll(c, -1, 0)) / 4
        out.append(dense((c + .5) / up - .5, step))
    return out


def cut(sheet, mask, step=4.0, edge=1.3, hole=30):
    """遮罩裁成三角网：返回 (原画像素坐标点, 三角形, 离边多远)。轮廓是真的边，不靠透明贴图。"""
    m = mask.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    for i in range(1, n):
        if st[i, 4] < 40:
            m[lab == i] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - m, connectivity=4)
    for i in range(1, n):
        if st[i, 4] < hole:
            m[lab == i] = 1
    cs = contour(m, step=edge)
    big = np.zeros((m.shape[0] * 4, m.shape[1] * 4), np.uint8)
    cv2.fillPoly(big, [np.round((c + .5) * 4).astype(np.int32) for c in cs], 1)
    dt = cv2.distanceTransform(big, cv2.DIST_L2, 5) / 4
    H, W = m.shape
    gy, gx = np.mgrid[0:H:step, 0:W:step]
    gx = gx + (np.arange(gx.shape[0]) % 2)[:, None] * step / 2
    g = np.stack([gx.ravel(), gy.ravel()], 1)
    at = lambda p, a: a[np.clip(np.round((p[:, 1] + .5) * 4).astype(int), 0, a.shape[0] - 1), np.clip(np.round((p[:, 0] + .5) * 4).astype(int), 0, a.shape[1] - 1)]
    g = g[at(g, dt) > step * .45]
    P = np.vstack(cs + [g])
    P = P + 1e-4 * np.random.default_rng(1).normal(size=P.shape)
    F = Delaunay(P).simplices
    c = P[F].mean(1)
    mid = [(P[F[:, i]] + P[F[:, (i + 1) % 3]]) / 2 for i in range(3)]
    ok = at(c, big) > 0
    for q in mid:
        ok &= at(q, cv2.dilate(big, np.ones((5, 5), np.uint8))) > 0
    F = F[ok]
    a = P[F]
    s = (a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 2, 0] - a[:, 0, 0]) * (a[:, 1, 1] - a[:, 0, 1])
    F = F[np.abs(s) > .02]
    s = s[np.abs(s) > .02]
    F[s > 0] = F[s > 0][:, ::-1]                                                      # 图里 y 朝下 → 正面朝观众
    return P + np.array(sheet.box[:2]), F, at(P, dt)


def relief(sheet, known=None, s0=2.2, s1=16., k=1.):
    """布的起伏：原画里亮的褶子往外、暗的往里。返回取样函数 (px,py) → 约 -1~1。"""
    g = cv2.cvtColor(sheet.raw, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    w = np.ones_like(g) if known is None else known.astype(np.float32)
    bl = lambda s: cv2.GaussianBlur(g * w, (0, 0), s) / np.maximum(cv2.GaussianBlur(w, (0, 0), s), 1e-3)
    r = np.clip((bl(s0) - bl(s1)) / 22., -1, 1) * k

    def f(p):
        q = sheet.loc(p)
        return map_coordinates(r, [q[..., 1], q[..., 0]], order=1, mode='nearest')
    return f


def big_mask(k, close=5):
    """只留最大的一块，补上小洞。"""
    k = cv2.morphologyEx(k.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(k)
    k = (lab == 1 + st[1:, 4].argmax()).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - k, connectivity=4)
    return (k > 0) | np.isin(lab, [i for i in range(1, n) if st[i, 4] < 400])


def inside(mask, shrink=2.5):
    """返回函数：把落在遮罩外面（或太靠边）的点拉回最近的里面，边上的墨线、白纸就不会印到布上。"""
    d = distance_transform_edt(mask)
    k = d > shrink
    i = distance_transform_edt(~k, return_distances=False, return_indices=True)

    def f(q):
        x, y = np.clip(q[..., 0], 0, mask.shape[1] - 1.01), np.clip(q[..., 1], 0, mask.shape[0] - 1.01)
        xi, yi = np.round(x).astype(int), np.round(y).astype(int)
        ok = k[yi, xi]
        return np.stack([np.where(ok, x, i[1][yi, xi]), np.where(ok, y, i[0][yi, xi])], -1)
    return f


def side_s(th):
    """绕身子的角度（0 = 正前，±90° = 正侧）→ 画里横着的位置 -1~1。中间照实投影，靠边匀开。"""
    a = np.abs(th)
    c = np.radians(40.)
    return np.sign(th) * np.where(a < c, np.sin(np.minimum(a, c)), np.sin(c) + (a - c) / (np.pi / 2 - c) * (.94 - np.sin(c)))


def split(m, th, F, B, map_f, map_b):
    """一个布面按朝向分成前后两张皮。th = 每个顶点绕自己轴的角度（-π~π，0 正前）；map(s) 给出原画像素。"""
    out = []
    c = np.cos(th[m.I]).mean(1)
    for sh, k, f in ((F, c >= 0, map_f), (B, c < 0, map_b)):
        u, inv = np.unique(m.I[k], return_inverse=True)
        t = th[u]
        s = side_s(np.where(np.cos(t) >= -1e-6, np.arcsin(np.clip(np.sin(t), -1, 1)), np.arcsin(np.clip(np.sin(t), -1, 1))))
        out.append(Mesh(sh.mat, m.P[u], inv.reshape(-1, 3), sh.uv(f(s, u)), m.C[u], m.N[u], m.part))
    return out


def extent(mask, y0):
    """每行遮罩的左右边（抹顺），返回 (py) → 中点, 半宽。"""
    r = np.nonzero(mask.any(1))[0]
    l = np.array([np.argmax(mask[i]) for i in r], float)
    e = np.array([mask.shape[1] - 1 - np.argmax(mask[i][::-1]) for i in r], float)
    g = lambda a: gaussian_filter(np.pad(a, 12, mode='edge'), 2.)[12:-12]
    l, e = g(l), g(e)
    return lambda py: (np.interp(py - y0, r, (l + e) / 2), np.interp(py - y0, r, (e - l) / 2))


def emblem(sh, mask, at, z, step=4.0, back=.0, part='Trim'):
    """从 07 图裁一件小饰品：at(px) → 平面坐标，z(px, 离边) → 鼓起多少。back>0 时背面也封上（厚的）。"""
    P, F, dt = cut(sh, mask, step)
    q = at(P)
    h = z(P, dt)
    T = sh.uv(inside(mask, 2.2)(sh.loc(P)) + np.array(sh.box[:2])) if back > .4 else sh.uv(P)            # 厚的东西，侧边别露出描线
    a = Mesh(sh.mat, np.c_[q, h], F, T, None, part=part)
    if a.N[:, 2].mean() < 0:
        a.flip()
    if not back:
        return [a]
    lo = z(P, dt * 0)
    b = Mesh(sh.mat, np.c_[q, lo - (h - lo) * back], F, T, None, part=part)
    if b.N[:, 2].mean() > 0:
        b.flip()
    return [a, b]
