"""衣服：每块布都从 04-Dress 的正反面裁下来，套到立体的裙型、袖型上。
外裙、两层荷叶边、蕾丝各是一层，前后有距离；侧面用同一块布转过去补，像一片片叠着的花瓣。"""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

import art
import cloth_masks as M
from art import CX, HY, PY, ROW, SX, Sheet, cut, fill, inside, paper, relief, side_s
from kit import Mesh, basis, grid, mirror, mixc, pch, rgb, rot, smooth, spline, unit

ZC = 3.0
AX = pch([340, 357, 370, 385, 400, 430, 456, 480, 515, 550, 575, 609, 640, 662, 700], [45, 46, 55, 67, 80, 106, 127, 147, 171, 186, 193, 194, 191, 188, 183])
DP = pch([340, 357, 400, 500, 640], [.79, .79, .84, .88, .88])
T0, T1 = np.radians(44.4), np.radians(88.)


def rad(row):
    """裙子外轮廓的半宽（量自原画的外沿）。"""
    return AX(row) + (AX(row) * .06 + 2.) * smooth(357, 420, row)


def ang(s):
    """横着的位置 -1~1 → 绕身子的角度。中间照实投影，靠边放开，侧面看就不会被拉成条。"""
    a = np.abs(s)
    return np.sign(s) * np.where(a < .7, np.arcsin(np.minimum(a, .7)), T0 + (a - .7) / .3 * (T1 - T0))


def cone(p, side, lift=0., turn=0., wide=0.):
    """原画像素 → 裙子表面的点和朝外的方向。turn = 绕身子再转多少度；wide = 往下多放宽多少（飘带用）。"""
    row = ROW(p[:, 1])
    A = rad(row) + wide * smooth(440, 640, row)
    s = (p[:, 0] - CX[side]) * SX / A
    th = ang(s) + np.radians(turn)
    a, sg = A + lift * smooth(352, 400, row), 1 if side == 'F' else -1                  # 背面图里画面右边是她右手边
    d = np.stack([sg * np.sin(th), 0 * th, sg * np.cos(th)], 1)
    return np.stack([a * d[:, 0], HY(row), ZC + a * DP(row) * d[:, 2]], 1), d


class Side:
    """正面或背面的一套布。"""

    def __init__(self, k):
        self.k = k
        box = M.BF if k == 'F' else M.BB
        hem, dark, lite, lace, rib, holes, band, pend = ((M.HEM, M.DARK, M.LITE, M.LACE_F, M.RIB_F, M.RIB_FH, M.BAND_F, M.PEND) if k == 'F' else (M.HEM_B, M.DARK_B, M.LITE_B, M.LACE_B, M.RIB_B, M.RIB_BH, M.BAND_B, M.PEND_B))
        a = self.a = Sheet('Art' + k, '04-Dress.png', box)
        self.air = paper(a.raw)
        up = lambda l: M.region(a, l, -1) & ~self.air
        skirt = np.zeros_like(self.air)
        skirt[int(322 - box[1]):] = True
        # 两只袖子、飘带尾巴不算裙子
        arm = np.zeros_like(self.air)
        for q in (M.PUFF, M.LOW, M.CUFF, *M.FRILL):
            for f in ((lambda q: q), (lambda q: [(782 - x, y) for x, y in q])):
                qq = f(q)
                arm |= a.poly(qq if k == 'F' else M.back(qq))
        c = CX[k]
        arm |= cv2.dilate(arm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        xx, yy = np.meshgrid(np.arange(a.w) + box[0], np.arange(a.h) + box[1])
        arm |= (yy < 520) & (np.abs(xx - c) > (AX(ROW(yy)) * 1.10 + 6) / SX)
        skirt &= ~arm
        purple = self.purple(a.raw)
        r = a.poly(rib, 3)
        for h in holes:
            r &= ~a.poly(h, 3)
        self.tail = M.big(r & ~self.air & ~purple, 200, 1, 1)
        fly = self.fly = a.poly(M.FLY, 3) if k == 'F' else np.zeros_like(r)
        wing = cv2.dilate(fly.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        self.band = M.big(a.poly(band, 3) & ~self.air & ~purple & ~wing, 200, 1, 1)
        pd = np.zeros_like(r)
        for q in pend:
            pd |= a.poly(q, 2)
        gold = np.zeros_like(r)
        if k == 'F':
            for q in M.CHAIN:
                gold |= M.strip(a, q, 7)
            gold |= a.poly(M.CLASP, 3)
        self.gold = gold
        hide = cv2.dilate((self.tail | self.band | fly | pd).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        o, d, l = up(hem) & skirt, up(dark) & skirt, up(lite) & skirt
        # 飘带挡着、又在裙子轮廓里的，也算裙子
        body = np.abs(xx - c) < rad(ROW(yy)) / SX * .985
        zone = M.region(a, lace, -1, 3) & skirt & ~self.air
        L = {}
        crop = lambda y0, y1: (slice(int(y0 - box[1]), int(y1 - box[1])), slice(None))
        self.box = box
        for nm, m, vis, y0, y1, md, dim in (('Out', o, o, 318, 800, 'near', None), ('Dark', d, d & ~o, 400, 780, 'up', (.80, .62, .74)), ('Lite', l, l & ~d & ~o, 560, 822, 'up', (.93, .74, .84)), ('Lace', zone, zone & ~l & ~o & ~d, 640, 870, 'up', (.90, .82, .87))):
            sl = crop(y0, y1)
            sh = Sheet(nm + k, '04-Dress.png', (box[0], y0, box[2], y1))
            known = vis & ~hide & ~self.air
            if nm == 'Out':                                                              # 飘带没擦干净的粉边不算裙子
                known = known & ~(self.pinkedge(a.raw) & (cv2.distanceTransform((~hide).astype(np.uint8), cv2.DIST_L2, 5) < 18))
            mm = m & (body | ~cv2.dilate((self.tail | pd).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)) if nm != 'Out' else m & (body | ~self.tail)
            sh.raw = fill(sh.raw, known[sl], md, 2.0, dim, (self.purple(a.raw) & (a.raw.max(2) < 150))[sl] if nm == 'Out' else None)
            if nm == 'Out':
                sh.raw = self.mirror(sh.raw, known[sl], c - box[0])
            # 被飘带挡住、又离看得见的布太远的侧边：不硬补，由转过去的那几片盖住
            kn = cv2.morphologyEx(known.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
            far = cv2.distanceTransform(1 - kn, cv2.DIST_L2, 5) > 10
            mm = mm & ~(far & (np.abs(xx - c) > rad(ROW(yy)) / SX * .58) & (yy > (670 if nm == 'Out' else 0)))
            if nm != 'Out':                                                             # 粉色荷叶边、蕾丝里不许混进深紫的碎块
                pu = cv2.morphologyEx(self.purple(sh.raw).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
                mm = mm.copy()
                mm[sl] &= cv2.dilate(pu, np.ones((7, 7), np.uint8)) == 0
            sh.mask = M.big(mm[sl] & ~(self.air[sl]), 400, 2, 1)
            sh.known = known[sl]
            if nm in ('Dark', 'Lite', 'Lace'):                                         # 上半截藏在里面，只留到露出来的地方往上 60 像素
                top = np.argmax(vis[sl] | ~sh.mask, 0)
            L[nm] = sh
        self.L = L

    @staticmethod
    def mirror(raw, known, c):
        """飘带挡住的一大块：照另一边画好的褶子、花藤镜像过来，不留糊斑。"""
        h, w = known.shape
        X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        m = cv2.remap(raw, (2 * c - X).astype(np.float32), Y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(float)
        ok = cv2.remap(known.astype(np.float32), (2 * c - X).astype(np.float32), Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        ok = cv2.GaussianBlur(cv2.erode(ok, np.ones((5, 5), np.uint8)), (0, 0), 1.5)
        k = cv2.morphologyEx(known.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        a = (smooth(1, 5, cv2.distanceTransform(1 - k, cv2.DIST_L2, 5)) * ok)[..., None]
        return np.clip(raw * (1 - a) + m * a, 0, 255).astype(raw.dtype)

    @staticmethod
    def pinkedge(im):
        h = cv2.cvtColor(im, cv2.COLOR_RGB2HSV_FULL).astype(float)
        return (h[..., 0] / 256 * 360 > 312) & (h[..., 1] > 96) & (h[..., 2] > 150)

    @staticmethod
    def purple(im):
        h = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), .7), cv2.COLOR_RGB2HSV_FULL).astype(float)
        H = h[..., 0] / 256 * 360
        return (H > 245) & (H < 302) & (h[..., 2] < 205) & (h[..., 1] > 70)


LIFT = {'Out': (0., 3.0), 'Dark': (-7., 4.5), 'Lite': (-13.5, 4.5), 'Lace': (-20., 2.5)}
SH = np.array([1., 1., 1.])


def hemwave(sh, p):
    """下摆低的地方往外翻、高的地方往里收：荷叶边从侧面看也是起伏的。"""
    m = sh.mask
    low = np.where(m.any(0), m.shape[0] - np.argmax(m[::-1], 0), np.nan)
    i = np.arange(len(low))
    ok = ~np.isnan(low)
    low = np.interp(i, i[ok], low[ok])
    d = gaussian_filter1d(low, 4) - gaussian_filter1d(low, 34)
    q = sh.loc(p)
    x = np.clip(q[:, 0], 0, len(d) - 1)
    lo = np.interp(x, i, gaussian_filter1d(low, 4))
    return np.interp(x, i, d) * smooth(70, 5, lo - q[:, 1]) if False else np.interp(x, i, d) * (1 - smooth(5, 70, lo - q[:, 1]))


def piece(S, nm, turn=0., extra=0., part='Skirt', rng=None):
    sh = S.L[nm]
    P, F, dt = cut(sh, sh.mask, 4.0)
    lift, amp = LIFT[nm]
    e = 1 - smooth(.78, .98, np.abs((P[:, 0] - CX[S.k]) * SX / rad(ROW(P[:, 1]))))                 # 画的边上别再起伏，不然锯齿
    r = relief(sh, None)(P) * e
    w = hemwave(sh, P) * e
    l = lift + extra + amp * r + (.30 if nm != 'Out' else .22) * np.clip(w, -14, 14)
    X, d = cone(P, S.k, l, turn)
    if rng is not None:                                                             # 只要某段角度
        s = (P[:, 0] - CX[S.k]) * SX / rad(ROW(P[:, 1]))
        ok = (s > rng[0]) & (s < rng[1])
        F = F[ok[F].all(1)]
    u, inv = np.unique(F, return_inverse=True)
    m = Mesh(sh.mat, X[u], inv.reshape(-1, 3), sh.uv(P[u]), None, part=part)
    if (m.N * d[u]).sum(1).mean() < 0:
        m.flip()
    return m


def skirt(A):
    q = []
    for k in 'FB':
        S = A[k]
        for nm in ('Out', 'Dark', 'Lite', 'Lace'):
            q.append(piece(S, nm))
        # 侧面：把画面里没被飘带挡的那半边转过去，压在前后两大片下面
        clean = (.42, 1.2) if k == 'F' else (-1.2, -.42)
        for nm, t in (('Out', 36), ('Dark', 40), ('Lite', 42), ('Lace', 44)):
            if k == 'B' and nm == 'Out':
                continue
            m = piece(S, nm, t if k == 'F' else -t, -2.5, rng=clean)
            q += [m, mirror(m)]
    return q


def ribbons(A):
    """飘带、腰带结：照原画的形状裁，浮在裙子外面，尾巴垂到裙摆下面。"""
    q = []
    for k in 'FB':
        S = A[k]
        a, sg = S.a, 1 if k == 'F' else -1
        tail = S.tail.copy()
        if k == 'B':                                                                # 飘带只有一条：背面图里看到的就是正面那条，这里只留结
            tail[int(430 - S.box[1]):] = False
        P, F, dt = cut(a, tail, 4.0)
        r = relief(a, S.tail, 2.5, 14.)(P)
        row = ROW(P[:, 1])
        X, d = cone(P, k, wide=40.)
        X = X + d * (4.5 + 3.5 * smooth(400, 480, row) + 3.5 * r + 2.0 * np.minimum(dt / 5, 1) - 2)[:, None]
        q.append((Mesh(a.mat, X, F, a.uv(P), None, part='Ribbon'), d))
        # 腰带和结：结比腰宽，伸到身子外面
        P, F, dt = cut(a, S.band, 3.0)
        r = relief(a, S.band, 2.5, 12.)(P)
        row, x = ROW(P[:, 1]), (P[:, 0] - CX[k]) * SX
        A0 = np.maximum(rad(row), 50.) + 3.0
        t = 1 - (x / A0) ** 2
        z = A0 * .80 * np.sqrt(np.where(t > .06, t, .06 * np.exp((t - .06) / .06 * .5)))
        d = unit(np.stack([sg * x, 0 * x, sg * z / .64], 1))
        X = np.stack([sg * x, HY(row), ZC + sg * z], 1) + d * (2.5 * r + 2.2 * np.minimum(dt / 5, 1))[:, None]
        q.append((Mesh(a.mat, X, F, a.uv(P), None, part='Waist'), d))
    return [m.flip() if (m.N * d).sum(1).mean() < 0 else m for m, d in q]


def panels(E):
    """两侧各一片大花瓣：07 图右下那片绣花外裙。"""
    c = (775 - M.B7[0], 545)
    mk = np.zeros((E.h, E.w), bool)
    mk[545:925, c[0]:1508 - M.B7[0]] = True
    mk &= ~E.air
    mk[902:, 1140 - M.B7[0]:1182 - M.B7[0]] = False
    mk = M.big(mk, 4000, 1, 1)
    P, F, dt = cut(E, mk, 5.0)
    row = 462 + (P[:, 1] - 552) * .385
    a = rad(row)
    u = (P[:, 0] - 1146) * .33
    th = np.pi / 2 - u / a
    r = relief(E, mk, 3., 24.)(P)
    out = []
    for turn, low in ((0, 0.), (30, 6.2), (-30, 6.2)):                                       # 正中一片，前后各垫一片，花瓣叠着花瓣
        t = th + np.radians(turn)
        l = 4.5 - low + 2.2 * r + 2.5 * smooth(520, 600, row)
        X = np.stack([-(a + l) * np.sin(t), HY(row), ZC + (a + l) * DP(row) * np.cos(t)], 1)
        ok = np.abs(np.degrees(t) - 90) < 50
        u_, inv = np.unique(F[ok[F].all(1)], return_inverse=True)
        m = Mesh(E.mat, X[u_], inv.reshape(-1, 3), E.uv(P[u_]), None, part='Skirt')
        if (m.N[:, 0] * -1).mean() < 0:
            m.flip()
        out += [m, mirror(m)]
    return out


# ------------------------------------------------ 上半身
UPP = [(488, 77), (512, 78), (541, 113), (560, 134), (571, 152), (573, 166), (567, 182), (557, 196)]
DNP = [(486, 142), (479, 163), (474, 185), (476, 201), (484, 213), (492, 217), (497, 217), (501, 216)]
UPL = [(556, 197), (578, 240), (600, 277), (622, 302), (660, 328), (690, 358), (705, 385), (706, 408), (700, 426), (692, 433)]
DNL = [(503, 218), (507, 250), (515, 295), (528, 340), (545, 390), (563, 425), (588, 456), (612, 469), (632, 469), (646, 460)]
UPC = [(692, 432), (704, 446), (714, 461), (729, 477)]
DNC = [(645, 459), (652, 473), (660, 487), (668, 499)]
W3 = lambda p, z=0.: np.stack([(np.asarray(p)[..., 0] - 391) * SX, HY(ROW(np.asarray(p)[..., 1])), z + 0 * np.asarray(p)[..., 0]], -1)


def tube2(U, D, n, seg, k, z, part):
    """上下两条轮廓线之间撑起来的袖筒：正面看轮廓跟原画一样。k = 前后厚度 / 宽度。返回布面、每点的角度、画里的中线和半宽。"""
    up, dp = spline([(*p, 0) for p in U], n)[:, :2], spline([(*p, 0) for p in D], n)[:, :2]
    u, d = W3(up), W3(dp)
    c, h = (u + d) / 2, (u - d) / 2
    r = np.linalg.norm(h, axis=1)
    t = np.linspace(0, 1, n)
    ph = np.linspace(0, 2 * np.pi, seg + 1)
    z = np.interp(t, np.linspace(0, 1, len(z)), z)
    P = c[:, None] + np.cos(ph)[None, :, None] * h[:, None] * .995
    P[..., 2] = z[:, None] + (r * np.interp(t, np.linspace(0, 1, len(k)), k))[:, None] * np.sin(ph)[None]
    m = grid('Art', P, None, None, part=part)
    if (m.N * (m.P - np.repeat(np.c_[c[:, :2], z], seg + 1, 0))).sum(1).mean() < 0:
        m.flip()
    return m, np.broadcast_to(np.pi / 2 - ph, (n, seg + 1)).ravel(), np.repeat((up + dp) / 2, seg + 1, 0), np.repeat((up - dp) / 2, seg + 1, 0)


def puffed(m, A, k, amp):
    """按原画的明暗给布面一点起伏。"""
    f = {s: relief(A[s].a, ~A[s].air) for s in 'FB'}
    w = m.N[:, 2]
    p = {s: np.stack([CX[s] + (1 if s == 'F' else -1) * m.P[:, 0] / SX, PY(1006 - m.P[:, 1])], 1) for s in 'FB'}
    r = np.where(w > 0, f['F'](p['F']), f['B'](p['B'])) * smooth(.15, .6, np.abs(w))
    m.P = m.P + m.N * (amp * r)[:, None]
    m.N = m.weld_normals()
    return m


class Wrap:
    """袖子、上身：前后两张原画绕一圈揉成一张图，正侧面没有接缝。"""

    def __init__(self, mat, w, h):
        self.mat, self.w, self.h, self.rows = mat, w, h, []

    def add(self, m, shape, th, F, B, ff, fb, sf, sb, h, blend=26.):
        """th 每点绕轴的角度；ff(横向位置, 第几行, 三维点) → 原画像素。"""
        n, k = shape
        i, j = np.meshgrid(np.linspace(0, n - 1, h), np.linspace(0, k - 1, self.w), indexing='ij')
        at = lambda a: cv2.remap(a.reshape(n, k, -1).astype(np.float32), j.astype(np.float32), i.astype(np.float32), cv2.INTER_LINEAR)
        t, X = at(np.asarray(th).ravel()), at(m.P)
        sn, c = np.sin(t), np.degrees(np.arcsin(np.clip(np.cos(t), -1, 1)))
        s_ = side_s(np.arcsin(np.clip(sn, -1, 1)))
        col = []
        for sh, f, mk in ((F, ff, sf), (B, fb, sb)):
            mk = cv2.distanceTransform(np.pad(mk[:sh.h].astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1] > 2.
            y_, x_ = np.nonzero(mk)
            a, b = np.maximum((x_.min() - 24, y_.min() - 24), 0), (x_.max() + 24, y_.max() + 24)
            sl = (slice(a[1], b[1]), slice(a[0], b[0]))
            p = f(s_, i, X) - np.array(sh.box[:2]) - a
            im = art.crisp(fill(sh.raw[sl], mk[sl], 'near', 2.5), 3)
            col.append(cv2.remap(im, ((p[..., 0] + .5) * 3 - .5).astype(np.float32), ((p[..., 1] + .5) * 3 - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32))
        w = smooth(-blend, blend, c + 6 * np.sin(i * n / h * .55))[..., None]
        y0 = sum(len(r) for r in self.rows)
        self.rows.append(np.clip(col[0] * w + col[1] * (1 - w), 0, 255).astype(np.uint8))
        gi, gj = np.meshgrid(np.arange(n), np.arange(k), indexing='ij')
        T = np.stack([(gj.ravel() / (k - 1) * (self.w - 1) + .5) / self.w, (y0 + 1 + gi.ravel() / (n - 1) * (h - 2)) / self.h], -1)
        return Mesh(self.mat, m.P, m.I, T, m.C, m.N, m.part)

    def finish(self):
        im = np.vstack(self.rows)
        assert len(im) == self.h, len(im)
        return im


def upper(A, wr):
    F, B = A['F'].a, A['B'].a
    pf = {k: F.poly(q, 4) & ~A['F'].air for k, q in (('puff', M.PUFF), ('low', M.LOW), ('cuff', M.CUFF), ('blouse', M.BLOUSE), ('collar', M.COLLAR), ('corset', M.CORSET))}
    pb = {k: B.poly(M.back(q), 5) & ~A['B'].air for k, q in (('puff', M.PUFF), ('low', M.LOW), ('cuff', M.CUFF), ('blouse', M.BLOUSE), ('collar', M.COLLAR), ('corset', M.CORSET))}
    q = []
    arm = [('puff', *tube2(UPP, DNP, 40, 72, [.62, .80, .92, .92, .85], [0, 0, -1, -2], 'UpperArm'), 2.0), ('low', *tube2(UPL, DNL, 64, 72, [.95, .95, .92, .92, 1.0], [-2, -3, -1, 2, 3], 'LowerArm'), 2.0),
           ('cuff', *tube2(UPC, DNC, 16, 60, [1.0, 1.0], [3, 6], 'Cuff'), .8)]
    pick = {}
    for nm, m, th, cc, hh, amp in arm:
        m = puffed(m, A, nm, amp)
        pick[nm] = m
        n, k = {'puff': (40, 73), 'low': (64, 73), 'cuff': (16, 61)}[nm]
        cc, hh = cc.reshape(n, k, 2)[:, 0], hh.reshape(n, k, 2)[:, 0]
        row = lambda a, i: np.stack([np.interp(i, np.arange(n), a[:, c]) for c in (0, 1)], -1)
        ff = lambda s_, i, x: row(cc, i) + s_[..., None] * row(hh, i)
        fb = lambda s_, i, x: ff(s_, i, x) * (-1, 1) + (1537, 0)
        m = wr.add(m, (n, k), th, F, B, ff, fb, pf[nm], pb[nm], {'puff': 460, 'low': 760, 'cuff': 190}[nm])
        q += [m, mirror(m)]
    # 袖箍下面的蕾丝荷叶边：前后各两瓣，浮在袖子外面
    for k, sg in (('F', 1), ('B', -1)):
        a = A[k].a
        ms = [pick['puff'], pick['low']]
        PP, NN = np.concatenate([m.P for m in ms]), np.concatenate([m.N for m in ms])
        ok = NN[:, 2] * sg > .1
        tr, PP = cKDTree(PP[ok][:, :2]), PP[ok]
        for fr in M.FRILL:
            mk = a.poly(fr if k == 'F' else M.back(fr), 3) & ~A[k].air
            P, T, dt = cut(a, mk, 3.0)
            X = np.stack([sg * (P[:, 0] - CX[k]) * SX, HY(ROW(P[:, 1]))], 1)
            dd, i = tr.query(X, k=8)
            w = 1 / (dd + .5)
            z = (PP[i, 2] * w).sum(1) / w.sum(1)
            t = np.linalg.norm(X - W3(np.array([(541., 200.)]))[0, :2], axis=1)
            z = z + sg * (1.5 + 6.0 * smooth(2, 32, t) + 1.6 * relief(a)(P)) - sg * 14 * smooth(3, 12, dd[:, 0])
            m = Mesh(a.mat, np.c_[X, z], T, a.uv(P), None, part='UpperArm')
            if m.N[:, 2].mean() * sg < 0:
                m.flip()
            q += [m, mirror(m)]
    return q, pf, pb


def plain(A):
    """上身的布：蝴蝶结、腰带、蝴蝶挡住的地方补好，单独一张图。"""
    F, B = A['F'].a, A['B'].a
    out = {}
    for k in 'FB':
        a = A[k].a
        im = a.raw.copy()
        if k == 'F':
            m = cv2.dilate(F.poly(M.BOW).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            y, x = np.nonzero(m)
            xb = np.clip(x + M.BF[0] - 391 + 1146 - M.BB[0], 0, B.w - 1)
            yb = np.clip(np.maximum(y + M.BF[1], 88) - M.BB[1], 0, B.h - 1)
            b = im.copy()
            b[y, x] = B.raw[yb, xb]
            w = cv2.GaussianBlur(cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1.2)[..., None]
            im = np.where(m[..., None], b, im * (1 - w) + cv2.GaussianBlur(b, (0, 0), 1.5) * w).astype(np.uint8)
        co = a.poly(M.CORSET if k == 'F' else M.back(M.CORSET), 3)
        hid = cv2.dilate((A[k].band | A[k].fly | A[k].tail).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        f = fill(im, co & ~hid, 'near', 2.0, None, A[k].purple(im) & co & (im.max(2) < 135))
        im = np.where((co & hid)[..., None], f, im)
        s = Sheet('Bod' + k, '04-Dress.png', (a.box[0], a.box[1], a.box[2], 335))
        s.raw = im[:s.h].astype(np.uint8)
        s.co = co
        out[k] = s
    return out


def body(A, S, pf, pb, wr):
    import top
    F, B = S['F'], S['B']
    q = []

    def wrap(m, shape, th, nm, h):
        ef, eb = art.extent(pf[nm], F.box[1]), art.extent(pb[nm], B.box[1])

        def g(e, cx, sg):
            def f(s_, i, X):
                py = PY(1006 - X[..., 1])
                if nm == 'blouse':                                                  # 上身照实投影，肩头不拉花
                    py = np.where(py < 132, 132 - (132 - py) * .38, py)
                    c, w = e(np.maximum(py, 118))
                    a = np.abs(X[..., 0]).max(1, keepdims=True)
                    return np.stack([cx + sg * X[..., 0] / a * np.minimum(a / SX, w * .90), py], -1)
                c, w = e(py)
                if nm == 'collar':                                                  # 领子只用中间清楚的那段蕾丝，往两边折回去
                    a = np.abs(s_) * 1.25
                    s_ = np.sign(s_) * np.where(a > .72, 1.44 - a, a)
                return np.stack([c + s_ * w, py], -1)
            return f
        lift = lambda sh, f: (lambda *a: f(*a) + np.array([sh.box[0], 0]))
        o = wr.add(m, shape, th, F, B, lift(F, g(ef, 391 - F.box[0], 1)), lift(B, g(eb, 1146 - B.box[0], -1)), pf[nm], pb[nm], h, 14. if nm != 'collar' else 20.)
        return [o]
    y = np.r_[np.linspace(195, 212, 12), np.linspace(214, 312, 46)][:, None]
    th = np.linspace(-np.pi, np.pi, 181)
    P = top.torso_at(th, y)
    d = unit(P - np.stack([0 * P[..., 0], P[..., 1], 0 * P[..., 2] + ZC], -1))
    P = P + d * (3.0 * smooth(272, 290, y) * (1 - smooth(293, 300, y)))[..., None]
    q += wrap(puffed(top.fix(grid('Art', P, None, None, part='Chest')), A, 'blouse', 1.2), P.shape[:2], np.broadcast_to(th, P.shape[:2]), 'blouse', 620)
    y = np.linspace(299.5, 358, 30)[:, None]
    th = np.linspace(-np.pi, np.pi, 145)
    q += wrap(top.fix(grid('Art', top.corset_at(th, y), None, None, part='Waist')), (30, 145), np.broadcast_to(th, (30, 145)), 'corset', 330)
    q.append(grid('Sky', np.concatenate([top.corset_at(th, 299.5, o)[None] for o in (0., -2.5, -6.)]), None, np.array([.6, .55, .65]), part='Waist'))
    c = top.collar()
    th = np.linspace(-np.pi, np.pi, 289)
    for m, n, h in zip(c[:2], (18, 9), (240, 110)):
        q += wrap(m, (n, 289), np.broadcast_to(th, (n, 289)), 'collar', h)
    return q + c[2:]


# ------------------------------------------------ 07 图的配饰
def dome(w):
    return lambda dt: np.sqrt(np.clip(1 - (1 - np.minimum(dt / w, 1)) ** 2, 0, 1))


def bow7(E):
    import top
    at = lambda p: np.stack([(p[:, 0] - 1120.5) * .175, HY(221.6 + (p[:, 1] - 153) * .190)], 1)

    def chest(p):
        x, row = (p[:, 0] - 1120.5) * .175, 221.6 + (p[:, 1] - 153) * .190
        return top._zc(row) + top._hd(row) * np.clip(1 - np.abs(x / top._hw(row)) ** 2.25, .05, 1) ** (1 / 2.25)
    r = relief(E, None, 3., 26.)
    q = []
    for t in (M.TAILL, M.TAILR):
        q += art.emblem(E, E.poly(t, 3) & ~E.air, at, lambda p, dt: chest(p) + 3.2 + 1.5 * dome(8)(dt) + 1.8 * r(p) + 3.0 * smooth(250, 520, p[:, 1]), 6., .0, 'Bow')
    z0 = float(chest(np.array([[1120.5, 160.]]))[0])
    for t in (M.LOOPL, M.LOOPR):
        bend = lambda p: z0 + 7.5 - .0026 * ((p[:, 0] - 1120.5) * .175) ** 2
        q += art.emblem(E, E.poly(t, 3) & ~E.air, at, lambda p, dt: bend(p) + (2.5 + 8.5 * smooth(40, 170, np.abs(p[:, 0] - 1120.5))) * dome(60)(dt) + 2.0 * r(p) * np.minimum(dt / 10, 1), 6., .75, 'Bow')
    q += art.emblem(E, E.poly(M.DROP, 3) & ~E.air, at, lambda p, dt: z0 + 7 + 2.4 * dome(16)(dt), 5., .6, 'Bow')
    q += art.emblem(E, E.poly(M.BROOCH, 3), at, lambda p, dt: z0 + 11 + 5.0 * dome(48)(dt), 5., .6, 'Bow')
    return q


def fly7(E):
    s = .29
    at = lambda p: np.stack([(p[:, 0] - 208.) * s, -(p[:, 1] - 727.) * s], 1)
    q = art.emblem(E, E.poly(M.FLY7, 2), at, lambda p, dt: .16 * np.abs(p[:, 0] - 208) * s + 1.5 * dome(5)(dt) + 2.6 * np.exp(-((p[:, 0] - 208) / 13) ** 2 - ((p[:, 1] - 727) / 24) ** 2), 4., .3, 'Waist')
    R = rot((0, 1, 0), -24) @ rot((1, 0, 0), -6)
    return [m.xf(R, (-35, float(HY(351.)), ZC + 41.)) for m in q]


def pin7(E):
    s = .212
    at = lambda p: np.stack([(p[:, 0] - 413.) * s, -(p[:, 1] - 215.) * s], 1)
    pin = np.zeros((E.h, E.w), bool)
    pin[:350, :590 - M.B7[0]] = True
    hang = E.poly([(384, 303), (412, 303), (425, 325), (418, 352), (445, 385), (432, 440), (424, 452), (432, 512), (398, 577), (362, 512), (372, 452), (360, 440), (352, 385), (376, 352), (370, 325)], 0) & ~E.air
    # 链子上端夹在两片叶子中间，只留金色的环
    pin &= ~E.air & ~hang
    curve = lambda p: -.0085 * ((p[:, 0] - 413) * s) ** 2
    q = art.emblem(E, M.big(pin, 60, 1, 0), at, lambda p, dt: curve(p) + 1.4 * dome(6)(dt) + .30 * s * np.clip(165 - p[:, 1], 0, 200) + 2 * np.exp(-((p[:, 0] - 297) ** 2 + (p[:, 1] - 218) ** 2) / 40 ** 2), 5., .25, 'Hairpin')
    for poly, (cx, cy), h in ((M.PIN2, (487, 153), 5.), (M.PIN1, (413, 230), 7.)):
        q += art.emblem(E, E.poly(poly, 3) & ~E.air, at, lambda p, dt: curve(p) + h + 3.2 * (np.hypot(p[:, 0] - cx, p[:, 1] - cy) / 80) ** 2 + 1.0 * dome(6)(dt) + 1.6 * np.exp(-((p[:, 0] - cx) ** 2 + (p[:, 1] - cy) ** 2) / 14 ** 2), 5., .15, 'Hairpin')
    q += art.emblem(E, M.big(hang, 60, 1, 0), at, lambda p, dt: 3.0 + 2.2 * dome(14)(dt), 4., .8, 'Dangle')
    import top
    for m in q:
        m.xf(basis(unit(np.array([-.70, .13, .70]))), top.PIN)
    return q


def pendants(A):
    """裙角、飘带尖上的星星水晶：立体的。"""
    from skirt import pendant
    q = []
    for k, p, w in (('F', (374, 688), 0), ('F', (130, 787), 0), ('B', (1187, 688), 0), ('B', (1410, 785), 0), ('F', (90, 927), 40.)):
        X, d = cone(np.array([p], float), k, 4. if not w else 9., wide=w)
        q += pendant(X[0], drop=3, st=6.2, w=13, h=27, face=d[0], part='Skirt' if not w else 'Ribbon')
    return q


def liner():
    """裙子里衬：从下面看是一圈干净的浅粉褶子，不露布料背面。"""
    th = np.linspace(0, 2 * np.pi, 361)
    row = np.linspace(372, 628, 40)[:, None]
    f = np.abs(np.sin(th * 24 + .5 * np.sin(th * 5)))
    a = rad(row) - 27 * smooth(372, 420, row) - 3 + 4.5 * f * smooth(380, 560, row)
    P = np.stack(np.broadcast_arrays(a * np.sin(th), HY(row), ZC + a * DP(row) * np.cos(th)), -1)
    c = mixc(rgb('e27cb4'), rgb('f3c0da'), smooth(500, 610, row))[:, :] * (1 - .30 * (1 - f[None, :, None]) ** 2) * (.72 + .28 * smooth(400, 600, row))[..., None]
    return [grid('Liner', P, None, c, part='Skirt')]


def build():
    from skirt import bloomers
    A = {k: Side(k) for k in 'FB'}
    S = plain(A)
    E = Sheet('Art7', '07-Accessories.png', M.B7, 2)
    E.air = paper(E.raw)
    slv, bod = Wrap('BodS', 1500, 1410), Wrap('BodT', 2100, 1300)
    up, pf, pb = upper(A, slv)
    bd = body(A, S, pf, pb, bod)
    ms = skirt(A) + panels(E) + ribbons(A) + up + bd + bow7(E) + fly7(E) + pin7(E) + pendants(A) + liner() + bloomers()
    sheets = [s for k in 'FB' for s in [A[k].a, *A[k].L.values()]] + [E]
    return ms, {**{s.mat: s.finish() for s in sheets}, 'BodS': slv.finish(), 'BodT': bod.finish()}
