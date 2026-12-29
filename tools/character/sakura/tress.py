"""头发：笔触取自原画。正面取 03-Face 正脸，侧面、背面取 05-Hair，揉成一张绕头一圈的展开图，套到头发的外形上，
亮的发束鼓出来、暗的凹进去；轮廓外散开的卷，另外裁成一片片立着的发片。"""
import cv2
import numpy as np
from functools import lru_cache

from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter1d

import art
import head as H
from art import crisp, cut, paper, relief
from hair import ZB
from kit import K, Mesh, grid, hx, hy, mixc, pch, rgb, smooth, unit

UP = 3
Y0, Y1, PY, PA = 995., 385., 4.0, 8.0                             # 展开图：高度范围，每 u、每度几像素
HT, WD = int((Y0 - Y1) * PY), int(360 * PA)
# 头发外形（高度 → 半宽、两侧所在的 z、后背 z）
_y = [995, 992, 985, 972, 955, 930, 900, 860, 820, 780, 740, 680, 620, 560, 500, 440, 385]
AW = pch(_y, [.4, 18, 34, 50, 61, 70, 76, 80, 84, 91, 101, 118, 133, 143, 146, 140, 126])
ZS = pch(_y, [-20, -16, -11, -7, -6, -10, -16, -25, -35, -45, -53, -62, -74, -94, -116, -129, -134])
ZK = pch([995, 993.5, 990, 985, 978, 965, 950, 930, 900, 860, 820, 780, 740, 680, 620, 560, 500, 440, 385], [-20.4, -32, -46, -61, -74, -90, -102, -110, -115, -122, -132, -143, -153, -168, -181, -191, -199, -204, -206])
_zt = pch([980.7, 986, 990, 993.5, 995], [22.9, 14, 5, -8, -19.6])                                  # 头顶往前的弧线
_zs = pch([385, 500, 560, 620, 680, 730, 780, 830, 860, 885, 905, 922, 940], [-112, -88, -58, -32, -16, -14, -14, -8, 6, 20, 38, 54, float(ZB(940.))])       # 两侧的头发：眉毛以下收到耳朵前面一点，不包住脸
ZF = lambda y: np.where(y > 980.7, _zt(np.clip(y, 980.7, 995)), np.where(y > 940, ZB(np.clip(y, 870, 981)), _zs(np.clip(y, 385, 940))))
row2y = lambda r: 1006. - r


def shell(az, y, lift=0.):
    """(方位角°, 高度) → 头发表面的点和朝外的方向。0 正前，90 她左手边，180 正后。"""
    t = np.radians(az)
    a, zc = AW(y), ZS(y)
    f = np.cos(t) > 0
    b = np.where(f, ZF(y) - zc, zc - ZK(y))
    p = np.where(f, 2.35, 2.1)
    s, c = np.sin(t), np.cos(t)
    u, v = np.sign(s) * np.abs(s) ** (2 / p), np.sign(c) * np.abs(c) ** (2 / p)
    n = unit(np.stack([u / a, 0 * u, v / b], -1))
    up = np.interp(y, [900, 995], [0., 1.4])
    n = unit(n + np.stack([0 * u, up, 0 * u], -1))
    return np.stack([a * u, y + 0 * u, zc + b * v], -1) + n * np.asarray(lift)[..., None], n


def clone(im, patch, mask):
    """把 patch 按 mask 融进 im：接缝处颜色连得上。"""
    m = (mask > 0).astype(np.uint8) * 255
    y, x = np.nonzero(m)
    c = (int((x.min() + x.max()) // 2), int((y.min() + y.max()) // 2))
    x0, x1, y0, y1 = x.min(), x.max() + 1, y.min(), y.max() + 1
    return cv2.seamlessClone(patch[y0:y1, x0:x1].copy(), im.copy(), m[y0:y1, x0:x1], (x0 + (x1 - x0) // 2, y0 + (y1 - y0) // 2), cv2.NORMAL_CLONE)


def poly(shape, pts, grow=0):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(np.array(pts, float) * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
    return cv2.dilate(m, np.ones((2 * grow + 1,) * 2, np.uint8)) if grow else m


def swap(im, patch, mask, match=True):
    """直接换成 patch 的发丝，颜色调到跟周围一样，边上揉开。"""
    m = mask > 0
    p = patch.astype(np.float32)
    if match:
        ring = (cv2.dilate(m.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0) & ~m & ~paper(im, 247)
        for i in range(3):
            a, b = p[..., i][m], im[..., i][ring].astype(np.float32)
            p[..., i] = (p[..., i] - a.mean()) * min(b.std() / max(a.std(), 1), 1.25) + b.mean()
    w = cv2.GaussianBlur(cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 2.)[..., None]
    return np.clip(im * (1 - w) + p * w, 0, 255).astype(np.uint8)


def air(a, top):
    """白纸，连同发卷中间漏出来的小块白纸；top 行以上的白是高光，不算。"""
    p = paper(a, 247)
    w = (a.min(2) >= 250).astype(np.uint8)
    w[:top] = 0
    n, lb, st, _ = cv2.connectedComponentsWithStats(w, connectivity=4)
    return p | np.isin(lb, [i for i in range(1, n) if st[i, 4] > 26])


# ------------------------------------------------ 三张原画：清掉发饰，量出头发的范围
@lru_cache
def front():
    a = art.src('03-Face.png')[:700, :834].copy()
    # 发饰挡住的地方：拿画面右边那半镜像过来
    pin = poly(a.shape, [(40, 235), (70, 170), (110, 160), (118, 50), (150, 45), (225, 80), (245, 110), (262, 60), (312, 45), (322, 120), (312, 200), (300, 235), (268, 262), (230, 275), (232, 335), (218, 380), (222, 420), (196, 450), (168, 420), (165, 330), (172, 290), (120, 290), (60, 265)], 3)
    a = swap(a, a[:, ::-1], pin, False)
    m = ~air(a, 230)
    m &= poly(a.shape, FACE) == 0
    m &= poly(a.shape, [(330, 505), (330, 590), (240, 610), (236, 700), (600, 700), (596, 610), (520, 590), (510, 505), (420, 512)]) == 0
    # 眉毛从刘海里透出来的那几小段抹掉
    k = np.zeros(m.shape, np.uint8)
    for x0, x1, y0, y1 in ((361, 371, 252, 263), (501, 511, 250, 262)):
        k[y0:y1, x0:x1] = 255
    b = cv2.inpaint(a, k, 4, cv2.INPAINT_TELEA)
    a = np.where((k > 0)[..., None] & m[..., None], b, a)
    return a, m


# 露出来的脸（照 03 正脸一缕缕描的刘海下沿），其余全是头发
FACE = [(276, 314), (283, 308), (292, 301), (302, 294), (312, 285), (310, 294), (306, 301), (315, 292), (324, 282), (333, 268), (341, 254), (348, 240), (357, 220), (365, 205), (374, 187),
        (373, 205), (371, 220), (369, 235), (366, 248), (362, 260), (357, 271), (350, 283), (341, 294), (331, 305), (332, 307), (340, 299), (349, 291), (357, 282), (366, 272), (376, 259), (383, 250), (388, 243),
        (387, 252), (386, 263), (384, 275), (381, 287), (378, 298), (373, 310), (364, 320), (378, 316), (390, 308), (400, 299), (396, 312), (388, 322), (375, 331), (390, 327), (402, 317), (412, 307), (420, 294), (429, 276), (437, 259), (445, 241), (450, 222),
        (451, 240), (448, 258), (443, 275), (436, 290), (428, 303), (420, 313), (411, 323), (422, 320), (433, 310), (443, 297), (452, 280), (458, 262), (462, 245), (464, 225), (464, 205), (462, 183), (459, 163), (470, 176), (479, 190), (487, 203), (495, 215),
        (498, 223), (501, 235), (503, 250), (503, 265), (502, 279), (498, 291), (492, 303), (500, 296), (506, 284), (510, 270), (511, 255), (510, 240), (508, 225), (516, 238), (524, 252), (531, 266), (537, 280), (542, 292), (544, 305), (545, 317), (548, 309), (550, 299), (552, 283),
        (556, 295), (558, 310), (559, 325), (558, 340), (555, 355), (551, 367), (546, 380), (538, 392), (529, 401), (520, 406), (508, 409), (521, 410), (533, 405), (543, 398), (550, 389), (558, 378), (566, 364), (569, 385), (571, 400), (562, 410), (549, 421),
        (520, 450), (478, 482), (478, 506), (360, 506), (355, 482), (318, 450), (296, 424), (280, 418), (264, 407), (264, 374), (271, 380), (279, 390), (288, 398), (298, 405), (311, 412), (325, 414), (313, 410), (303, 404), (295, 395), (289, 384), (284, 373), (279, 360), (276, 345), (275, 330)]


@lru_cache
def backs():
    a = art.src('05-Hair.png')[:, :565].copy()
    pin = poly(a.shape, [(330, 40), (360, 38), (402, 40), (404, 85), (440, 100), (438, 130), (410, 145), (402, 165), (402, 212), (374, 212), (374, 160), (350, 130), (348, 100)], 2)
    x = np.arange(565)
    mir = cv2.remap(a, np.tile((568 - x).astype(np.float32), (a.shape[0], 1)), np.tile(np.arange(a.shape[0], dtype=np.float32)[:, None], (1, 565)), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    pm = pin > 0
    a[pm] = mir[pm]
    return a, ~air(a, 230)


@lru_cache
def sides():
    a = art.src('05-Hair.png')[:, 560:985].copy()
    b = art.src('05-Hair.png')
    pin = poly(a.shape, [(q[0] - 560, q[1]) for q in [(698, 135), (715, 98), (745, 100), (738, 55), (760, 52), (800, 78), (812, 82), (830, 45), (856, 42), (856, 80), (862, 110), (852, 140), (838, 160), (822, 165), (822, 200), (816, 242), (790, 242), (786, 190), (780, 168), (748, 160), (705, 150)]], 3)
    # 发饰底下：从背面图后脑那块顺直的头发搬一块过来，斜着放，跟侧面的走向一致
    y, x = np.nonzero(pin)
    p = cv2.warpAffine(b, cv2.invertAffineTransform(np.array([[.98, .32, 130.], [-.10, 1.02, 10.]], np.float32)) if False else np.array([[1., -.35, 25.], [0., 1., 8.]], np.float32), (425, 1024), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    a = swap(a, p, pin)
    return a, ~air(a, 230)


def extents(m, s=14., k=.93, hold=None):
    r = np.nonzero(m.sum(1) > 3)[0]
    l = np.array([np.quantile(np.nonzero(m[i])[0], .015) for i in r])
    e = np.array([np.quantile(np.nonzero(m[i])[0], .985) for i in r])
    c, h = (l + e) / 2, (e - l) / 2 * k
    if hold is not None:
        i = np.searchsorted(r, hold)
        c[i:], h[i:] = c[i - 60:i].mean(), np.maximum(h[i:], h[i - 40:i].mean() * .92)
    g = lambda v: np.r_[v[:6], gaussian_filter1d(v, s, mode='nearest')[6:]]
    c = gaussian_filter1d(c, 30, mode='nearest')
    return lambda y: (np.interp(y, r, c), np.interp(y, r, g(h)))


def side_s(th):
    a = np.abs(th)
    c = np.radians(42.)
    return np.sign(th) * np.where(a < c, np.sin(np.minimum(a, c)), np.sin(c) + (a - c) / (np.pi / 2 - c) * (.97 - np.sin(c)))


W1, W2, CC = np.array([0, 976., 30.]), np.array([0, 988., -48.]), np.array([0, 890., -25.])      # 发缝的前端、后端，头的中心
LOW, A1, A2 = 836., 57., 116.
curve = lambda pts, t: np.stack([np.interp(t, np.linspace(0, 1, 200), c) for c in np.moveaxis(H.spline(pts, 200), -1, 0)], -1)
INNER = [(409, 78), (434, 108), (463, 156), (492, 202), (528, 250), (544, 284), (551, 316)]            # 03 正脸右半边：最靠里、最靠外的两根发丝
OUTER = [(410, 66), (440, 50), (500, 50), (556, 84), (598, 142), (626, 215), (640, 290)]


def slerp(a, b, t):
    o = np.arccos(np.clip((a * b).sum(-1, keepdims=True), -1, 1))
    return (a * np.sin((1 - t) * o) + b * np.sin(t * o)) / np.sin(o)


def crown(q, y):
    """头两侧的发丝从头顶发缝垂下来。返回（第几根 0 前 ~ 1 后, 从发缝到发梢走了几成）。"""
    f, t = np.meshgrid(np.linspace(-.25, 1.25, 91), np.linspace(0, 1.15, 60), indexing='ij')
    f, t = f.ravel(), t.ravel()[:, None]
    a = unit(W1 * (1 - np.clip(f, 0, 1))[:, None] + W2 * np.clip(f, 0, 1)[:, None] - CC)
    b = unit(shell(A1 + (A2 - A1) * f, np.full(len(f), LOW))[0] - CC)
    flat = lambda d: (np.arccos(np.clip(d[..., 0], -1, 1)) / np.maximum(np.hypot(d[..., 1], d[..., 2]), 1e-6))[..., None] * d[..., 1:]
    g = LinearNDInterpolator(flat(slerp(a, b, t)), np.c_[f, t])
    v = g(flat(unit(shell(q, y)[0] - CC)))
    return v[..., 0], v[..., 1]


BY = lambda y: 12 + (1006 - y - 14) / .592                          # 高度 → 05 图的行


def take(im, m, X, R, pull):
    """从原画取色。pull（0~1）：取样点拉回头发里面，不碰白纸和皮肤。返回颜色、遮罩。"""
    g = art.inside(m, 2.0)(np.stack([X, R], -1))
    w = np.broadcast_to(pull, X.shape)[..., None]
    t = np.stack([X, R], -1) * (1 - w) + g * w
    X, R = ((t[..., 0] + .5) * UP - .5).astype(np.float32), ((t[..., 1] + .5) * UP - .5).astype(np.float32)
    c = cv2.remap(crisp(im, UP), X, R, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    mm = cv2.GaussianBlur(cv2.resize(m.astype(np.float32), None, fx=UP, fy=UP, interpolation=cv2.INTER_LINEAR), (0, 0), 1.6)
    return c, cv2.remap(mm, X, R, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def P_x(az, y):
    t = np.radians(az)
    return np.sign(t) * AW(y) * np.abs(np.sin(t)) ** (2 / np.where(np.cos(t) > 0, 2.35, 2.1))


def atlas():
    """整圈头发的展开图和遮罩（不含刘海）。"""
    az = (np.arange(WD) + .5) / PA - 180
    y = Y0 - (np.arange(HT) + .5) / PY
    A, Y = np.meshgrid(az, y)
    q, sg = np.abs(A), np.sign(A)
    fa, fm = front()
    ba, bm = backs()
    sa, sm = sides()
    be, se = extents(bm, hold=830), extents(sm, hold=800)
    solid = smooth(600, 660, Y)                                                                   # 上面一整片都是头发，发梢才照原画剪
    n = int((Y0 - LOW + 6) * PY)                                                                  # 只算头那一截
    ca, cy = np.meshgrid(np.linspace(0, 180, 361), np.r_[np.linspace(Y0, Y0 - n / PY, 260)])
    f, t = crown(ca, cy)
    up = lambda v, bad: cv2.remap(np.where(np.isnan(v), bad, v).astype(np.float32), (q[:n] * 2).astype(np.float32), ((Y0 - Y[:n]) / (n / PY) * 259).astype(np.float32), cv2.INTER_LINEAR)
    f, t = up(f, np.where(ca < 90, -9., 9.)), up(t, 0.)
    # 正面：照实投影，跟脸对得上
    Yf = np.minimum(Y, 990)
    fc, _ = take(fa, fm, np.clip(417 + P_x(A, Yf) * K, 0, 833), np.clip(510 - (Yf - 836) * K, 0, 699), 1.)
    # 后面、侧面
    Yb = np.minimum(Y, np.interp(q, [90, 140, 180], [976, 982, 984]))
    c, h = be(BY(Yb))
    bc, bmm = take(ba, bm, c - sg * side_s(np.radians(180 - q)) * h * (1 - .26 * smooth(790, 875, Y)), BY(Yb), solid)               # 背面图里左边是她左手边
    a0 = 56 * (1 - smooth(775, 865, Y))                                                           # 肩膀以下，侧面图的前缘就到胳膊后面为止
    Ys = np.minimum(Y, 880)
    c, h = se(BY(Ys))
    sc, smm = take(sa, sm, c + side_s(np.radians(48 - (q - a0) / (180 - a0) * 138)) * h, BY(Ys), solid)
    # 头两侧：03 正脸右半边那一扇发丝，一片压一片
    u = np.clip(f, 0, 1) * 2.3 + .05 * np.sin(t * 5 + sg[:n]) + np.where(sg[:n] > 0, .15, .55)
    s = np.mod(u, 1)
    v = np.clip(.20 + .80 * t + .07 * np.sin(np.floor(u) * 2.3 + sg[:n]), 0, 1)
    p = curve(INNER, v) * (1 - s[..., None]) + curve(OUTER, v) * s[..., None]
    k = np.maximum(.9 * np.exp(-(t / .045) ** 2), .55 * np.exp(-(np.minimum(s, 1 - s) / .022) ** 2) * smooth(.05, .3, t))[..., None]
    hc = np.zeros_like(fc)
    hc[:n] = take(fa, fm, p[..., 0], p[..., 1], 1.)[0] * (1 - k * (1 - np.array([.74, .58, .80])))
    j = 5 * np.sin(Y / 23.) + 3 * np.sin(Y / 9. + 1)                                              # 交界线弯弯曲曲
    F = np.full(Y.shape, -9., np.float32)
    F[:n] = f
    tip = 850 + 15 * np.abs(np.sin(q * np.pi / 17 + .6)) ** .7 + 7 * np.sin(q / 5.3)               # 上面一层的发梢，一撮一撮搭在下面那层上
    wh = smooth(-.012, .012, F + .006 * j) * (1 - smooth(.97, 1.01, F + .008 * j)) * smooth(-2, 2, Y - tip)
    wf = (1 - wh) * np.where(Y > 858, F < .3, 1 - smooth(-3, 3, q - np.interp(Y, [790, 830, 858], [48, 56, 58]) - .3 * j))
    wf = np.where((Y > 975) & (q < 90), 1 - wh, wf)
    wb = (1 - wh - wf) * np.maximum(smooth(-.5, .5, q - 121 - 6 * np.sin(Y / 31. + sg) - 2.5 * np.sin(Y / 11.)), smooth(-2, 2, Y - tip))
    ws = np.clip(1 - wh - wf - wb, 0, 1)
    e = 1e-3                                                                                      # 只在真有头发的那张图里取色，免得把白纸混进来
    W = [wh, wf * (smooth(690, 720, Y) + e), ws * (np.maximum(smm, solid) + e), wb * (np.maximum(bmm, solid) + e)]
    dk = np.exp(-((wb - .5) / .42) ** 2) * (Y < tip)                                                  # 压在上面的那一撮，边上留一道深色的线
    col = sum(w[..., None] * c for w, c in zip(W, (hc, fc, sc, bc))) / sum(W)[..., None]
    col = col * (1 - .8 * dk[..., None] * (1 - np.array([.74, .58, .80])))
    m = np.maximum(ws * smm + wb * bmm, solid)
    x = np.abs(P_x(A, Y))
    lim = np.interp(Y, [760, 780, 811, 830, 870, 938], [80, 76, 62, 54, 48, 47]) + 2.0 * np.sin(Y / 6.)
    m = np.where((Y < 938) & (x < lim) & (q < 90), 0, m)                                          # 脸和脖子前面空出来：刘海另做
    m = np.where(q < np.interp(Y, [385, 775, 790], [58, 57, -9]) + 2.5 * np.sin(Y / 7.), 0, m)      # 胳膊那边不让头发穿过去
    return np.clip(col, 0, 255), m


CUT = 204                                                            # 剪短多少 u：发梢从大腿提到腰
_wave = lambda q, a: a * np.sin(q / 7.3) + .6 * a * np.sin(q / 3.1 + 1.7)


def front_gap(A, Y):
    return np.abs(A) < np.interp(Y, [385, 775, 790], [58, 57, -9]) + 2.5 * np.sin(Y / 7.)


def shorten(c, m):
    """剪短：发梢那一截原样提上来，和上面接在颜色最像的地方；空隙里垫一层错开的发梢，不会剪出一条平边。"""
    n = CUT * PY
    A, Y = np.meshgrid((np.arange(WD) + .5) / PA - 180, Y0 - (np.arange(HT) + .5) / PY)

    def shift(k, roll=0):
        o, q = np.zeros_like(c), np.zeros_like(m)
        o[:HT - k], q[:HT - k] = c[k:], m[k:]
        return np.roll(o, roll, 1), np.roll(q, roll, 1)
    B, bm = shift(int(n))
    r0, r1 = int((Y0 - 800) * PY), int((Y0 - 700) * PY)                                             # 接缝在肩胛骨附近找
    f = lambda a: cv2.resize(cv2.GaussianBlur(a.astype(np.float32), (0, 0), 2), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    d = np.abs(f(c[r0:r1]) - f(B[r0:r1])).sum(-1) + 400 * (1 - f(bm[r0:r1]))
    H_, W_ = d.shape
    E, back = d.copy(), np.zeros((H_, W_), int)
    for x in range(1, W_):                                                                        # 逐列找最省的一条线
        p = np.stack([np.r_[np.full(max(-s, 0), 1e9), E[max(s, 0):H_ + min(s, 0), x - 1], np.full(max(s, 0), 1e9)] + 6 * abs(s) for s in range(-3, 4)])
        k = p.argmin(0)
        E[:, x] += p[k, np.arange(H_)]
        back[:, x] = np.arange(H_) + k - 3
    s = np.zeros(W_, int)
    s[-1] = E[:, -1].argmin()
    for x in range(W_ - 1, 0, -1):
        s[x - 1] = np.clip(back[s[x], x], 0, H_ - 1)
    seam = np.interp((np.arange(WD) + .5) / 4 - .5, np.arange(W_), gaussian_filter1d(s.astype(float), 1.0)) * 4 + r0
    dy = np.arange(HT)[:, None] - seam[None]
    big = lambda a: cv2.GaussianBlur(a.astype(np.float32), (0, 0), 40)
    ga, gb = big(c), big(np.where(bm[..., None] > .5, B, c))
    w0, w1 = smooth(-180, 180, dy)[..., None], smooth(-5, 5, dy)[..., None]                        # 大块颜色慢慢过渡，发丝纹理一刀换过去
    low = ga * (1 - w0) + gb * w0
    top = low + (c - ga)
    out = top * (1 - w1) + (low + (np.where(bm[..., None] > .5, B, c) - gb)) * w1
    # 空隙里：错开的一层发梢，再往里是原来的头发
    C, cm = shift(int(n + 46 * PY), int(17 * PA))
    dark = np.array([.80, .70, .86])
    under = np.where(cm[..., None] > .5, C * dark, c * dark * .94)
    um = np.where(cm > .5, 1., (Y > 742 + _wave(A, 8)).astype(float))
    k = np.maximum(1 - smooth(-5, 5, dy), smooth(.35, .65, bm))
    col = out * k[..., None] + under * (1 - k[..., None])
    mask = np.maximum(np.where(dy < 0, m, bm), np.where(dy < 0, m, um))
    mask = np.where((np.abs(A) < 72) & (Y > 770) & (m < .5), 0, mask)                                # 脸和脖子前面照旧空着
    return np.clip(col, 0, 255), np.where((Y < 775) & front_gap(A, Y), 0, mask)


class Skin:
    """展开图当 Sheet 用（给 art.cut / relief）。"""
    mat, box = 'HairA', (0, 0, WD, HT)

    def __init__(self, raw):
        self.raw = raw.astype(np.uint8)
        self.h, self.w = raw.shape[:2]

    def uv(self, p):
        return np.stack([p[..., 0] / self.w, p[..., 1] / self.h], -1)

    def loc(self, p):
        return np.asarray(p, float)


def cap(S, m, lift=0., amp=1., turn=0., drop=0., tint=1., part='Hair', step=10.):
    """整片头发：沿遮罩剪出发梢，亮的发束鼓起来。turn 只转后半圈，脸旁边不动。"""
    small = cv2.resize(m.astype(np.float32), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA) > .5

    class Q:
        box = (0, 0)
    P, F, dt = cut(Q, small, step / 4, 1.0, 12)
    P = (P + .5) * 4 - .5
    P[:, 0] = np.where(P[:, 0] < 3, 0, np.where(P[:, 0] > WD - 4, WD, P[:, 0]))                       # 正后方的缝对齐
    az, y = P[:, 0] / PA - 180, Y0 - (P[:, 1] + .5) / PY
    r = S.rel(P) * smooth(0, 60, np.minimum(P[:, 0], WD - P[:, 0]))
    k = amp * np.interp(y, [500, 780, 860, 985], [5.5, 4.0, 1.5, .5])
    edge = 1 - .6 * (1 - smooth(0, 6, dt))
    X, n = shell(az + turn * smooth(75, 120, np.abs(az)), np.clip(y - drop, Y1, Y0), lift + k * r * edge + 3 * smooth(950, 972, y))
    M = Mesh('HairA', X, F, S.uv(P), np.asarray(tint, float) * np.ones(3), part=part)
    if (M.N * n).sum(1).mean() < 0:
        M.flip()
    M.N = unit(M.N * .4 + n * .6)
    return M


def bang():
    """刘海：03 正脸上直接裁下来，鼓在额头前面；垂到脸颊的几根贴着脸走。"""
    a, m = front()
    sh = art.Sheet('HairF', '03-Face.png', (0, 0, a.shape[1], a.shape[0]))
    sh.raw = a
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    x, y = np.abs(hx(xx)), hy(yy)
    k = m & (x < np.interp(y, [863, 870, 876, 898, 950, 965], [34, 44, 48, 57, 57, 44]) + 1.0 * np.sin(yy / 13.)) & (y < 970) & (y > 862)
    P, F, dt = cut(sh, k, 5.0, 1.0, 12)
    x, y = hx(P[:, 0]), hy(P[:, 1])
    ax = np.abs(x)
    w = H.W0(y) + np.interp(P[:, 1], [55, 90, 140, 250, 420], [6, 13, 16, 14, 12])
    c = H.Zm(y)
    far = c + (ZB(y) - c) * (1 - np.clip(ax / w, 0, .985) ** 2.5) ** .4                            # 刘海面
    w = H.W0(y) + 3
    near = c + (H.Zb(y) + 3.5 - c) * (1 - np.clip(np.minimum(ax, 37) / w, 0, .985) ** 2.6) ** (1 / 2.6) - 1.25 * np.maximum(ax - 37, 0)      # 贴脸面，到鬓角就垂在耳朵前面
    zc, a_ = ZS(y), AW(y)
    side = zc + (ZF(y) - zc) * (1 - np.clip(ax / a_, 0, .99) ** 2.35) ** (1 / 2.35)               # 两侧头发面
    g = np.maximum(smooth(885, 912, y), 1 - smooth(24, 34, ax))
    z = near * (1 - g) + np.maximum(far, near) * g
    t = np.maximum(smooth(44, 58, ax) * smooth(890, 915, y), smooth(955, 970, y))
    z = z * (1 - t) + side * t + (.9 + 1.5 * relief(sh, m, 3., 22.)(P)) * (1 - t) * smooth(0, 5, dt) + .5
    M = Mesh('HairF', np.stack([x, y, z], -1), F, sh.uv(P), None, part='Bang')
    if M.N[:, 2].mean() < 0:
        M.flip()
    M.N = unit(M.N * .4 + unit(np.stack([x / 60, 0 * x + .15, 0 * x + .8], -1)) * .6)
    return M, sh


def fins():
    """轮廓外面散开的卷：背面图、侧面图边上的那几缕，顺着原画平平地伸出去。"""
    out, sheets = [], []
    for nm, (a, m), box, hold in (('HairB', backs(), (0, 0, 565, 1024), 830), ('HairS', sides(), (560, 0, 985, 1024), 800)):
        sh = art.Sheet(nm, '05-Hair.png', box)
        sh.raw = a[:sh.h]
        ex = extents(m, hold=hold)
        P, F, dt = cut(sh, m[:sh.h], 6.0, 1.2, 14)
        L = sh.loc(P)
        c, h = ex(L[:, 1])
        s = (L[:, 0] - c) / h
        y = 1006 - (14 + (L[:, 1] - 12) * .592)
        sides_ = ((92, -1), (-92, 1), (132, -1), (-132, 1)) if nm == 'HairB' else ((180, -1),)
        y_ = y
        for turn, sg, y, lo, hi in [(*q, y_ + d, a_, b_) for q in sides_ for d, a_, b_ in ((0, 728, 925), (CUT, 392 + CUT, 815))]:      # 上半截原样，下半截（发梢）提上来
            rho = s * sg
            top = hi - (0 if hi > 900 else 34 * np.abs(np.sin(rho * 11 + turn)) + 30 * smooth(.9, 1.5, rho))       # 上沿参差，不是一条平线
            bot = lo + (36 * np.abs(np.sin(rho * 13 + turn)) if hi > 900 else 0)
            ok = (rho > .62) & (y > bot) & (y < top) & (rho < 1.7)
            f = F[ok[F].all(1)]
            u, inv = np.unique(f, return_inverse=True)
            X, n = shell(np.full(len(u), float(turn)), y[u])
            t = np.stack([n[:, 2], 0 * u, -n[:, 0]], 1)
            k = rho[u] - .82
            R_ = np.interp(y[u], [392, 560, 800, 900], [118, 128, 84, 66])
            X = X + n * (k * R_ - 16 * smooth(885, 922, y[u]) - 14 * (1 - smooth(396, 420, y[u])))[:, None] + t * (14 * np.maximum(k, 0) * np.sin(y[u] / 55 + turn))[:, None]
            M = Mesh(nm, X, inv.reshape(-1, 3), sh.uv(P[u]), None, part='Hair')
            if lo > 500 and hi < 900:                                                       # 提上来的发梢：上头染回淡紫，不留一道粉边
                M.C = 1 - smooth(690, 800, y[u])[:, None] * (1 - np.array([.90, .86, .96]))
            M.N = unit(M.N * .1 + n * .9)
            out.append(M)
        sheets.append(sh)
    return out, sheets


def build():
    c, m = shorten(*atlas())
    S = Skin(c)
    S.rel = relief(S, m > .5, 9., 60., 1.2)
    low = np.zeros_like(m)
    low[:HT - int(34 * PY)] = m[int(34 * PY):]                                                        # 里面那层短一点
    low = np.minimum(low, m)
    low[:, int((180 - 68) * PA):int((180 + 68) * PA)] = 0
    b, bs = bang()
    f, sh = fins()
    q = [cap(S, m), cap(S, low, -8., 1., 8., -4., (.86, .78, .90)), b]
    return q + f, {'HairA': S.raw, bs.mat: bs.finish(), **{s.mat: s.finish() for s in sh}}
