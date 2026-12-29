"""长发：发缝在正中偏前，刘海按正面图一缕缕摆，侧面和后面沿引导线往下流，越往下波浪越大、越粉。"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

import head as H
from kit import K, Mesh, grid, hx, hy, hz, merge, mixc, pch, rgb, rng, smooth, spline, tube, unit

LILAC, PALE, DEEP, PINK, PINKD, WHITE = rgb('e2bfee'), rgb('f2dafa'), rgb('a373c0'), rgb('fdb0dc'), rgb('dd84c2'), rgb('fff3ff')
# 引导线：方位角（0 正前，90 她的左手边，180 正后）→ 从发根到发梢的 11 个点（u）
G = {
    38: [(1, 977, 31), (23, 974, 42), (45, 944, 32), (55, 906, 0), (56, 868, -30), (58, 825, -36), (72, 755, -46), (100, 672, -62), (124, 580, -74), (126, 500, -80), (106, 450, -82)],
    62: [(1, 980, 26), (32, 977, 25), (58, 940, 10), (68, 892, -20), (72, 845, -36), (84, 780, -46), (112, 700, -62), (144, 615, -78), (164, 535, -92), (158, 462, -99), (130, 412, -103)],
    90: [(1, 986, 16), (36, 984, 2), (64, 946, -14), (78, 888, -32), (89, 822, -47), (108, 745, -66), (134, 665, -86), (158, 585, -106), (168, 512, -121), (152, 445, -131), (116, 398, -135)],
    122: [(1, 991, -2), (33, 990, -22), (58, 950, -48), (71, 885, -68), (81, 815, -86), (94, 738, -110), (111, 658, -133), (125, 578, -152), (127, 505, -165), (112, 436, -172), (84, 390, -174)],
    152: [(1, 993, -20), (20, 988, -50), (35, 950, -80), (44, 885, -102), (50, 810, -121), (58, 730, -144), (66, 650, -165), (70, 570, -181), (66, 490, -192), (55, 425, -198), (38, 378, -200)],
    180: [(0, 994, -32), (0, 985, -64), (0, 945, -93), (0, 880, -112), (0, 805, -131), (0, 725, -153), (0, 645, -173), (0, 565, -189), (0, 485, -200), (0, 415, -206), (0, 362, -208)]}
_a = sorted(G)
_all = _a + [360 - a for a in _a[-2::-1]]
_P = np.array([G[a] if a <= 180 else [(-x, y, z) for x, y, z in G[360 - a]] for a in _all], float)
_f = CubicSpline(_all, _P, axis=0)
SEC = np.array([(-1, 0), (-.80, .46), (-.40, .86), (.05, 1.0), (.48, .80), (.80, .46), (1, 0), (0, -.30), (-1, 0)])
THIN = np.array([(-1, 0), (-.3, 1), (.5, .8), (1, 0), (-1, 0)])


def guide(al, n):
    """方位角 al 的引导线，等弧长 n 点。"""
    return spline(_f(al), n)


def lock(C, out, w, th=.30, roll=0., tint=0., pink=None, hi=None, root=.05, seg=SEC, dark=0., shade=.16, soft=.55):
    """一缕头发：横截面是带脊的扁片，两头收尖。out 每点朝外的方向。"""
    n = len(C)
    t = unit(np.gradient(C, axis=0))
    b = unit(out - t * (out * t).sum(1, keepdims=True))
    a = np.cross(t, b)
    r = np.broadcast_to(np.radians(roll), (n,))[:, None]
    a, b = a * np.cos(r) + b * np.sin(r), b * np.cos(r) - a * np.sin(r)
    w = np.asarray(w)[:, None, None] / 2
    P = C[:, None] + a[:, None] * w * seg[None, :, :1] + b[:, None] * w * 2 * th * seg[None, :, 1:]
    s = np.linspace(0, 1, n)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
    T = np.stack(np.broadcast_arrays((np.linspace(0, 1, len(seg))[None] * w[:, :, 0].max() / 11 + tint * 7.3), (L / 190 + tint * 3.1)[:, None]), -1)
    p = np.zeros(n) if pink is None else pink
    col = mixc(LILAC, PALE, .5 + .5 * np.sin(tint * 40))
    col = np.broadcast_to(col, (n, 3))
    col = mixc(col, PINK, np.clip(p, 0, 1))
    dk = mixc(DEEP, PINKD, np.clip(p, 0, 1))
    if hi is not None:                                        # 正的往白提，负的往深压
        col = mixc(mixc(col, WHITE, np.clip(hi, 0, 1)), dk, np.clip(-hi, 0, 1))
    k = np.clip(dark + .75 * (1 - smooth(0, root, s)), 0, 1)
    col = mixc(col, dk, k)
    e = np.abs(seg[:, 0])
    m = shade * (1 - np.clip(seg[:, 1], 0, 1)) ** 1.3
    m = np.where(seg[:, 1] < -.01, .5, m)
    CC = mixc(col[:, None], dk[:, None], np.broadcast_to(m, (n, len(seg))))
    # 两边各一条亮边，像参考图里的描线
    ed = np.exp(-((e - .80) / .10) ** 2) * (seg[:, 1] > .1) * .42
    CC = mixc(CC, np.broadcast_to(mixc(WHITE, np.array([1, .93, .98]), np.clip(p, 0, 1))[:, None], CC.shape), np.broadcast_to(ed, (n, len(seg))) * smooth(.04, .14, s)[:, None])
    m = grid('Hair', P, T, CC, part='Hair')
    if soft:
        m.N = unit(m.N * (1 - soft) + np.repeat(unit(out), len(seg), 0) * soft * np.where((m.N * np.repeat(out, len(seg), 0)).sum(1, keepdims=True) < -.2, -1, 1))
    return m


def outward(C):
    """从头 / 身体中轴往外的方向。"""
    y = C[:, 1]
    c = np.stack([0 * y, np.where(y > 900, 905 + (y - 900) * .15, y - 12), np.interp(y, [400, 700, 850, 950], [-30, -25, -14, -14])], 1)
    return unit(C - c)


def taper(n, a=.10, b=.72, tip=.02, start=.35):
    s = np.linspace(0, 1, n)
    return (start + (1 - start) * smooth(0, a, s)) * (tip + (1 - tip) * (1 - smooth(b, 1.0, s) ** 1.25))


def wave(C, out, amp, lam, ph, s0=.24, rad=.45):
    """加波浪：左右摆加前后摆。amp 幅度，lam 波长（u），返回曲线和相位。"""
    n = len(C)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
    s = L / L[-1]
    t = unit(np.gradient(C, axis=0))
    a = unit(np.cross(t, out))
    b = np.cross(a, t)
    g = smooth(s0 - .06, s0 + .22, s) * (.62 + .38 * s)
    q = 2 * np.pi * np.maximum(L - s0 * L[-1], 0) ** 1.03 / lam + ph
    f = np.sin(q) - np.sin(ph) * (1 - smooth(s0, s0 + .3, s))
    return C + a * (amp * g * f)[:, None] + b * (amp * rad * g * np.cos(q))[:, None], q, g


def shine(n, r, at=.155, w=.035, a=.8):
    s = np.linspace(0, 1, n)
    return a * np.exp(-((s - at) / w) ** 2) + .30 * np.exp(-((s - r.uniform(.42, .62)) / .05) ** 2) + .22 * np.exp(-((s - r.uniform(.70, .85)) / .04) ** 2)


def under():
    """最里层：一整片深色头发，挡住空隙，不露头皮也不透光。"""
    al = np.linspace(33, 327, 160)
    n = 90
    P = np.stack([guide(a, n) for a in al], 1)
    s = np.linspace(0, 1, n)[:, None]
    c = P.reshape(-1, 3)
    o = outward(c).reshape(P.shape)
    d = np.interp(s, [0, .06, .2, .4, .7, 1], [5, 7, 10, 17, 26, 30])[..., None]
    wv = np.sin(al[None] * .55 + s * 11 + 1.4 * np.sin(al[None] * .13)) * 5 * smooth(.3, .6, s)
    P = P - o * (d + wv[..., None])
    cut = .74 + .05 * np.sin(al * .9) + .035 * np.sin(al * 2.3 + 1)                       # 下缘参差
    P = np.stack([spline(P[:, j], None)(np.linspace(0, cut[j], n)) for j in range(P.shape[1])], 1)
    T = np.stack(np.broadcast_arrays(al[None] / 16, s * 3.0), -1)
    col = mixc(mixc(DEEP, LILAC, .10 + .16 * (.5 + .5 * np.sin(al[None] * 1.9 + s * 9))), PINKD, smooth(.38, .85, s * np.ones(len(al))) * .8)
    m = grid('Hair', P, T, col, part='Hair')
    # 头皮上再包一层帽子
    n2 = 26
    a2 = np.linspace(-180, 180, 121)
    q = []
    for a in a2:
        aa = a % 360
        if 33 <= aa <= 327:
            g = guide(aa, 90)[:n2]
            q.append(g - outward(g) * 7.0)
        else:
            x = (aa if aa < 180 else aa - 360) / 33
            q.append(np.stack([bang_pt(np.interp(np.linspace(0, 1, n2), [0, 1], [412, 417 + 128 * x]), np.interp(np.linspace(0, 1, n2) ** .8, [0, 1], [72, 138 + 150 * x ** 4 + 9 * np.sin(x * 21)]), 3.0)], 0)[0])
    Q = np.stack(q, 1)
    k = grid('Hair', Q, np.stack(np.broadcast_arrays(a2[None] / 14, np.linspace(0, .6, n2)[:, None]), -1), mixc(DEEP, LILAC, .72 * smooth(.02, .45, np.linspace(0, 1, n2)))[:, None] * np.ones((1, len(a2), 1)), part='Hair')
    return [m, k]


# 刘海外表面：侧面轮廓（行, 列）
ZB = pch(hy(np.array([52, 58, 70, 85, 105, 130, 160, 200, 250, 300, 340, 420, 520])), hz(np.array([1968, 1990, 2020, 2042, 2064, 2084, 2098, 2108, 2112, 2110, 2104, 2085, 2050])))


def bang_pt(px, py, lift=0.):
    """正面图上的一点 → 刘海表面上的三维点。lift 再往外多少 u（负数往里）。"""
    x, y = hx(px), hy(py)
    w = H.W0(y) + np.interp(np.asarray(py, float), [55, 90, 140, 250, 420], [6, 13, 16, 14, 12])
    m = H.Zm(y)
    u = np.clip(np.abs(x) / w, 0, .985)
    z = m + (ZB(y) - m) * (1 - u ** 2.5) ** (1 / 2.5)
    P = np.stack([x, y, z], -1)
    n = unit(np.stack([x / w ** 2 * 2.2, np.interp(np.asarray(py, float), [55, 120, 200], [.030, .012, .0]), (z - m) / (ZB(y) - m) ** 2], -1))
    return P + n * np.asarray(lift)[..., None]


#        控制点（03 正面图像素）                                                                   宽   抬高
BANGS = [([(409, 74), (397, 128), (384, 200), (374, 262), (350, 318)], 27, -.5), ([(410, 74), (404, 134), (396, 205), (389, 266), (366, 323)], 30, .8), ([(411, 74), (413, 134), (411, 205), (404, 268), (383, 330)], 32, 1.6),
         ([(412, 74), (423, 134), (427, 205), (424, 266), (403, 329)], 31, 1.0), ([(413, 74), (433, 134), (443, 205), (442, 262), (424, 325)], 29, .2), ([(414, 74), (445, 131), (458, 198), (460, 254), (449, 309)], 24, -.8),
         ([(410, 74), (418, 130), (418, 200), (414, 250), (396, 300)], 20, 3.2), ([(412, 74), (438, 128), (450, 185), (452, 235), (440, 282)], 15, 2.6), ([(409, 74), (392, 126), (376, 190), (360, 246), (334, 296)], 18, 2.4),
         ([(408, 74), (383, 126), (356, 188), (328, 248), (292, 302)], 27, -.2), ([(407, 74), (371, 120), (334, 184), (304, 254), (287, 332)], 33, .4), ([(407, 74), (378, 122), (346, 184), (318, 250), (296, 318)], 17, 2.8),
         ([(406, 74), (357, 113), (312, 174), (284, 250), (274, 330), (282, 386), (322, 414)], 30, 1.0), ([(406, 74), (350, 110), (302, 168), (274, 248), (264, 332), (270, 402), (302, 440)], 19, 2.6),
         ([(405, 73), (344, 106), (294, 162), (266, 244), (254, 330), (256, 402), (270, 462), (318, 474)], 30, .0),
         ([(407, 74), (360, 102), (318, 146), (289, 205), (270, 268)], 36, .6), ([(418, 74), (474, 102), (518, 146), (548, 205), (566, 268)], 36, .6), ([(408, 74), (374, 106), (342, 152), (316, 210), (300, 262)], 30, .2), ([(417, 74), (460, 106), (494, 152), (520, 210), (534, 262)], 30, .2),
         ([(416, 74), (457, 124), (487, 180), (505, 240), (510, 290), (496, 316)], 13, 1.2), ([(417, 74), (470, 117), (512, 174), (538, 245), (549, 322), (541, 382), (510, 410)], 31, .8),
         ([(416, 74), (462, 120), (498, 176), (522, 240), (532, 306), (526, 352)], 18, 2.4), ([(418, 74), (482, 111), (532, 164), (562, 240), (573, 322), (567, 404), (546, 466), (514, 478)], 31, .4),
         ([(418, 74), (476, 113), (524, 166), (552, 240), (564, 318), (560, 388), (536, 428)], 17, 2.8), ([(419, 73), (492, 107), (548, 159), (582, 240), (596, 332), (592, 422), (578, 500), (560, 540)], 32, .0)]


def bangs(r):
    out = []
    for p, w, lift in BANGS:
        q = spline(np.array(p, float), 44)
        s = np.linspace(0, 1, 44)
        C = bang_pt(q[:, 0], q[:, 1], lift - 2.5 + 2.6 * smooth(.1, .6, s) + 2.0 * smooth(.75, 1, s) * (len(p) < 6))
        o = unit(bang_pt(q[:, 0], q[:, 1], lift + 4) - bang_pt(q[:, 0], q[:, 1], lift))
        pk = .55 * smooth(.45, 1, s)
        out.append(lock(C, o, w / K * 1.46 * taper(44, .30, .42, .010, .46), th=.10, roll=r.uniform(-6, 6), tint=r.uniform(), pink=pk, hi=1.0 * np.exp(-((s - r.uniform(.33, .44)) / .085) ** 2) * r.uniform(.7, 1) + .22 * smooth(.6, .9, s), root=.09, shade=.12))
        # 每缕旁边带一两根细丝
        for _ in range(1):
            d = r.normal(0, .5) * w
            q2 = q + np.stack([d * smooth(0, .3, s) + r.normal(0, 7) * smooth(.5, 1, s), r.uniform(-26, -4) * s ** 2], 1)
            C = bang_pt(q2[:, 0], q2[:, 1], lift + 1.6 + 2.4 * smooth(.6, 1, s))
            out.append(lock(C, o, r.uniform(1.0, 2.0) * taper(44, .1, .5, .05, .3), th=.4, tint=r.uniform(), pink=pk, hi=np.full(44, .4), root=.05, shade=.05, seg=THIN))
    return out


def curl(al, inn, w, amp, lam, ph, end, r, n=110, dark=0., th=.16, hi=1., seg=SEC, tp=(.26, .66), out0=0., rad=.75, hook=1.):
    """一缕长卷发：顺着引导线往下，越往下绕得越开（真的是螺旋，从哪边看都卷），发梢勾起来。"""
    C = guide(al, 160)
    o = outward(C)
    s = np.linspace(0, 1, 160)
    C = C - o * inn * np.interp(s, [0, .05, .2, 1], [.25, .45, .75, 1])[:, None] + o * out0 * smooth(.25, .7, s)[:, None]
    C = spline(C, None)(np.linspace(0, min(end, .995), 160))
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    s = L / L[-1]
    t = unit(np.gradient(C, axis=0))
    o = outward(C)
    a = unit(np.cross(t, o))
    b = np.cross(a, t)
    x = np.maximum(L - 95, 0)
    q = 2 * np.pi * (x + .11 * x * x / 520) / lam + ph                                  # 往下波长越来越短
    g = smooth(60, 280, L) * (.60 + .50 * s)
    f = np.sin(q) - np.sin(ph) * (1 - smooth(60, 260, L))
    C = C + a * (amp * g * f)[:, None] + b * (amp * rad * g * (np.cos(q) + .35))[:, None]
    e = smooth(.86, 1, s) ** 2 * hook                                                                    # 发梢往上勾
    C = C + (a * np.cos(q)[:, None] + b * .5) * (amp * .9 * e)[:, None] + np.array([0, 1, 0]) * (amp * .55 * e)[:, None]
    q = np.interp(np.linspace(0, 1, n), s, q)
    C = spline(C, n)
    g = np.interp(np.linspace(0, 1, n), s, g)
    s = np.linspace(0, 1, n)
    o = outward(C)
    o = unit(o + .9 * g[:, None] * unit(np.cross(unit(np.gradient(C, axis=0)), o)) * np.cos(q)[:, None] * .6)       # 片子跟着卷翻一点
    h = hi * shine(n, r, .15 + r.normal(0, .010), .034, r.uniform(.5, .95)) + (.48 * np.sin(q + .7) - .10) * g
    return lock(C, o, w * taper(n, *tp, .010, .20), th=th, roll=r.uniform(-7, 7), tint=r.uniform(), pink=smooth(.27, .70, s * end + r.normal(0, .03)), hi=np.clip(h, -1, .9), dark=dark, root=.05, seg=seg, shade=.24)


def falls(r):
    """侧面和后面的长发：里层深、外层一缕缕大卷，再加细丝。"""
    out = []
    coh = lambda al: 2.0 * np.sin(np.radians(al * 1.5)) + .5 * np.sin(np.radians(al * 4 + 40))        # 相邻的卷一起起伏，才像一头头发
    lam = 178.
    bk = lambda al: .45 + .55 * np.exp(-((al - 180) / 50) ** 2)                                        # 正后方的前后也要绕，侧面看才是卷的
    for al in np.linspace(46, 314, 30):
        out.append(curl(al + r.normal(0, 1.5), 20 + r.uniform(-2, 3), r.uniform(34, 44), r.uniform(14, 17), lam, coh(al) + r.normal(0, .15), r.uniform(.70, .84), r, dark=.24, hi=.2, rad=bk(al)))
    for al in np.linspace(47, 313, 40):
        out.append(curl(al + r.normal(0, 1.5), 12 + r.uniform(-2, 2), r.uniform(20, 30), r.uniform(17, 21), lam, coh(al) + .5 + r.normal(0, .2), r.uniform(.70, .90), r, dark=.08, rad=bk(al)))
    # 外层两侧的大卷：一起起伏，长短错落
    for sg in (0, 1):
        for i, al in enumerate((49, 55, 62, 69, 77, 85, 93, 101, 110, 119, 128)):
            x = al + r.normal(0, 1.2)
            x = 360 - x if sg else x
            out.append(curl(x, 1 - r.uniform(0, 3), r.uniform(15, 23), r.uniform(26, 32), lam, coh(x) + .22 * (i % 3) + r.normal(0, .15), (.84, .74, .93, .80, .88, .72, .95, .82, .90, .76, .92)[i] + r.normal(0, .02), r, out0=r.uniform(0, 6), rad=.5))
    for al in np.linspace(50, 310, 30):
        out.append(curl(al + r.normal(0, 3), 5 + r.uniform(-2, 2), r.uniform(7, 12), r.uniform(20, 27), lam, coh(al) + r.normal(0, .45), r.uniform(.66, .93), r, th=.22, rad=.5))
    for al in np.r_[r.uniform(50, 125, 14), r.uniform(235, 310, 14)]:
        out.append(curl(al, -r.uniform(2, 6), r.uniform(2.0, 3.6), r.uniform(24, 36), lam + r.uniform(-14, 14), coh(al) + r.normal(0, .8), r.uniform(.50, .92), r, n=140, th=.4, out0=r.uniform(4, 18), seg=THIN, tp=(.12, .5)))
    return out


# 背面一条条大波浪：照 05-Hair.png 背面图描的（像素坐标），最后是宽度和离表面多高
WAVES = [
    ([(228, 60), (212, 150), (200, 230), (198, 290), (222, 335), (262, 368), (288, 400), (290, 432)], 30, 1.0), ([(270, 52), (262, 130), (268, 210), (300, 255), (342, 300), (355, 345), (338, 388)], 28, 3.0),
    ([(300, 52), (330, 130), (355, 210), (372, 290), (364, 345), (340, 380), (312, 412)], 34, 1.5),
    ([(310, 60), (330, 130), (350, 200), (368, 260), (372, 320), (355, 370), (320, 410), (292, 445), (288, 485), (310, 525), (348, 555), (358, 590), (340, 625), (300, 655), (280, 690), (285, 725), (315, 750), (330, 780), (312, 815), (290, 850), (295, 885), (318, 906)], 42, 2.5),
    ([(215, 70), (208, 160), (200, 240), (212, 310), (240, 355), (270, 385), (284, 415), (260, 450), (210, 485), (165, 520), (150, 560), (165, 600), (205, 625), (232, 650), (215, 680), (193, 715), (195, 755), (230, 785), (262, 815), (262, 850), (230, 880), (205, 910), (205, 945), (234, 966)], 42, 3.0),
    ([(250, 60), (243, 130), (243, 205), (258, 265), (295, 305), (325, 345), (331, 385), (308, 425), (262, 462), (238, 505), (236, 540), (258, 575), (292, 598), (306, 630), (285, 655), (256, 685), (250, 720), (270, 752), (315, 765), (345, 785), (342, 815), (305, 838), (270, 855), (262, 885), (285, 912), (308, 940), (302, 975), (280, 992), (276, 1010), (292, 1018)], 47, 6.0),
    ([(238, 58), (228, 130), (224, 200), (205, 250), (172, 295), (158, 345), (163, 392), (195, 425), (222, 456), (214, 490), (180, 512), (130, 530), (102, 565), (96, 600), (112, 632), (160, 655), (190, 685), (186, 715), (160, 745), (140, 780), (143, 812), (168, 835), (210, 838)], 45, 5.0),
    ([(320, 60), (330, 130), (345, 200), (368, 250), (398, 300), (413, 345), (412, 385), (395, 418), (355, 446), (325, 470), (319, 500), (345, 528), (390, 552), (430, 580), (447, 615), (432, 643), (380, 660), (340, 682), (326, 712), (336, 745), (368, 775), (396, 803), (398, 838), (370, 868), (346, 893), (351, 918), (384, 929)], 45, 5.5),
    ([(345, 78), (378, 160), (398, 240), (410, 300), (398, 350), (375, 400), (372, 450), (390, 500), (430, 540), (457, 580), (455, 620), (420, 650), (375, 670), (355, 705), (365, 745), (400, 775), (432, 800), (440, 830), (412, 848)], 40, 3.5),
    ([(355, 90), (390, 180), (415, 270), (430, 340), (434, 400), (462, 450), (468, 500), (455, 560), (470, 620), (500, 665), (508, 705), (480, 735), (438, 746)], 30, 1.5),
    ([(350, 90), (390, 200), (415, 290), (420, 380), (402, 450), (415, 520), (440, 590), (415, 650), (395, 700), (420, 740), (462, 765), (482, 805), (472, 845), (438, 866)], 32, 2.0),
    ([(350, 82), (382, 160), (408, 230), (420, 300), (432, 365), (470, 398), (500, 430), (500, 458), (478, 482)], 28, 4.5),
    ([(205, 85), (185, 170), (178, 260), (165, 330), (140, 385), (105, 425), (70, 455), (55, 490), (68, 528)], 30, 4.0),
    ([(208, 85), (180, 180), (160, 270), (150, 350), (125, 420), (118, 490), (130, 540), (105, 590), (68, 630), (52, 670), (65, 700), (100, 711)], 30, 2.0),
    ([(212, 85), (190, 200), (180, 300), (160, 380), (150, 450), (165, 520), (150, 590), (165, 650), (130, 700), (92, 735), (80, 770), (95, 800), (134, 817)], 34, 1.5),
    ([(250, 200), (240, 320), (225, 420), (222, 500), (240, 580), (258, 640), (235, 690), (225, 740), (245, 790), (262, 840), (240, 880), (222, 910), (238, 938), (274, 951)], 32, 1.0),
    ([(215, 200), (210, 320), (205, 430), (195, 510), (192, 580), (215, 650), (210, 720), (225, 770), (215, 810), (175, 840), (160, 870), (170, 895), (198, 904)], 30, 1.5)]
_tab = {}


def back_pt(X, y):
    """背面视图里的 (x, 高度) → 头发表面上的点和朝外方向。"""
    if not _tab:
        al = np.linspace(75, 285, 141)
        ys = np.linspace(362, 985, 200)
        g = [guide(a, 160) for a in al]
        _tab['x'] = np.stack([np.interp(-ys, -q[:, 1], q[:, 0]) for q in g], 1)
        _tab['z'] = np.stack([np.interp(-ys, -q[:, 1], q[:, 2]) for q in g], 1)
        _tab['y'] = ys
    ys = _tab['y']
    k = np.clip(np.searchsorted(ys, y) - 1, 0, len(ys) - 2)
    f = np.clip((y - ys[k]) / (ys[k + 1] - ys[k]), 0, 1)[:, None]
    xr, zr = _tab['x'][k] * (1 - f) + _tab['x'][k + 1] * f, _tab['z'][k] * (1 - f) + _tab['z'][k + 1] * f
    out, N = np.zeros((len(X), 3)), np.zeros((len(X), 3))
    for i in range(len(X)):
        z = np.interp(-X[i], -xr[i], zr[i])
        z1, z2 = np.interp(-X[i] - 3, -xr[i], zr[i]), np.interp(-X[i] + 3, -xr[i], zr[i])
        over = max(abs(X[i]) - np.abs(xr[i]).max(), 0)
        out[i] = X[i], y[i], z + over * .5
        N[i] = unit(np.array([(z1 - z2) / 6 * 1.0, .10, -1.0]))
    return out, N


# 侧面的大波浪：照 05-Hair.png 侧面图描，两边各一份（左边错开一点，不完全对称）
SIDES = [([(805, 300), (812, 400), (800, 500), (795, 600), (795, 680), (830, 735), (868, 775), (865, 808), (832, 818)], 32, 3.0),
         ([(860, 60), (812, 95), (775, 160), (757, 230), (768, 290), (800, 335), (806, 368), (772, 402), (750, 442), (767, 488), (815, 522), (868, 556), (902, 600), (893, 640), (850, 664)], 38, 9.0),
         ([(850, 58), (795, 100), (762, 180), (766, 250), (760, 325), (735, 375), (682, 402), (647, 442), (660, 498), (720, 530), (788, 560), (824, 610), (814, 660), (764, 690), (738, 730), (752, 775)], 42, 11.0),
         ([(820, 50), (752, 90), (712, 160), (702, 240), (698, 300), (660, 350), (615, 385), (595, 430), (605, 480), (644, 520)], 32, 7.0),
         ([(830, 55), (772, 100), (737, 180), (727, 260), (728, 330), (742, 400), (735, 470), (720, 540), (694, 592), (640, 620), (597, 660), (600, 700), (638, 740), (650, 770), (627, 789), (594, 790)], 38, 5.0),
         ([(725, 440), (722, 560), (694, 640), (662, 720), (668, 780), (646, 830), (652, 870), (694, 886)], 36, 4.0),
         ([(880, 62), (852, 130), (836, 200), (845, 262), (850, 320), (826, 380), (800, 430), (812, 480), (858, 512), (890, 545), (890, 585)], 26, 6.0)]
_side = {}


def side_pt(z, y, sg):
    """侧面视图里的 (前后, 高度) → 头发侧面上的点和朝外方向。"""
    if not _side:
        al = np.linspace(42, 172, 131)
        ys = np.linspace(385, 990, 190)
        g = [guide(a, 160) for a in al]
        _side['x'] = np.stack([np.interp(-ys, -q[:, 1], q[:, 0]) for q in g], 1)
        _side['z'] = np.stack([np.interp(-ys, -q[:, 1], q[:, 2]) for q in g], 1)
        _side['y'] = ys
    ys = _side['y']
    k = np.clip(np.searchsorted(ys, y) - 1, 0, len(ys) - 2)
    f = np.clip((y - ys[k]) / (ys[k + 1] - ys[k]), 0, 1)[:, None]
    xr, zr = _side['x'][k] * (1 - f) + _side['x'][k + 1] * f, _side['z'][k] * (1 - f) + _side['z'][k + 1] * f
    P, N = np.zeros((len(z), 3)), np.zeros((len(z), 3))
    for i in range(len(z)):
        zz = -np.maximum.accumulate(-zr[i])
        x = np.interp(-z[i], -zz, xr[i])
        d = (np.interp(-z[i] - 4, -zz, xr[i]) - np.interp(-z[i] + 4, -zz, xr[i])) / 8
        P[i] = sg * x, y[i], z[i]
        N[i] = unit(np.array([sg, .12, np.clip(-d, -1.2, 1.2)]))
    return P, N


def ribbon(r, q, C, N, w, k, root, lift=0.):
    """一条大波浪，外加三根贴着走的细丝。q 是图上的坐标（只用行号定颜色）。"""
    n = len(C)
    s = np.linspace(0, 1, n)
    L = np.linspace(0, len(C) - 1, len(C)) * 4.0                  # 大约走了多远
    C = C + N * (5.0 * smooth(.9, 1, s) + lift * smooth(10, 170, L) - (10 if root else 4.5) * (1 - smooth(0, 70, L)))[:, None]
    t = unit(np.gradient(C, axis=0))
    B = np.cross(t, N)
    lean = np.convolve(np.pad((t - t.mean(0)) @ unit(np.cross((0, 1, 0), N.mean(0))), 4, 'edge'), np.ones(9) / 9, 'valid')
    row = q[:, 1]
    C = C + N * (7 * np.sin(2 * np.pi * L / 185 + k * .8) * smooth(300, 520, row))[:, None]        # 前后也起伏，侧面看轮廓是卷的
    low = smooth(200, 280, row)
    # 往外鼓、斜着的地方亮，折进去的地方暗；头顶一圈高光
    hi = .85 * np.exp(-((row - 116 - 10 * np.sin(k * 2.1)) / 24) ** 2) + low * (.50 * smooth(.25, .65, np.abs(lean)) - .26 * (1 - smooth(.05, .32, np.abs(lean))))
    pk = smooth(250, 610, row)
    W = w * .613 * 1.15 * taper(n, .16 if root else .3, .72, .02, .28 if root else .02)
    out = [lock(C, N, W, th=.15, roll=16 * lean, tint=r.uniform(), pink=pk, hi=np.clip(hi, -1, .85), root=root, shade=.34, soft=.40)]
    for j in range(5):
        d, e = r.uniform(-.55, .55) * w * .613, r.uniform(.7, 1.0)
        m = int(n * e)
        D = C[:m] + B[:m] * (d * smooth(0, .15, s[:m]) + r.normal(0, 5) * smooth(.4, 1, s[:m]))[:, None] + N[:m] * r.uniform(1.8, 4.5)
        out.append(lock(D, N[:m], r.uniform(1.3, 2.8) * taper(m, .1, .55, .05, .3), th=.35, tint=r.uniform(), pink=pk[:m], hi=np.full(m, .45 if j < 3 else -.45), root=root, shade=.05, seg=THIN))
    return out


def waves(r):
    out = []
    for k, (p, w, lift) in enumerate(WAVES):
        p = np.array(p, float)
        q = spline(p, int(len(p) * 5 + 24))
        C, N = back_pt(-(q[:, 0] - 285) * .613, 994 - (q[:, 1] - 15) * .613)
        # 靠近轮廓边的地方深度会突变，抹顺，不然从侧面看是一截截横着的带子
        g = smooth(170, 330, q[:, 1])                                 # 发根不动，免得从头皮上翘出来
        C[:, 2] = C[:, 2] * (1 - g) + gaussian_filter1d(C[:, 2], 17, mode='nearest') * g
        N = unit(gaussian_filter1d(N, 9, axis=0, mode='nearest'))
        out += ribbon(r, q, C, N, w, k, 0 if p[0, 1] > 150 else .05, lift * 1.3 + 7)
    for sg in ():
        for k, (p, w, lift) in enumerate(SIDES):
            p = np.array(p, float)
            if sg > 0:                                         # 左边：整体错一点相位、改改粗细
                m = p[:, 1] > 200
                p[m] += np.stack([14 * np.sin(p[m, 1] / 63 + k), 26 * smooth(200, 420, p[m, 1])], 1) + r.normal(0, 5, (m.sum(), 2))
                w = w * r.uniform(.85, 1.15)
            q = spline(p, int(len(p) * 5 + 24))
            z, y = 68 - (965 - q[:, 0]) * .613, 994 - (q[:, 1] - 15) * .613
            z = np.where((z > -26) & (y < 900), -26 + (z + 26) * (1 - .75 * (1 - smooth(840, 900, y))), z)     # 别伸到胳膊上去
            z = z - 26 * (1 - smooth(450, 640, y))                                                        # 越往下越靠后，跟背后的头发接上
            C, N = side_pt(z, y, sg)
            a = np.radians(sg * (12 + 34 * np.sin(np.linspace(0, 3.2, len(q)) + k)) * (1 - smooth(560, 800, y)))                                     # 往下慢慢扭，别从后面看成一条线
            N = np.stack([N[:, 0] * np.cos(a) - N[:, 2] * np.sin(a), N[:, 1], N[:, 0] * np.sin(a) + N[:, 2] * np.cos(a)], 1)
            out += ribbon(r, q, C, N, w, k + 5, 0 if p[0, 1] > 150 else .05, lift * .9 + 3)
    return out


# 正面看两侧垂下来的头发：照 02-Turnaround.png 正面图描（画面右边，左边镜像再打乱）
FRONTS = [([(345, 60), (364, 110), (371, 150), (384, 190), (404, 230), (424, 270), (432, 310), (452, 345), (472, 372), (474, 402), (452, 430), (440, 455)], 24, 0), ([(352, 85), (368, 130), (372, 180), (394, 240), (420, 290), (455, 328), (482, 360), (488, 392), (472, 420), (484, 452)], 20, -5),
          ([(350, 85), (360, 130), (362, 175), (380, 222), (410, 265), (448, 290), (470, 316), (462, 345), (436, 362), (425, 390)], 24, -9), ([(356, 100), (362, 150), (366, 200), (384, 255), (396, 310), (420, 360), (440, 400), (430, 440), (446, 480)], 26, -14),
          ([(352, 80), (378, 130), (390, 170), (402, 205), (430, 235), (440, 268), (426, 300)], 7, 3), ([(362, 110), (378, 175), (406, 232), (442, 262), (468, 288), (478, 312), (462, 338)], 6, 5), ([(400, 250), (440, 318), (480, 345), (494, 372), (482, 400), (500, 420), (506, 437), (488, 447)], 8, 2),
          ([(345, 55), (370, 95), (386, 128), (392, 160), (384, 178)], 4, 4), ([(420, 300), (452, 350), (462, 395), (488, 415), (498, 440), (478, 462)], 11, -4)]


def fronts(r):
    out = []
    g = guide(44, 160)
    zf = lambda y: np.interp(-y, -g[:, 1], g[:, 2])
    for sg in (-1, 1):
        for k, (p, w, dz) in enumerate(FRONTS):
            p = np.array(p, float)
            if sg < 0:
                m = p[:, 1] > 160
                p[m] += np.stack([r.normal(0, 5, m.sum()), 12 * smooth(160, 300, p[m, 1]) + r.normal(0, 4, m.sum())], 1)
            q = spline(p, int(len(p) * 5 + 14))
            y = 1006 - q[:, 1]
            n = len(q)
            s = np.linspace(0, 1, n)
            C = np.stack([sg * (q[:, 0] - 303), y, zf(y) + (dz + 13) * smooth(0, .3, s) - 5 + 7 * np.sin(s * 9 + k) * smooth(.3, .6, s)], 1)
            N = np.repeat(unit(np.array([sg * .42, .06, .9]))[None], n, 0)
            t = unit(np.gradient(C, axis=0))
            lean = np.abs(t[:, 0])
            pk = smooth(170, 370, q[:, 1])
            thin = w < 12
            W = w * 1.1 * (taper(n, .12, .5, .04, .3) if thin else taper(n, .2, .68, .02, .25))
            out.append(lock(C, N, W, th=.3 if thin else .16, roll=12 * t[:, 0] * sg, tint=r.uniform(), pink=pk, hi=(.45 * smooth(.3, .7, lean) - .22 * (1 - smooth(.1, .4, lean))) * (0 if thin else 1) + (.3 if thin else 0), root=.05, shade=.05 if thin else .32, soft=.4, seg=THIN if thin else SEC))
            for j in range(0 if thin else 4):
                D = C + np.cross(t, N) * (r.uniform(-.5, .5) * w + r.normal(0, 4) * smooth(.4, 1, s))[:, None] + N * r.uniform(1.6, 3)
                out.append(lock(D, N, r.uniform(1.2, 2.4) * taper(n, .1, .5, .05, .3), th=.35, tint=r.uniform(), pink=pk, hi=np.full(n, .4 if j < 2 else -.4), root=.05, shade=.05, seg=THIN))
    return out


# 两鬓：照侧面图描（侧面图的列、行），左右各一份
TEMPLE = [([(1984, 74), (1935, 125), (1902, 190), (1878, 250), (1858, 302), (1832, 345), (1812, 400)], 46, 1.0), ([(1986, 75), (1956, 130), (1932, 200), (1912, 265), (1888, 315), (1858, 350), (1836, 385)], 42, 2.5),
          ([(1988, 75), (1974, 130), (1958, 200), (1942, 265), (1922, 325), (1912, 385), (1922, 440)], 38, 2.0), ([(1991, 75), (1992, 130), (1988, 200), (1976, 262), (1958, 320), (1944, 375), (1950, 430), (1976, 470)], 36, 3.2),
          ([(1993, 75), (2008, 130), (2014, 200), (2006, 255), (1992, 305), (1976, 350)], 30, 1.5), ([(1980, 80), (1958, 160), (1940, 250), (1920, 330), (1910, 400), (1920, 450), (1912, 510), (1888, 570), (1872, 625), (1884, 660)], 20, 4.0),
          ([(1987, 78), (1966, 160), (1950, 250), (1938, 330), (1932, 400), (1942, 460), (1936, 520), (1914, 580)], 13, 5.0), ([(1982, 78), (1940, 150), (1910, 230), (1890, 300), (1870, 345)], 16, 4.2)]


def temple(r):
    out = []
    for s in (-1, 1):
        for p, w, lift in TEMPLE:
            q = spline(np.array(p, float) + (np.r_[[[0, 0]], r.normal(0, 4, (len(p) - 1, 2))]), 48)
            y, z = hy(q[:, 1]), hz(q[:, 0])
            m = H.Zm(y)
            W = np.maximum(H.W0(y), np.interp(q[:, 1], [0, 330, 420, 700], [0, 44, 45, 52]))
            D = np.where(z > m, ZB(y) - m, 60)
            u = np.clip(np.abs(z - m) / D, 0, .97)
            x = (W + np.interp(q[:, 1], [60, 110, 200, 340, 700], [3, 8, 11, 7, 7])) * (1 - u ** 2.4) ** (1 / 2.4)
            N = unit(np.stack([s * np.ones(48), np.interp(q[:, 1], [60, 150, 260], [1.3, .5, .05]), .9 * np.sign(z - m) * u ** 1.6], 1))
            C = np.stack([s * x, y, z], 1) + N * lift
            C[0, 0] = s * 1.5
            t = np.linspace(0, 1, 48)
            out.append(lock(C, N, w / K * 1.5 * taper(48, .28, .55, .015, .42), th=.12, tint=r.uniform(), pink=.40 * smooth(.45, 1, t), hi=.85 * np.exp(-((t - r.uniform(.30, .36)) / .06) ** 2) + .2 * smooth(.6, .9, t), root=.08, shade=.14))
    return out


def loops(r):
    """头顶和两侧几根飘起来的细发圈。"""
    out = []
    for s in (-1, 1):
        for h, w, l in ((5, 44, 78), (7, 54, 104), (3, 62, 132)):
            a = np.array([(s * 6, 972, 20 - w * .5), (s * w * .5, 984 + h, 14 - w * .7), (s * (w + 8), 984 + h * .5 - l * .16, 8 - w * .7), (s * (w * 1.05 + 24), 965 - l * .7, -w * .5), (s * (w * .9 + 24), 958 - l * 1.25, -w * .4)])
            C = spline(a + r.normal(0, 1.5, a.shape), 110)
            out.append(lock(C, outward(C), r.uniform(1.0, 1.7) * taper(110, .1, .5, .05, .3), th=.5, tint=r.uniform(), hi=np.full(110, .3), shade=.05, seg=THIN))
    return out


def build(seed=7):
    r = rng(seed)
    return under() + [merge(falls(r) + waves(r), part='Hair')] + [merge(fronts(r), part='Hair'), merge(temple(r) + bangs(r) + loops(r), part='Hair')]


def texture(n=1024, seed=3):
    """发丝贴图：竖着的细丝，深浅不一，可平铺。乘在顶点颜色上，平均约 0.93。"""
    import cv2
    r = rng(seed)
    x = np.zeros(n)
    for f, a in ((9, .5), (23, .7), (57, .9), (120, .8), (240, .6)):
        x += a * np.sin(2 * np.pi * (np.arange(n) / n * f + r.uniform()) + 1.7 * np.sin(2 * np.pi * np.arange(n) / n * (f // 5 + 1)))
    g = np.repeat(x[None], n, 0)
    y = np.arange(n) / n
    sh = (3 * np.sin(2 * np.pi * y) + 2 * np.sin(4 * np.pi * y + 1))
    g = np.stack([np.interp((np.arange(n) + sh[i]) % n, np.arange(n), g[i]) for i in range(n)])
    lo = cv2.resize(r.normal(0, 1, (6, 24)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
    g = g / np.abs(g).max() * .75 + lo * .10
    v = .925 + .13 * g
    w = smooth(.55, .95, g)
    c = np.stack([v * (1 - .02 * g), v * (1 - .035 * (g < 0) * -g * 2), v + .01], -1)
    c = c + w[..., None] * .05
    return (np.clip(c, 0, 1) * 255).astype(np.uint8)
