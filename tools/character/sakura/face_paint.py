"""脸的贴图：4096，画布坐标就是 03-Face.png 正面图的像素。左右眼照参考图，眼珠高光不镜像。"""
import cv2
import numpy as np

from kit import GEN, REF, smooth
from paint import Canvas

X0, Y0, S, N = 212., 150., 10.0, 4096                        # 覆盖 x 212~621.6，y 150~559.6
SKIN = np.array([254, 236, 233.])
FLIP = lambda p: np.stack([834 - np.asarray(p, float)[:, 0], np.asarray(p, float)[:, 1]], 1)


def uv(px, py):
    return np.stack([(np.asarray(px) - X0) * S / N, (np.asarray(py) - Y0) * S / N], -1)


LASH = [(457, 326), (461, 317), (458, 313), (467, 306), (477, 300), (488, 296), (499, 294.5), (510, 296), (519, 299), (528, 303), (533, 306), (539, 311.5), (545, 316.5), (548, 322.5), (551, 328.5), (555, 332),
        (551, 334.5), (547, 338), (543, 344), (537, 350.5), (530, 355.5), (534, 349), (537, 342), (537.5, 336), (534, 329.5), (527, 321.5), (518, 314), (508, 309), (497, 307), (486, 308.5), (476, 313), (467, 319)]
OPEN = [(465, 322), (476, 313), (486, 308.5), (497, 307), (508, 309), (518, 314), (527, 321.5), (534, 329.5), (537.5, 336), (537, 342), (534, 349), (529, 355), (521, 360.5), (511, 362.5), (498, 362.5), (486, 361.5), (475, 359), (467, 350), (464, 336)]


def fields(c, pts, blur=0):
    m = np.zeros((c.h, c.w), np.float32)
    r = c.mask([pts], blur)
    (x0, y0, x1, y1), k = r
    m[y0:y1, x0:x1] = k
    return m


# ---- 眼睛和嘴直接取自用户给的 08-Expressions.png（左上「开心」、左下「睁大」），放大后收紧线条
E08 = 1.113                                                    # 08 图 1 像素 = 03 图 1/1.113


def m08(p, dy=0., dx=0.):
    """08 图坐标 → 脸贴图用的 03 图坐标。"""
    p = np.asarray(p, float)
    return np.stack([417 + (p[..., 0] - dx - 353.2) / E08, 335 + (p[..., 1] - dy - 318) / E08], -1)


def crisp(im, it=8, sig=3.2):
    """放大后的图发虚：亮的一侧往外长、暗的一侧往里收，边线就利了，像矢量画。"""
    im = im.astype(np.float32)
    k = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
    for _ in range(it):
        lap = cv2.Laplacian(cv2.GaussianBlur(im, (0, 0), sig), cv2.CV_32F, ksize=3)
        w = np.clip(np.abs(lap) * 90, 0, 1)
        im = im * (1 - w) + np.where(lap > 0, cv2.erode(im, k), cv2.dilate(im, k)) * w
    return cv2.GaussianBlur(im, (0, 0), 1.3)


def art(x0, y0, x1, y1, dy=0., fix=None, flip=False, dx=0.):
    """08 图的一块 → 画布大小的 RGB（范围外是 0）和它在画布上的范围。"""
    a = cv2.imread(str(REF / '08-Expressions.png'))
    if fix is not None:
        for q, col in fix:                                         # 盖掉横过睫毛的头发
            m = np.zeros(a.shape[:2], np.uint8)
            cv2.fillPoly(m, [np.round(np.array(q, float) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
            m = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), .6)[..., None]
            a = a * (1 - m) + np.array(col[::-1], float) * m
    a = a[..., ::-1].astype(np.float32) / 255
    k = S / E08
    o = (m08((0, 0), dy, dx) - (X0, Y0)) * S
    M = np.array([[k, 0, o[0] + .5 * k], [0, k, o[1] + .5 * k]])
    lo = np.floor(M[:, :2] @ (x0, y0) + M[:, 2]).astype(int)
    hi = np.ceil(M[:, :2] @ (x1, y1) + M[:, 2]).astype(int)
    M2 = M.copy()
    M2[:, 2] -= lo
    q = crisp(cv2.warpAffine(a, M2, tuple(int(v) for v in hi - lo), flags=cv2.INTER_CUBIC))
    if flip:                                                       # 以脸中线 417 镜像
        q = q[:, ::-1]
        w = q.shape[1]
        lo = np.array([int(round(((834 - 2 * X0) * S) - lo[0] - w)), lo[1]])
    return np.clip(q, 0, 1), lo


def paste(im, q, lo, m, dark=False):
    """dark：只留比底色深的线条，原图线条外的白边和头发都不带进来。"""
    h, w = q.shape[:2]
    y, x = lo[1], lo[0]
    if dark:
        q = np.minimum(q, im[y:y + h, x:x + w])
    k = m[y:y + h, x:x + w, None]
    im[y:y + h, x:x + w] = im[y:y + h, x:x + w] * (1 - k) + q * k


# 画面右边那只眼：睁开的范围、连睫毛带下眼线的外框（08 图坐标），左眼镜像
OPEN8 = [(405, 303), (412, 296.5), (419, 290), (427, 286.4), (438, 285), (450, 285.8), (460, 288.8), (469, 294.4), (477, 301), (484, 308), (487.6, 314), (487.8, 320), (486, 327), (482, 334), (477, 338.6), (470, 342), (462, 344.4), (450, 344.9), (438, 343.8), (426, 341.6), (417, 338.6), (409, 332), (404, 321), (402, 311)]
RIM8 = [(394, 309), (395, 290), (408, 277), (424, 270), (435, 268), (436, 263), (440, 263.5), (443, 268.5), (456, 268.5), (466, 270), (472, 260), (476, 262), (472, 273), (483, 280), (493, 276), (496, 279), (488.5, 285), (494, 291.5), (500, 293.5), (509, 291), (512, 294), (502, 298), (498, 300), (506, 306), (518, 308), (519, 311.5), (509, 314.5), (501, 319), (496, 327), (489, 335), (482, 340), (487, 341), (484, 344), (477, 344), (477, 350), (466, 349), (462, 354), (450, 351), (446, 354), (440, 350), (424, 348), (414, 344), (400, 334), (396, 320)]
STRAND = [([(443, 250), (455, 250), (451, 267), (441, 268.5)], (254, 236, 233)), ([(442, 270.5), (451, 270), (447, 276), (441, 279), (436, 283), (434, 280.5), (438, 276)], (82, 38, 62))]
STRAND_SHUT = [([(1064, 311.5), (1074, 311.5), (1074, 317.5), (1064, 317.5)], (96, 46, 74))]
SHUT8 = [(1020, 338), (1020, 326), (1036, 314), (1054, 307), (1066, 306), (1068, 299), (1072, 299), (1072, 306), (1090, 307), (1098, 298), (1102, 300), (1096, 309), (1106, 313), (1114, 310.5), (1118, 313), (1111, 317), (1119, 322), (1130, 319), (1137, 320), (1138, 323), (1126, 326), (1124, 328), (1134, 333), (1146, 334), (1146, 337), (1136, 339), (1128, 343), (1127, 348), (1122, 347), (1112, 341), (1098, 333), (1080, 325), (1066, 323.5), (1050, 325), (1036, 331)]                      # 横过睫毛的一根头发
# 睁大那张里两颗完整的眼珠：圆心、半径
IRIS8 = [((265.4, 943.4), (264.6, 318.0)), ((440.9, 942.4), (441.6, 317.2))]


def lids(c, F):
    """双眼皮和眼尾的红。"""
    Q = lambda pts: F(np.array(pts, float))
    c.stroke(Q([(458, 304), (468, 295.5), (480, 289.6), (494, 287.4), (508, 288.6), (522, 292.6), (534, 300), (541, 307.5)]), [1.0, 6, 7, 6, 1.0], (249, 200, 196), .55, .9)
    c.stroke(Q([(458, 303), (468, 295), (480, 289.4), (494, 287.2), (508, 288.4), (522, 292.2), (533, 298.6), (540.5, 307)]), [.3, 1.4, 1.5, 1.4, 1.2, .3], (188, 98, 104), .95, .1)
    c.poly(Q([(530, 356), (538, 350), (546, 341), (550, 338), (546, 348), (538, 355)]), (232, 118, 124), .45, 1.6)


def eyes(c):
    """睫毛、眼白画进 c；眼珠单独一层返回（RGBA），游戏里可以转。返回 (眼珠, 眼睛睁开的范围)。"""
    ir = np.zeros((c.h, c.w, 4), np.float32)
    op = np.zeros((c.h, c.w), np.float32)
    X, Y = c.coords()
    for F, flip, (src, dst) in ((FLIP, True, IRIS8[0]), (lambda p: np.asarray(p, float), False, IRIS8[1])):
        lids(c, F)
        q, lo = art(388, 256, 524, 358, fix=STRAND, flip=flip)
        paste(c.im, q, lo, fields(c, F(m08(np.array(RIM8, float))), .5), True)
        o = m08(np.array(OPEN8, float))
        m = fields(c, F(o), .25)
        x = 834 - X if flip else X
        up = np.interp(x, o[1:12, 0], o[1:12, 1])
        k = (1 - smooth(2, 15, Y - up + .12 * (505 - x).clip(0, 40)))[..., None]
        w, s = np.array([254, 247, 249.]) / 255, np.array([214, 194, 212.]) / 255
        a = (m * smooth(461, 470, x))[..., None]
        c.im[:] = c.im * (1 - a) + (w * (1 - .85 * k) + s * .85 * k) * a
        op = np.maximum(op, m * smooth(459, 465, x))
        # 眼珠：从「睁大」那张取整颗
        q, lo = art(src[0] - 36, src[1] - 38, src[0] + 36, src[1] + 38, dy=src[1] - dst[1])
        t = np.linspace(0, 2 * np.pi, 121)[:-1]
        e = m08(np.stack([src[0] + 30.4 * np.cos(t), src[1] + 32.0 * np.sin(t)], 1), src[1] - dst[1])
        e[:, 0] += (dst[0] - src[0]) / E08
        lo = lo + (int(round((dst[0] - src[0]) / E08 * S)), 0)
        m = fields(c, e, .22)
        paste(ir[..., :3], q, lo, (m > 0).astype(np.float32))
        ir[..., 3] = np.maximum(ir[..., 3], m)
    return ir, op


def over(im, ir, op, dx=0, dy=0):
    """把眼珠盖到脸上（上眼皮在眼珠上落一道影子已经在画里）。dx, dy 像素。"""
    if dx or dy:
        ir = np.roll(ir, (dy, dx), (0, 1))
    a = (ir[..., 3] * op)[..., None]
    return im * (1 - a) + ir[..., :3] * a


def mouth_open(c):
    """张嘴笑（08 左上）。"""
    q, lo = art(300, 400, 408, 474)
    k = .90
    m = fields(c, m08(np.array([(309, 420), (312, 412), (330, 408), (354, 406), (378, 408), (397, 411), (401, 419), (396, 436), (384, 452), (368, 464), (354, 469), (338, 464), (322, 452), (312, 436)], float)), .9)
    # 以嘴中心缩一点：02 正面图里的嘴比 08 的特写略小
    h, w = q.shape[:2]
    M = np.array([[k, 0, (1 - k) * w / 2], [0, k, (1 - k) * h * .35]])
    q2 = cv2.warpAffine(q, M, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    m2 = np.zeros_like(m)
    m2[lo[1]:lo[1] + h, lo[0]:lo[0] + w] = cv2.warpAffine(m[lo[1]:lo[1] + h, lo[0]:lo[0] + w], M, (w, h))
    paste(c.im, q2, lo, m2)


def closed(c, F):
    """闭眼：向上弯的月牙（08 右上）。"""
    q, lo = art(1012, 292, 1152, 352, dx=627., fix=STRAND_SHUT, flip=F is FLIP)
    paste(c.im, q, lo, fields(c, F(m08(np.array(SHUT8, float), 0., 627.)), .5), True)
    c.stroke(F(m08(np.array([(1027, 311), (1040, 303.5), (1056, 299), (1074, 299), (1092, 303), (1106, 309), (1118, 317)], float), 0., 627.)), [.3, 1.3, 1.5, 1.4, 1.2, .3], (206, 122, 126), .85, .15)


def base():
    c = Canvas(X0, Y0, S, N, N, SKIN / 255)
    for sx in (333, 501):                                          # 腮红
        c.ell((sx, 387), (41, 24), (255, 180, 190), .40, 10)
        c.ell((sx, 390), (27, 14), (255, 164, 178), .16, 7)
        for i, d in enumerate((-19, -12, -5, 3, 10, 17)):
            h = 9 + 3 * (i % 2)
            c.stroke([(sx + d + 3, 388 - h), (sx + d - 2.5, 388 + h)], [.2, 1.0, .2], (244, 150, 166), .42, .3)
    c.ell((309, 382), (1.7, 1.4), (255, 255, 255), .9, .4)
    c.ell((525, 378), (1.7, 1.4), (255, 255, 255), .9, .4)
    c.ell((417.6, 376), (6.4, 7.4), (255, 255, 255), .95, 1.3)       # 鼻尖
    c.stroke([(416.8, 387), (416.8, 391), (417, 395)], [.4, 2.0, .4], (206, 78, 88), .9, .35)
    c.ell((417, 397.6), (8, 2.6), (250, 196, 192), .45, 2.0)
    return c


def mouth_soft(c):
    """抿嘴微笑（03 正面）。"""
    c.ell((417, 446), (15, 4.2), (250, 176, 182), .62, 1.8)
    c.stroke([(388.6, 433.6), (395, 437.4), (405, 440), (417, 441), (429, 440), (439, 437.4), (445.4, 433.4)], [1.7, 1.8, 1.4, 1.3, 1.4, 1.8, 1.7], (176, 56, 70), .98, .12)
    c.ell((389.6, 434), (1.3, 1.1), (120, 34, 48), .8, .2)
    c.ell((444.4, 433.8), (1.3, 1.1), (120, 34, 48), .8, .2)
    c.ell((417, 446.6), (4.2, 1.2), (255, 255, 255), .85, .4)


def brows(c):
    """眉毛：比平视时抬高一点、弯一点，才有精神（08 左上）。"""
    for F in (FLIP, lambda p: np.asarray(p, float)):
        B = m08(np.array([(396, 224), (409, 217.6), (426, 215.4), (443, 217.4), (458, 222.6), (471, 230.6), (482, 239.6)], float))
        c.stroke(F(B), [1.0, 5.0, 5.4, 4.9, 3.8, 2.3, .3], (140, 92, 146), .92, .2)
        c.stroke(F(B) + (0, .1), [.3, 3.2, 3.9, 3.4, 2.4, 1.1, .1], (208, 162, 212), .95, .35)


def paint():
    """返回 睁眼张嘴的底（没有眼珠）、眼睛睁开的范围、眼珠层、闭眼抿嘴。"""
    c = base()
    shut = Canvas(X0, Y0, S, N, N)
    shut.im = c.im.copy()
    mouth_soft(shut)
    mouth_open(c)
    ir, op = eyes(c)
    for F in (FLIP, lambda p: np.asarray(p, float)):
        closed(shut, F)
    brows(c)
    brows(shut)
    return c.im, op, ir, shut.im


if __name__ == '__main__':
    a, op, ir, b = paint()
    (GEN / 'tex').mkdir(parents=True, exist_ok=True)
    u8 = lambda q: (np.clip(q, 0, 1) * 255 + .5).astype(np.uint8)
    f = over(a, ir, op)
    for n, q in (('Face', f), ('FaceShut', b)):
        cv2.imwrite(str(GEN / f'tex/{n}.png'), u8(q[..., ::-1]))
    cv2.imwrite(str(GEN / 'tex/FaceBase.png'), u8(np.dstack([a[..., ::-1], op])))
    cv2.imwrite(str(GEN / 'tex/Iris.png'), u8(ir[..., [2, 1, 0, 3]]))
    r = cv2.imread(str(REF / '08-Expressions.png'))[190:480, 180:526]
    r = cv2.resize(r, None, fx=3, fy=3, interpolation=cv2.INTER_LANCZOS4)
    p, q = m08((180, 190)), m08((526, 480))
    o = [r]
    for z in (f, over(a, ir, op, -45, 12), b):
        z = u8(z[..., ::-1])[int((p[1] - Y0) * S):int((q[1] - Y0) * S), int((p[0] - X0) * S):int((q[0] - X0) * S)]
        o.append(cv2.resize(z, (r.shape[1], r.shape[0]), interpolation=cv2.INTER_AREA))
    cv2.imwrite(str(GEN / 'cmp_face.png'), np.vstack([np.hstack(o[:2]), np.hstack(o[2:])]))
