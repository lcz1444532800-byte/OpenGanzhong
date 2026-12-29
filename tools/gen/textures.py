"""生成可以无缝重复的贴图：颜色、法线、ORM（环境遮蔽/粗糙度/金属度）。全部是程序画的，不含照片。

用法：python tools/gen/textures.py [名字...]，输出到 generated/textures（不进 Git）。
"""
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(__file__).resolve().parents[2] / "generated" / "textures"
N = 2048


def noise(n=N, cells=8, octaves=5, seed=0, stretch=(1, 1), gain=.55):
    """可无缝平铺的多层噪声，0～1。"""
    rng, out, amp = np.random.default_rng(seed), np.zeros((n, n), np.float32), 1.0
    for _ in range(octaves):
        cy, cx = max(1, int(cells * stretch[0])), max(1, int(cells * stretch[1]))
        if max(cx, cy) > n:
            break
        g = np.pad(rng.random((cy, cx), np.float32), ((2, 2), (2, 2)), mode="wrap")
        big = cv2.resize(g, None, fx=n / cx, fy=n / cy, interpolation=cv2.INTER_CUBIC)
        oy, ox = round(2 * n / cy), round(2 * n / cx)
        out += amp * big[oy:oy + n, ox:ox + n]
        cells, amp = cells * 2, amp * gain
    out -= out.min()
    return out / out.max()


def normal(h, size_m, depth_m):
    k = depth_m / (size_m / h.shape[0])
    dx, dy = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * k / 2, (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * k / 2
    v = np.stack([-dx, -dy, np.ones_like(h)], 2)
    v /= np.linalg.norm(v, axis=2)[..., None]
    return ((v * .5 + .5) * 255).round().astype(np.uint8)


def save(name, col, h, rough, size_m, depth_m, metal=0.0, alpha=None):
    OUT.mkdir(parents=True, exist_ok=True)
    c = (np.clip(col, 0, 1) * 255).round().astype(np.uint8)
    if alpha is not None:
        c = np.dstack([c, (np.clip(alpha, 0, 1) * 255).astype(np.uint8)])
    Image.fromarray(c).save(OUT / f"T_{name}_D.png")
    Image.fromarray(normal(h.astype(np.float32), size_m, depth_m)).save(OUT / f"T_{name}_N.png")
    ao = np.clip(1 - (cv2.GaussianBlur(np.tile(h, (1, 1)), (0, 0), 9) - h) * 1.5, .35, 1)
    orm = np.dstack([ao, np.broadcast_to(np.clip(rough, .03, 1), h.shape), np.full(h.shape, metal)])
    Image.fromarray((orm * 255).round().astype(np.uint8)).save(OUT / f"T_{name}_ORM.png")


def rgb(s):
    return np.array([int(s[i:i + 2], 16) / 255 for i in (0, 2, 4)], np.float32)


def tiles(nx, ny, gap_px, seed, offset=0.0):
    """瓷砖格：返回 (每砖随机值 0~1, 高度 0~1)。"""
    y, x = np.mgrid[0:N, 0:N].astype(np.float32)
    v = y / N * ny
    row = np.floor(v).astype(int) % ny
    u = (x / N * nx + (row % 2) * offset) % nx
    col = np.floor(u).astype(int) % nx
    d = np.minimum(np.minimum(u % 1, 1 - u % 1) * N / nx, np.minimum(v % 1, 1 - v % 1) * N / ny)
    h = np.clip((d - gap_px / 2) / 3.0, 0, 1)
    r = np.random.default_rng(seed).random((ny, nx, 3), np.float32)
    return r[row, col], h * h * (3 - 2 * h)


def tile_wall(name, base, grout, nx, ny, size, seed, var=.10, rough=.42, gap=5, offset=0.0, dirt=.12):
    r, h = tiles(nx, ny, gap, seed, offset)
    f, big = noise(cells=64, octaves=4, seed=seed), noise(cells=3, octaves=5, seed=seed + 1)
    c = rgb(base) * (1 + (r[..., :1] - .5) * 2 * var + (f[..., None] - .5) * .10)
    c = c * (1 + (r[..., 1:2] - .5) * np.array([.05, 0, -.06], np.float32))
    c = rgb(grout) * (.8 + .4 * f[..., None]) * (1 - h[..., None]) + c * h[..., None]
    c *= 1 - (dirt if dirt > .2 else dirt * .15) * np.clip(big[..., None] * 1.6 - .7, 0, 1)      # 两米一重复的灰斑一眼就看得出来：大块深浅交给材质里不重复的那几层
    tilt = (r[..., 2] - .5) * .10
    save(name, c, h * (.9 + tilt) + f * .04, rough + (1 - h) * .45 + (f - .5) * .18 + big * .08, size, .0025)


def granite(name, base, specks, size, rough, seed, joint=None, blotch=.5):
    c = np.ones((N, N, 1), np.float32) * rgb(base)
    c = c * (1 - blotch / 2 + blotch * noise(cells=24, octaves=5, seed=seed)[..., None])
    for i, (s, lo) in enumerate(specks):
        m = np.clip((noise(cells=150 + 40 * i, octaves=2, seed=seed + 5 + i) - lo) * 14, 0, 1)[..., None]
        c = c * (1 - m) + rgb(s) * m
    h = np.ones((N, N), np.float32)
    if joint:
        r, h = tiles(*joint, 4, seed)
        c = c * (.93 + .14 * r[..., :1]) * (.35 + .65 * h[..., None])
    save(name, c, h, rough + (1 - h) * .5 + (noise(cells=6, seed=seed + 9) - .5) * .10, size, .0012)


def brick_terracotta():
    # 实拍（2023-09 图文第 5～7 张）是灰调桃粉色，砖缝只比砖深一点
    tile_wall("Terracotta", "BD937A", "8F7260", 32, 8, 2.0, 11, var=.10, gap=5, dirt=.18)


def brick_tile():
    """高三楼的外墙砖：6×24 厘米的小条砖横贴、竖缝对齐（2022 返校图文第 32、33 张近看）；同一批里深浅不匀。"""
    tile_wall("BrickTile", "BC8E77", "A17F6C", 8, 32, 2.0, 14, var=.045, rough=.62, gap=5, dirt=.07)


def white_strip():
    tile_wall("WhiteStrip", "D6D3C9", "8B887F", 8, 32, 2.0, 15, var=.05, rough=.45, gap=6, dirt=.18)


def granite_pale():
    granite("GranitePale", "C9BFB3", [("8F857B", .66), ("E3DBD0", .62), ("6E665F", .74)], 2.4, .55, 24, blotch=.28)


def white_tile():
    tile_wall("WhiteTile", "DAD7CD", "7F7C75", 36, 10, 2.0, 12, var=.03, rough=.34, gap=7, dirt=.16)


def grey_brick():
    """教学楼墙根的凿毛石块：约 60×22 厘米错缝，面上是凿出来的坑洼，块块深浅不同（V0002:30、33 秒近看）。一张 2.4 米。"""
    r = np.random.default_rng(13)
    R, C = 11, 4
    y, x = np.mgrid[0:N, 0:N].astype(np.float32) / N
    wob = (noise(cells=9, octaves=4, seed=131) - .5) * .010
    row = np.floor((y + wob) * R).astype(int) % R
    off = r.uniform(.25, .75, R) * (np.arange(R) % 2) + r.uniform(-.06, .06, R)
    u = (x + wob * .6) * C + off[row]
    col = np.floor(u).astype(int) % C
    fu, fv = u - np.floor(u), ((y + wob) * R) % 1
    mm = 2400.0
    e = np.minimum(np.minimum(fu, 1 - fu) * mm / C, np.minimum(fv, 1 - fv) * mm / R) + (noise(cells=110, octaves=3, seed=132) - .5) * 7      # 离缝几毫米，边是崩的
    joint = np.clip((e - 3.5) / 4, 0, 1)
    pillow = np.clip(e / 34, 0, 1) ** .55
    a, b, f = noise(cells=26, octaves=5, seed=133, gain=.62), noise(cells=70, octaves=4, seed=134), noise(cells=300, octaves=2, seed=135)
    chis = np.abs(a - .5) * 2                                  # 凿面：一棱一棱的
    h = joint * (.30 + .28 * pillow + .55 * (1 - chis) * pillow + .20 * (b - .5)) + .03 * f
    k = r.normal(1, .075, (R, C))[row, col] * (1 + .035 * r.normal(0, 1, (R, C))[row, col])
    warm = 1 + r.normal(0, .006, (R, C))[row, col][..., None] * np.array([1, 0, -1.3], np.float32)
    c = rgb("8F8A80") * (k * (.70 + .22 * a + .18 * (1 - chis) + .14 * (b - .5) + .10 * f))[..., None] * warm
    st = np.clip(noise(cells=7, octaves=5, seed=136) * 4 - 2.2, 0, 1)[..., None]
    c = c * (1 - .22 * st) * joint[..., None] + rgb("5A5750") * (.85 + .3 * f[..., None]) * (1 - joint[..., None])
    save("GreyBrick", c.astype(np.float32), h.astype(np.float32), (.80 + .08 * f).astype(np.float32), 2.4, .030)


def granite_red():
    granite("GraniteRed", "5A332B", [("1A1211", .62), ("8C5A4B", .66), ("2B1A18", .60)], 2.4, .16, 21, (3, 3))


def granite_steps():
    granite("GraniteSteps", "6A5049", [("1A1412", .62), ("7C5A4E", .66)], 2.4, .38, 22, (2, 2))


def granite_dark():
    granite("GraniteDark", "2A2D2E", [("0D0E0F", .60), ("5C6163", .70)], 2.0, .22, 23)


def concrete():
    a, b, f = noise(cells=3, octaves=7, seed=31), noise(cells=10, octaves=5, seed=32), noise(cells=200, octaves=3, seed=33)
    c = rgb("B3A99B") * (.82 + .22 * a + .10 * b + .06 * f)[..., None]
    save("Concrete", c, .6 * f + .4 * b, .78 + .12 * (b - .5), 3.0, .003)


def roof():
    a, b, f = noise(cells=3, octaves=6, seed=41), noise(cells=9, octaves=5, seed=42), noise(cells=160, octaves=3, seed=43)
    y, x = np.mgrid[0:N, 0:N]
    seam = np.exp(-((x % (N // 4) - N // 8) / 5.0) ** 2)
    c = rgb("9A9D9E") * (.68 + .42 * a + .14 * b - .10 * seam)[..., None]
    save("Roof", c, f * .3 + seam * .5, .55 + .3 * a, 4.0, .004)


def asphalt():
    """旧沥青：几毫米大小、颜色不一的石子嵌在发灰的油里，有的地方露得多，有的地方被灰糊住（P0001 近处）。大污渍、补丁在 macro()。"""
    from scipy.spatial import cKDTree
    r = np.random.default_rng(51)
    K = 120000
    P = r.random((K, 2)) * N
    y, x = np.mgrid[0:N, 0:N].astype(np.float32)
    d, i = cKDTree(P, boxsize=N).query(np.stack([x, y], -1).reshape(-1, 2), k=1, workers=3)
    d, i = d.reshape(N, N).astype(np.float32), i.reshape(N, N)
    rad = r.uniform(1.6, 3.9, K).astype(np.float32)
    tone = np.clip(r.normal(.86, .20, K), .45, 1.65) + (r.random(K) < .06) * r.uniform(.2, .6, K)
    hue = 1 + r.normal(0, .035, (K, 1)) * np.array([[1, .1, -1.1]])
    st = np.clip(1.5 - d / rad[i], 0, 1)
    a, w = noise(cells=10, octaves=5, seed=53), noise(cells=5, octaves=5, seed=57)
    show = np.clip(.35 + 1.1 * (w - .5) + .9 * (noise(cells=60, octaves=3, seed=52) - .3), .12, 1) * st       # 露出多少石子
    binder = .70 + .12 * (a - .5) + .10 * (noise(cells=400, octaves=2, seed=56) - .5)
    c = rgb("77777A") * (binder * (1 - show) + show * tone[i])[..., None] * (1 + show[..., None] * (hue[i] - 1))
    c *= (1 - .06 * np.clip(noise(cells=17, octaves=5, seed=58) * 5 - 3.1, 0, 1))[..., None]
    save("Asphalt", c.astype(np.float32), (show * .75 + .25 * noise(cells=120, octaves=3, seed=59)).astype(np.float32), (.86 + .06 * a - .12 * show).astype(np.float32), 3.0, .0028)


def macro():
    """大尺度变化。R 明暗和污渍，G 裂缝和补缝，B 中等斑驳。26 米一张。"""
    a, b = noise(cells=5, octaves=7, seed=301, gain=.6), noise(cells=26, octaves=5, seed=302)
    st = np.clip(noise(cells=9, octaves=4, seed=303) * 3.4 - 2.25, 0, 1)
    k = np.zeros((N, N), np.float32)
    for s, w in ((304, .0016), (305, .0011)):
        c = np.abs(noise(cells=3, octaves=7, seed=s) - .5)
        k = np.maximum(k, np.clip(1.4 - c / w, 0, 1) * np.clip(noise(cells=4, octaves=3, seed=s + 9) * 4 - 1.9, 0, 1))
    m = np.dstack([np.clip(.5 + (a - .5) * 1.15 - .32 * st, 0, 1), k, b])
    Image.fromarray((m * 255).round().astype(np.uint8)).save(OUT / "T_Macro_ORM.png")


def wear():
    """凑近看的旧痕，一张 1.3 米。ORM 图：R 剥落斑块（边棱掉漆、磕碰用），G 细龟裂和发丝缝，B 污点、水渍、灰泥点。法线图是坑点、裂缝和轻微的不平。"""
    from scipy.spatial import cKDTree
    n = N // 2
    y, x = np.mgrid[0:n, 0:n].astype(np.float32) / n
    wx, wy = (noise(n, 7, 5, q) - .5 for q in (901, 902))
    X, Y = x + .16 * wx, y + .16 * wy

    def cells(k, seed):
        P = np.random.default_rng(seed).random((k, 2))
        Q = np.concatenate([P + [i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)])
        d, _ = cKDTree(Q).query(np.stack([X, Y], -1).reshape(-1, 2), k=2, workers=2)
        return (d[:, 1] - d[:, 0]).reshape(n, n).astype(np.float32)
    big, small = cells(26, 903), cells(190, 904)
    gate = np.clip(noise(n, 4, 4, 905) * 5 - 2.3, 0, 1)                    # 裂缝时有时无
    gate2 = np.clip(noise(n, 5, 4, 906) * 7 - 4.2, 0, 1)
    k = np.maximum(np.clip(1.25 - big / .0042, 0, 1) * gate, .8 * np.clip(1.2 - small / .0030, 0, 1) * gate2)
    k = np.clip(k - 1.6 * cv2.GaussianBlur(k, (0, 0), 7, borderType=cv2.BORDER_REFLECT), 0, 1) * 1.3   # 只留细线，去掉整块发白的
    a = noise(n, 6, 7, 907, gain=.68)
    a = (a.argsort(axis=None).argsort().reshape(n, n) / a.size).astype(np.float32)   # 拉平成均匀分布，阈值就是面积比例
    b = np.clip(noise(n, 9, 6, 908, gain=.6) * 4.2 - 2.35, 0, 1) * .7
    r = np.random.default_rng(909)
    dots, pit = np.zeros((n, n), np.float32), np.zeros((n, n), np.float32)
    for q in range(1500):
        cx, cy, rr = *(r.random(2) * n), .8 + 5.5 * r.random() ** 5 * (1 + 1.6 * (r.random() < .1))
        i, j = int(cy), int(cx)
        w = int(rr * 2) + 2
        iy, ix = np.arange(i - w, i + w), np.arange(j - w, j + w)
        d = np.hypot(iy[:, None] - cy, (ix[None] - cx) * r.uniform(.7, 1.3)) / rr
        t = np.clip(1.6 - 1.5 * d, 0, 1) * r.uniform(.3, 1)
        (dots if q % 2 else pit)[np.ix_(iy % n, ix % n)] = np.maximum((dots if q % 2 else pit)[np.ix_(iy % n, ix % n)], t)
    b = np.maximum(b, dots)
    f = noise(n, 200, 2, 910)
    h = .55 + .30 * (noise(n, 5, 5, 911) - .5) + .10 * (f - .5) - .30 * k - .22 * pit - .10 * np.clip((a - .80) * 9, 0, 1)
    up = lambda q: cv2.resize(q.astype(np.float32), (N, N), interpolation=cv2.INTER_CUBIC)
    save("Wear", np.full((N, N, 3), .5, np.float32), up(h), .8 + np.zeros((N, N), np.float32), 1.3, .010)
    Image.fromarray((np.clip(np.dstack([up(a), up(k), up(b)]), 0, 1) * 255).round().astype(np.uint8)).save(OUT / "T_Wear_ORM.png")


def _paving(name, field, line, node, seed, tile_node):
    """广场花砖：一块砖 25 厘米带弧形压花，八块砖一个图案（2 米）。"""
    n = 8
    y, x = np.mgrid[0:N, 0:N].astype(np.float32)
    u, v = x / N * n, y / N * n
    ci, ri = u.astype(int) % n, v.astype(int) % n
    r, h = tiles(n, n, 5, seed)
    fu, fv = u % 1, v % 1
    q = (ci + ri) % 4
    fu, fv = np.where(q % 2, 1 - fu, fu), np.where(q > 1, 1 - fv, fv)
    d = np.hypot(fu, fv)
    groove = np.minimum.reduce([np.abs(d - k) for k in (.28, .46, .64, .82, 1.0)])
    g = np.clip(groove / .022, 0, 1)
    # 实拍近看是小砖拼的：每格再分成两横两竖，相邻格子换方向
    turn = (ci + ri) % 2 == 0
    su, sv = np.where(turn, u % 1, (u * 2) % 1), np.where(turn, (v * 2) % 1, v % 1)
    joint = np.minimum(np.minimum(su, 1 - su) * np.where(turn, 1, .5), np.minimum(sv, 1 - sv) * np.where(turn, .5, 1))
    g = np.minimum(.55 + .45 * g, np.clip(joint / .022, 0, 1))
    sub_ = noise(cells=16, octaves=1, seed=seed + 5)
    band = (ci >= 8 - tile_node) | (ri >= 8 - tile_node)
    dot = (ci >= 8 - tile_node) & (ri >= 8 - tile_node)
    c = np.where(band[..., None], rgb(line), rgb(field))
    c = np.where(dot[..., None], rgb(node), c).astype(np.float32)
    w, f = noise(cells=5, octaves=6, seed=seed + 1), noise(cells=90, octaves=4, seed=seed + 2)
    c = c * (.86 + .16 * r[..., :1] + .14 * sub_[..., None]) * (.76 + .26 * w[..., None] + .16 * f[..., None])
    c = c * (.62 + .38 * np.minimum(h, .4 + .6 * g))[..., None]
    save(name, c, h * .6 + g * .4 + f * .06, .66 + .14 * (f - .5) + .10 * (1 - g), 2.0, .004)


def paver_relief():
    """压花水泥砖近看：25 厘米一块，中间一个小圆，两个对角是三圈圆角，圆角的线接着往两边直走，在另外两个角上交叉成井字；四块一组镜像（2022 图文 6 号楼门前、P0001 右下角）。灰的，颜色靠材质染。一张 1 米。"""
    y, x = np.mgrid[0:N, 0:N].astype(np.float32) / N * 4
    ci, ri = x.astype(int) % 4, y.astype(int) % 4
    fu, fv = x % 1, y % 1
    wob = (noise(cells=24, octaves=3, seed=701) - .5) * .010
    wo2 = (noise(cells=24, octaves=3, seed=706) - .5) * .010
    fu, fv = np.where(ci % 2, 1 - fu, fu) - .5 + wob, np.where(ri % 2, 1 - fv, fv) - .5 + wo2
    d = np.hypot(fu, fv)
    same = fu * fv > 0                                   # 这两个角走圆弧，另外两个角走直线
    au, av = np.abs(fu), np.abs(fv)
    g = np.abs(d - .115)
    for k in (.205, .295, .385):
        g = np.minimum(g, np.where(same, np.abs(d - k), np.minimum(np.where(av < .5, np.abs(au - k), 9), np.abs(av - k))))
    g = np.where(~same & (d < .17), np.abs(d - .115), g)
    brk = noise(cells=34, octaves=3, seed=707)           # 磨平、填了泥的地方槽浅
    deep = np.clip(.45 + 1.1 * brk, .35, 1)
    e = np.clip(g / .017, 0, 1)
    e = e * e * (3 - 2 * e)
    e = 1 - (1 - e) * deep
    r, h = tiles(4, 4, 7, 702)
    ch = noise(cells=60, octaves=4, seed=703)
    h = h * np.clip(1.25 - np.clip(.55 - ch, 0, 1) * 3 * (1 - h), 0, 1)
    f, w, q = noise(cells=260, octaves=2, seed=704), noise(cells=5, octaves=6, seed=705), noise(cells=40, octaves=4, seed=708)
    top = np.minimum(h, .15 + .85 * e)
    pit = np.clip((noise(cells=190, octaves=2, seed=709) - .74) * 6, 0, 1)
    c = rgb("B9B4AB") * ((.80 + .20 * r[..., :1]) * (.78 + .22 * w[..., None] + .20 * (q[..., None] - .5) + .22 * (f[..., None] - .5)) * (.36 + .64 * top[..., None]) * (1 - .35 * pit[..., None]))
    save("PaverRelief", c.astype(np.float32), (h * .5 + e * .45 + f * .10 - .12 * pit).astype(np.float32), .80 + .10 * (f - .5) + .06 * (1 - e), 1.0, .0048)


def dorm_wall():
    """宿舍外墙：米白抹灰很匀净，抹刀一下一下留着斜的浅坡和小坑，细看有砂粒（2022 图文 6 号楼山墙）。"""
    y, x = np.mgrid[0:N, 0:N].astype(np.float32) / N
    wx, wy = noise(cells=3, octaves=3, seed=721), noise(cells=3, octaves=3, seed=722)
    a, b = noise(cells=7, octaves=3, seed=723, stretch=(1, .6)), noise(cells=16, octaves=2, seed=724, stretch=(.45, 1))
    ridge = 1 - np.abs(2 * noise(cells=9, octaves=2, seed=725, stretch=(.7, 1)) - 1)      # 抹刀收口的棱
    ridge = np.clip((ridge - .80) * 5, 0, 1) ** 2 * np.clip((a - .45) * 4, 0, 1)
    f, s_ = noise(cells=300, octaves=2, seed=726), noise(cells=120, octaves=3, seed=727)
    pit = np.clip((noise(cells=110, octaves=2, seed=728) - .82) * 9, 0, 1)
    c = rgb("CFC8BA") * (.955 + .05 * wx + .03 * (a - .5) + .035 * (f - .5))[..., None] * (1 - .10 * pit[..., None])
    c = c * (1 + (wy[..., None] - .5) * np.array([.012, 0, -.03], np.float32))
    save("DormWall", c, .34 * a + .30 * b + .02 * ridge + .06 * f + .09 * s_ - .06 * pit, .86 + .05 * (f - .5), 3.0, .034)


def ox_stone():
    """石牛的石头：墨绿发黑的底，一团团土黄的皮色和细脉，抛过光（2023-09 图文第 15 张）。"""
    a, b, c_ = noise(cells=3, octaves=6, seed=731), noise(cells=7, octaves=6, seed=732), noise(cells=18, octaves=5, seed=733)
    v = 1 - np.abs(2 * noise(cells=5, octaves=6, seed=734) - 1)
    v = np.clip((v - .90) * 9, 0, 1)
    f = noise(cells=240, octaves=2, seed=735)
    k = np.clip((.55 * a + .45 * b - .50) * 4.6, 0, 1)[..., None]
    c = rgb("35403A") * (.55 + .75 * c_[..., None]) * (1 - k) + rgb("7E7150") * (.62 + .55 * b[..., None]) * k
    c = c * (1 - .45 * v[..., None]) + rgb("6F6A50") * (.25 * v[..., None]) * (1 - k)
    c = c * (.93 + .14 * f[..., None])
    save("OxStone", c.astype(np.float32), (.35 * c_ + .2 * f - .25 * v).astype(np.float32), .40 + .18 * k[..., 0] + .12 * (c_ - .5), 1.4, .0025)


def paving():
    _paving("Paving", "9E6A61", "97907A", "CBC8BE", 61, 1)


def paving_edge():
    _paving("PavingEdge", "A26E65", "99907A", "A09F90", 65, 2)


def court():
    """教学楼内院：浅色 10 厘米小砖，每 4 米一道红边分格。"""
    r, h = tiles(40, 40, 5, 161)
    i = np.arange(N) * 40 // N
    ci, ri = i[None, :], i[:, None]
    red, blue = (ci < 2) | (ri < 2), (ci < 2) & (ri < 2)
    inner = ((ci == 6) | (ci == 35)) & (ri >= 6) & (ri <= 35) | ((ri == 6) | (ri == 35)) & (ci >= 6) & (ci <= 35)
    c = np.where((red | inner)[..., None], rgb("8C5752"), rgb("B4A8A0"))
    c = np.where(blue[..., None], rgb("5E6E7C"), c)
    w, f = noise(cells=6, octaves=6, seed=162), noise(cells=140, octaves=3, seed=163)
    c = c * (.84 + .24 * r[..., :1]) * (.64 + .42 * w + .2 * f)[..., None] * (.55 + .45 * h[..., None])
    save("Court", c, h + f * .1, .72 + .1 * f, 4.0, .003)


def fan_pave():
    """南天井：扇形（鱼鳞）铺的小方砖，每片扇半径 1 米，外圈一道蓝灰砖（2022-08 实拍）。"""
    y, x = np.mgrid[0:N, 0:N].astype(np.float32) / N * 4
    rr, cx, cy = np.full((N, N), 9., np.float32), np.zeros((N, N), np.float32), np.zeros((N, N), np.float32)
    for j in range(-2, 7):  # 后画的压住先画的
        for i in range(-1, 4):
            x0, y0 = i * 2 + (j % 2), float(j)
            r = np.hypot(x - x0, y - y0)
            k = r <= 1
            rr[k], cx[k], cy[k] = r[k], x0, y0
    ring = np.floor(rr * 10)
    ang = np.arctan2(y - cy, x - cx) / math.pi + 1
    cnt = np.maximum(np.round((ring + .5) * math.pi * .1 * 10 / 2) , 3)
    t = ang * cnt + ring * .37 + .21
    d = np.minimum(np.minimum(rr * 10 % 1, 1 - rr * 10 % 1) * .1, np.minimum(t % 1, 1 - t % 1) / cnt * math.pi * np.maximum(rr, .05))
    h = np.clip((d - .005) / .006, 0, 1)
    q = np.sin((ring * 12.9898 + np.floor(t % (2 * cnt)) * 78.233 + (cx % 4) * 37.7 + (cy % 4) * 11.3)) * 43758.5453
    q = q - np.floor(q)
    blue = rr > .90
    c = np.where(blue[..., None], rgb("8C969C"), rgb("BDB6A2"))
    w, f = noise(cells=6, octaves=6, seed=165), noise(cells=140, octaves=3, seed=166)
    c = c * (.86 + .22 * q[..., None]) * (.70 + .36 * w + .16 * f)[..., None] * (.55 + .45 * h[..., None])
    save("FanPave", c, h + f * .1, .72 + .1 * f, 4.0, .003)


def drain():
    y, x = np.mgrid[0:N, 0:N].astype(np.float32) / N
    bar = np.clip(np.minimum(np.abs((x * 16) % 1 - .5) - .16, .06) / .03, 0, 1) * 1.0
    edge = (np.abs(y - .5) > .42) | (((x * 2) % 1) < .03)
    h = np.maximum(1 - bar, edge)
    save("Drain", rgb("3A3B3B") * (.25 + .75 * h * (.7 + .5 * noise(cells=20, seed=171)))[..., None], h, .6 + 0 * h, .4, .02, metal=.4)


def city():
    """远处住宅楼的外墙：一格 3.4 米宽、3 米高，窗、阳台、空调随机。"""
    n, rng = 8, np.random.default_rng(181)
    c = np.ones((N, N, 3), np.float32) * rgb("BDB5A8")
    h, q = np.ones((N, N), np.float32), N // n
    for r in range(n):
        for k in range(n):
            x0, y0 = k * q, r * q
            wide = k % 4 in (1, 2)
            a, b = (.12, .88) if wide else (.28, .72)
            ys, ye = y0 + int(q * .22), y0 + int(q * .78)
            xs, xe = x0 + int(q * a), x0 + int(q * b)
            c[ys:ye, xs:xe] = rgb("39434A") * rng.uniform(.6, 1.5)
            h[ys:ye, xs:xe] = .2
            for m in np.linspace(xs, xe - 5, 4 if wide else 3).astype(int):
                c[ys:ye, m:m + 5] = rgb("D0D0CC")
            if wide:
                c[y0 + int(q * .78):y0 + int(q * .98), xs:xe] = rgb("D6D0C4")
            elif rng.random() < .6:
                c[y0 + int(q * .8):y0 + int(q * .95), xs:xs + q // 5] = rgb("E2E2DE")
    save("City", c * (.8 + .3 * noise(cells=5, octaves=5, seed=182))[..., None], h, .35 + .5 * h, 27.0, .3)


def paver_red():
    r, h = tiles(12, 12, 4, 71)
    w, f = noise(cells=3, octaves=6, seed=72), noise(cells=100, octaves=4, seed=73)
    y, x = np.mgrid[0:N, 0:N].astype(np.float32)
    s = np.abs(((x + y) / N * 48) % 1 - .5)
    g = np.clip(np.abs(s - .25) / .07, 0, 1)
    c = rgb("AE6E67") * (.84 + .16 * r[..., :1] + .20 * (w[..., None] - .5) + .1 * f[..., None])
    c *= (.62 + .38 * np.minimum(h, .55 + .45 * g))[..., None]
    save("PaverRed", c, h * .7 + g * .3, .74 + .1 * f, 3.0, .003)


def curb():
    r, h = tiles(2, 8, 5, 75)
    f, w = noise(cells=200, octaves=3, seed=76), noise(cells=4, octaves=5, seed=77)
    save("Curb", rgb("A7A59E") * (.7 + .3 * w + .14 * f)[..., None] * (.6 + .4 * h[..., None]), h + f * .1, .8 + 0 * f, 2.0, .003)


def ground():
    a, f, m = noise(cells=14, octaves=6, seed=81), noise(cells=260, octaves=3, seed=82), noise(cells=40, octaves=4, seed=83)
    g = np.clip(.62 + (a - .5) * .5 + (m - .5) * .7, 0, 1)[..., None]
    c = (rgb("6E6844") * (1 - g) + rgb("5C7434") * g) * (.62 + .76 * f[..., None])
    save("Ground", c, f * .7 + m * .3, .9 + 0 * f, 3.0, .02)


def bark():
    f = noise(cells=6, octaves=7, seed=91, stretch=(1, 5))
    k = noise(cells=30, octaves=4, seed=92)
    save("Bark", rgb("6E6458") * (.45 + .75 * f + .15 * k)[..., None], f, .88 + 0 * f, 1.0, .012)


def leaf():
    """叶片贴图：上半是正面，下半是背面；u 横跨叶宽，v 从叶柄到叶尖。"""
    y, x = np.mgrid[0:N, 0:N].astype(np.float32) / N
    top, v = y < .5, (y * 2) % 1
    s = np.abs(x - .5) * 2
    mid = np.exp(-(s / .035) ** 2)
    veins = np.exp(-((((v + s * .35) * 11) % 1 - .5) / .09) ** 2) * (1 - s) * .8
    f = noise(cells=20, octaves=5, seed=95)
    face = rgb("35502A") * (.72 + .5 * f)[..., None] + (mid * .16 + veins * .05)[..., None] * rgb("C8CF8A")
    back = rgb("7A7F4E") * (.75 + .4 * f)[..., None] + (mid * .14)[..., None] * rgb("D8D09A")
    save("Leaf", np.where(top[..., None], face, back), 1 - .7 * veins - mid * .6 + .1 * f, .42 + .2 * f, .2, .002)


def lotus():
    """荷叶：从上往下看的整张圆叶，二十来条叶脉从叶心放射出去、到边上分叉，叶面蒙一层白粉，边上发黄、有虫眼。荷花瓣：根部白、尖上粉，细竖纹。上半是正面，下半是背面。"""
    y, x = np.mgrid[0:N, 0:N].astype(np.float32) / N
    top, v = y < .5, (y * 2) % 1
    X, Y = (x - .5) / .47, (v - .5) / .47
    r, a = np.hypot(X, Y), np.arctan2(Y, X)
    f, g = noise(cells=20, octaves=5, seed=96), noise(cells=5, octaves=4, seed=97)
    a = a + .035 * np.sin(r * 9 + g * 6)
    k = 21
    d1 = np.abs((a * k / (2 * np.pi)) % 1 - .5) * 2 * np.pi / k * r
    split = np.clip((r - .55) / .45, 0, 1) * .5                    # 主脉到外圈分成两股
    d2 = np.abs(np.abs((a * k / (2 * np.pi)) % 1 - .5) - split * .5) * 2 * np.pi / k * r
    d = np.where(r < .55, d1, d2)
    w = .013 * (1.15 - .75 * r)
    main = np.exp(-(d / w) ** 2) * np.clip(1.08 - r, 0, 1) ** .3
    net = np.exp(-(np.abs((r * 13 + .35 * np.sin(a * k) + g) % 1 - .5) / .055) ** 2) * .35 * (r > .12)
    hub = np.exp(-(r / .055) ** 2)
    bloom = np.clip(g * 1.5 - .45, 0, 1)                          # 白粉
    edge = np.clip((r - .90 - .16 * (g - .5)) / .10, 0, 1)
    face = rgb("35502A") * (.72 + .42 * f)[..., None] + (main * .10 + net * .025 + hub * .22)[..., None] * rgb("C3D08E") + (bloom * .045)[..., None] * rgb("BFD6CC")
    face = face * (1 - .55 * edge[..., None]) + rgb("7A6A2E") * (.55 * edge * (.6 + .6 * f))[..., None]
    back = rgb("6F7F55") * (.74 + .34 * f)[..., None] + (main * .22 + net * .05 + hub * .1)[..., None] * rgb("CBD3A0")
    spot = noise(cells=46, octaves=3, seed=98) > .87              # 虫眼、焦斑
    face, back = np.where(spot[..., None], rgb("5A4A24") * .8, face), np.where(spot[..., None], rgb("5A4A24"), back)
    save("Lotus", np.where(top[..., None], face, back), 1 - .75 * main - .25 * net + .12 * f, .46 + .22 * f, .5, .004)
    t = np.clip(v, 0, 1)
    line = .5 + .5 * np.sin((x - .5) * 150 * (1 - .35 * t) + 2 * np.sin(v * 7))
    pink = np.clip((t - .30 + .16 * (g - .5)) / .62, 0, 1) ** 1.3 * (1 - .25 * np.abs(x - .5) * 2)
    col = rgb("F4EEDC") * (1 - pink)[..., None] + rgb("DE6F98") * pink[..., None]
    col = col * (.93 + .07 * line)[..., None] * (.92 + .13 * f)[..., None]
    save("LotusPetal", np.where(top[..., None], col, col * .93 + .03), .5 + .1 * line, .5 + .1 * f, .12, .0006)


def glass(name="Glass", base="2C343A", tints=("9C988A", "7F8A7A", "8E8172"), blind=False, seed=101):
    """窗户里面看到的样子，4×4 种：暗屋子、窗帘、半拉的窗帘、吊灯。白天从外面看，屋里比墙暗十来倍（P0001、P0004）。"""
    n, k = N, 4
    c, s, rng = np.zeros((n, n, 3), np.float32), n // k, np.random.default_rng(seed)
    y, x = np.mgrid[0:s, 0:s].astype(np.float32) / s
    for i in range(k * k):
        room = np.ones((s, s, 1)) * rgb(base) * (.55 + .60 * (1 - y))[..., None]
        room += (np.clip(1 - np.abs(y - .14) / .02, 0, 1) * (np.abs(x - rng.uniform(.3, .7)) < .22) * .25)[..., None]
        room = np.where((y > .72)[..., None], room * .6, room)
        cover = [0, 0, .28, .28, .5, 1, .4, 0][i % 8] * rng.uniform(.8, 1.1)
        fold = .5 + .5 * np.sin(x * 95 + np.sin(x * 23) * 2 + rng.uniform(0, 6))
        tint = rgb(tints[i % 3])
        cur = tint * (.45 + .45 * fold)[..., None] * (.75 + .3 * (1 - y))[..., None]
        on = (x < cover / 2) | (x > 1 - cover / 2) if i % 3 else x < cover
        if blind:  # 从上往下拉的青绿色帘子，下沿一道白穗
            on = y < cover * .75
            cur = tint * (.92 + .06 * fold)[..., None] * (1 + .18 * (np.abs(y - cover * .75 + .02) < .02))[..., None]
        img = np.where(on[..., None], cur, room)
        r0, c0 = divmod(i, k)
        c[r0 * s:r0 * s + s, c0 * s:c0 * s + s] = img
    wav = noise(cells=5, octaves=2, seed=102)
    save(name, c, wav, .05 + .05 * noise(cells=8, seed=103), 4.0, .010)  # 不带金属度：带了会把整片天映成灰白


def glass_teal():
    """文昌楼的窗：近黑的深蓝玻璃，三分之一拉着青绿色帘子（P0004）。"""
    glass("GlassTeal", "303B49", ("93BAB9", "86AAA6", "A3C6C6"), True, 107)


def frosted():
    w = noise(cells=3, octaves=6, seed=111, stretch=(1, 3))
    save("Frosted", rgb("A3A797") * (.7 + .4 * w)[..., None], w, .32 + .25 * w, 3.0, .002)


def ac():
    im = Image.new("RGB", (1024, 1024), "#d3d0c6")
    d, h = ImageDraw.Draw(im), Image.new("L", (1024, 1024), 200)
    e = ImageDraw.Draw(h)
    for D, a, b in ((d, "#2b2c2c", "#b9b6ac"), (e, 30, 220)):
        D.ellipse((60, 190, 700, 830), fill=a)
        for r in range(20, 320, 26):
            D.ellipse((380 - r, 510 - r, 380 + r, 510 + r), outline=b, width=7)
        D.line((380, 190, 380, 830), fill=b, width=9)
        D.line((60, 510, 700, 510), fill=b, width=9)
        for y in range(230, 800, 34):
            D.rectangle((760, y, 970, y + 13), fill=a)
    f = cv2.resize(noise(cells=4, octaves=6, seed=121), (1024, 1024))
    c = np.asarray(im, np.float32) / 255 * (.72 + .36 * f)[..., None]
    save("AC", c, np.asarray(h, np.float32) / 255, .5 + 0 * f, .8, .02)


def frieze():
    """门厅上的黑色剪影浮雕。照片里有云纹、日轮、飞鸟、书、人物；这里是自己画的同类图案，不是描摹。"""
    W, H = 4096, 512
    m = Image.new("L", (W, H), 0)
    d, rng = ImageDraw.Draw(m), np.random.default_rng(7)

    def cloud(x, y, s):
        for i, (dx, w) in enumerate(((0, 240), (70, 260), (-50, 230))):
            yy = y + i * 34 * s
            d.rounded_rectangle((x + dx * s, yy, x + (dx + w) * s, yy + 13 * s), int(7 * s), fill=255)
            for q in (dx, dx + w):
                d.ellipse((x + q * s - 15 * s, yy - 9 * s, x + q * s + 17 * s, yy + 23 * s), fill=255)

    def bird(x, y, s, f=1):
        d.polygon([(x, y), (x + 40 * s * f, y - 12 * s), (x + 22 * s * f, y - 44 * s), (x + 62 * s * f, y - 14 * s),
                   (x + 96 * s * f, y - 20 * s), (x + 66 * s * f, y + 6 * s), (x + 30 * s * f, y + 36 * s), (x + 36 * s * f, y + 8 * s)], fill=255)

    def sun(x, y, r, rays=0):
        for i in range(rays):
            a = i * 6.2832 / rays
            d.line((x + np.cos(a) * r * 1.15, y + np.sin(a) * r * 1.15, x + np.cos(a) * r * 1.8, y + np.sin(a) * r * 1.8), fill=255, width=9)
        d.ellipse((x - r, y - r, x + r, y + r), fill=255)

    def robe(x, y, s, f=1):
        d.ellipse((x - 26 * s, y - 150 * s, x + 26 * s, y - 96 * s), fill=255)
        d.polygon([(x - 30 * s, y - 100 * s), (x + 34 * s, y - 100 * s), (x + 74 * s, y + 60 * s), (x - 70 * s, y + 60 * s)], fill=255)
        d.polygon([(x + 10 * s * f, y - 88 * s), (x + 105 * s * f, y - 40 * s), (x + 96 * s * f, y - 22 * s), (x, y - 40 * s)], fill=255)

    def ring(x, y, r):
        d.ellipse((x - r, y - r, x + r, y + r), outline=255, width=13)
        robe(x, y + r * .45, r / 190)
    ring(190, 170, 118); robe(130, 430, 1.0); robe(260, 440, .9, -1)
    ring(1120, 190, 128)
    for x, y, s in ((420, 120, 1.0), (560, 330, .9), (1500, 90, 1.0), (1980, 170, 1.05), (2230, 300, .9), (2700, 90, 1.0), (3000, 380, .9), (1300, 380, .8)):
        cloud(x, y, s)
    for x, y, r, k in ((700, 90, 40, 0), (860, 420, 46, 0), (1700, 80, 60, 14), (2480, 90, 44, 0), (2900, 430, 44, 0), (3420, 420, 40, 0), (3830, 120, 74, 16)):
        sun(x, y, r, k)
    for x, y in ((1640, 260), (1840, 270)):
        d.polygon([(x - 80, y), (x, y + 30), (x + 80, y), (x + 80, y + 110), (x, y + 140), (x - 80, y + 110)], fill=255)
    d.pieslice((1420, 330, 1640, 620), 180, 360, fill=255)
    for i, x in enumerate((2350, 2520, 2700, 2880, 3060)):
        d.polygon([(x, 300 - i * 14), (x + 150, 250 - i * 10), (x + 250, 262), (x + 130, 296), (x + 40, 350)], fill=255)
        d.ellipse((x + 232, 232, x + 280, 280), fill=255)
    for x, y, s in ((760, 230, 1.5), (1010, 60, 1.2), (1780, 400, 1.4), (2560, 200, 1.4), (3180, 130, 1.3), (330, 400, 1.2)):
        cloud(x, y, s)
    t = np.linspace(0, 1, 90)  # 一条盘旋的长带，像龙也像云
    for k, (x0, y0, L, A) in enumerate(((2150, 250, 1150, 78), (560, 250, 760, 52))):
        px, py = x0 + L * t, y0 + A * np.sin(t * 13 + k) * (.5 + .5 * t)
        for x, y, q in zip(px, py, t):
            r = 12 + 26 * np.sin(q * np.pi)
            d.ellipse((x - r, y - r * .8, x + r, y + r * .8), fill=255)
        for i in range(6, 86, 7):
            d.polygon([(px[i] - 14, py[i]), (px[i] + 4, py[i] - 66), (px[i] + 20, py[i])], fill=255)

    def branch(x, y, a, L, w):
        if L < 16:
            d.ellipse((x - 13, y - 13, x + 13, y + 13), fill=255)
            return
        u, v = x + np.cos(a) * L, y - np.sin(a) * L
        d.line((x, y, u, v), fill=255, width=max(3, int(w)))
        for q in (-.5, .12, .62):
            branch(u, v, a + q + rng.normal(0, .12), L * rng.uniform(.62, .78), w * .62)
    branch(3560, 512, 1.6, 120, 34), branch(1330, 512, 1.5, 78, 22)
    for _ in range(26):
        bird(rng.uniform(3450, 3760), rng.uniform(60, 330), rng.uniform(.5, .95), rng.choice([-1, 1]))
    robe(3960, 430, 1.35, -1); robe(3330, 420, 1.0)
    for y in (470, 488):
        d.line((420, y, 1250, y), fill=255, width=6); d.line((2050, y, 2900, y), fill=255, width=6)
    a = np.asarray(m, np.float32) / 255
    f = cv2.resize(noise(cells=6, octaves=6, seed=131, stretch=(1, 1)), (W, H))
    st = cv2.resize(noise(cells=2, octaves=6, seed=132, stretch=(1, 24)), (W, H))
    c = rgb("CFA596") * (.72 + .28 * f + .16 * st)[..., None]
    c = c * (1 - a[..., None]) + rgb("16181A") * (.8 + .5 * f[..., None]) * a[..., None]
    c *= (1 - .35 * np.clip(cv2.GaussianBlur(np.roll(a, 9, 0), (0, 0), 7) - a, 0, 1))[..., None]
    save("Frieze", c, cv2.GaussianBlur(a, (0, 0), 1.5), .62 - .15 * a, 1.6, .03)


def vase():
    y, x = np.mgrid[0:1024, 0:1024].astype(np.float32) / 1024
    a = cv2.resize(noise(cells=9, octaves=4, seed=141), (1024, 1024))
    p = np.clip((np.abs(a - .5) < .05) * 1.0 + (a > .66), 0, 1)
    b = np.zeros_like(y)
    for k in (.06, .2, .33, .8, .93):
        b = np.maximum(b, np.abs(y - k) < .010)
    b = np.maximum(b, ((y > .84) & (y < .9) & (np.abs((x * 24) % 1 - .5) < .28)))
    m = np.maximum(cv2.GaussianBlur(p.astype(np.float32), (0, 0), 1.3), b)[..., None]
    save("Vase", rgb("E2E6E8") * (1 - m) + rgb("1D3C86") * m, 0 * y, .08 + 0 * y, 1.0, 0)


def motto():
    """主席台立面：蓝底红字「崇德尚学」，中间一个圆徽（示意，不是照校徽描的）。"""
    W, H = 4096, 768
    im = Image.new("RGB", (W, H), "#2f78b8")
    d, f = ImageDraw.Draw(im), ImageFont.truetype("C:/Windows/Fonts/STKAITI.TTF", 520)
    for x, ch in zip((330, 1130, 2960, 3760), "崇德尚学"):
        d.text((x, H / 2), ch, font=f, fill="#b51f1c", stroke_width=26, stroke_fill="#f2efe8", anchor="mm")
        d.text((x, H / 2), ch, font=f, fill="#b51f1c", stroke_width=9, stroke_fill="#b51f1c", anchor="mm")
    d.ellipse((1748, 84, 2348, 684), fill="#eef1f3")
    d.ellipse((1778, 114, 2318, 654), outline="#2f78b8", width=14)
    d.ellipse((1838, 174, 2258, 594), outline="#2f78b8", width=10)
    d.arc((1900, 260, 2200, 520), 150, 400, fill="#2f78b8", width=46)
    d.arc((1900, 330, 2140, 640), 200, 330, fill="#2f78b8", width=36)
    g = cv2.resize(noise(cells=5, octaves=6, seed=191), (W, H))
    save("Motto", np.asarray(im, np.float32) / 255 * (.8 + .25 * g)[..., None], np.zeros((H, W), np.float32), .5 + 0 * g, 1.0, 0)


def _panel(name, nx, ny, base, size, seed, rough=.42, stain=.18, gap=7):
    """幕墙石板、铝板：大块、细缝，缝下有淡淡的水痕。nx=0 表示只有横缝。"""
    r, h = tiles(max(nx, 1), ny, gap, seed)
    if not nx:
        y = np.mgrid[0:N, 0:N][0].astype(np.float32) / N * ny
        h = np.clip((np.minimum(y % 1, 1 - y % 1) * N / ny - gap / 2) / 3, 0, 1)
    st = noise(cells=2, octaves=7, seed=seed + 1, stretch=(1, 14))
    a, f = noise(cells=4, octaves=6, seed=seed + 2), noise(cells=220, octaves=2, seed=seed + 3)
    c = rgb(base) * (.95 + .08 * r[..., :1]) * (1 - stain * .15 * np.clip(st * 1.9 - .8, 0, 1) - .02 * a + .04 * f)[..., None]
    c *= (.30 + .70 * h)[..., None]
    save(name, c, h + f * .02, rough + .12 * a + (1 - h) * .4, size, .004)


def panel_grid():
    _panel("Panel", 2, 2, "B9BDB1", 2.6, 201, stain=.10, gap=11)


def panel_rows():
    _panel("PanelH", 0, 2, "B9BDB1", 2.6, 205, stain=.10, gap=11)


def alu_panel():
    _panel("AluPanel", 2, 1, "AEB0AF", 2.4, 209, .45, .10)


def gym_white():
    """体育馆的白色小块墙板：约 105 × 60 厘米。"""
    _panel("GymWhite", 4, 7, "E3E5E4", 4.2, 231, .48, .05, 5)


def gym_grey():
    """体育馆的灰色铝板：约 160 × 122 厘米。"""
    _panel("GymGrey", 3, 4, "9DA3AB", 4.9, 235, .40, .06, 5)


def square_tile():
    """食堂的方格白瓷砖：10 厘米见方，缝发红褐。"""
    tile_wall("SquareTile", "E4DDD3", "A08F86", 20, 20, 2.0, 241, var=.035, rough=.32, gap=8, dirt=.13)


def shop_tile():
    """食堂、书店楼的白方砖：砖 10 厘米、黑灰缝 1 厘米，11 厘米一格（正面照拉正后量的）。"""
    tile_wall("ShopTile", "E3E2DF", "5E5F63", 20, 20, 2.2, 243, var=.04, rough=.34, gap=8, dirt=.12)


def base_tile():
    """墙脚灰色大砖：40×20 厘米，错半块，深缝。"""
    tile_wall("BaseTile", "A2A5AA", "5C5E62", 6, 12, 2.4, 245, var=.07, rough=.55, gap=6, offset=.5, dirt=.25)


def g3_posters():
    """高三楼外面挂的贴的：四条红横幅竖挂、蓝底招贴、淡绿字画、宣传栏版面。横幅和两个大字照片里看得清，其余小字画成看不清的横杠，不放人像。"""
    W = "C:/Windows/Fonts/"
    F = lambda f, z: ImageFont.truetype(W + f, z)  # noqa: E731
    im = Image.new("RGB", (2048, 2048), "#D4D6D2")
    d = ImageDraw.Draw(im)
    for i, (t, y0, dy) in enumerate((("灵活、机敏、得心应手，妙笔生花有佳音。", 330, 86), ("百日苦战，快马加鞭，英雄少年今岁誓折蟾宫桂。", 330, 76), ("信心，决心，恒心，三心同在", 210, 138), ("灵气，勇气，朝气，三气并存", 210, 138))):
        x = 160 * i
        d.rectangle([x, 0, x + 159, 2047], fill="#C9202C")
        for q in (72, 92):
            d.rectangle([x, q, x + 159, q + 5], fill="#D9A93A")
        z = min(118, int(dy * 1.06))
        for ch in t:
            pn, f = ch in "、，。", F("simkai.ttf", z)
            if pn:                                         # 竖排的标点：小小的，靠右上角，不压下一个字
                a, b, c_, e = f.getbbox(ch)
                d.text((x + 80 + z * .34 - (a + c_) / 2, y0 - dy * .34 - (b + e) / 2), ch, font=f, fill="#F3C73C", stroke_width=2, stroke_fill="#F3C73C")
            else:
                d.text((x + 80, y0), ch, font=f, fill="#F3C73C", anchor="mm", stroke_width=3, stroke_fill="#F3C73C")
            y0 += dy * (.42 if pn else 1.02)
    r = np.random.default_rng(77)

    pool = "校园学生活动安全卫生管理规章制度通知公示表彰优秀班级教育文明礼貌勤奋读书理想目标计划总结比赛成绩"

    def fake(x, y, z, fill, q, font="simhei.ttf", fat=0):
        """照片里看不清的字：两个字各取半边拼成一个假字，像字但读不出，不替学校编内容。"""
        z = int(z)
        g = Image.new("L", (z, z), 0)
        for h, box in ((0, (0, 0, z // 2, z)), (1, (z // 2, 0, z, z))):
            t = Image.new("L", (z, z), 0)
            ImageDraw.Draw(t).text((z / 2, z / 2), pool[int(q.integers(len(pool)))], font=F(font, z), fill=255, anchor="mm", stroke_width=fat)
            g.paste(t.crop(box), box[:2])
        im.paste(Image.new("RGB", (z, z), fill), (int(x), int(y)), g)

    def bars(x0, y0, x1, y1, h, fill, seed, w=.55):
        q, y = np.random.default_rng(seed), y0
        while y + h < y1:
            x, end = x0, x1 - (0 if q.random() < .75 else q.uniform(.1, .6) * (x1 - x0))
            while x + h * .8 < end:
                fake(x, y, h * .86, fill, q)
                x += h * .88
            y += h * 1.12

    for i in range(3):                                     # 北楼另外三条红竖幅：航拍里只看得见红布，字看不清
        x = 1820 + 72 * i
        d.rectangle([x, 0, x + 63, 575], fill="#C9202C"), d.rectangle([x, 26, x + 63, 28], fill="#D9A93A"), d.rectangle([x, 34, x + 63, 36], fill="#D9A93A")
        for j in range(12):
            fake(x + 10, 62 + 41 * j, 43, "#F3C73C", r, "simkai.ttf", 1)
    for i, t in enumerate(("潜心", "主动")):               # 蓝天白云黄叶的招贴
        x = 660 + 340 * i
        for y in range(600):
            k = min(1, max(0, (y - 180) / 330))
            d.line([x, y, x + 319, y], fill=tuple(int(a + (b - a) * k) for a, b in zip((44, 128, 196), (196, 222, 232))))
        for _ in range(26):
            a, b, w = x + r.uniform(0, 300), r.uniform(250, 470), r.uniform(16, 60)
            d.ellipse([max(x, a - w), b - w * .35, min(x + 319, a + w), b + w * .35], fill=(226, 236, 240))
        for _ in range(60):
            a, b, w = x + r.uniform(4, 150), r.uniform(4, 80), r.uniform(5, 16)
            d.ellipse([a, b, a + w * 1.6, b + w], fill=("#E3C93A", "#C9BC3C", "#8FB04A")[int(r.integers(3))])
            a, b = x + r.uniform(4, 300), r.uniform(520, 590)
            d.ellipse([a, b, a + w, b + w], fill=("#A7C04E", "#E0CF4B", "#5E9A3E")[int(r.integers(3))])
        for a, b in ((210, 60), (240, 90), (270, 50), (255, 130)):
            d.line([x + a - 12, b - 6, x + a, b, x + a + 12, b - 7], fill="#F4F8F8", width=4)
        for j, ch in enumerate(t):
            d.text((x + 160, 170 + 118 * j), ch, font=F("STHUPO.TTF", 116), fill="#EBD53F", anchor="mm", stroke_width=4, stroke_fill="#5D93BE")
        for j in range(2):                                 # 下面两个字照片里看不清
            fake(x + 160 - 50, 372 + 104 * j, 100, "#EBD53F", r, "STHUPO.TTF", 1)
        d.rectangle([x, 0, x + 319, 599], outline="#E8EDE8", width=6)
    for i in range(2):                                     # 淡绿底的字画
        x = 1340 + 240 * i
        d.rectangle([x, 0, x + 219, 639], fill="#D3DFD3")
        for j in range(5 + i):
            fake(x + 78, 60 + 72 * j, 66, "#26302C", r, "STXINGKA.TTF", 1)
        d.rectangle([x + 100, 70 + 72 * (5 + i), x + 122, 92 + 72 * (5 + i)], fill="#B0342E")
        for k in range(3):
            P = [(x + q, 560 + 18 * k - 34 * abs(math.sin(q * .021 + k * 1.3 + i)) - 14 * math.sin(q * .05 + k)) for q in range(6, 214, 6)]
            d.polygon(P + [(x + 213, 632), (x + 6, 632)], fill=("#A9BCAF", "#7E978A", "#4F6A5E")[k])
        d.rectangle([x, 0, x + 219, 639], outline="#EEF2EC", width=7)
    for i, (x, y) in enumerate(((660, 680), (1340, 680), (660, 1090), (1340, 1090))):      # 宣传栏版面：蓝顶、米黄底、分栏小字、红绸带
        d.rectangle([x, y, x + 659, y + 389], fill="#D9D3BE" if i != 2 else "#C9D7D4")
        d.rectangle([x, y, x + 659, y + 62], fill="#2B62A6"), bars(x + 90, y + 18, x + 560, y + 60, 34, "#EAF0F2", 80 + i, .7)
        n = 4 - i % 2
        for c in range(n):
            a, b = x + 26 + c * 620 / n, x + 26 + (c + 1) * 620 / n - 18
            d.rectangle([a, y + 78, b, y + 104], fill=("#A8322E", "#2F6FAF", "#A8322E", "#4C7E45")[(c + i) % 4])
            bars(a, y + 116, b, y + 330, 17, "#6E675C", 90 + i * 7 + c)
        P = [(x + q, y + 356 - 14 * math.sin(q * .012 + i)) for q in range(0, 661, 20)]
        d.polygon(P + [(x + 659, y + 389), (x, y + 389)], fill="#B02A2C"), d.line(P, fill="#DDB24A", width=5)
    d.rectangle([660, 1500, 1999, 1599], fill="#1D3F86"), bars(800, 1530, 1700, 1590, 46, "#E6EBF0", 131, .8)
    a = np.asarray(im, np.float32) / 255
    f = cv2.resize(noise(cells=5, octaves=6, seed=249), (2048, 2048))
    save("G3Posters", a * (.90 + .14 * f)[..., None], np.zeros((2048, 2048), np.float32), .46 + .22 * f, 1.0, .001)


def shop_signs():
    """书店楼的招牌拼图：竖招牌、美术教育中心木牌、小牌子、红告示、银行告示、教室牌。只有单位名，小字一律画成看不清的横杠。"""
    W = "C:/Windows/Fonts/"
    F = lambda f, z: ImageFont.truetype(W + f, z)  # noqa: E731
    im = Image.new("RGB", (2048, 2048), "#C9CCCB")
    d = ImageDraw.Draw(im)

    def bars(x0, y0, x1, y1, h, fill, seed):
        r, y = np.random.default_rng(seed), y0
        while y + h < y1:
            d.rectangle([x0, y, x0 + (x1 - x0) * r.uniform(.55, 1), y + h * .55], fill=fill)
            y += h
    # 竖招牌 1.90 × 4.35 米：上白、左白条、右粉红
    d.rectangle([0, 0, 895, 2047], fill="#E6E9E8"), d.rectangle([250, 492, 895, 2047], fill="#D05C80")
    from letters import MARK
    for k, c in (("@phoenix_gold", "#A08A6C"), ("@phoenix_red", "#B02A44")):
        g = Image.new("L", (640, 640), 0)
        MARK[k](g)
        g = g.resize((300, 300), Image.LANCZOS)
        im.paste(Image.new("RGB", g.size, c), (262, 28), g)
    for i, ch in enumerate("江苏凤凰"):
        d.text((170 + 170 * i, 400), ch, font=F("STZHONGS.TTF", 118), fill="#8E3A4A", anchor="mm", stroke_width=2, stroke_fill="#8E3A4A")
    for i, ch in enumerate("赣榆高级中学校园书店"):
        d.text((126, 590 + 148 * i), ch, font=F("msyhbd.ttc", 124), fill="#1E2630", anchor="mm")
    for i, ch in enumerate("新華書店"):
        g = Image.new("L", (420, 420), 0)
        ImageDraw.Draw(g).text((210, 210), ch, font=F("FZSTK.TTF", 330), fill=255, anchor="mm", stroke_width=5, stroke_fill=255)
        g = g.transform((420, 420), Image.AFFINE, (1, .28, -58, 0, 1, 0), Image.BICUBIC)
        im.paste(Image.new("RGB", g.size, "#F3E9EC"), (440, 510 + 372 * i), g)
    g = Image.new("L", (1500, 130), 0)
    ImageDraw.Draw(g).text((0, 65), "XINHUA   BOOKSTORE", font=F("arialbd.ttf", 118), fill=255, anchor="lm")
    g = g.rotate(-90, expand=True)
    im.paste(Image.new("RGB", g.size, "#F0DDE4"), (290, 540), g)
    # 美术教育中心：白底黑字竖牌
    d.rectangle([896, 0, 1151, 1615], fill="#D9D8D0"), d.rectangle([906, 10, 1141, 1605], outline="#9A988F", width=5)
    for i, ch in enumerate("江苏省赣榆高级中学美术教育中心"):
        d.text((1024, 82 + 103.6 * i), ch, font=F("STZHONGS.TTF", 104), fill="#17191B", anchor="mm", stroke_width=2, stroke_fill="#17191B")
    d.rectangle([1152, 0, 1663, 255], fill="#1F6DB8"), bars(1190, 40, 1620, 220, 46, "#DDE8F2", 3)
    d.rectangle([1152, 256, 1663, 415], fill="#E1E3E0"), bars(1190, 286, 1620, 400, 38, "#4A4D50", 4)
    d.rectangle([1152, 416, 1663, 735], fill="#8E1420"), bars(1200, 480, 1620, 700, 58, "#D9B77A", 5)
    d.rectangle([1152, 736, 1663, 1247], fill="#C22B33"), d.rectangle([1182, 766, 1633, 1217], fill="#E9EBEA"), bars(1210, 800, 1600, 1200, 44, "#5B6166", 6)
    d.rectangle([1152, 1248, 1663, 1503], fill="#15171A"), bars(1200, 1300, 1610, 1470, 62, "#D4D6D6", 7)
    a = np.asarray(im, np.float32) / 255
    f = noise(cells=5, octaves=6, seed=247)
    f = cv2.resize(f, (2048, 2048))
    h = np.zeros((2048, 2048), np.float32)
    save("ShopSigns", a * (.90 + .14 * f)[..., None], h, .42 + .25 * f, 1.0, .001)


def red_mesh():
    """文昌楼窗边的红褐色竖条：密密的小凸点。"""
    y, x = np.mgrid[0:N, 0:N].astype(np.float32) / N * 40
    d = np.hypot((x + .5 * (y.astype(int) % 2)) % 1 - .5, y % 1 - .5)
    h, a = np.clip((.42 - d) * 6, 0, 1), noise(cells=5, octaves=5, seed=211)
    save("RedMesh", rgb("8E4A3A") * ((.55 + .45 * h) * (.85 + .25 * a))[..., None], h, .6 + 0 * a, 1.2, .006)


def slab():
    r, h = tiles(4, 8, 5, 215, .5)
    a, f = noise(cells=4, octaves=6, seed=216), noise(cells=240, octaves=2, seed=217)
    save("Slab", rgb("B9B7AE") * ((.86 + .16 * r[..., 0]) * (.84 + .2 * a + .12 * f) * (.45 + .55 * h))[..., None], h + f * .05, .62 + .15 * a, 3.6, .003)


def slab_dark():
    r, h = tiles(12, 12, 7, 221)
    a, f = noise(cells=4, octaves=6, seed=222), noise(cells=240, octaves=2, seed=223)
    save("SlabDark", rgb("85878A") * ((.72 + .34 * r[..., 0]) * (.85 + .2 * a + .14 * f) * (.45 + .55 * h))[..., None], h + f * .05, .7 + .1 * a, 2.4, .004)


def brown_stone():
    """南门石柱和校名墙：打磨过的红褐色花岗岩。颜色按 2025-07 原图里石柱和铝板的亮度比算出来。"""
    granite("BrownStone", "7A5D51", [("634A40", .62), ("8E7165", .69)], 2.4, .34, 225, blotch=.16)


def roof_blue():
    """南门雨棚顶：蓝色压型钢板，有掉漆和积灰。"""
    x = np.mgrid[0:N, 0:N][1].astype(np.float32) / N * 12
    h = np.clip((np.abs(x % 1 - .5) - .30) * 9, 0, 1)
    a, st = noise(cells=3, octaves=7, seed=231), noise(cells=3, octaves=6, seed=232, stretch=(1, 8))
    wear = np.clip((a - .74) * 9, 0, 1)[..., None]
    c = rgb("4F9CCB") * (.80 + .22 * st)[..., None] * (1 - .12 * h)[..., None]
    save("RoofBlue", c * (1 - wear * .6) + rgb("8C8A84") * wear * .6, h, .42 + .25 * a, 3.0, .03)


def signs():
    """文字：楼名（金字）、展板。白底黑字的蒙版，给镂空材质用。"""
    def text(name, s, font, w, h, size, gap, color="C9A24A", metal=1.0):
        m = Image.new("L", (w, h), 0)
        d, f = ImageDraw.Draw(m), ImageFont.truetype(f"C:/Windows/Fonts/{font}", size)
        step = w / len(s)
        for i, ch in enumerate(s):
            d.text((step * (i + .5), h / 2), ch, font=f, fill=255, anchor="mm")
        a = np.asarray(m, np.float32) / 255
        c = np.ones((h, w, 1), np.float32) * rgb(color)
        hh = np.clip(cv2.distanceTransform((a > .5).astype(np.uint8), cv2.DIST_L2, 5) / 10, 0, 1)
        save(name, c, hh, .28 + 0 * a, 1.0, .01, metal=metal, alpha=a)
    text("SignWenyan", "文晏楼", "FZSTK.TTF", 2048, 512, 420, 0)
    text("SignWensheng", "文晟楼", "FZSTK.TTF", 2048, 512, 420, 0)
    text("SignWenchang", "文昌楼", "FZSTK.TTF", 4096, 576, 540, 0, "EDB847", .25)
    text("SignVirtue", "崇德尚学", "simkai.ttf", 2048, 512, 400, 0, "ECE8DC", 0)
    text("SignSmallHall", "小报告厅", "STXINGKA.TTF", 4096, 672, 560, 0, "D9B45A", .4)
    text("SignCanteen", "餐厅", "STXINGKA.TTF", 2048, 1024, 980, 0, "D9A940", .5)
    text("SignTech", "科技楼", "FZSTK.TTF", 2048, 512, 440, 0, "4A3A2C", 0)
    text("SignHistory", "赣中校史馆", "STXINGKA.TTF", 2048, 512, 400, 0, "F2C64A", .3)
    text("SignDing", "崇德尚學", "FZSTK.TTF", 2048, 560, 470, 0, "8C9488", .5)
    text("SignNorth", "江蘇省贛榆高級中學", "FZSTK.TTF", 4096, 448, 370, 0, "D6AE62", .35)
    text("SignUnity", "团结奉献　务实争先", "STXINGKA.TTF", 4096, 512, 470, 0, "9E1B22", 0)
    text("RoadFire", "消防通道", "simhei.ttf", 2048, 420, 380, 0, "D9A72E", 0)
    text("RoadNoPark", "禁止占用", "simhei.ttf", 2048, 420, 380, 0, "D9A72E", 0)
    m = Image.new("L", (4096, 1024), 0)  # 门卫室墙上三行字
    d, f = ImageDraw.Draw(m), ImageFont.truetype("C:/Windows/Fonts/simhei.ttf", 250)
    for j, t in enumerate(("富强　民主　文明　和谐", "自由　平等　公正　法治", "爱国　敬业　诚信　友善")):
        for i, ch in enumerate(t):
            d.text((4096 / 11 * (i + .5), 180 + j * 332), ch, font=f, fill=255, anchor="mm")
    a = np.asarray(m, np.float32) / 255
    save("SignValues", np.ones((1024, 4096, 1), np.float32) * rgb("B5231C"), a, .4 + 0 * a, 1.0, .01, metal=0, alpha=a)
    text("SignGate", "江蘇省贛榆高級中學", "FZSTK.TTF", 4096, 448, 370, 0, "D6AE62", .35)


def roof_tile():
    """校外民房的红瓦：一垄垄机瓦，横向一道道压着，深浅不匀，长了黑苔。3 米一张，15 垄、9 排。"""
    y, x = np.mgrid[0:N, 0:N].astype(np.float32) / N
    u, v = x * 15, y * 9
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    r = np.random.default_rng(271).random((9, 15))
    k = r[j % 9, i % 15]
    wave = .5 + .5 * np.cos((u % 1 - .5) * 2 * np.pi)
    lap = v % 1
    h = .62 * wave + .38 * lap
    a, b, st = noise(cells=4, octaves=6, seed=272), noise(cells=30, octaves=4, seed=273), noise(cells=6, octaves=5, seed=274, stretch=(1, 5))
    c = rgb("8A5A50") * (.74 + .40 * k)[..., None] * (.62 + .46 * wave)[..., None] * (.80 + .36 * a)[..., None]
    c = c * (1 - .55 * np.clip((lap - .90) * 10, 0, 1))[..., None]
    moss = np.clip((st - .50) * 3.2, 0, 1) * (.45 + .55 * b) * (1.1 - .6 * wave)
    c = c * (1 - .72 * moss)[..., None] + rgb("4A4A40") * (.72 * moss)[..., None]
    c = np.where((k > .965)[..., None], c * .5 + rgb("9C8C7C") * .4, c)
    save("RoofTile", c, h, .70 + .22 * b, 3.0, .05)


def north_signs():
    """北门和怀仁北路上的牌子拼图（位置表在 north_gate.py 的 SIGN）。看得清的字照写：慢、减速慢行、有你有我、16、禁止吸烟；看不清的画成横杠。"""
    W = "C:/Windows/Fonts/"
    F = lambda f, z: ImageFont.truetype(W + f, z)  # noqa: E731
    S = 2
    im = Image.new("RGB", (4096, 4096), "#B9BBB8")
    d = ImageDraw.Draw(im)
    R = lambda x0, y0, x1, y1, c, r=0: d.rounded_rectangle([x0 * S, y0 * S, x1 * S, y1 * S], r * S, fill=c)  # noqa: E731
    T = lambda x, y, t, z, c, f="simhei.ttf", w=0: d.text((x * S, y * S), t, font=F(f, z * S), fill=c, anchor="mm", stroke_width=w * S, stroke_fill=c)  # noqa: E731

    def bars(x0, y0, x1, y1, h, c, seed, k=.55):
        r, y = np.random.default_rng(seed), y0
        while y + h * k <= y1:
            x = x0
            e = x0 + (x1 - x0) * (1 if r.random() < .72 else r.uniform(.35, .9))
            while x < e:                          # 一个个小方块，远看像一行字
                w = h * k * r.uniform(.75, 1.0)
                R(x, y + r.uniform(0, .06) * h, min(x + w, e), y + h * k, c)
                x += w + h * .12
            y += h
    # 减速慢行
    R(0, 0, 519, 909, "#D9DB52"), R(0, 600, 519, 909, "#2E6DB4"), R(30, 30, 482, 40, "#F0F0E0")
    d.polygon([(q * S, w * S) for q, w in ((256, 90), (430, 330), (256, 570), (82, 330))], fill="#1D1E1C"), d.polygon([(q * S, w * S) for q, w in ((256, 118), (410, 330), (256, 542), (102, 330))], fill="#E6D83C")
    T(256, 330, "慢", 200, "#1B1C1B", "msyhbd.ttc"), T(256, 700, "减速慢行", 104, "#F2F5F6", "msyhbd.ttc"), bars(110, 800, 400, 850, 34, "#CFE0EE", 1)
    # 浅蓝的告示
    R(520, 0, 1039, 909, "#BFD6DC"), R(545, 25, 1010, 875, "#D5E4E6"), bars(610, 60, 950, 120, 56, "#33689C", 2), bars(580, 170, 975, 560, 40, "#5C7E94", 3)
    R(600, 600, 760, 800, "#7FB0A0"), R(790, 600, 960, 800, "#8FB6CC"), bars(600, 820, 950, 860, 30, "#5C7E94", 4)
    # 两块红牌，金黄字
    for x0, y0, x1, y1, q in ((1040, 0, 1540, 420, 5), (1040, 430, 1640, 900, 6)):
        R(x0, y0, x1, y1 + 9, "#A81C1E"), R(x0 + 14, y0 + 14, x1 - 14, y1 - 14, "#C4281F"), R(x0 + 22, y0 + 22, x1 - 22, y1 - 22, "#A81C1E")
        bars(x0 + 60, y0 + 40, x1 - 60, y0 + 90, 52, "#E3B548", q)
        w = (x1 - x0) / 2
        R(x0 + w - 150, y0 + 120, x0 + w + 150, y1 - 60, "#C99A34" if q == 5 else "#B8281E"), bars(x0 + w - (120 if q == 5 else 200), y0 + 150, x0 + w + (120 if q == 5 else 200), y1 - 90, 84, "#8E1A16" if q == 5 else "#EBC257", q + 10)
        d.polygon([(a * S, b * S) for a, b in ((x0 + 22, y1 - 22), (x0 + 130, y1 - 22), (x0 + 22, y1 - 120))], fill="#D98A2A"), d.polygon([(a * S, b * S) for a, b in ((x1 - 22, y1 - 22), (x1 - 130, y1 - 22), (x1 - 22, y1 - 120))], fill="#D98A2A")
    # 门牌、禁烟
    R(1641, 420, 1959, 649, "#2F7FC2"), R(1660, 440, 1940, 630, "#3A8BCB"), bars(1720, 456, 1880, 490, 40, "#E8F1F7", 7), T(1800, 562, "16", 120, "#F4F8FA", "arialbd.ttf")
    R(1641, 650, 1819, 919, "#E4E6E4"), d.ellipse([1672 * S, 680 * S, 1788 * S, 796 * S], outline="#C22A2C", width=15 * S), R(1690, 730, 1768, 746, "#2A2B2B"), d.line([(1692 * S, 700 * S), (1768 * S, 776 * S)], fill="#C22A2C", width=13 * S)
    bars(1672, 815, 1788, 890, 34, "#3A3B3C", 8)
    # 宣传栏：蓝底、上头大字，中间四张图，底下一排绿山和房子
    y, x = np.mgrid[0:650 * S, 0:1409 * S].astype(np.float32)
    g = np.clip(y / (650 * S), 0, 1)[..., None]
    im.paste(Image.fromarray(((1 - g) * np.array([64, 142, 200]) + g * np.array([176, 214, 226])).astype(np.uint8)), (0, 910 * S))
    T(560, 978, "有你有我", 112, "#F3F6F4", "msyhbd.ttc", 5), T(560, 978, "有你有我", 112, "#D8452E", "msyhbd.ttc"), bars(900, 960, 1330, 1000, 40, "#EEF4F6", 9)
    for i, c in enumerate(("#4FA27C", "#E9EEEE", "#58A7D6", "#8CCDE0")):
        a = 60 + i * 325
        R(a, 1060, a + 300, 1330, c, 12), bars(a + 24, 1345, a + 276, 1400, 28, "#33546A", 20 + i)
        d.ellipse([(a + 70) * S, 1100 * S, (a + 210) * S, 1240 * S], fill=("#E8D25A", "#D9573A", "#F1F4F4", "#F4F6F0")[i]), d.polygon([(q * S, w * S) for q, w in ((a + 20, 1318), (a + 120, 1210), (a + 190, 1270), (a + 280, 1318))], fill=("#2F7A56", "#6C9CC0", "#E9F1F4", "#3F8E6A")[i])
    r = np.random.default_rng(12)
    d.polygon([(q * S, w * S) for q, w in [(0, 1570)] + [(k * 70, 1490 - r.uniform(0, 60)) for k in range(21)] + [(1409, 1570)]], fill="#4E8F58")
    for k in range(34):
        a, h = r.uniform(0, 1370), r.uniform(18, 60)
        R(a, 1555 - h, a + r.uniform(14, 34), 1570, ("#E8E6DC", "#C9553F", "#6E93AE", "#E7C46A")[int(r.integers(4))])
    # 红架子里的白板子
    for x0, q, c in ((1410, 30, "#B03A30"), (1730, 31, "#2F6E9E")):
        R(x0, 911, x0 + 319, 1429, "#DEDFDA"), bars(x0 + 40, 945, x0 + 270, 990, 50, c, q), R(x0 + 40, 1020, x0 + 270, 1160, "#9CB4A4" if q == 30 else "#B9A98C"), bars(x0 + 32, 1185, x0 + 280, 1390, 26, "#5A5D5C", q + 5)
    # 三联垃圾桶的门：深灰、红、蓝
    for i, (c, e) in enumerate((("#3A3D3F", "#A9ADAE"), ("#A3262C", "#EBD9D6"), ("#23639F", "#DCE6EE"))):
        a = i * 300
        R(a, 1571, a + (300 if i < 2 else 309), 2048, "#8E9292"), R(a + 12, 1584, a + 288, 2036, c, 10)
        d.polygon([(q * S, w * S) for q, w in ((a + 150, 1650), (a + 205, 1745), (a + 95, 1745))], outline=e, width=12 * S), bars(a + 70, 1800, a + 235, 1840, 46, e, 40 + i), bars(a + 80, 1870, a + 220, 1890, 24, e, 50 + i)
        R(a + 250, 1790, a + 268, 1850, "#1A1B1C", 4)
    # 贴在玻璃上的告示
    R(905, 1571, 1140, 1910, "#DEDCD6"), R(950, 1600, 1090, 1700, "#B8322E"), bars(935, 1720, 1108, 1880, 24, "#4E4B48", 60), R(1010, 1640, 1060, 1690, "#E2DFD6")
    a = np.asarray(im.resize((2048, 2048), Image.LANCZOS), np.float32) / 255
    f, st = cv2.resize(noise(cells=5, octaves=6, seed=261), (2048, 2048)), cv2.resize(noise(cells=9, octaves=5, seed=262, stretch=(1, 7)), (2048, 2048))
    dirt = np.clip((st - .52) * 2.4, 0, 1)[..., None]    # 晒褪色、往下淌的灰印子
    a = a * .90 + .10 * a.mean(2, keepdims=True) + .015
    save("NorthSigns", a * (.86 + .20 * f)[..., None] * (1 - .30 * dirt) + rgb("6B655B") * dirt * .16, np.zeros((2048, 2048), np.float32), .42 + .25 * f, 1.0, .001)


def heyuan():
    """「龢」石上的红篆字（照近照的笔画走向重画，底是刷过又剥落的白漆）；门墙两条黑木联（小字看不清，用读不出的假字）。"""
    S = 1024
    m = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(m)
    w = 46

    def ln(*p, w=w):
        p = [(x * 1.02, y * 1.02) for x, y in p]
        d.line(p, fill=255, width=w, joint="curve")
        for x, y in p:
            d.ellipse((x - w / 2, y - w / 2, x + w / 2, y + w / 2), fill=255)
    arc = lambda cx, cy, rx, ry, a0, a1: [(cx + rx * math.cos(t), cy + ry * math.sin(t)) for t in np.linspace(math.radians(a0), math.radians(a1), 24)]  # noqa: E731
    ln((335, 70), (110, 300)), ln((335, 70), (560, 300)), ln((190, 290), (480, 290))
    for x in (125, 280, 435):
        ln((x, 370), (x + 110, 370), (x + 110, 465), (x, 465), (x, 370), w=34)
    ln((115, 545), (555, 545)), ln((115, 740), (555, 740), w=38)
    for x in (115, 225, 335, 445, 555):
        ln((x, 545), (x, 945), w=42)
    ln(*arc(700, 175, 95, 95, 190, 330)), ln((770, 130), (770, 950))
    ln(*arc(770, 300, 150, 165, 180, 0)[::-1]), ln((620, 300), (620, 262)), ln((920, 300), (920, 262))
    ln(*arc(770, 700, 150, 190, 200, 270)), ln(*arc(770, 700, 150, 190, 270, 340)), ln((629, 640), (612, 950)), ln((911, 640), (930, 950))
    a = np.asarray(m.filter(ImageFilter.GaussianBlur(2)), np.float32) / 255
    y, x = np.mgrid[0:S, 0:S].astype(np.float32) / S
    n = noise(cells=7, octaves=5, seed=771)
    n = cv2.resize(n, (S, S))
    e = np.minimum(np.minimum(x, 1 - x), np.minimum(y, 1 - y))
    patch = np.clip((e - .012 - .07 * n) * 60, 0, 1) * np.clip((cv2.resize(noise(cells=26, octaves=4, seed=772), (S, S)) - .22) * 9, 0, 1)
    f = cv2.resize(noise(cells=40, octaves=4, seed=773), (S, S))
    c = rgb("CFCDC6") * (.80 + .3 * f)[..., None]
    r = rgb("B3241C") * (.75 + .5 * f)[..., None]
    k = a * np.clip((f - .10) * 8, .55, 1)
    save("HeSeal", c + (r - c) * k[..., None], -.6 * a, .75 + 0 * a, 1.0, .02, metal=0, alpha=np.maximum(patch, a))
    im = Image.new("L", (512, 1024), 0)
    q, pool, F = np.random.default_rng(88), "春风雨露桃李芬芳园林水石书香德学和敬清雅云松竹梅", ImageFont.truetype("C:/Windows/Fonts/STXINGKA.TTF", 88)
    for u in range(2):
        for i in range(11):
            g = Image.new("L", (100, 92), 0)
            for box in ((0, 0, 50, 92), (50, 0, 100, 92)):
                t = Image.new("L", (100, 92), 0)
                ImageDraw.Draw(t).text((50, 46), pool[int(q.integers(len(pool)))], font=F, fill=255, anchor="mm")
                g.paste(t.crop(box), box[:2])
            im.paste(g, (128 + 256 * u - 50, 10 + i * 92))
    b = np.asarray(im, np.float32) / 255
    save("HeCouplet", np.ones((1024, 512, 1), np.float32) * rgb("D9D6CC"), b, .5 + 0 * b, 1.0, .004, metal=0, alpha=b)


def led_text():
    """高三楼雨篷上的红字屏（2023-09 图文第 20 张那一句）。"""
    m = Image.new("L", (4096, 256), 0)
    d, f, t = ImageDraw.Draw(m), ImageFont.truetype("C:/Windows/Fonts/simhei.ttf", 176), "不给人生留遗憾，成为惊艳世人的那匹黑马吧！"
    for i, ch in enumerate(t):
        d.text((4096 / len(t) * (i + .5), 128), ch, font=f, fill=255, anchor="mm")
    a = np.asarray(m, np.float32) / 255
    y, x = np.mgrid[0:256, 0:4096]
    a = a * ((x % 9 > 1) & (y % 9 > 1))
    save("SignLed", np.ones((256, 4096, 1), np.float32) * rgb("FF2A1C"), 0 * a, .5 + 0 * a, 1.0, .001, metal=0, alpha=a)


def kongzi():
    m = Image.new("L", (2048, 1024), 0)
    d = ImageDraw.Draw(m)
    d.text((1024, 330), "孔 子", font=ImageFont.truetype("C:/Windows/Fonts/simkai.ttf", 400), fill=255, anchor="mm")
    d.text((1024, 780), "（公元前551年—公元前479年）", font=ImageFont.truetype("C:/Windows/Fonts/simkai.ttf", 124), fill=255, anchor="mm")
    a = np.asarray(m, np.float32) / 255
    save("SignKongzi", np.ones((1024, 2048, 1), np.float32) * rgb("D9B24A"), a, .35 + 0 * a, 1.0, .004, metal=.3, alpha=a)


def boards():
    """路口的校园平面图（用我们自己的布局数据画）和宣传牌牌面。文字是自己排的。"""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import campus_layout as c
    W, H = 1024, 1626
    im = Image.new("RGB", (W, H), "#2f4a2c")
    d, k, x0, y0 = ImageDraw.Draw(im), 1.10, 130, 335
    q = lambda P: [((x - x0) * k + 20, (y - y0) * k + 40) for x, y in P]  # noqa: E731
    d.polygon(q(c.GROUND), fill="#4c6b3c")
    tone = {"asphalt": "#9b9a94", "paving": "#b9897b", "grass": "#5f8a48", "track": "#a4553f", "stone": "#c9c3b4", "green": "#3f7a5c"}
    for s in c.SURFACES:
        d.polygon(q(s[2]), fill=tone.get(s[4], "#8d8c80"))
    d.polygon(q(c.RIVER), fill="#4d7f93")
    for s in c.PONDS:
        d.polygon(q(s[1]), fill="#4d7f93")
    for s in c.BUILDINGS:
        d.polygon(q([(x + 3, y + 4) for x, y in s[2]]), fill="#27331f")
        d.polygon(q(s[2]), fill="#d8b48c" if s[5] == "orange" else "#e4ded0")
    d.rectangle([W - 118, 0, W, H], fill="#23381f")
    f = ImageFont.truetype("C:/Windows/Fonts/simkai.ttf", 84)
    for i, ch in enumerate("江苏省赣榆高级中学校园平面图"):
        d.text((W - 59, 120 + i * 104), ch, font=f, fill="#d9c27a", anchor="mm")
    a = np.asarray(im.resize((N, N), Image.LANCZOS), np.float32) / 255
    save("CampusMap", a, np.zeros((N, N), np.float32), .32 + np.zeros((N, N), np.float32), 1.5, .001)
    im = Image.new("RGB", (W, H), "#cfd6c4")
    d = ImageDraw.Draw(im)
    d.rectangle([46, 46, W - 46, H - 46], outline="#6d7a5c", width=6)
    f = ImageFont.truetype("C:/Windows/Fonts/simkai.ttf", 128)
    for col, s in enumerate(("学而不厌", "诲人不倦", "博学笃志", "切问近思")):
        for i, ch in enumerate(s):
            d.text((W - 190 - col * 214, 250 + i * 176), ch, font=f, fill="#2c2b26", anchor="mm")
    for i in range(5):  # 下面一丛墨竹
        x = 250 + i * 120
        d.line([(x, H - 90), (x + 26, H - 560 + 40 * (i % 3))], fill="#4a5a44", width=11)
        for j in range(7):
            y = H - 170 - j * 56
            d.polygon([(x + 12, y), (x + 96 * (-1) ** j, y - 34), (x + 60 * (-1) ** j, y + 8)], fill="#56684f")
    a = np.asarray(im.resize((N, N), Image.LANCZOS), np.float32) / 255
    save("SignText", a, np.zeros((N, N), np.float32), .3 + np.zeros((N, N), np.float32), 1.5, .001)


def gate_alu():
    """南门雨棚铝板：1.2 米一块，竖缝发黑，雨水顺着往下淌的灰黑印子。一张铺 4.8 米。"""
    y, x = np.mgrid[0:N, 0:N].astype(np.float32) / N
    seam = np.abs((x * 4 + .5) % 1 - .5) * 1.2
    k = np.random.default_rng(301).uniform(-1, 1, 4)[(x * 4).astype(int) % 4]
    wrap = lambda a, sx, sy: cv2.GaussianBlur(np.tile(a, (3, 3)), (0, 0), sx, sigmaY=sy)[N:2 * N, N:2 * N]  # noqa: E731
    unit_ = lambda a: (a - a.min()) / (a.max() - a.min())  # noqa: E731
    soft = unit_(wrap(noise(cells=9, octaves=4, seed=302, stretch=(1, 3)), N / 90, N / 14))  # 大片柔和的灰
    run = unit_(wrap(noise(cells=26, octaves=3, seed=306, stretch=(1, 7)), N / 420, N / 22))  # 少数几道细的淌痕
    big, fine = noise(cells=5, octaves=6, seed=303, stretch=(1, 2)), noise(cells=300, octaves=2, seed=304)
    near = np.exp(-seam / .16)
    amt_k = np.random.default_rng(307).uniform(.45, 1.25, 4)[(x * 4).astype(int) % 4]  # 每块板脏的程度不一样
    bend = noise(cells=6, octaves=3, seed=305)
    for name, amt in (("GateAluTop", 1.0), ("GateAlu", .30)):
        st = np.clip(((soft - .46) * 1.7 + np.clip(run - .62, 0, 1) * 1.1 + near * .42) * amt_k, 0, .85) * amt
        c = rgb("A6A5AC") * (1 + .05 * k - .08 * (big - .5) + .03 * (fine - .5))[..., None]
        c = c * (1 - st * .62)[..., None] + rgb("45413E") * (st * .62)[..., None]
        c = c * (1 - .80 * np.clip(1.6 - seam / .009, 0, 1))[..., None]
        save(name, c, bend * .5 + np.clip(seam / .012, 0, 1) * .5, .42 + .30 * st + .10 * (big - .5), 4.8, .012, metal=.12)


def led_off():
    """关着的电子屏：小模组拼缝和密密的灯珠，近看不是一块死黑。一张铺 .96 米。"""
    y, x = np.mgrid[0:N, 0:N].astype(np.float32) / N
    r = np.random.default_rng(311).uniform(-1, 1, (6, 3))
    k = r[(y * 6).astype(int) % 6, (x * 3).astype(int) % 3]
    seam = (np.minimum(np.abs((x * 3 + .5) % 1 - .5) / 3, np.abs((y * 6 + .5) % 1 - .5) / 6) < .0012).astype(np.float32)
    d = np.hypot((x * 192) % 1 - .5, (y * 192) % 1 - .5)
    dot = np.clip((.36 - d) * 8, 0, 1)
    c = rgb("16181F") * (1 + .10 * k)[..., None] * (1 + .55 * dot)[..., None]
    save("LedOff", c * (1 - .5 * seam)[..., None], dot * .4 + (1 - seam) * .6, .42 + .12 * (1 - dot), .96, .0015)


def gate_boards():
    """南门的牌子：金色校牌、生源基地铜牌、告示牌、门卫室墙上的字。校牌小字按常见写法排，未逐字核对。"""
    F_ = lambda n, z: ImageFont.truetype("C:/Windows/Fonts/" + n, z)  # noqa: E731
    im = Image.new("L", (1024, 2048), 0)
    d = ImageDraw.Draw(im)
    for x, t in ((760, "江苏省赣榆高级中学"), (270, "中共江苏省赣榆高级中学委员会")):
        st = 1900 / len(t)
        for i, ch in enumerate(t):
            d.text((x, 90 + st * (i + .5)), ch, font=F_("simkai.ttf", int(min(400, st * 1.12))), fill=255, anchor="mm")
    a = cv2.resize(np.asarray(im, np.float32) / 255, (N, N))
    h = np.clip(cv2.distanceTransform((a > .5).astype(np.uint8), cv2.DIST_L2, 5) / 12, 0, 1)
    g = noise(cells=40, octaves=5, seed=321)
    c = rgb("B98A35") * (.80 + .35 * g)[..., None]
    save("GatePlaque", c * (1 - .80 * a)[..., None], h + .25 * g, .30 + .25 * g + .2 * a, 1.6, .02, metal=.75)
    cols = (("D9DADC", "E0A33A", "D89A34", "2C5FC0"), ("D8D3CC", "D3D6DB", "DE9E38", "E2A63E"), ("DADBDD", "DDA945", "C4CCDB", "C9D0DC"))
    im = Image.new("RGB", (2048, 2048), "#888888")
    d = ImageDraw.Draw(im)
    for j, r_ in enumerate(cols):
        for i, k in enumerate(r_):
            x0, y0, w, q = i * 512, j * 682, 512, 682
            d.rectangle([x0, y0, x0 + w, y0 + q], fill="#" + k)
            ink = "#e8eefc" if k == "2C5FC0" else ("#4a2c10" if k[0] in "ED" and int(k[4:6], 16) < 100 else "#2b2b30")
            d.rectangle([x0 + 16, y0 + 22, x0 + w - 16, y0 + q - 22], outline=ink, width=4)
            d.text((x0 + 256, y0 + 220), ("东南大学", "大学", "师范大学", "理工大学")[(i + j * 2 + 2) % 4], font=F_("simkai.ttf", 108), fill=ink, anchor="mm")
            d.text((x0 + 256, y0 + 450), "优质生源基地", font=F_("simhei.ttf", 70), fill=ink, anchor="mm")
    a = np.asarray(im, np.float32) / 255
    g = noise(cells=30, octaves=5, seed=322, stretch=(6, 1))
    save("Plaques", a * (.86 + .25 * g)[..., None], 0 * g, .28 + .2 * g, 1.0, .001, metal=.35)
    im = Image.new("RGB", (1024, 1536), "#e9f1f6")
    d = ImageDraw.Draw(im)
    for y in range(1536):
        t = y / 1536
        d.line([(0, y), (1024, y)], fill=(int(60 + 170 * t), int(130 + 100 * t), int(205 + 35 * t)))
    d.text((512, 150), "温馨提示", font=F_("simhei.ttf", 150), fill="#ffffff", anchor="mm")
    for i in range(15):
        d.line([(110, 330 + i * 62), (914 if i % 5 != 4 else 560, 330 + i * 62)], fill="#34557a", width=15)
    d.rectangle([0, 1360, 1024, 1536], fill="#6da33c")
    a = np.asarray(im.resize((N, N), Image.LANCZOS), np.float32) / 255
    save("Notice", a, np.zeros((N, N), np.float32), .22 + np.zeros((N, N), np.float32), 1.5, .001)


def bank_stone():
    """河岸的条石墙：一层层方块石，灰里带点暖红，水渍深浅不一（V0006）。"""
    tile_wall("BankStone", "9A8F86", "4E4842", 7, 11, 2.6, 401, var=.17, rough=.85, gap=11, offset=.5, dirt=.35)


def ripple():
    """水面的细波纹，只用法线。"""
    y, x = np.mgrid[0:N, 0:N].astype(np.float32) / N * 2 * math.pi
    r, h = np.random.default_rng(402), np.zeros((N, N), np.float32)
    for _ in range(46):
        k = r.normal(0, 1, 2) * [9, 16]
        k = np.round(k).astype(int)
        q = math.hypot(*k)
        if q > 1:
            h += np.sin(x * k[0] + y * k[1] + r.uniform(0, 6.28) + .5 * np.sin(x * int(r.integers(1, 4)) + y * int(r.integers(1, 4)))) / q ** 1.1
    h = (h - h.min()) / (h.max() - h.min())
    save("Ripple", np.full((N, N, 3), .5, np.float32), h, .1 + 0 * h, 4.0, .10)


def wc_sign():
    im = Image.new("RGB", (2048, 1024), "#1f56a8")
    d = ImageDraw.Draw(im)
    d.rectangle([1024, 0, 2048, 1024], fill="#c03a5a")
    f = ImageFont.truetype("C:/Windows/Fonts/simhei.ttf", 720)
    d.text((512, 512), "男", font=f, fill="#f4f6f8", anchor="mm"), d.text((1536, 512), "女", font=f, fill="#f4f6f8", anchor="mm")
    a = np.asarray(im.resize((N, N), Image.LANCZOS), np.float32) / 255
    save("WcSign", a, np.zeros((N, N), np.float32), .3 + np.zeros((N, N), np.float32), .6, .001)


def crazy_pave():
    """乱石铺的小路：大小不一的碎石板，灰、褐、暖白混着（V0001 航拍）。"""
    r = np.random.default_rng(411)
    P = r.random((420, 2))
    Q = np.concatenate([P + [i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)]) * N
    lab = np.zeros((N, N), np.int32)
    seed = np.full((N, N), 255, np.uint8)
    best, sec = np.full((N, N), 1e9, np.float32), np.full((N, N), 1e9, np.float32)
    y, x = np.mgrid[0:N, 0:N].astype(np.float32)
    w = N * .11
    for k, (px, py) in enumerate(Q):
        x0, x1, y0, y1 = (int(np.clip(v, 0, N)) for v in (px - w, px + w, py - w, py + w))
        if x1 <= x0 or y1 <= y0:
            continue
        s_ = np.s_[y0:y1, x0:x1]
        d = np.hypot(x[s_] - px, y[s_] - py)
        b, c2 = best[s_], sec[s_]
        near = d < b
        sec[s_] = np.where(near, b, np.minimum(c2, d))
        lab[s_] = np.where(near, k % 420, lab[s_])
        best[s_] = np.where(near, d, b)
    h = np.clip((sec - best - 5) / 9, 0, 1)
    tone = np.array([rgb(t) for t in ("9A948C", "7F7A76", "A89C90", "8E7468", "B4ADA2", "6E6C6C")])[r.integers(0, 6, 420)] * r.uniform(.85, 1.12, (420, 1))
    f = noise(cells=60, octaves=4, seed=412)
    col = tone[lab] * (.86 + .28 * f[..., None]) * h[..., None] + rgb("6B655E") * (1 - h[..., None])
    save("CrazyPave", col.astype(np.float32), h * .9 + f * .1, .75 + .15 * (1 - h), 3.6, .006)


def rock_face():
    """劈裂面的花岗石：凿痕横向错落，灰白里带浅红。"""
    a, b, f = noise(cells=14, octaves=6, seed=421, stretch=(1.6, .7)), noise(cells=4, octaves=4, seed=422), noise(cells=180, octaves=3, seed=423)
    ridge = 1 - np.abs(a * 2 - 1)
    c = rgb("B7A79B") * (.70 + .42 * ridge + .10 * b + .10 * f)[..., None]
    save("RockFace", c, ridge * .8 + f * .1, .85 + 0 * f, 2.0, .03)


def stucco():
    """外墙涂料：抹子印、起伏（P0007、P0008 宿舍墙）。裂缝和补刷块不画进来，不然隔几米就重复一次，由 ageing.py 逐处长。"""
    a, b = noise(cells=3, octaves=6, seed=701), noise(cells=9, octaves=5, seed=702)
    f, t = noise(cells=220, octaves=3, seed=703), noise(cells=26, octaves=4, seed=704, stretch=(1, .35))
    c = rgb("C9BFAE") * (.84 + .15 * a + .10 * b + .07 * f)[..., None]
    c = c * (1 + (b[..., None] - .5) * np.array([.02, 0, -.05], np.float32))
    save("Stucco", c, .42 * t + .30 * f + .35 * b, .80 + .10 * (a - .5) + .06 * f, 3.0, .0042)


def roughcast():
    """粗喷灰：拇指大小的疙瘩，背光面发灰（V0001:512 宿舍山墙）。"""
    a, b = noise(cells=3, octaves=6, seed=711), noise(cells=8, octaves=4, seed=712, stretch=(.5, 1))
    g, f = noise(cells=52, octaves=2, seed=713), noise(cells=260, octaves=2, seed=714)
    h = np.clip((g - .42) * 3.0, 0, 1)
    h = .72 * h * h * (3 - 2 * h) + .28 * f
    c = rgb("B9B0A4") * (.70 + .20 * a + .14 * b + .10 * h - .06 * f)[..., None]
    save("Roughcast", c, h + .25 * b, .90 + 0 * f, 2.0, .010)


def rubber():
    """塑胶跑道：红色颗粒，磨薄的地方发黑，边上有磨白的印（V0001:196、283）。"""
    a, b = noise(cells=3, octaves=6, seed=721), noise(cells=12, octaves=5, seed=722, stretch=(1, .5))
    g, f = noise(cells=300, octaves=2, seed=723), noise(cells=150, octaves=2, seed=724)
    c = rgb("A85A48") * (.66 + .24 * a + .12 * b + .30 * g)[..., None]
    c = c * (1 - .30 * np.clip(f * 2.4 - 1.5, 0, 1)[..., None])
    c = c + (rgb("B79C86") - c) * (.32 * np.clip(b * 2.2 - 1.2, 0, 1))[..., None]
    save("Rubber", c, .7 * g + .3 * f, .86 + .08 * g - .10 * a, 2.4, .0035)


def dirt_field():
    """踩秃的操场：压实的黄土、碎石子、脚印坑、细裂纹（V0001:220）。"""
    a, b = noise(cells=3, octaves=6, seed=731), noise(cells=14, octaves=5, seed=732)
    g, f = noise(cells=170, octaves=3, seed=733), noise(cells=42, octaves=3, seed=734)
    st = np.clip((noise(cells=190, octaves=1, seed=735) - .80) * 9, 0, 1)
    c = rgb("A58F73") * (.70 + .22 * a + .16 * b + .12 * g)[..., None]
    c = c * (1 - .25 * np.clip(f * 2.5 - 1.5, 0, 1)[..., None])
    c = c * (1 - st[..., None]) + rgb("8D867B") * (.75 + .5 * g[..., None]) * st[..., None]
    save("DirtField", c, .35 * f + .25 * g + .5 * st + .25 * b, .93 + 0 * f, 3.0, .016)


def acrylic():
    """球场的丙烯酸面层：颗粒细，磨白的地方（V0001:208、301）。"""
    a, b = noise(cells=3, octaves=6, seed=741), noise(cells=10, octaves=5, seed=742)
    f = noise(cells=300, octaves=2, seed=743)
    c = rgb("4E7F70") * (.74 + .20 * a + .14 * b + .10 * f)[..., None]
    c = c + (rgb("9A9F92") - c) * (.30 * np.clip(b * 2.4 - 1.35, 0, 1))[..., None]
    save("Acrylic", c, .6 * f + .4 * b, .74 + .14 * f - .12 * a, 4.0, .002)


def old_concrete():
    """露天老水泥：模板印、泛碱白、发黑的水渍、麻面（看台、台阶、墩子）。"""
    a, b = noise(cells=3, octaves=7, seed=751), noise(cells=11, octaves=5, seed=752, stretch=(.4, 1))
    f, p = noise(cells=230, octaves=3, seed=753), noise(cells=90, octaves=2, seed=754)
    pit = np.clip((p - .80) * 12, 0, 1)
    y = np.mgrid[0:N, 0:N][0]
    form = np.exp(-((y % (N // 5) - N // 10) / 3.0) ** 2) * (.4 + .6 * a)
    c = rgb("A29C90") * (.60 + .34 * a + .18 * b + .08 * f)[..., None]
    c = c + (rgb("C6C2B8") - c) * (.40 * np.clip(b * 2.6 - 1.6, 0, 1))[..., None]
    c = c * (1 - .45 * pit - .20 * form)[..., None]
    save("OldConcrete", c, .35 * f + .25 * b - .8 * pit - .5 * form, .86 + .08 * f, 3.0, .006)


def hist_brick():
    """校史馆的浅灰青砖：一皮 6 厘米，逐块深浅，崩角、返碱，白灰缝。2 米一张。"""
    r, h = tiles(8, 32, 6, 871, .5)
    f, b, big = noise(cells=70, octaves=4, seed=872), noise(cells=16, octaves=5, seed=873), noise(cells=5, octaves=5, seed=874)
    c = rgb("8F918C") * (1 + (r[..., :1] - .5) * .34 + (f[..., None] - .5) * .22 + (b[..., None] - .5) * .16)
    c = c * (1 + (r[..., 1:2] - .5) * np.array([.045, .01, -.04], np.float32))
    c = np.where((r[..., 2:] > .93), c * .74, c)
    chip = np.clip((noise(cells=44, octaves=4, seed=875) - .66) * 14, 0, 1) * (1 - np.clip(h * 1.4 - .5, 0, 1) * .6)
    c = c * (1 - .35 * chip[..., None])
    salt = np.clip((big - .60) * 5, 0, 1)[..., None] * (.3 + .7 * f[..., None])
    c = c * (1 - .30 * salt) + rgb("C9C8C0") * .30 * salt
    g = rgb("B4B1A7") * (.72 + .5 * f[..., None])
    save("HistBrick", g * (1 - h[..., None]) + c * h[..., None], h * (.86 + .14 * r[..., 2]) - .3 * chip + .10 * f, .86 - .06 * r[..., 0] + (f - .5) * .1, 2.0, .005)


def bronze():
    """旧铜鼎：黑褐色，高处磨亮，凹处发绿。1.2 米一张。"""
    a, b, f = noise(cells=5, octaves=6, seed=881), noise(cells=18, octaves=5, seed=882), noise(cells=120, octaves=3, seed=883)
    c = rgb("4A4538") * (.62 + .5 * a + .3 * b)[..., None]
    v = np.clip((b * .6 + a * .5 - .60) * 7, 0, 1)[..., None]
    c = c * (1 - .20 * v) + rgb("4E5E54") * .20 * v
    k = np.clip((f - .62) * 8, 0, 1)[..., None]
    save("Bronze", c * (1 + .35 * k), .5 * b + .5 * f, .46 + .30 * v[..., 0] + (f - .5) * .15, 1.2, .0016, .75)


def turf():
    """俯看的矮草皮：一根根草叶压着草叶，夹着枯草、三叶草和土。2 米一张。"""
    r = np.random.default_rng(761)
    a, b = noise(cells=5, octaves=5, seed=762), noise(cells=30, octaves=4, seed=763)
    im = (rgb("5A4C38") * (.55 + .5 * b)[..., None]).astype(np.float32)
    ht = (.18 * b).astype(np.float32)
    green = [rgb(q) for q in ("3E5423", "4F6A2B", "5F7A34", "6E8740", "47602F", "7C8A4A")]
    dry = [rgb(q) for q in ("A08F5C", "8E7D4C", "B7A777")]
    n = 52000
    xy, ang, L = r.uniform(0, N, (n, 2)), r.uniform(0, 2 * math.pi, n), r.gamma(5, 6.5, n) + 12
    for i in range(n):
        x, y = xy[i]
        if b[int(y), int(x)] + r.normal(0, .16) < .30:
            continue
        t = i / n
        c = (dry[r.integers(3)] if r.random() < .13 else green[r.integers(6)]) * float(.42 + .72 * t) * r.uniform(.8, 1.2)
        q = (x + L[i] * math.cos(ang[i]), y + L[i] * math.sin(ang[i]))
        w = 3 if t > .5 else 2
        for ox in ((0, -N) if q[0] >= N else (0, N) if q[0] < 0 else (0,)):
            for oy in ((0, -N) if q[1] >= N else (0, N) if q[1] < 0 else (0,)):
                A, B = (round(x + ox), round(y + oy)), (round(q[0] + ox), round(q[1] + oy))
                cv2.line(im, A, B, tuple(map(float, c)), w, cv2.LINE_AA), cv2.line(ht, A, B, float(.3 + .7 * t), w, cv2.LINE_AA)
    # 去掉大块明暗：不然从高处看一格格重复，像棋盘
    low = cv2.GaussianBlur(np.tile(im, (3, 3, 1)), (0, 0), N / 22)[N:2 * N, N:2 * N]
    im = im * (im.mean((0, 1)) / np.maximum(low, .02)).clip(.5, 2.2)
    save("Turf", im, ht, .80 + .12 * (1 - ht), 2.0, .022)


def chain_link():
    """球场围网：菱形铁丝网，带透明。1 米一张，每格 6 厘米多。"""
    y, x = np.mgrid[0:N, 0:N].astype(np.float32) / N
    k, out, sh = 11, np.zeros((N, N), np.float32), np.zeros((N, N), np.float32)
    for sg in (1, -1):
        u = (x + sg * y) * k
        d = np.abs(u - np.round(u)) / k / math.sqrt(2)
        d2 = d + .0009 * np.sin((x - sg * y) * k * math.pi) * 0
        out = np.maximum(out, np.clip((.0021 - d2) / .0005, 0, 1))
        sh = np.maximum(sh, np.clip(1 - d2 / .0021, 0, 1))
    c = rgb("4E7D5C") * (.6 + .5 * sh)[..., None] * (.85 + .3 * noise(cells=20, seed=771))[..., None]
    save("ChainLink", c.astype(np.float32), sh, .45 + 0 * sh, 1.0, .002, alpha=out)


def stand_board():
    """主席台上的喷绘牌子（V0001:220）：红底，两行白色行书，底下一道剪影。旧了，发粉、有折痕和雨印。"""
    W, H = 4096, 2048
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    k = np.clip((x / W - .2) * .9 + (y / H) * .25, 0, 1)[..., None]
    im = rgb("B3202F") * (1 - k) + rgb("CC2A5A") * k
    r = np.hypot((x - W / 2) / 1.0, (y + 40) / .55) / 520          # 上边正中的一圈圈光纹
    glow = np.exp(-(r / 1.3) ** 2) * (.45 + .4 * np.sin(r * 26)) + np.exp(-(r / .22) ** 2)
    im = im + (rgb("F3D9CE") - im) * np.clip(glow, 0, .85)[..., None]
    pic = Image.new("L", (W, H), 0)
    d, f = ImageDraw.Draw(pic), ImageFont.truetype("C:/Windows/Fonts/STXINGKA.TTF", 330)
    for j, t in enumerate(("学习百年党史", "汲取奋进力量")):
        for i, ch in enumerate(t):
            d.text((1060 + i * 425, 760 + j * 500), ch, font=f, fill=255, anchor="mm")
    t = np.asarray(pic, np.float32)[..., None] / 255
    im = im * (1 - t) + rgb("F2ECE6") * t
    u = x[0] / W                                                      # 底下淡淡的一片山和城墙剪影
    h = H * (.90 - .035 * np.sin(u * 23) * np.sin(u * 7) - .05 * (np.abs((u * 14) % 2 - 1) > .55) * (u < .3) - .07 * np.exp(-((u - .9) / .05) ** 2))
    k = np.clip((y - h[None]) / 26, 0, 1) * (.35 + .4 * np.clip((y / H - .86) * 7, 0, 1))
    im = im + (rgb("EFC7C0") - im) * k[..., None]
    a = cv2.resize(noise(cells=4, octaves=6, seed=781), (W, H))
    b = cv2.resize(noise(cells=60, octaves=3, seed=782), (W, H))
    im = im * .80 + im.mean(2, keepdims=True) * .20                    # 晒褪色
    im = im * (.80 + .30 * a + .06 * b)[..., None]
    for q in (.25, .5, .75):                                          # 拼幅的接缝
        im *= 1 - .18 * np.exp(-((x / W - q) * 1500) ** 2)[..., None]
    im = cv2.resize(im.astype(np.float32), (N, N), interpolation=cv2.INTER_AREA)
    save("StandBoard", im, noise(cells=8, seed=783), .55 + .2 * noise(cells=20, seed=784), 6.0, .01)


def streak():
    """墙面的雨水痕，横 9 米、竖 6 米一张。R：一道道往下淌的黑印子；G：大块发黄发暗；B：碎斑。"""
    a = noise(cells=170, octaves=2, seed=401, stretch=(.018, 1))
    b = noise(cells=60, octaves=3, seed=402, stretch=(.05, 1))
    on = np.clip(noise(cells=7, octaves=4, seed=403, stretch=(.6, 1)) * 2.6 - 1.05, 0, 1)
    r = np.clip(a * 2.6 - 1.25, 0, 1) * .65 + np.clip(b * 2.4 - 1.1, 0, 1) * .6
    m = np.dstack([np.clip(r * on * 1.5, 0, 1), noise(cells=4, octaves=6, seed=404), noise(cells=50, octaves=4, seed=405)])
    Image.fromarray((m * 255).round().astype(np.uint8)).save(OUT / "T_Streak_ORM.png")


def terrazzo():
    """走廊和窄道的水磨石：一米左右的大板、细黑缝、密密的黑白石子、踩出来的脏斑和几道裂纹（P0014、P0016、V0002:7）。"""
    r, h = tiles(3, 3, 3, 431)
    a, b = noise(cells=4, octaves=6, seed=432), noise(cells=22, octaves=5, seed=433)
    c = rgb("A79F94") * (.90 + .10 * r[..., 0] + .10 * a)[..., None]
    for i, (t, lo) in enumerate((("4A4541", .60), ("D9D3C8", .60), ("7E736A", .55), ("8C6A5E", .67))):
        k = np.clip((noise(cells=300 + 60 * i, octaves=2, seed=434 + i) - lo) * 12, 0, 1)[..., None]
        c = c * (1 - .8 * k) + rgb(t) * .8 * k
    dirt = np.clip((b * .55 + a * .6 - .60) * 4, 0, 1)  # 脏斑沿着板缝更重
    c = c * (1 - .17 * dirt * (.6 + .4 * noise(cells=90, octaves=3, seed=440)))[..., None]
    q = noise(cells=5, octaves=6, seed=441)
    crack = np.exp(-((q - .5) / .0022) ** 2) * (noise(cells=3, octaves=2, seed=442) > .60)
    c = c * (1 - .5 * crack[..., None]) * (.42 + .58 * h[..., None])
    save("Terrazzo", c.astype(np.float32), h - .3 * crack, np.clip(.34 + .30 * dirt + .12 * b + (1 - h) * .3, 0, 1), 3.0, .0012)


def woods():
    """远处树冠的表面：一簇簇叶子，簇和簇之间是黑的深缝。6 米一张。"""
    r = np.random.default_rng(941)
    im, ht = np.zeros((N, N, 3), np.float32) + rgb("0E140A"), np.zeros((N, N), np.float32)
    tone = noise(cells=5, octaves=4, seed=942)
    pal = [rgb(q) for q in ("2C3D1C", "3A4E24", "465C2B", "516534", "354822", "5E6B38")]
    n = 30000
    X, Y, A = r.integers(0, N, n), r.integers(0, N, n), r.uniform(0, 180, n)
    for i in range(n):
        t = i / n
        clump = tone[Y[i], X[i]]
        c = pal[r.integers(6)] * float((.35 + .95 * t) * (.55 + .9 * clump) * r.uniform(.75, 1.25))
        a = (int(r.uniform(10, 26)), int(r.uniform(5, 12)))
        for ox in (0, N if X[i] < 30 else -N if X[i] > N - 30 else 0):
            for oy in (0, N if Y[i] < 30 else -N if Y[i] > N - 30 else 0):
                q = (int(X[i] + ox), int(Y[i] + oy))
                cv2.ellipse(im, q, a, float(A[i]), 0, 360, tuple(map(float, c)), -1, cv2.LINE_AA), cv2.ellipse(ht, q, a, float(A[i]), 0, 360, float(.25 + .5 * t + .3 * clump), -1, cv2.LINE_AA)
    save("Woods", im, ht, np.full((N, N), .85, np.float32), 6.0, .16)


def far_field():
    """校外的大地俯看：一垄垄田、菜地、土路、空地拼在一起。120 米一张。"""
    r = np.random.default_rng(951)
    lab, n = np.zeros((N, N), int), 26
    y, x = np.mgrid[0:N, 0:N].astype(np.float32) / N
    P = r.random((n, 2))
    wob = .03 * (noise(cells=6, octaves=4, seed=952) - .5)
    best = np.full((N, N), 9., np.float32)
    second = best.copy()
    for i, (a, b) in enumerate(P):
        dx, dy = np.abs(x + wob - a), np.abs(y - wob - b)
        d = np.maximum(np.minimum(dx, 1 - dx), np.minimum(dy, 1 - dy) * 1.7)
        k = d < best
        second = np.where(k, best, np.minimum(second, d))
        lab, best = np.where(k, i, lab), np.where(k, d, best)
    pal = np.array([rgb(q) for q in ("5B6B34", "6E7A3E", "8A8451", "7A6B4B", "4C5F2C", "95875E", "66733F", "857655")])
    im = pal[r.integers(0, 8, n)][lab]
    ang = r.integers(0, 2, n)[lab]
    row = .5 + .5 * np.sin(2 * math.pi * np.where(ang > 0, x, y) * 70)
    g, f = noise(cells=8, octaves=6, seed=953), noise(cells=90, octaves=3, seed=954)
    im = im * (.72 + .22 * row + .35 * (g - .5) + .35 * (f - .5) + .2)[..., None]
    edge = np.clip(1 - (second - best) / .012, 0, 1)[..., None]
    im = im + (rgb("9A8C6C") - im) * edge * .8
    save("FarField", im, .3 * row + .5 * f, np.full((N, N), .92, np.float32), 120.0, .5)


ALL = [paver_relief, dorm_wall, ox_stone, wear, roof_tile, north_signs, lotus, streak, terrazzo, crazy_pave, rock_face, bank_stone, ripple, wc_sign, gate_alu, led_off, gate_boards, boards, macro, brick_terracotta, brick_tile, white_strip, granite_pale, led_text, heyuan, kongzi, white_tile, grey_brick, granite_red, granite_steps, granite_dark, concrete, roof, asphalt, paving, paving_edge, court, fan_pave, drain, city, motto,
       paver_red, curb, ground, bark, leaf, glass, glass_teal, frosted, ac, frieze, vase, signs,
       panel_grid, panel_rows, alu_panel, gym_white, gym_grey, square_tile, shop_tile, base_tile, shop_signs, g3_posters, red_mesh, slab, slab_dark, brown_stone, roof_blue, stucco, roughcast, rubber, dirt_field, acrylic, old_concrete, turf, chain_link, stand_board, woods, far_field, hist_brick, bronze]

if __name__ == "__main__":
    todo = [f for f in ALL if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]]
    with ProcessPoolExecutor(4) as ex:
        for f, r in [(f, ex.submit(f)) for f in todo]:
            r.result()
            print(f.__name__, end=" ", flush=True)
