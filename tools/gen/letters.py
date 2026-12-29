"""立体字：把字体的轮廓切成带厚度的模型（金字、招牌字）。轮廓用 PIL 画大图再取边，正面用三角剖分。"""
import math
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import CubicSpline
from scipy.spatial import Delaunay

BIG = 512


def _curve(P, n=24):
    """过这几个点的光滑曲线。"""
    P = np.asarray(P, float)
    t, q = np.linspace(0, len(P) - 1, n * (len(P) - 1)), np.arange(len(P))
    return [tuple(v) for v in np.column_stack([CubicSpline(q, P[:, i])(t) for i in (0, 1)])]


def _phoenix(part):
    """书店标志：左上一弯金色，右下一弯红色往里卷，头上一簇红焰（正面照近看）。"""
    def draw(m):
        d = ImageDraw.Draw(m)
        if part == "gold":
            d.polygon(_curve([(352, 196), (262, 176), (170, 232), (128, 330), (150, 430), (196, 474)]) + _curve([(196, 474), (206, 400), (222, 330), (262, 276), (318, 262), (362, 290)]), fill=255)
        else:
            d.polygon(_curve([(196, 486), (262, 540), (352, 546), (440, 496), (482, 410), (464, 322), (410, 276)]) + _curve([(410, 276), (424, 340), (392, 402), (330, 424), (286, 398), (290, 350), (330, 330)]) + _curve([(330, 330), (262, 340), (244, 398), (252, 440), (196, 486)]), fill=255)
            d.polygon(_curve([(286, 60), (300, 110), (356, 144), (420, 170), (468, 226)]) + _curve([(468, 226), (470, 170), (432, 128), (362, 104), (286, 60)]), fill=255)
    return draw


MARK = {"@phoenix_gold": _phoenix("gold"), "@phoenix_red": _phoenix("red")}


@lru_cache(None)
def shape(ch, font):
    """返回 (正面三角形 (n,3,2), 边线段 (k,2,2), 边外法线 (k,2))，坐标以字中心为原点、字高约 1。"""
    m = Image.new("L", (BIG * 5 // 4,) * 2, 0)
    c = m.size[0] / 2
    if ch[0] == "@":
        MARK[ch](m)
    else:
        f, _, bold = font.partition("+")                 # "字体+笔画加粗"：招牌字常比电脑字体粗
        ImageDraw.Draw(m).text((c, c), ch, font=ImageFont.truetype(f"C:/Windows/Fonts/{f}", BIG), fill=255, anchor="mm", stroke_width=int(bold or 0), stroke_fill=255)
    a = (np.asarray(m) > 127).astype(np.uint8)
    pts, seg = [], []
    for k in cv2.findContours(a, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]:
        q = cv2.approxPolyDP(k, 2.2, True)[:, 0].astype(float)
        if len(q) < 3:
            continue
        r = []
        for u, v in zip(q, np.roll(q, -1, 0)):          # 长边再切几刀，剖分才不会跨过缺口
            n = max(1, int(np.linalg.norm(v - u) / 26))
            r += [u + (v - u) * i / n for i in range(n)]
        r = np.array(r)
        pts.append(r), seg.append(np.stack([r, np.roll(r, -1, 0)], 1))
    P, S = np.concatenate(pts), np.concatenate(seg)
    rng = np.random.default_rng(0)
    t = Delaunay(P + rng.normal(0, 1e-3, P.shape)).simplices
    T = P[t]
    ok = np.ones(len(T), bool)
    for w in ((1 / 3, 1 / 3, 1 / 3), (.7, .15, .15), (.15, .7, .15), (.15, .15, .7)):
        g = np.einsum("j,njk->nk", np.array(w), T).round().astype(int).clip(0, a.shape[0] - 1)
        ok &= a[g[:, 1], g[:, 0]] > 0 if w[0] == 1 / 3 else True
    T = T[ok]
    d = S[:, 1] - S[:, 0]
    n = np.stack([d[:, 1], -d[:, 0]], 1) / (np.linalg.norm(d, axis=1)[:, None] + 1e-9)
    g = (S.mean(1) + n * 3).round().astype(int).clip(0, a.shape[0] - 1)
    n[a[g[:, 1], g[:, 0]] > 0] *= -1
    f = lambda q: (q - c) / BIG * [1, -1]  # noqa: E731
    return f(T), f(S), n * [1, -1]


def put(F, mat, ch, s, z, size, o=.02, thick=.07, font="STXINWEI.TTF", side=None, wide=1.0):
    """在立面坐标 F 上放一个字：(s, z) 是字中心。F 的走向要朝看字人的右手边。"""
    if not ch.strip():
        return
    T, S, N = shape(ch, font)
    T, S = T * [wide, 1], S * [wide, 1]
    m, side = F.m, side or mat
    q = T * size
    p = np.array([[F.pt(s + a, o + thick, z + b) for a, b in t] for t in q])
    m.tris(mat, p, np.full(p.shape, F.vec(0, 1, 0), float), q * [1, -1])
    A = []
    U = []
    W = []
    for (a, b), n in zip(S * size, N):
        v = [F.pt(s + a[0], o, z + a[1]), F.pt(s + b[0], o, z + b[1]), F.pt(s + b[0], o + thick, z + b[1]), F.pt(s + a[0], o + thick, z + a[1])]
        w = np.array(F.vec(n[0], 0, 0), float) + [0, 0, n[1]]
        for i in ((0, 1, 2), (0, 2, 3)):
            A.append([v[j] for j in i]), W.append([w] * 3), U.append([[(0, 0), (.1, 0), (.1, .1), (0, .1)][j] for j in i])
    m.tris(side, np.array(A), np.array(W), np.array(U))


def line(F, mat, text, s0, s1, z, size, **k):
    """一行字，字中心在 s0～s1 之间匀开；空格占位。"""
    for ch, s in zip(text, np.linspace(s0, s1, len(text))):
        put(F, mat, ch, float(s), z, size, **k)
