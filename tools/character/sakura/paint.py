"""矢量画图：用参考图的像素坐标下笔，画到高清画布上。"""
import cv2
import numpy as np

from kit import spline


class Canvas:
    def __init__(self, x0, y0, s, w, h, bg=(1, 1, 1)):
        self.x0, self.y0, self.s, self.w, self.h = x0, y0, s, w, h
        self.im = np.broadcast_to(np.asarray(bg, np.float32), (h, w, 3)).copy()

    def px(self, p):
        return (np.asarray(p, float) - (self.x0, self.y0)) * self.s

    def _box(self, q, pad):
        a = np.floor(q.min(0) - pad).astype(int)
        b = np.ceil(q.max(0) + pad).astype(int)
        return max(a[0], 0), max(a[1], 0), min(b[0], self.w), min(b[1], self.h)

    def mask(self, polys, blur=0, clip=None):
        """多边形掩膜（可羽化）。返回 (范围, 掩膜)。"""
        q = [self.px(p) for p in polys]
        pad = blur * self.s * 3 + 3
        x0, y0, x1, y1 = self._box(np.concatenate(q), pad)
        if x1 <= x0 or y1 <= y0:
            return None
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        for r in q:
            cv2.fillPoly(m, [np.round((r - (x0, y0) - .5) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        m = m.astype(np.float32) / 255
        if blur:
            m = cv2.GaussianBlur(m, (0, 0), blur * self.s)
        if clip is not None:
            m = m * clip[y0:y1, x0:x1]
        return (x0, y0, x1, y1), m

    def put(self, bm, col, a=1.0):
        if bm is None:
            return
        (x0, y0, x1, y1), m = bm
        m = (m * a)[..., None]
        c = np.asarray(col, np.float32) / (255 if np.max(col) > 1.01 else 1)
        if callable(getattr(col, '__call__', None)):
            c = col
        self.im[y0:y1, x0:x1] = self.im[y0:y1, x0:x1] * (1 - m) + (c if c.ndim == 1 else c[y0:y1, x0:x1]) * m

    def poly(self, pts, col, a=1.0, blur=0, curve=False, clip=None):
        pts = np.asarray(pts, float)
        if curve:
            pts = spline(np.vstack([pts, pts[:1]]), 160)
        self.put(self.mask([pts], blur, clip), col, a)

    def ell(self, c, r, col, a=1.0, blur=0, clip=None, ang=0):
        t = np.linspace(0, 2 * np.pi, 97)[:-1]
        p = np.stack([np.cos(t) * r[0], np.sin(t) * r[1]], 1)
        q = np.radians(ang)
        p = p @ np.array([[np.cos(q), np.sin(q)], [-np.sin(q), np.cos(q)]])
        self.poly(p + c, col, a, blur, clip=clip)

    def stroke(self, pts, w, col, a=1.0, blur=0, n=80, clip=None):
        """粗细会变的线。w：常数，或沿线的几个宽度。"""
        c = spline(pts, n) if len(pts) > 2 else np.linspace(pts[0], pts[1], n)
        w = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, np.size(w)), np.atleast_1d(w)) / 2
        t = np.gradient(c, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
        k = np.stack([-t[:, 1], t[:, 0]], 1) * w[:, None]
        self.put(self.mask([np.vstack([c + k, (c - k)[::-1]])], blur, clip), col, a)

    def coords(self):
        y, x = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        return (x + .5) / self.s + self.x0, (y + .5) / self.s + self.y0
