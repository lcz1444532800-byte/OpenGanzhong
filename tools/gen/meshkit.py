"""小型建模工具：用方块、柱面、放样拼出带真实厚度的构件，写成 .glb 给虚幻导入。

坐标用虚幻的方向（x 北，y 东，z 上），单位米。UV 也按米算，材质里再除以贴图尺寸。
"""
import json
import math
import os
import struct

import numpy as np

import splitglass
import unfight
import worn

BEVEL = .02  # 方块圆角的默认大小（米）


class Mesh:
    def __init__(self):
        self.d = {}

    def tris(self, mat, pos, nrm, uv):
        """pos/nrm/uv：形状 (n, 3, k) 的三角形。绕向自动对齐法线。"""
        pos, nrm, uv = (np.asarray(a, np.float32) for a in (pos, nrm, uv))
        g = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
        bad = (g * nrm.mean(1)).sum(1) < 0
        for a in (pos, nrm, uv):
            a[bad] = a[bad][:, [0, 2, 1]]
        self.d.setdefault(mat, []).append((pos.reshape(-1, 3), nrm.reshape(-1, 3), uv.reshape(-1, 2)))

    def quad(self, mat, a, b, c, d, n=None, uv=None):
        p = np.array([a, b, c, d], np.float64)
        if n is None:
            n = np.cross(p[1] - p[0], p[3] - p[0])
        n = np.asarray(n, float)
        n = n / (np.linalg.norm(n) or 1)
        if uv is None and n[2] > .9 and mat.startswith("Line") and worn.rough_line(self, mat, p):
            return
        if uv is None:
            if abs(n[2]) > .7:
                uv = p[:, [1, 0]] * [1, -1]
            else:
                t = np.array([-n[1], n[0]]) / math.hypot(n[0], n[1])
                uv = np.stack([p[:, :2] @ t, -p[:, 2]], 1)
        uv = np.asarray(uv, float)
        i = [[0, 1, 2], [0, 2, 3]]
        self.tris(mat, p[i], np.broadcast_to(n, (2, 3, 3)).copy(), uv[i])

    def grid(self, mat, pos, nrm, uv):
        """(r, c, k) 的网格点，平滑法线。"""
        pos, nrm, uv = (np.asarray(a, float) for a in (pos, nrm, uv))

        def t(a):
            q = np.stack([a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]], 2).reshape(-1, 4, a.shape[-1])
            return q[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3, a.shape[-1])
        self.tris(mat, t(pos), t(nrm), t(uv))

    def poly(self, mat, pts, z, up=True):
        """水平的凸多边形面。"""
        p = np.array([(x, y, z) for x, y in pts], float)
        for i in range(1, len(p) - 1):
            t = p[[0, i, i + 1]][None]
            self.tris(mat, t, np.full((1, 3, 3), [0, 0, 1 if up else -1], float), t[..., [1, 0]] * [1, -1])

    def cyl(self, mat, cx, cy, r, z0, z1, a0=0, a1=360, n=32, r1=None, cap=None, inward=False):
        r1 = r if r1 is None else r1
        a = np.radians(np.linspace(a0, a1, n + 1))
        c, s = np.cos(a), np.sin(a)
        pos = np.stack([np.stack([cx + q * c, cy + q * s, np.full(n + 1, z)], 1) for q, z in ((r, z0), (r1, z1))])
        k = (r - r1) / ((z1 - z0) or 1)
        nr = np.stack([c, s, np.full(n + 1, k)], 1)
        nr /= np.linalg.norm(nr, axis=1)[:, None]
        nr = np.stack([nr, nr]) * (-1 if inward else 1)
        uv = np.stack([np.stack([a * r, np.full(n + 1, -z)], 1) for z in (z0, z1)])
        self.grid(mat, pos, nr, uv)
        for z, q, up in ((z1, r1, True), (z0, r, False)):
            if cap and q > 0:
                self.poly(mat if cap is True else cap, list(zip(cx + q * c, cy + q * s)), z, up)

    def tube(self, mat, pts, r, n=8):
        """沿折线的圆管；r 可以是每点一个半径。"""
        p = np.asarray(pts, float)
        r = np.broadcast_to(np.asarray(r, float), len(p))
        t = np.gradient(p, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
        ref = np.array([0, 0, 1.0]) if abs(t[:, 2]).mean() < .8 else np.array([1.0, 0, 0])
        u = np.cross(t, ref)
        u /= np.linalg.norm(u, axis=1)[:, None] + 1e-9
        v = np.cross(t, u)
        a = np.linspace(0, 2 * math.pi, n + 1)
        nr = u[:, None] * np.cos(a)[None, :, None] + v[:, None] * np.sin(a)[None, :, None]
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        uv = np.stack(np.broadcast_arrays(a[None] * r[:, None], L[:, None]), 2)
        self.grid(mat, p[:, None] + nr * r[:, None, None], nr, uv)

    def merge(self, other, yaw=0.0, at=(0, 0, 0), scale=1.0):
        a = math.radians(yaw)
        R = np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]], np.float32)
        for m, parts in other.d.items():
            for p, n, u in parts:
                self.d.setdefault(m, []).append((p @ R * scale + np.float32(at), n @ R, u))

    def count(self):
        return sum(len(p[0]) for v in self.d.values() for p in v) // 3

    def save(self, path):
        blob, views, acc, prims, mats = bytearray(), [], [], [], []

        def put(a, kind, target=34962, ctype=5126):
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": a.nbytes, "target": target})
            e = {"bufferView": len(views) - 1, "componentType": ctype, "count": len(a), "type": kind}
            if kind == "VEC3" and target == 34962:
                e["min"], e["max"] = a.min(0).tolist(), a.max(0).tolist()
            acc.append(e)
            blob.extend(a.tobytes())
            blob.extend(b"\0" * (-len(blob) % 4))
            return len(acc) - 1
        D = {m: [np.concatenate([q[i] for q in parts]).astype(np.float64) for i in range(3)] for m, parts in self.d.items()}
        if not os.environ.get("NO_UNFIGHT"):
            log = unfight.run({m: v[:2] for m, v in D.items()})
            print("叠面挪开", log) if log[0] else None
        for m in self.d:
            p, n, u = (q.astype(np.float32) for q in D[m])
            n, col = worn.decode(n)
            p, n = p[:, [0, 2, 1]], n[:, [0, 2, 1]]  # 换成 glTF 的 y 轴朝上
            raw = np.concatenate([np.round(p, 4), np.round(n, 3), np.round(u, 4)] + ([] if col is None else [col[:, :3].astype(np.float32)]), 1)
            uq, idx = np.unique(raw, axis=0, return_inverse=True)
            idx = idx.reshape(-1, 3)[:, [0, 2, 1]].reshape(-1).astype(np.uint32)
            at = {"POSITION": put(uq[:, :3].copy(), "VEC3"), "NORMAL": put(uq[:, 3:6].copy(), "VEC3"),
                  "TEXCOORD_0": put(uq[:, 6:8].copy(), "VEC2")}
            if col is not None:
                c4 = np.full((len(uq), 4), 1, np.float32)
                c4[:, :3] = uq[:, 8:11] / 255
                at["COLOR_0"] = put(c4, "VEC4")
            prims.append({"attributes": at, "indices": put(idx, "SCALAR", 34963, 5125), "material": len(mats)})
            mats.append({"name": m})
        js = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
              "meshes": [{"primitives": prims}], "materials": mats, "accessors": acc, "bufferViews": views,
              "buffers": [{"byteLength": len(blob)}]}
        j = json.dumps(js).encode()
        j += b" " * (-len(j) % 4)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)  # 刚下载的仓库里还没有 generated/meshes
        with open(path, "wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(j) + len(blob)))
            f.write(struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(blob), 0x004E4942) + blob)
        r = splitglass.split(str(path))
        print(r) if r else None


class Frame:
    """立面坐标：s 沿墙走，o 朝外，z 向上。"""

    def __init__(self, mesh, origin, along, out):
        self.m, self.p0 = mesh, np.array(origin, float)
        self.a = np.array(along, float) / np.linalg.norm(along)
        self.o = np.array(out, float) / np.linalg.norm(out)

    def pt(self, s, o, z):
        q = self.p0 + self.a * s + self.o * o
        return (q[0], q[1], z)

    def vec(self, s, o, z):
        q = self.a * s + self.o * o
        return (q[0], q[1], z)

    def face(self, mat, s0, s1, z0, z1, o=0.0, uv=None):
        self.m.quad(mat, self.pt(s0, o, z0), self.pt(s1, o, z0), self.pt(s1, o, z1), self.pt(s0, o, z1), self.vec(0, 1, 0), uv)

    def box(self, mat, s0, s1, o0, o1, z0, z1, skip="", bevel=None):
        """方块；露在外面的棱都磨出小圆角（法线平滑过渡），边上才有真实的高光。skip 里的面不做。"""
        (s0, s1), (o0, o1), (z0, z1) = sorted((s0, s1)), sorted((o0, o1)), sorted((z0, z1))
        if mat.startswith("Curb") and max(s1 - s0, o1 - o0) > 1.7 and z1 - z0 < .8 and min(s1 - s0, o1 - o0) < .7:     # 路沿不会是一整根：切成一块块，高低、前后都差一点
            rng = np.random.default_rng(worn._seed(self.pt(s0, o0, z0)))
            along = s1 - s0 >= o1 - o0
            a, e = (s0, s1) if along else (o0, o1)
            cut = np.linspace(a, e, max(2, round((e - a) / .82) + 1))
            cut[1:-1] += rng.uniform(-.10, .10, len(cut) - 2)
            for x, y in zip(cut, cut[1:]):
                g, d, h = rng.uniform(.002, .007, 2), rng.normal(0, .005), rng.normal(0, .005) - (rng.uniform(.01, .026) if rng.random() < .07 else 0)
                x, y = (x + g[0] if x > a or "l" not in skip else x), (y - g[1] if y < e or "r" not in skip else y)
                self.box(mat, *((x, y, o0 + d, o1 + d) if along else (s0 + d, s1 + d, x, y)), z0, z1 + h, skip, bevel)
            return
        lo, hi = (s0, o0, z0), (s1, o1, z1)
        small = min(b - a for a, b in zip(lo, hi))
        b = min(BEVEL, small * .22) if bevel is None else min(bevel, small * .49)
        if b < .0025 or max(q - p for p, q in zip(lo, hi)) < .12:
            b = 0
        name = {(0, 0): "l", (0, 1): "r", (1, 0): "b", (1, 1): "f", (2, 0): "u", (2, 1): "t"}
        on = {k: v not in skip for k, v in name.items()}
        k = worn.kind(mat)
        if k and b and small >= (.035 if k != "漆" else .05) and z0 < (9 if k == "石" else 3.2):
            return worn.rough_box(self, mat, lo, hi, on, b if k != "漆" else min(b, .006), k)
        tone = worn._seed(self.pt(s0, o0, z0)) % 97 / 96 * .5 + .25
        E = (lambda n_, e: worn.code(np.asarray(n_, float), np.asarray(e, float), tone)) if k else (lambda n_, e: n_)
        P = lambda q: self.pt(*q)
        V = lambda k: np.array(self.vec(*[(1 if k[1] else -1) if i == k[0] else 0 for i in range(3)]), float)

        def corner(face, u, su, w, sw):
            """某个面上靠 (u,su)、(w,sw) 那个角的点：相邻面也在时往里缩一个圆角。"""
            q = [0, 0, 0]
            q[face[0]] = hi[face[0]] if face[1] else lo[face[0]]
            for a, sd in ((u, su), (w, sw)):
                q[a] = (hi[a] - b * on[(a, 1)]) if sd else (lo[a] + b * on[(a, 0)])
            return q
        for f in name:
            if on[f]:
                u, w = [a for a in range(3) if a != f[0]]
                self.m.quad(mat, *[P(corner(f, u, x, w, y)) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))], V(f))
        if not b:
            return
        for f in name:
            for g in name:
                if f[0] < g[0] and on[f] and on[g]:
                    w = 3 - f[0] - g[0]
                    A, B = [P(corner(f, g[0], g[1], w, e)) for e in (0, 1)], [P(corner(g, f[0], f[1], w, e)) for e in (0, 1)]
                    p = np.array([A[0], A[1], B[1], B[0]])
                    n = E(np.array([V(f), V(f), V(g), V(g)]), np.ones(4))
                    L = np.linalg.norm(p[1] - p[0])
                    uv = np.array([(0, 0), (L, 0), (L, b), (0, b)])
                    t = [[0, 1, 2], [0, 2, 3]]
                    self.m.tris(mat, p[t], n[t], uv[t])
        for x in (0, 1):
            for y in (0, 1):
                for z in (0, 1):
                    F3 = ((0, x), (1, y), (2, z))
                    if all(on[k] for k in F3):
                        p = np.array([P(corner(F3[0], 1, y, 2, z)), P(corner(F3[1], 0, x, 2, z)), P(corner(F3[2], 0, x, 1, y))])
                        self.m.tris(mat, p[None], E(np.array([V(k) for k in F3]), np.ones(3))[None], np.zeros((1, 3, 2)))

    def wall(self, mat, s0, s1, z0, z1, holes=(), depth=.2, o=0.0, reveal=None):
        """带洞口的墙面，洞口四周做出厚度。"""
        holes = [h for h in holes]
        if depth > .03 and holes and worn.kind(mat) == "石":
            ok, g = worn.roundable(holes, s0, s1, z0, z1), worn.RING
            if any(ok):
                worn.hole_edges(self, mat, reveal or mat, [h[:4] for h, k in zip(holes, ok) if k], o, depth, z0)
                cut = [(h[0] - g, h[1] + g, h[2] if h[2] <= z0 + 1e-6 else h[2] - g, h[3] + g) for h, k in zip(holes, ok) if k]
                rest = [h for h, k in zip(holes, ok) if not k]
                return self._wall(mat, s0, s1, z0, z1, rest, cut, depth, o, reveal)
        return self._wall(mat, s0, s1, z0, z1, holes, [], depth, o, reveal)

    def _wall(self, mat, s0, s1, z0, z1, done, cut, depth, o, reveal):
        holes = [*done, *cut]
        S = sorted({s0, s1, *[v for h in holes for v in h[:2]]})
        Z = sorted({z0, z1, *[v for h in holes for v in h[2:4]]})
        for a, b in zip(S, S[1:]):
            run = None
            for c, d in zip(Z, Z[1:]):
                mid = ((a + b) / 2, (c + d) / 2)
                solid = not any(h[0] < mid[0] < h[1] and h[2] < mid[1] < h[3] for h in holes)
                if solid:
                    run = (run[0], d) if run else (c, d)
                if run and (not solid or d == Z[-1]):
                    self.face(mat, a, b, run[0], run[1], o)
                    run = None
        r, P, q = reveal or mat, self.pt, self.m.quad
        for a, b, c, d in (h[:4] for h in done):
            q(r, P(a, o, c), P(a, o - depth, c), P(a, o - depth, d), P(a, o, d), self.vec(1, 0, 0))
            q(r, P(b, o, c), P(b, o - depth, c), P(b, o - depth, d), P(b, o, d), self.vec(-1, 0, 0))
            q(r, P(a, o, d), P(b, o, d), P(b, o - depth, d), P(a, o - depth, d), (0, 0, -1))
            q(r, P(a, o, c), P(b, o, c), P(b, o - depth, c), P(a, o - depth, c), (0, 0, 1))
