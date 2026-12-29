"""有机形状：先写成「到表面的距离」，再从体积里取出平滑表面。孔子像、太湖石用它做，不用圆柱方块拼。"""
import numpy as np


def ell(p, c, r):
    """椭球。"""
    q = (p - c) / r
    k = np.linalg.norm(q, axis=-1)
    return (k - 1) * min(r)


def cap(p, a, b, r0, r1=None, sq=(1, 1, 1)):
    """两头粗细不同的胶囊；sq 把某个方向压扁。"""
    r1 = r0 if r1 is None else r1
    a, b, sq = (np.asarray(v, float) for v in (a, b, sq))
    pa, ba = (p - a) / sq, (b - a) / sq
    h = np.clip((pa @ ba) / (ba @ ba), 0, 1)
    return np.linalg.norm(pa - h[..., None] * ba, axis=-1) - (r0 + (r1 - r0) * h)


def join(a, b, k=.05):
    """圆滑地并起来。"""
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def cut(a, b, k=.05):
    """从 a 里圆滑地挖掉 b。"""
    return -join(-a, b, k)


def wob(p, size, seed):
    """三个方向叠起来的不规则起伏，大约 -1～1。"""
    g, out = np.random.default_rng(seed), 0
    for i in range(7):
        d = g.normal(size=3)
        out = out + np.sin((p @ (d / np.linalg.norm(d))) * (2 * np.pi / size) * g.uniform(.6, 1.7) + g.uniform(0, 6.28)) * g.uniform(.5, 1)
    return out / 3.2


def surface(f, lo, hi, step):
    """取零值面：每个跨面的小格放一个点，相邻四格连成片。返回 (三角形, 法线)。"""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.ceil((hi - lo) / step).astype(int) + 1
    P = np.stack(np.meshgrid(*[lo[i] + step * np.arange(n[i]) for i in range(3)], indexing="ij"), -1)
    V = f(P)
    acc, cnt = np.zeros((*(n - 1), 3)), np.zeros(n - 1)
    E = []
    for ax in range(3):
        a = np.take(V, range(n[ax] - 1), ax)
        b = np.take(V, range(1, n[ax]), ax)
        hit = np.argwhere((a < 0) != (b < 0))
        t = (a / (a - b + 1e-12))[tuple(hit.T)]
        q = hit.astype(float)
        q[:, ax] += t
        o1, o2 = (ax + 1) % 3, (ax + 2) % 3
        keep = np.ones(len(hit), bool)
        for d1 in (0, 1):
            for d2 in (0, 1):
                c = hit.copy()
                c[:, o1] -= d1
                c[:, o2] -= d2
                ok = ((c >= 0) & (c < n - 1)).all(1)
                keep &= ok
                np.add.at(acc, tuple(c[ok].T), q[ok]), np.add.at(cnt, tuple(c[ok].T), 1)
        E.append((ax, hit[keep], (a < 0)[tuple(hit[keep].T)]))
    vert = lo + acc / np.maximum(cnt, 1)[..., None] * step
    T = []
    for ax, h, neg in E:
        o1, o2 = (ax + 1) % 3, (ax + 2) % 3
        q = []
        for d1, d2 in ((0, 0), (1, 0), (1, 1), (0, 1)):
            c = h.copy()
            c[:, o1] -= d1
            c[:, o2] -= d2
            q.append(vert[tuple(c.T)])
        T += [np.stack([q[0], q[1], q[2]], 1), np.stack([q[0], q[2], q[3]], 1)]
    T = np.concatenate(T)
    T = T[np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) > 1e-10]
    e = step * .5
    N = np.stack([f(T + d) - f(T - d) for d in np.eye(3) * e], -1)
    return T, N / (np.linalg.norm(N, axis=-1, keepdims=True) + 1e-9)


def add(m, mat, T, N, at=(0, 0, 0), yaw=0.0):
    """放进模型：绕竖轴转 yaw（弧度）再平移；贴图按朝向从最正的一面投。"""
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    T, N = T @ R.T + at, N @ R.T
    k = np.abs(N.mean(1)).argmax(1)
    uv = np.where((k == 0)[:, None, None], T[..., [1, 2]], np.where((k == 1)[:, None, None], T[..., [0, 2]], T[..., [0, 1]]))
    m.tris(mat, T, N, uv * [1, -1])


def confucius(step=.021):
    """拱手站立的孔子像，连头巾高 2.36 米，脸朝 -x（2023-09 图文第 20 张）。衣褶用竖向起伏，下摆外张。"""
    def f(p):
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        a = np.arctan2(y, -x)
        fold = .016 * np.sin(a * 9 + 1.6 * np.sin(z * 2.2)) * np.clip(1.5 - z, 0, 1) + .008 * np.sin(a * 17 + z * 3)
        r = np.interp(z, [0, .10, .5, 1.0, 1.35, 1.62, 1.80, 1.90], [.375, .36, .325, .31, .33, .35, .27, .10])
        body = (np.sqrt((x * 1.28) ** 2 + y ** 2) - r - fold) * .8
        body = np.maximum(body, np.maximum(-z, z - 1.92))
        for s in (-1, 1):                                   # 上臂、小臂、宽袖
            body = join(body, cap(p, (0, s * .32, 1.68), (-.05, s * .43, 1.36), .115, .13), .07)
            body = join(body, cap(p, (-.05, s * .43, 1.36), (-.30, s * .09, 1.46), .13, .085), .05)
            q = p - [-.19, s * .25, 1.12]
            c, d = np.cos(s * .62), np.sin(s * .62)
            u, v = q[..., 0] * c + q[..., 1] * d, -q[..., 0] * d + q[..., 1] * c
            w = .070 + .014 * np.sin(v * 42 + z * 4)
            sl = np.maximum(np.maximum(np.abs(u) - w, np.abs(v) - .17 - .05 * (1.3 - z)), np.abs(q[..., 2]) - .36) * .85
            body = join(body, sl, .06)
        body = join(body, ell(p, [-.34, 0, 1.49], [.075, .095, .10]), .035)   # 手
        for k in range(4):
            body = join(body, cap(p, (-.395, -.05 + .033 * k, 1.44), (-.385, -.045 + .03 * k, 1.56), .014), .012)
        body = join(body, cap(p, (0, 0, 1.80), (-.02, 0, 1.96), .095), .05)
        h = ell(p, [-.035, 0, 2.06], [.125, .108, .155])      # 头
        h = join(h, ell(p, [-.05, 0, 1.985], [.105, .088, .085]), .04)
        h = join(h, cap(p, (-.150, 0, 2.075), (-.172, 0, 2.025), .016, .024), .018)
        for s in (-1, 1):
            h = join(h, cap(p, (-.142, s * .018, 2.112), (-.118, s * .078, 2.104), .014), .012)
            h = cut(h, ell(p, [-.158, s * .042, 2.082], [.022, .026, .016]), .012)
            h = join(h, ell(p, [-.02, s * .112, 2.05], [.035, .018, .055]), .012)
            h = join(h, cap(p, (-.158, s * .012, 2.003), (-.135, s * .06, 1.965), .012, .008), .010)
        h = join(h, ell(p, [.02, 0, 2.19], [.115, .105, .085]), .03)          # 头巾和发髻
        h = join(h, cap(p, (.03, 0, 2.24), (.04, 0, 2.32), .058, .042), .02)
        b = cap(p, (-.125, 0, 1.955), (-.215, 0, 1.66), .062, .018, (.75, 1, 1)) - .007 * np.sin(y * 120 + z * 14)
        body = join(body, join(h, b * .9, .025), .02)
        for t in (0, 1):                                     # 衣领交叠、腰带垂下来的一条
            body = join(body, cap(p, (-.13, .13 * (1 - 2 * t), 1.80), (-.27, -.05 * (1 - 2 * t), 1.52), .018, .016), .012)
        body = join(body, np.maximum(np.maximum(np.abs(x + .275) - .02, np.abs(y) - .055 - .01 * np.sin(z * 9)), np.abs(z - .62) - .48), .02)
        for s in (-1, 1):
            body = join(body, ell(p, [-.30, s * .12, .045], [.13, .075, .06]), .03)
        return body
    return surface(f, (-.62, -.72, -.02), (.42, .72, 2.42), step)


def rubble(seed, step=.088):
    """一块开山毛石，长约 1、宽 .75、高 .55，底在 z=0 上下：一刀刀劈出来的面，棱磨钝了，面上有层理、崩口。"""
    g = np.random.default_rng(seed)
    a = np.array([.50, .37, .30]) * g.uniform(.88, 1.12, 3)
    N = [(sx * a[0], (sx, 0, 0)) for sx in (-1, 1)] + [(sy * a[1], (0, sy, 0)) for sy in (-1, 1)] + [(sz * a[2], (0, 0, sz)) for sz in (-1, 1)]
    N = [(np.array(d, float) + g.normal(0, .24, 3), abs(r)) for r, d in N]
    for _ in range(7):                                   # 再斜着劈几刀
        d = g.normal(size=3)
        d /= np.linalg.norm(d)
        N.append((d, float(np.linalg.norm(d * a)) * g.uniform(.80, 1.02)))
    bed, w = g.normal(0, .35, 3) + [0, 0, 1], g.uniform(26, 40)
    bed /= np.linalg.norm(bed)

    def f(p):
        q = p - [0, 0, a[2] * .8]
        q = q + .030 * np.stack([wob(q, .42, seed + 1), wob(q, .36, seed + 2), wob(q, .40, seed + 3)], -1)
        d = None
        for n, r in N:
            e = q @ (n / np.linalg.norm(n)) - r
            d = e if d is None else -join(-d, -e, .035)
        t = q @ bed * w + 1.2 * wob(q, .5, seed + 4)
        return d + .010 * np.abs(np.sin(t)) + .012 * np.maximum(wob(q, .20, seed + 5), 0)
    m = .74
    return surface(f, (-m, -m, -.45), (m, m, .85), step)


def taihu(size, seed, step=.045, holes=5):
    """太湖石：几个凸包叠成的石头，再挖出透的窝和洞，竖着的沟。size 是长宽高。"""
    g, (a, b, c) = np.random.default_rng(seed), size
    B = [((g.uniform(-.55, .55) * a / 2, g.uniform(-.4, .4) * b / 2, g.uniform(.12, .5) * c), np.array([a * g.uniform(.20, .34), b * g.uniform(.26, .42), c * g.uniform(.26, .48)])) for _ in range(6)]
    B.append(((g.uniform(-.2, .2) * a / 2, 0, c * .62), np.array([a * .16, b * .30, c * .38])))
    H = [((g.uniform(-.7, .7) * a / 2, g.uniform(-.25, .25) * b, g.uniform(.22, .78) * c), g.uniform(.10, .17) * c, g.uniform(-.5, .5)) for _ in range(holes)]

    def f(p):
        q = p + .05 * c * np.stack([wob(p, .55 * c, seed + 1), wob(p, .5 * c, seed + 2), wob(p, .7 * c, seed + 3)], -1)
        d = None
        for o, r in B:
            e = ell(q, np.array(o), r)
            d = e if d is None else join(d, e, .10 * c)
        for o, r, t in H:
            d = cut(d, cap(q, (o[0] - t * b, o[1] - b, o[2]), (o[0] + t * b, o[1] + b, o[2] + .1 * c), r, r * .8, (1, 1, 1.35)), .05 * c)
        d = d + .022 * c * wob(p * [1, 1, .45], .16 * c + .05, seed + 4) + .010 * c * wob(p, .10 * c + .03, seed + 5)
        return np.maximum(d * .7, -p[..., 2] - .08)
    return surface(f, (-a * .8, -b * .95, -.14), (a * .8, b * .95, c * 1.25), step)


def ridge(p, size, seed, sharp=1.0):
    """尖棱起伏：0 在沟里，1 在棱上。两层叠在一起，看着像凿出来的褶。"""
    a = 1 - np.abs(np.clip(wob(p, size, seed) * 1.5, -1, 1))
    b = 1 - np.abs(np.clip(wob(p, size * .45, seed + 1) * 1.5, -1, 1))
    return .7 * a ** sharp + .3 * b ** sharp


def ox(step=.0145):
    """食堂对面的石牛：低头往前顶，后腿蹬直，尾巴翘起来打弯（2023-09 图文第 15 张）。头朝 +x，蹄子底 z=0，牛角到尾巴约 2.6 米。"""
    A = np.array
    def f(p):
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        b = join(ell(p, A([-.04, 0, .62]), A([.62, .27, .235])), ell(p, A([.36, 0, .80]), A([.40, .27, .30])), .12)       # 肚子、隆起的肩
        b = join(b, ell(p, A([-.50, 0, .70]), A([.33, .245, .255])), .10)
        b = join(b, cap(p, (.36, 0, 1.00), (-.42, 0, .90), .10, .07, (1, .8, 1)), .10)                              # 脊背
        b = join(b, cap(p, (.55, 0, .86), (.88, 0, .60), .235, .165), .08)
        for k in range(4):                                                                                       # 脖子底下一层层垂肉
            b = join(b, cap(p, (.60 + .075 * k, 0, .66 - .05 * k), (.70 + .065 * k, 0, .40 - .02 * k), .060, .035, (.8, 1.1, 1)), .025)
        h = join(cap(p, (.86, 0, .62), (1.03, 0, .33), .135, .080), ell(p, A([1.05, 0, .285]), A([.085, .080, .070])), .03)
        h = join(h, cap(p, (.90, 0, .74), (1.05, 0, .52), .075, .045), .03)                                         # 额头、鼻梁
        for s in (-1, 1):
            h = join(h, ell(p, A([.955, s * .100, .555]), A([.050, .032, .034])), .014)
            h = cut(h, ell(p, A([.985, s * .125, .548]), A([.024, .016, .014])), .008)
            h = cut(h, ell(p, A([1.115, s * .036, .300]), A([.020, .016, .016])), .010)
            h = cut(h, cap(p, (1.09, s * .05, .235), (.99, s * .085, .27), .008), .012)                              # 嘴
            H = [(.86, s * .10, .72), (.98, s * .235, .74), (1.17, s * .275, .70), (1.42, s * .18, .60)]             # 牛角：往外、往前弯，根部一圈圈
            for i, (r0, r1) in enumerate(((.074, .068), (.068, .050), (.050, .010))):
                h = join(h, cap(p, H[i], H[i + 1], r0, r1), .012)
            h = join(h, cap(p, (.80, s * .13, .76), (.70, s * .27, .86), .050, .012, (.45, 1, 1)), .014)              # 耳朵
        b = join(b, h, .035)
        L = (((.42, .17, .66), (.60, .20, .36), (.74, .19, .10), .165, .092, .072), ((.32, -.17, .66), (.28, -.21, .36), (.20, -.20, .10), .165, .092, .072),
             ((-.50, .15, .68), (-.36, .20, .40), (-.18, .19, .10), .200, .100, .070), ((-.58, -.15, .68), (-.84, -.21, .38), (-1.16, -.21, .13), .205, .105, .068))
        for a, k, t, r0, r1, r2 in L:
            a, k, t = A(a), A(k), A(t)
            s = np.sign(a[1])
            b = join(b, cap(p, a, k, r0, r1), .035)
            for q0, q1, r in ((.02, .75, .085), (.25, .95, .060)):                                                  # 大腿、肩膀上一条条鼓起的肉
                o = A([.085 if q0 < .1 else -.075, s * .055, .02])
                b = join(b, cap(p, a + (k - a) * q0 + o, a + (k - a) * q1 + o * .55, r, r * .55), .016)
            b = join(b, cap(p, k, t, r1 * .92, r2), .020)
            b = join(b, ell(p, k, A([.098, .092, .100])), .018)                                                      # 膝盖
            b = join(b, cap(p, k + (t - k) * .15 + A([-.045, 0, 0]), t + A([-.030, 0, .02]), .040, .032), .010)      # 筋
            b = join(b, ell(p, t + A([0, 0, .055]), A([.090, .085, .045])), .012)                                     # 蹄子上面一圈毛
            hoof = np.maximum(cap(p, t + A([0, 0, -.01]), (t[0] + .045, t[1], .050), .082, .112), -z)
            b = join(b, np.maximum(hoof, .007 - np.abs(y - t[1])), .008)
        T = A([(-.62, 0, .80), (-.80, 0, .90), (-.98, .02, .955), (-1.12, .02, .90), (-1.19, .02, .77), (-1.17, .02, .64), (-1.12, .01, .54), (-1.15, -.01, .46), (-1.23, -.02, .41)])
        t9 = np.linspace(0, 8, 21)
        T = np.stack([np.interp(t9, range(9), np.convolve(np.pad(T[:, i], 1, "edge"), [.18, .64, .18], "valid")) for i in range(3)], 1)
        for i in range(20):
            b = join(b, cap(p, T[i], T[i + 1], .062 - .0011 * i, .061 - .0011 * i), .008)
        for i in range(9):                                                                                          # 尾梢一撮，一绺绺翻卷
            t0 = (-1.21, -.05 + .02 * (i % 5), .42 - .02 * (i // 5))
            t1 = (-1.33 - .02 * (i % 3), -.13 + .033 * i, .40 - .035 * (i % 4))
            b = join(b, cap(p, t0, t1, .034, .013), .007)
            b = join(b, cap(p, t1, (t1[0] - .03, t1[1] + .01, t1[2] + .06), .014, .007), .006)
        for s in (-1, 1):                                                                                           # 肌肉之间的沟
            for q0, q1, r in (((.16, .28, .98), (.26, .29, .55), .016), ((.48, .27, .98), (.55, .27, .56), .014), ((.62, .24, .90), (.72, .19, .56), .012), ((-.26, .26, .88), (-.36, .28, .50), .016), ((-.44, .30, .90), (-.60, .275, .54), .016),
                             ((-.60, .29, .88), (-.80, .235, .50), .016), ((-.10, .28, .70), (.14, .28, .50), .010), ((-.20, .28, .72), (.02, .28, .48), .010), ((.02, .28, .76), (.18, .28, .60), .010)):
                b = cut(b, cap(p, (q0[0], s * q0[1], q0[2]), (q1[0], s * q1[1], q1[2]), r), .028)
        w = np.clip((x - .55) / .3, 0, 1)
        leg = np.clip(1 - np.abs(np.abs(x + .05) - .50) / .26, 0, 1) * np.clip((np.abs(y) - .10) / .08, 0, 1) * np.clip((z - .22) / .15, 0, 1)
        fold = .010 * (ridge(p * A([1, .5, .45]), .16, 5) - .6) * (.55 + .6 * w)
        u = np.where(x < 0, x * .80 - z * .45, x * .95 + z * .22)                                                  # 大腿、肩上一棱一棱的肌肉
        fold = fold + .021 * leg * (np.abs(np.sin(u * 27 + 1.1 * wob(p, .6, 8))) ** .6 - .62)
        return b - fold + .004 * wob(p, .30, 6)
    return surface(f, (-1.52, -.48, -.01), (1.50, .48, 1.24), step)


def slab_rock(L, W, H, seed, carve=.08, step=.0165, plain=0.0):
    """雕过的石座：长条石头，刻成一层层翻卷的山石；plain 是中间留平（刻字）的半宽。底 z=0。"""
    A = np.array
    def f(p):
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        e = .035 * wob(p, .7, seed + 5)
        q = np.abs(np.stack([x + e, y + e * .6, z - H / 2], -1)) - A([L / 2, W / 2, H / 2]) + .06
        d = np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - .06
        k = np.clip((np.abs(x) - plain) / .10, 0, 1) if plain else 1.0
        t = p @ A([.55, .30, .80]) + .07 * wob(p, .42, seed)                                  # 斜着一层压一层
        lay = (t / .115) % 1.0
        leaf = np.minimum(lay * 1.25, (1 - lay) * 5)                                          # 一边缓一边陡
        side = np.clip(1.15 - np.abs(z - H) / .05, 0, 1) * .75                                 # 顶面刻得浅
        return d + carve * k * (1 - side) * (.62 - .55 * np.clip(leaf, 0, 1) - .35 * ridge(p, .30, seed + 2, 1.6) + .28) + .004 * wob(p, .09, seed + 1)
    return surface(f, (-L / 2 - .10, -W / 2 - .10, -.02), (L / 2 + .12, W / 2 + .12, H + .08), step)
