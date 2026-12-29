"""校史馆和门前的铜鼎：浅灰砖两层、灰线脚、暗红窗、红瓦四坡顶、屋顶排气帽、一层一排空调；院子铺花岗岩，桂花树坑，红花岗岩座上的方鼎。

照抖音近照（大门、南面全景、方鼎）和航拍（7193… 17.4 秒）做：南北两面当中各有一个挑出来的平雨篷，红圆柱顶在雨篷前角；西山墙三间，当中一扇红门。
东山墙还没有照片，按西山墙不开门做。四周铺地、花坛、树在 lotus.py。
用法：python tools/gen/history.py → SM_History.glb、instances_History.json、lamps_History.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "gen")]
import ageing as ag  # noqa: E402
import campus_layout as c  # noqa: E402
import dorm  # noqa: E402
import natural as nt  # noqa: E402
from meshkit import Frame, Mesh  # noqa: E402

rng, m, INST, LAMPS = np.random.default_rng(1921), Mesh(), {}, []
dorm.m, dorm.rng = m, rng
F = Frame(m, (0, 0), (1, 0), (0, 1))
X0, X1, Y0, Y1 = 379.3, 395.2, 90.8, 131.2      # 楼的南、北、西、东
FZ, ZE, ZR = .45, 7.55, 10.1                     # 一层地面、檐口、屋脊
BR, TR, FR = "HistBrick", "HistTrim", "WineFrame"


def put(kind, x, y, z=0.0, yaw=None, s=1.0):
    INST.setdefault(kind, []).append((x, y, z, rng.uniform(0, 360) if yaw is None else yaw, s))


def flat(mat, x0, x1, y0, y1, z):
    m.quad(mat, (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), (0, 0, 1))


def win(G, a, b, z0, z1, bars=False, narrow=False):
    """暗红窗：两扇平开，上亮窗，里面挂浅色窗帘；窗台石挑出来。"""
    i, k, w = rng.integers(16), 4.0, .06
    u0, v0 = i % 4 / 4 + .004, i // 4 / 4 + .004
    G.face("Glass", a, b, z0, z1, -.13, [(u0 * k, (v0 + .242) * k), ((u0 + .242) * k, (v0 + .242) * k), ((u0 + .242) * k, v0 * k), (u0 * k, v0 * k)])
    for s0, s1 in ((a + .08, a + (b - a) * rng.uniform(.12, .42)), (b - (b - a) * rng.uniform(.12, .42), b - .08)):
        if rng.random() < .8:      # 窗帘：一道道褶
            n = max(3, int((s1 - s0) / .07))
            for j in range(n):
                p, q = s0 + (s1 - s0) * j / n, s0 + (s1 - s0) * (j + 1) / n
                e = (.0, .006) if j % 2 else (.006, .0)
                G.m.quad("Curtain", G.pt(p, -.126 + e[0], z0 + .06), G.pt(q, -.126 + e[1], z0 + .06), G.pt(q, -.126 + e[1], z1 - .06), G.pt(p, -.126 + e[0], z1 - .06), G.vec(.5 if j % 2 else -.5, 1, 0))
    zt, mid = z0 + (z1 - z0) * .70, (a + b) / 2
    for p, q, r, s in ((a, a + w, z0, z1), (b - w, b, z0, z1), (a, b, z0, z0 + w), (a, b, z1 - w, z1), (a, b, zt - .035, zt + .035)) + (() if b - a < .9 else ((mid - .045, mid + .045, z0, z1),)):
        G.box(FR, p, q, -.16, -.07, r, s, "b", .006)
    for z in (z0 + (zt - z0) * .36, zt + (z1 - zt) * .5):       # 细窗棂：每扇再分格（南面近照）
        G.box(FR, a + w, b - w, -.12, -.085, z - .013, z + .013, "blr", 0)
    for u in ((a + (b - a) * .25, a + (b - a) * .75) if b - a > .9 else ()):
        G.box(FR, u - .013, u + .013, -.12, -.085, z0 + w, z1 - w, "btu", 0)
    if not narrow:
        G.box(TR, a - .18, b + .18, -.12, .10, z0 - .14, z0 + .012, "b", .012)
    if bars:
        for s in np.arange(a + .12, b - .05, .13):
            G.box("DoorIron", s - .008, s + .008, .0, .016, z0, z1, "btu", 0)


TRI = ((-1.62, -1.02), (-.78, .78), (1.02, 1.62))         # 大门上面那组三联窗


def wall_frame(p, q):
    d = np.subtract(q, p)
    return Frame(m, p, d, (-d[1], d[0])), float(np.hypot(*d))


def side(p, q, n, door=None, gate=False, plain=False):
    """一面墙：n 间窗，墙根灰粉刷，中间一道线脚带，檐下抹灰带。door 那间是大门；gate 时是山墙上的小红门。"""
    G, L = wall_frame(p, q)
    bw, H = L / n, []
    for i in range(n):
        s = bw * (i + .5)
        for f, (z0, z1) in enumerate(((1.35, 3.25), (4.95, 6.65))):
            if i == door and gate and f == 0:
                continue
            if i == door and not gate:
                if f:
                    H += [(s + u, s + v, 4.80, 6.70) for u, v in TRI]
                continue
            H.append((s - .80, s + .80, z0, z1))
    holes, cuts = list(H), []
    if door is not None:
        s = bw * (door + .5)
        cuts = [(s - .55, s + .55, FZ, 3.0)] if gate else [(s - 2.02, s + 2.02, FZ, 3.60)]
        holes += cuts
    G.wall(BR, 0, L, 1.12, ZE - .62, [(*h[:2], max(h[2], 1.12), h[3]) for h in holes], .16)
    E = [0] + [v for h in cuts for v in h[:2]] + [L]
    for a, b in zip(E[::2], E[1::2]):
        G.box(TR, a, b, -.1, .035, -.2, 1.12, "blr", 0)
    for h in H:
        tri = door is not None and not gate and any(abs(h[0] - bw * (door + .5) - u) < .01 for u, _ in TRI)
        win(G, *h, bars=False, narrow=tri)
        if tri:                                          # 三联窗当中的灰壁柱
            for u in h[:2]:
                G.box(TR, u - .12, u + .12, -.05, .07, 4.62, ZE - .5, "b", .01)
    for a, b, o in ((3.86, 3.93, .05), (3.93, 4.52, .022), (4.52, 4.60, .06)):      # 两层之间的灰带
        G.box(TR, 0, L, -.05, o, a, b, "blr", 0)
    G.box(TR, 0, L, -.05, .05, ZE - .62, ZE - .50, "blr", .006), G.box("HistTrimL", 0, L, -.05, .022, ZE - .50, ZE, "blr", 0)
    # 旧：墙根返潮、窗台水痕、砖缝返碱、檐下雨印
    ag.weather(G, rng, .1, L - .1, 1.14, 3.84, holes, 0, "HistBrickD", "HistBrickN", None, .9, cracks=False)
    ag.weather(G, rng, .1, L - .1, 4.62, ZE - .64, holes, 0, "HistBrickD", "HistBrickN", None, .9, foot=False, cracks=False)
    ag.weather(Frame(m, G.pt(0, .035, 0)[:2], G.a, G.o), rng, .1, L - .1, .0, 1.11, [h for h in holes if h[2] < 1], 0, "HistTrimD", None, "Mortar", 1.8)
    for i in range(n):              # 南面、北面一层窗下的旧空调外机；二层偶尔墙上挂一台
        s = bw * (i + .5)
        if i == door or gate or plain:
            continue
        if rng.random() < .55:
            for k in range(int(rng.integers(1, 3))):
                ac(G, s - .55 + k * .95 + rng.normal(0, .05), .13, rng.random() < .35)
        if rng.random() < .14:
            ac(G, s + rng.uniform(.4, .7), 4.02, False, True)
    if not gate and not plain:       # 分格的竖线脚和落水管
        for s in (bw * 3, bw * (n - 3)):
            dorm.pipe(G, s, .1, ZE - .1, "HistTrimL", .055, .10)
    if door is not None:
        (small_door if gate else entrance)(G, bw * (door + .5))
    return G


def ac(G, a, z, big, hung=False):
    mat = "AcOld" if rng.random() < .5 else "PaintWhite"
    h = 1.25 if big else .62
    if hung:
        for u in (-.32, .32):
            G.box("Rust", a + u - .02, a + u + .02, .03, .50, z - .04, z, "b", 0)
    else:
        G.box("OldConcrete", a - .44, a + .44, .12, .52, 0, z, "u", .01)
    G.box(mat, a - .43, a + .43, .14, .50, z, z + h, "u", .012)
    for q in ((z, z + h / 2) if big else (z,)):
        G.face("AC", a - .42, a + .42, q + .01, q + (h / 2 if big else h) - .01, .505, [(0, 1), (1, 1), (1, 0), (0, 0)])
    m.tube("PipeWrap", [G.pt(a + .46, .3, z + .37), G.pt(a + .56, .15, z + .37), G.pt(a + .58, .06, z + .77), G.pt(a + .58, .055, z + 1.17), G.pt(a + .5, -.02, z + 1.20)], .03, 6)


def lattice(K, u0, u1, z0, z1, o, fr=FR):
    """花格：回字纹。"""
    w, h = u1 - u0, z1 - z0
    for a, b, c, d in ((0, 1, .10, .10), (0, 1, .90, .90), (.12, .12, 0, 1), (.88, .88, 0, 1), (.30, .30, .0, .20), (.70, .70, .80, 1.0), (.12, .42, .24, .24), (.58, .88, .76, .76), (.42, .42, .10, .24), (.58, .58, .76, .90)):
        K.box(fr, u0 + w * a - .011, u0 + w * b + .011, o, o + .022, z0 + h * c - .011, z0 + h * d + .011, "b", 0)


def big_vase(p, z, s=1.0):
    """门厅玻璃后面一人高的青花大瓷瓶。"""
    q = np.array([(.13, 0), (.15, .03), (.115, .10), (.13, .25), (.20, .55), (.255, .85), (.262, 1.00), (.235, 1.13), (.14, 1.25), (.105, 1.36), (.105, 1.46), (.17, 1.60), (.185, 1.63)]) * s
    for (r0, a), (r1, b) in zip(q, q[1:]):
        m.cyl("Vase", p[0], p[1], r0, z + a, z + b, r1=r1, n=26)
    m.cyl("BoardWood", p[0], p[1], .21 * s, z - .14, z, n=20, cap=True)


def entrance(G, s):
    """大门：四级台阶上一块平台，平雨篷挑出来，两根大红圆柱顶着雨篷前角，柱头像喇叭；当中对开玻璃花格门，两边花格玻璃后面各一只青花瓷瓶；深木匾金字。"""
    P, q = G.pt, m.quad
    D, W = 2.55, 3.15                                    # 平台深、半宽
    T = X1 - X0 - .16
    # 洞口里：灰壁柱把门面分成三开间
    for a, b in ((-2.02, -1.80), (-1.02, -.86), (.86, 1.02), (1.80, 2.02)):
        G.box(TR, s + a, s + b, -.16, .05, FZ, 3.60, "bu", .008)
    q(TR, P(s - 2.02, 0, 3.588), P(s + 2.02, 0, 3.588), P(s + 2.02, -.16, 3.588), P(s - 2.02, -.16, 3.588), (0, 0, -1))
    for sg in (-1, 1):                                   # 边上两间：整片玻璃花格，下面一截实心裙板，上面亮窗
        u0, u1 = sorted((s + sg * 1.02, s + sg * 1.80))
        G.face("ClearGlass", u0, u1, FZ + .25, 3.60, -.12)
        for a, b, c_, d in ((u0, u0 + .07, FZ, 3.6), (u1 - .07, u1, FZ, 3.6), (u0, u1, FZ, FZ + .28), (u0, u1, 2.72, 2.82), (u0, u1, 3.52, 3.6)):
            G.box(FR, a, b, -.15, -.07, c_, d, "b", .006)
        lattice(G, u0 + .07, u1 - .07, 2.82, 3.52, -.11), lattice(G, u0 + .07, u1 - .07, FZ + .28, 2.72, -.11)
        big_vase(P((u0 + u1) / 2, -.62, 0), FZ + .16, 1.12)
    G.box(FR, s - .86, s + .86, -.15, -.07, 2.72, 2.80, "b", .006)
    G.face("ClearGlass", s - .86, s + .86, 2.80, 3.60, -.12), lattice(G, s - .80, s + .80, 2.84, 3.54, -.11)
    for sg in (-1, 1):                                   # 门扇：往外开着，花格玻璃，铜把手
        e = s + sg * .82
        a = Frame(m, P(e, -.06, 0)[:2], np.array(G.vec(sg * .34, .94, 0))[:2], np.array(G.vec(-sg * .94, .34, 0))[:2])
        for u0, u1, c_, d in ((0, .09, FZ + .02, 2.70), (.69, .78, FZ + .02, 2.70), (0, .78, FZ + .02, FZ + .34), (0, .78, 2.60, 2.70)):
            a.box(FR, u0, u1, -.025, .025, c_, d, "", .006)
        a.box("ClearGlass", .09, .69, -.004, .004, FZ + .34, 2.60, "", 0), lattice(a, .09, .69, FZ + .34, 2.60, -.011)
        for o in (-.06, .06):
            m.tube("Bronze", [a.pt(.70, o, 1.25), a.pt(.70, o, 1.75)], .014, 8)
        m.tube("SteelGrey", [P(s + sg * .40, -.08, 2.76), P(s + sg * .62, .12, 2.74), a.pt(.42, 0, 2.72)], .010, 6)     # 闭门器
    # 门里：亮地砖、木条吊顶、两边展板，能一直看到对面的门
    q("Floor2", P(s - 2.0, -.16, FZ + .002), P(s + 2.0, -.16, FZ + .002), P(s + 2.0, -T / 2, FZ + .002), P(s - 2.0, -T / 2, FZ + .002), (0, 0, 1)), q("BoardWood", P(s - 2.0, -.16, 3.6), P(s + 2.0, -.16, 3.6), P(s + 2.0, -T / 2, 3.6), P(s - 2.0, -T / 2, 3.6), (0, 0, -1))
    for u, sg in ((s - 2.0, 1), (s + 2.0, -1)):
        q("HistTrimL", P(u, -.16, FZ), P(u, -T / 2, FZ), P(u, -T / 2, 3.6), P(u, -.16, 3.6), G.vec(sg, 0, 0))
        for t in np.arange(1.7, T / 2 - 1.9, 2.3):       # 展板（内容看不清，只有框）
            G.box("BoardWood", u, u + sg * .05, -t - 1.8, -t, 1.25, 2.75, "", .008), G.box("Paper", u + sg * .05, u + sg * .056, -t - 1.72, -t - .08, 1.33, 2.67, "", 0)
    for t in np.arange(1.2, T / 2, 1.6):
        G.box("Lamp", s - .08, s + .08, -t - .5, -t, 3.56, 3.59, "t", 0)
    p = P(s, -2.6, 0)
    LAMPS.append((p[0], p[1], 3.2, 8, .5))
    # 匾
    G.box("SignWood", s - .84, s + .84, .02, .10, 2.83, 3.57, "b", .02)
    G.face("SignHistory", s - .78, s + .78, 3.00, 3.42, .114, [(0, 1), (1, 1), (1, 0), (0, 0)])
    # 平台、台阶、垂带
    G.box("StepBeige", s - W, s + W, 0, D, -.1, FZ, "bu", .012)
    for i in range(3):
        G.box("StepBeige", s - W + .35, s + W - .35, D, D + .32 * (3 - i), -.1 if i == 0 else FZ * i / 4 + .03, .115 + (FZ - .115) * (i + 1) / 4, "bu", .010)
    for sg in (-1, 1):
        e = s + sg * (W - .175)
        t = [P(e - .175, D, 0), P(e + .175, D, 0)]
        for k in range(2):
            v = e + (-.175, .175)[k]
            m.tris("BedStone", np.array([[P(v, D, .0), P(v, D + 1.05, .0), P(v, D, FZ + .06)], [P(v, D + 1.05, .0), P(v, D + 1.05, .16), P(v, D, FZ + .06)]]), np.full((2, 3, 3), G.vec((-1, 1)[k], 0, 0), float), np.zeros((2, 3, 2)))
        q("BedStone", P(e - .175, D, FZ + .06), P(e + .175, D, FZ + .06), P(e + .175, D + 1.05, .16), P(e - .175, D + 1.05, .16), G.vec(0, .3, 1)), q("BedStone", P(e - .175, D + 1.05, .0), P(e + .175, D + 1.05, .0), P(e + .175, D + 1.05, .16), P(e - .175, D + 1.05, .16), G.vec(0, 1, 0))
    G.box("CourtGreen" if False else "GateBlack", s - .95, s + .95, .45, 1.35, FZ, FZ + .012, "b", 0)    # 门垫
    # 柱：石础、红柱身、喇叭柱头
    for sg in (-1, 1):
        p = P(s + sg * 2.62, 1.98, 0)
        m.cyl("BedStone", p[0], p[1], .36, FZ, FZ + .10, n=28, cap=True), m.cyl("RedPillar", p[0], p[1], .245, FZ + .10, 3.24, n=32)
        for (r0, a), (r1, b) in zip(*(lambda k: (k, k[1:]))([(.245, 3.24), (.275, 3.30), (.275, 3.35), (.30, 3.42), (.35, 3.52), (.38, 3.60), (.38, 3.66)])):
            m.cyl("RedPillar", p[0], p[1], r0, a, b, r1=r1, n=32)
        for u in (sg * 2.62,):                           # 梁
            G.box("HistTrimL", s + u - .16, s + u + .16, 0, 2.2, 3.66, 3.86, "b", .01)
    # 雨篷：薄边两道线脚，底下抹白，吸顶灯
    G.box("HistTrimL", s - 3.05, s + 3.05, 0, 2.42, 3.84, 3.92, "b", .006), G.box(TR, s - 3.12, s + 3.12, 0, 2.50, 3.92, 4.06, "b", .012), G.box(TR, s - 3.18, s + 3.18, 0, 2.58, 4.06, 4.14, "b", .012)
    q("RoofGrey", P(s - 3.0, .03, 4.145), P(s + 3.0, .03, 4.145), P(s + 3.0, 2.45, 4.145), P(s - 3.0, 2.45, 4.145), (0, 0, 1))
    ag.weather(Frame(m, P(0, 2.50, 0)[:2], G.a, G.o), rng, s - 3.05, s + 3.05, 3.92, 4.06, (), 0, "HistTrimD", None, None, 1.5, cracks=False)
    p = P(s, 1.1, 0)
    m.cyl("PaintWhite", p[0], p[1], .20, 3.80, 3.84, n=24), m.cyl("Lamp", p[0], p[1], .17, 3.77, 3.82, n=24)
    m.poly("Lamp", [(p[0] + .17 * math.cos(v), p[1] + .17 * math.sin(v)) for v in np.linspace(0, 2 * math.pi, 25)[:-1]], 3.77, False)
    LAMPS.append((p[0], p[1], 3.5, 8, .5))
    for u in (s - 3.75, s + 3.75):          # 门口两个石盆
        p = P(u, 2.9, 0)
        z = .115
        for (r0, a), (r1, b) in zip(*(lambda k: (k, k[1:]))([(.28, 0), (.31, .07), (.25, .12), (.40, .36), (.47, .52), (.45, .57)])):
            m.cyl("RailStone", p[0], p[1], r0, z + a, z + b, r1=r1, n=26)
        m.cyl("Soil", p[0], p[1], .43, z + .50, z + .51, n=24, cap=True), put("BallC", p[0], p[1], z + .42, None, .56)


def small_door(G, s):
    """西山墙当中的小红门：两扇，上半玻璃，平雨篷，四级台阶。"""
    G.face("GlassDark", s - .55, s + .55, FZ, 3.0, -.13)
    for a, b, c_, d in ((-.55, -.47, FZ, 3.0), (.47, .55, FZ, 3.0), (-.55, .55, 2.92, 3.0), (-.55, .55, 2.45, 2.53), (-.035, .035, FZ, 2.45), (-.55, .55, FZ, FZ + .10), (-.55, .55, 1.25, 1.35)):
        G.box("DoorRed", s + a, s + b, -.15, -.05, c_, d, "b", .006)
    G.box("DoorRed", s - .47, s + .47, -.13, -.09, FZ + .1, 1.27, "b", .004)
    for u in (-.10, .10):
        m.tube("Alu", [G.pt(s + u, -.03, 1.40), G.pt(s + u, -.03, 1.62)], .012, 6)
    G.box("HistTrimL", s - 1.25, s + 1.25, 0, 1.20, 3.42, 3.50, "b", .008), G.box(TR, s - 1.32, s + 1.32, 0, 1.28, 3.50, 3.64, "b", .012)
    for u in (-1.0, 1.0):
        G.box(TR, s + u - .08, s + u + .08, 0, .85, 3.24, 3.42, "b", .01)
    for i in range(4):
        G.box("StepBeige", s - .95, s + .95, 0, .60 + .30 * (3 - i), -.1 if i == 0 else FZ * i / 4, .115 + (FZ - .115) * (i + 1) / 4, "bu", .012)


def roof():
    """红瓦四坡顶：一垄垄瓦、檐口线、正脊斜脊、排气帽。"""
    o = .75
    x0, x1, y0, y1 = X0 - o, X1 + o, Y0 - o, Y1 + o
    zc, xm = ZE + .12, (X0 + X1) / 2
    run = xm - x0
    A, B = np.array([xm, y0 + run, ZR + .1]), np.array([xm, y1 - run, ZR + .1])
    C = [np.array(q + (zc,), float) for q in ((x0, y0), (x0, y1), (x1, y1), (x1, y0))]
    F.box("HistTrimL", x0 + .05, x1 - .05, y0 + .05, y1 - .05, ZE - .02, ZE + .05, "", 0)
    for a, b, u, v in ((C[0], C[1], B, A), (C[1], C[2], B, B), (C[2], C[3], A, B), (C[3], C[0], A, A)):
        e, up = (b - a) / np.linalg.norm(b - a), None
        L = np.linalg.norm(b - a)
        t = np.array([(a, b, u), (a, u, v)] if not np.allclose(u, v) else [(a, b, u)])
        nr = np.cross(e, u - b)
        nr = nr / np.linalg.norm(nr) * np.sign(nr[2])
        m.tris("RoofTileRed", t, np.full(t.shape, nr), np.stack([(t - a) @ e, -np.linalg.norm((t - a) - ((t - a) @ e)[..., None] * e, axis=-1)], -1))
        h = np.cross(nr, e)
        h *= np.sign(h[2])
        S = np.linalg.norm(((u - a) - ((u - a) @ e) * e))
        n = int(L / .30)
        for i in range(n):                   # 每垄瓦：半圆的筒瓦，长短不齐
            s = (i + .5) * L / n
            top = S * min(1, s / run, (L - s) / run)
            if top < .35:
                continue
            p0, p1 = a + e * (s + rng.normal(0, .006)) - h * rng.uniform(.02, .07), a + e * s + h * top
            w = np.linspace(0, math.pi, 5)
            pos = np.stack([[p + e * .062 * math.cos(k) + nr * (.058 * math.sin(k) - .006) for k in w] for p in (p0, p1)])
            nn = np.stack([[e * math.cos(k) + nr * math.sin(k) for k in w]] * 2)
            m.grid("RoofTileRed" if rng.random() < .86 else "RoofTileRedD", pos, nn, np.stack([[(k * .06, 0) for k in w], [(k * .06, top) for k in w]]))
        m.tube("RoofTileRedD", [a - h * .02 + nr * .01, b - h * .02 + nr * .01], .07, 8)
        q = a + (b - a) * 0
        m.quad("WineFrame", a - [0, 0, .20], b - [0, 0, .20], b, a, np.cross([0, 0, 1], e) * (1 if np.cross([0, 0, 1], e) @ (a - (A + B) / 2) > 0 else -1))
    for p, q in ((A, B), (C[0], A), (C[3], A), (C[1], B), (C[2], B)):
        m.tube("RoofTileRedD", [p + [0, 0, .06], q + [0, 0, .06]], .13, 10)
    for y in np.arange(Y0 + 5, Y1 - 3, 7.3):      # 排气帽
        x = xm - rng.uniform(2.4, 3.2)
        z = ZR + .1 - (xm - x) * (ZR + .1 - zc) / run
        m.cyl("RoofTileRed", x, y, .20, z - .2, z + .40, n=14), m.cyl("Alu", x, y, .13, z + .4, z + .60, n=14)
        t = np.linspace(-.9, 1.3, 7)
        for t0, t1 in zip(t, t[1:]):
            m.cyl("Alu", x, y, .25 * math.cos(t0), z + .78 + .2 * math.sin(t0), z + .78 + .2 * math.sin(t1), r1=.25 * math.cos(t1), n=18)
        for a in np.arange(0, 6.28, .35):
            m.tube("SteelGrey", [(x + .255 * math.cos(k) * math.cos(a), y + .255 * math.cos(k) * math.sin(a), z + .78 + .205 * math.sin(k)) for k in t], .008, 4)


def ding(x, y):
    """「崇德尚学」铜方鼎（V0001:507）：口大底小的方斗，四角扉棱，夔龙带，乳钉，四条兽面腿，两只立耳；红花岗岩座，斜面嵌铭牌。"""
    F0 = Frame(m, (x, y), (0, 1), (-1, 0))        # along 朝东，out 朝南（正面）
    B, h0 = "Bronze", .86
    # 座：四面斜削的红花岗岩，前后斜面当中凹进去放铭牌
    W, D = 2.15, 1.75
    for sg, G, w, d in ((1, F0, W, D), (1, Frame(m, (x, y), (0, -1), (1, 0)), W, D), (1, Frame(m, (x, y), (1, 0), (0, 1)), D, W), (1, Frame(m, (x, y), (-1, 0), (0, -1)), D, W)):
        m.quad("GraniteRed", G.pt(-w, d, 0), G.pt(w, d, 0), G.pt(w - .06, d - .06, h0), G.pt(-w + .06, d - .06, h0), G.vec(0, 1, .07))
    m.quad("GraniteRed", *[F0.pt(a * (W - .06), b * (D - .06), h0) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], (0, 0, 1))
    F0.box("SlabWalk", -W - .5, W + .5, -D - .5, D + .5, 0, .10, "u", .012)
    for sg in (1, -1):
        G = F0 if sg > 0 else Frame(m, (x, y), (0, -1), (1, 0))
        m.quad(B, G.pt(-.46, D + .22, .10), G.pt(.46, D + .22, .10), G.pt(.40, D - .045, h0 - .02), G.pt(-.40, D - .045, h0 - .02), G.vec(0, 1, .35))
        for u in (-1, 1):
            t = np.array([[G.pt(u * .46, D + .22, .10), G.pt(u * .40, D - .045, h0 - .02), G.pt(u * .47, D - .01, .10)]])
            m.tris("GraniteRed", t, np.full((1, 3, 3), G.vec(u, 0, 0)), t[..., :2])
            m.tube(B, [G.pt(u * .44, D + .235, .12), G.pt(u * .385, D - .03, h0 - .04)], .018, 6)
        for i in range(9):           # 铭牌上一行行字，远看是细密的横道
            t = .16 + .72 * i / 9
            for j in range(11):
                s = (-.34 + .068 * j) * (1 - .12 * t)
                if rng.random() < .82:
                    p = np.array(G.pt(s, D + .22 - .265 * t + .004, .10 + (h0 - .12) * t))
                    e = np.array(G.pt(s, D + .22 - .265 * (t + .05) + .004, .10 + (h0 - .12) * (t + .05)))
                    w = np.array(G.vec(.019, 0, 0))
                    m.quad("BronzeL", p - w, p + w, e + w, e - w, G.vec(0, 1, .35))
    # 腿：上粗下细，带兽面和两道箍
    z1, z2, z3 = h0 + 1.32, h0 + 2.62, h0 + 2.80        # 斗底、斗口、口沿顶
    bx, by, tx, ty = 1.02, .74, 1.26, .94               # 斗底、斗口的半宽
    for a in (-1, 1):
        for b in (-1, 1):
            px, py = a * (bx - .16), b * (by - .14)
            p = F0.pt(px, py, 0)
            for z, zz, r, rr in ((h0, h0 + .10, .23, .20), (h0 + .10, h0 + .62, .185, .175), (h0 + .62, h0 + .70, .215, .215), (h0 + .70, h0 + .78, .18, .18), (h0 + .78, h0 + .86, .215, .215), (h0 + .86, z1 + .06, .20, .30)):
                m.cyl(B, p[0], p[1], r, z, zz, r1=rr, n=24, cap=True)
            for G, s in ((F0 if b > 0 else Frame(m, (x, y), (0, -1), (1, 0)), px * b), ):          # 兽面：眼睛、眉、鼻、獠牙
                o = by - .14 + .22
                for e in (-1, 1):
                    q = G.pt(s + e * .10, o + .02, z1 - .22)
                    ball(B, q, .045), m.tube(B, [G.pt(s + e * .02, o + .045, z1 - .12), G.pt(s + e * .12, o + .04, z1 - .08), G.pt(s + e * .22, o - .02, z1 - .13), G.pt(s + e * .24, o - .05, z1 - .22)], [.02, .03, .026, .01], 7)
                    m.tube(B, [G.pt(s + e * .04, o + .03, z1 - .36), G.pt(s + e * .14, o + .0, z1 - .40), G.pt(s + e * .17, o - .03, z1 - .30)], [.022, .024, .01], 7)
                m.tube(B, [G.pt(s, o + .05, z1 - .10), G.pt(s, o + .075, z1 - .30), G.pt(s, o + .02, z1 - .46)], [.02, .034, .014], 8)
    # 斗：四个斜面 + 花纹
    faces = ((F0, bx, tx, by, ty), (Frame(m, (x, y), (0, -1), (1, 0)), bx, tx, by, ty), (Frame(m, (x, y), (1, 0), (0, 1)), by, ty, bx, tx), (Frame(m, (x, y), (-1, 0), (0, -1)), by, ty, bx, tx))
    for k, (G, wb, wt, ob, ot) in enumerate(faces):
        def P(u, t, e=0.0):
            """u 从 -1 到 1 横着，t 从斗底 0 到斗口 1，e 往外鼓出多少。"""
            s = G.pt(u * (wb + (wt - wb) * t), ob + (ot - ob) * t + e, z1 + (z2 - z1) * t - e * .12)
            return np.array(s, float)
        N = np.array(G.vec(0, 1, -.15), float)
        m.quad(B, P(-1, 0), P(1, 0), P(1, 1), P(-1, 1), N)
        w = (wb + wt) / 2
        H = z2 - z1

        def strip(u0, u1, t0, t1, e):       # 凸出来的一条
            A = [P(u0, t0, e), P(u1, t0, e), P(u1, t1, e), P(u0, t1, e)]
            Z = [P(u0, t0), P(u1, t0), P(u1, t1), P(u0, t1)]
            m.quad(B, *A, N)
            cc = sum(A) / 4
            for i in range(4):
                j = (i + 1) % 4
                m.quad(B, Z[i], Z[j], A[j], A[i], (A[i] + A[j]) / 2 - cc)
        for r in ((-.96, .96, .965, .985, .025), (-.96, .96, .735, .755, .025), (-.96, -.945, .735, .985, .025), (.945, .96, .735, .985, .025)):
            strip(*r)
        # 夔龙带：两条相对的龙，卷尾张口，正中一颗圆珠
        c0 = P(0, .86, .012)
        cyl_along(B, c0, N, .115 if k < 2 else .085, .035)
        for e in (-1, 1):
            q = lambda s, v, g=.02: P(e * s / w, .86 + v / H, g)  # noqa: E731
            sc = w / 1.14
            body = [(.20, -.02), (.30, .055), (.42, .02), (.52, -.055), (.64, -.03), (.74, .05), (.86, .045), (.95, -.02), (.92, -.075), (.84, -.06), (.85, -.02)]
            m.tube(B, [q(s * sc, v) for s, v in smooth(body)], .024, 7)
            m.tube(B, [q(s * sc, v) for s, v in smooth([(.20, -.02), (.15, .05), (.22, .095), (.32, .09), (.38, .06)])], .017, 6)
            m.tube(B, [q(s * sc, v) for s, v in smooth([(.24, -.03), (.20, -.085), (.30, -.095), (.36, -.055)])], .015, 6)
            for s, v in ((.44, -.05), (.60, .055), (.78, -.025)):
                m.tube(B, [q(s * sc, v), q((s + .035) * sc, v - .045), q((s + .075) * sc, v - .035)], .013, 6)
            ball(B, q(.27 * sc, .035, .035), .020)
        # 乳钉：两边三列、下面三排（正面当中留给字牌）
        pit = .135
        nx = int(2 * w * .92 / pit)
        for j in range(5):
            t = .075 + j * .135
            hw = wb + (wt - wb) * t
            for i in range(nx + 1):
                s = -w * .92 + 2 * w * .92 * i / nx
                if k < 2 and j > 1 and abs(s) < .66:
                    continue
                if abs(s) < hw - .05:
                    ball(B, P(s / hw, t, .012), .043, N)
        if k < 2:
            u = .60
            for r in ((-u, u, .33, .352, .03), (-u, u, .678, .70, .03), (-u, -u + .02, .33, .70, .03), (u - .02, u, .33, .70, .03)):
                strip(*r)
            T = [P(-u + .04, .36, .012), P(u - .04, .36, .012), P(u - .04, .67, .012), P(-u + .04, .67, .012)]
            m.quad("SignDing", *T, N, [(0, 1), (1, 1), (1, 0), (0, 0)])
        for sg in (-1, 1):                  # 四角的扉棱：一节一节的
            for j in range(5):
                t0, t1 = .02 + j * .196, .02 + j * .196 + .178
                a0, a1 = P(sg, t0), P(sg, t1)
                o = np.array(G.vec(sg * .16, .16, 0), float)
                s_ = np.array(G.vec(.03, -.03 * sg, 0), float) * .7
                Q = [a0 - s_, a0 + s_, a1 + s_, a1 - s_]
                R = [v + o for v in Q]
                m.quad(B, R[0], R[1], R[2], R[3], o)
                cc = sum(Q + R) / 8
                for i in range(4):
                    jn = (i + 1) % 4
                    m.quad(B, Q[i], Q[jn], R[jn], R[i], (Q[i] + Q[jn] + R[i] + R[jn]) / 4 - cc)
    F0.box(B, -bx, bx, -by, by, z1 - .05, z1 + .01, "", .02)
    for a0, a1, b0, b1 in ((-tx - .12, tx + .12, ty - .10, ty + .12), (-tx - .12, tx + .12, -ty - .12, -ty + .10), (-tx - .12, -tx + .10, -ty, ty), (tx - .10, tx + .12, -ty, ty)):
        F0.box(B, a0, a1, b0, b1, z2, z3, "", .02)
    F0.box("Dark", -tx + .13, tx - .13, -ty + .11, ty - .11, z2 - .5, z2 - .49, "u", 0)
    for sg in (-1, 1):                       # 立耳：拱形，中间有洞，边上一圈小疙瘩
        s0 = sg * (tx + .0)
        t = np.linspace(0, math.pi, 17)
        out = np.array([(-.34, 0)] + [(.34 * -math.cos(v), .34 + .30 * math.sin(v)) for v in t] + [(.34, 0)])
        inn = np.array([(-.15, 0)] + [(.15 * -math.cos(v), .34 + .13 * math.sin(v)) for v in t] + [(.15, 0)])
        for e, nn in ((-.07, -1), (.07, 1)):
            pos = np.stack([[F0.pt(s0 + e, u, z3 + v) for u, v in r] for r in (inn, out)])
            m.grid(B, pos, np.full(pos.shape, F0.vec(nn, 0, 0), float), np.zeros(pos.shape[:2] + (2,)))
        for r, d in ((out, 1), (inn, -1)):
            pos = np.stack([[F0.pt(s0 + e, u, z3 + v) for u, v in r] for e in (-.07, .07)])
            nr = np.array([F0.vec(0, d * u / .34, d * max(v - .3, .01) / .34) for u, v in r])
            m.grid(B, pos, np.stack([nr, nr]), np.zeros(pos.shape[:2] + (2,)))
        for v in t[1::2]:
            for e in (-.075, .075):
                ball(B, F0.pt(s0 + e, -.245 * math.cos(v), z3 + .34 + .215 * math.sin(v)), .024)


def smooth(p, n=5):
    p = np.array(p, float)
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(q) - 2):
        for t in np.arange(n) / n:
            a, b, c_, d = q[i - 1:i + 3]
            out.append(.5 * (2 * b + (c_ - a) * t + (2 * a - 5 * b + 4 * c_ - d) * t * t + (3 * b - a - 3 * c_ + d) * t ** 3))
    return np.array(out + [p[-1]])


def ball(mat, p, r, n=None):
    """小圆球；给了 n 就只做朝外的半个。"""
    ax = np.array(n if n is not None else (0, 0, 1), float)
    ax /= np.linalg.norm(ax)
    a = np.cross(ax, (0, 0, 1) if abs(ax[2]) < .9 else (1, 0, 0))
    a /= np.linalg.norm(a)
    b = np.cross(ax, a)
    T, U = np.linspace(0 if n is not None else -math.pi / 2, math.pi / 2, 4 if n is not None else 7), np.linspace(0, 2 * math.pi, 11)
    N = np.array([[math.cos(t) * (math.cos(u) * a + math.sin(u) * b) + math.sin(t) * ax for u in U] for t in T])
    m.grid(mat, np.asarray(p, float) + N * r, N, np.zeros((len(T), 11, 2)))


def cyl_along(mat, p, n, r, h):
    n = n / np.linalg.norm(n)
    a = np.cross(n, (0, 0, 1))
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    t = np.linspace(0, 2 * math.pi, 25)
    R = np.array([math.cos(v) * a + math.sin(v) * b for v in t])
    m.grid(mat, np.stack([p + R * r, p + R * r + n * h]), np.stack([R, R]), np.zeros((2, 25, 2)))
    k = np.stack([np.stack([p + n * h, p + n * h + R[i] * r, p + n * h + R[i + 1] * r]) for i in range(24)])
    m.tris(mat, k, np.full(k.shape, n), np.zeros((24, 3, 2)))


def yard():
    """方鼎、散水、说明牌、墙根的草。铺地和花坛在 lotus.py。"""
    ding(366.0, 111.0)
    for a0, a1, b0, b1 in ((X0 - .8, X0, Y0, 106.9), (X0 - .8, X0, 115.1, Y1 + .8), (X1, X1 + .8, 105.8, 106.9), (X1, X1 + .8, 115.1, 116.2), (X0, X1, Y1, Y1 + .8)):
        F.box("OldConcrete", a0, a1, b0, b1, -.1, .128, "u", .008)
    G = Frame(m, (373.4, 89.4), np.array([.35, .94]), np.array([-.94, .35]))      # 西南角的说明牌：棕红座，斜面牌
    G.box("DoorRed", -.55, .55, -.22, .22, .10, .62, "u", .02)
    q = [G.pt(-.62, .30, .64), G.pt(.62, .30, .64), G.pt(.62, -.22, 1.32), G.pt(-.62, -.22, 1.32)]
    m.quad("DoorRed", *q, G.vec(0, .8, .6)), m.quad("DoorRed", *[np.array(v) - np.array(G.vec(0, .045, .035)) for v in q], G.vec(0, -.8, -.6))
    k = [np.array(v) * [1, 1, 1] + np.array(G.vec(0, .004, .003)) for v in (G.pt(-.55, .245, .71), G.pt(.55, .245, .71), G.pt(.55, -.175, 1.26), G.pt(-.55, -.175, 1.26))]
    m.quad("CampusMap", *k, G.vec(0, .8, .6), [(0, 1), (1, 1), (1, 0), (0, 0)])
    for u, v in ((-.62, .62),):
        for x in (u, v):
            m.tris("DoorRed", np.array([[G.pt(x, .30, .64), G.pt(x, -.22, 1.32), G.pt(x, -.22, .60)]]), np.full((1, 3, 3), G.vec(1 if x > 0 else -1, 0, 0), float), np.zeros((1, 3, 2)))
    for _ in range(46):
        y = rng.uniform(Y0, Y1)
        put(str(rng.choice(["WeedA", "GrassC", "WeedB"])), X0 - rng.uniform(.02, .12) if rng.random() < .6 else X1 + rng.uniform(.02, .12), y, .10, None, rng.uniform(.2, .55))


if __name__ == "__main__":
    side((X0, Y0), (X0, Y1), 11, 5)
    side((X1, Y1), (X1, Y0), 11, 5), side((X0, Y1), (X1, Y1), 3, plain=True), side((X1, Y0), (X0, Y0), 3, 1, gate=True)
    roof(), yard()
    nt.dump(ROOT / "generated" / "instances_History.json", INST, 505, None)
    a, (ox, oy) = math.radians(3), c.to_world([(500, 1524)])[0]
    (ROOT / "generated" / "lamps_History.json").write_text(json.dumps([[float(ox + (x * math.cos(a) - y * math.sin(a)) * 100), float(oy + (x * math.sin(a) + y * math.cos(a)) * 100), z * 100, r * 100, k] for x, y, z, r, k in LAMPS]))
    m.save(ROOT / "generated" / "meshes" / "SM_History.glb")
    print("校史馆", m.count(), sorted(m.d), {k: len(v) for k, v in INST.items()})
