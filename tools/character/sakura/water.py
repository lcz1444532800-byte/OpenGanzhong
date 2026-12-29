"""游泳和坐船：没有动捕，按关键姿势算。swim() 蛙泳；boat('Row'|'SitA'|'SitB') 划桨和两种坐姿（和 tools/gen/row.py 用同一条桨的公式，手和桨柄对得上）。"""
import sys
import types

import numpy as np

import flow
import rig
from kit import smooth, unit
from moves import Clip
from rig import HIP, IX, KNEE, NAMES, NS, POS, SW, U

ROOT = rig.GEN.parents[1]
rx = lambda d: np.array([[1, 0, 0], [0, np.cos(np.radians(d)), -np.sin(np.radians(d))], [0, np.sin(np.radians(d)), np.cos(np.radians(d))]])


def _row():
    """借用 tools/gen/row.py 的坐姿算法，换成她的骨架。"""
    s = types.ModuleType('rig')
    s.BONES, s.POS, s.U, s.orient, s.GEN = rig.BONES, rig.POS, U / 100, rig.orient, rig.GEN
    old = sys.modules.get('rig')
    sys.modules['rig'] = s
    sys.path.insert(0, str(ROOT / 'tools' / 'gen'))
    try:
        import row
    finally:
        sys.modules['rig'] = old
        sys.path.pop(0)
    row.hipz = 11.6
    return row


def drape(c, edge):
    """坐着时裙子铺成什么样：前面顺着大腿铺到膝盖外再垂下，两边搭过腿落在坐板上，后面铺在坐板上、过了板边往下垂。u。"""
    L = np.linalg.norm(np.diff(flow.S0, axis=1), axis=2)
    out = np.zeros((c.F, NS, 4, 3))
    for f in range(c.F):
        J = lambda n: c.T[f, IX[n]]
        pin = (flow.S0[:, 0] - POS[IX['pelvis']]) @ c.G[f, IX['pelvis']].T + J('pelvis')
        for j in range(NS):
            th = np.radians(j * 360 / NS)
            sx, cz = np.sin(th), np.cos(th)
            s = 'l' if sx >= 0 else 'r'
            sg = 1 if sx >= 0 else -1
            a, b = J(f'thigh_{s}'), J(f'calf_{s}')
            d = unit(b - a)
            n = np.linalg.norm(b - a)
            wave = np.sin(j * 2.4)
            X = [pin[j]]
            for i in range(3):
                t = L[j, :i + 1].sum()
                if cz > -.3:                                                              # 前面和两侧：贴着大腿走
                    k = np.clip((cz + .3) / 1.3, 0, 1)                                    # 1 正前，0 侧后
                    u = np.clip((pin[j] - a) @ d, 0, 60) + t * (.45 + .53 * k)
                    over = max(u - n - 12, 0)
                    u = min(u, n + 12 + over * .35)
                    x = abs(a[0] + d[0] * u) * smooth(0, .5, abs(sx)) + (1 - k) * t * .62 + abs(sx) * 26 * (i + 1) / 3
                    h = (56 + 4 * wave) * (1 - .45 * (1 - k)) - over * .95 - (1 - k) * t * .30
                    p = np.array([sg * x, (a + d * u)[1] + h, (a + d * u)[2]])
                else:
                    r = t * .92
                    p = pin[j] + np.array([sx * r * .8, -t * .75, cz * r])
                p[1] = max(p[1], (7 + 3 * wave) if p[2] > edge else 7 - (edge - p[2]) * 1.5)
                X.append(X[-1] + unit(p - X[-1]) * L[j, i])
            out[f, j] = X
    return out


def boat(kind):
    row = _row()
    F = [q for q in row.poses(kind)]
    G = np.stack([[SW @ D[n] @ SW for n in NAMES] for D, P in F])
    T = np.stack([[P[n][[0, 2, 1]] / U for n in NAMES] for D, P in F])
    z = np.zeros(len(F))
    c = Clip('Boat' + kind, G, T, np.zeros((len(F), 3)), z, z, True)
    c.ride()
    edge = (-6.5 if kind == 'Row' else -15.) / U
    flow.simulate(c, sit=drape(c, edge), seat=(0., edge), wind=.7)
    return c


# 直立时的方向（左边一侧；右边 x 取反；x 左、y 前、z 上）：上臂、前臂
KEYS = [(.00, (.16, .20, 1), (.02, .10, 1)),
        (.14, (.45, .22, .9), (.40, .20, .9)),
        (.32, (.95, .30, .35), (.62, .62, .35)),
        (.46, (.70, .55, -.30), (-.35, .85, .55)),
        (.60, (.30, .85, .35), (-.12, .45, 1)),
        (.72, (.18, .50, .95), (-.02, .20, 1)),
        (.84, (.16, .22, 1), (.02, .10, 1)),
        (1.0, (.16, .20, 1), (.02, .10, 1))]


def at(t, i):
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator([k[0] for k in KEYS], np.array([k[i] for k in KEYS], float))(t)


def swim(N=54, tilt=74., height=112.):
    """手划蛙泳、两腿并拢打水，一圈。身子前倾 tilt 度（头朝前），骨盆离脚底基准 height 厘米。"""
    F = N + 1
    t = np.arange(F) / N
    G, T = np.tile(np.eye(3), (F, len(NAMES), 1, 1)), np.zeros((F, len(NAMES), 3))
    w = 2 * np.pi
    B = np.stack([rx(tilt - 8 * np.sin(w * (q - .22))) for q in t])
    w = 2 * np.pi
    dirs = {b: at(t, i)[:, [0, 2, 1]] for i, b in ((1, 'upperarm'), (2, 'lowerarm'))}
    for b, bend in (('thigh', 0.), ('calf', 1.)):                                             # 两腿并着，交替打水
        ph = {'l': 0., 'r': np.pi}
        dirs[b] = {q: np.stack([0 * t + .02, 0 * t - 1, .20 * np.sin(2 * w * t + ph[q]) * (1 - .3 * bend) - bend * (.24 + .18 * np.sin(2 * w * t + ph[q] - 1.1))], 1) for q in 'lr'}
    nx = dict(upperarm='lowerarm', lowerarm='hand', thigh='calf', calf='foot')
    for n, p in zip(NAMES, rig.PAR):
        i, b, s = IX[n], n[:-2], n[-1]
        if n.startswith(('root', 'ik_')):
            continue
        if n == 'pelvis':
            G[:, i] = B
        elif n in ('neck_01', 'neck_02', 'head'):
            k = {'neck_01': 18, 'neck_02': 36, 'head': 54}[n]
            G[:, i] = B @ rx(-k)
        elif n.startswith('spine'):
            G[:, i] = B @ rx(-2.4 * int(n[-1]))
        elif b in nx:
            sg = np.array([1 if s == 'l' else -1, 1, 1])
            r = POS[IX[f'{nx[b]}_{s}']] - POS[i]
            d = unit((dirs[b][s] if isinstance(dirs[b], dict) else dirs[b]) * sg)
            G[:, i] = B @ rig.minrot(np.broadcast_to(r, d.shape), d)
        elif b == 'foot':
            G[:, i] = G[:, IX[f'calf_{s}']] @ rx(46)
        else:
            G[:, i] = G[:, p]
    T[:, IX['pelvis']] = np.stack([0 * t, height / U + 14 * np.sin(w * (t - .22)), -28 + 20 * np.sin(w * (t - .30))], 1)
    c = Clip('Swim', G, T, np.zeros((F, 3)), 0 * t, 0 * t, True)
    c.body()
    c.ride()
    # 水把裙子压拢，贴着腿往后拖，从身后看不散开
    S = flow.S0.copy()
    L = np.linalg.norm(np.diff(S, axis=1), axis=2)
    for i, (kx, kz) in enumerate(((.80, .66), (.52, .38), (.40, .30))):
        q = S[:, i + 1] * (kx, 1, kz) - (0, 90. * (i + 1), 0)
        S[:, i + 1] = S[:, i] + unit(q - S[:, i]) * L[:, i:i + 1]
    j = IX['pelvis']
    sit = np.einsum('fij,nkj->fnki', G[:, j], S - POS[j]) + T[:, j][:, None, None]
    flow.simulate(c, sit=sit, air=np.array([0, 0, -150.]) / U, drag=3., grav=.12, wind=.6, ring_k=.04)
    return c
