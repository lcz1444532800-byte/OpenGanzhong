"""骨架和蒙皮权重，导出 generated/sakura/SK_Sakura.glb。身上的骨头和虚幻假人同名；裙子 16 列×3 节、头发 7 列×5 节、飘带、发饰坠子另加。
模型坐标：x 她左手边、y 上、z 前，1 u = 0.17 厘米；虚幻坐标 = (x, z, y)。python rig.py 导出。"""
import json
import pickle
import struct
import sys

import numpy as np

import dress
import figure as FG
import tress
from kit import GEN, Mesh, compact, smooth

U = .170                                                           # 厘米 / u
HY = lambda r: 1006. - np.asarray(r, float)
SHO, ELB, WRI = np.array([62., 787, -2]), FG.ELB, FG.WRI
HIP, KNEE, ANK, BALL = np.array([31., 505, -4]), FG.KNEE, FG.ANKLE, np.array([52., 15, 34])
SPINE = [('pelvis', (0, 535, -5)), ('spine_01', (0, 572, -5)), ('spine_02', (0, 618, -2)), ('spine_03', (0, 662, 1)), ('spine_04', (0, 706, 0)), ('spine_05', (0, 752, -6)), ('neck_01', (0, 806, -5)), ('neck_02', (0, 832, -5)), ('head', (0, 856, -8))]
NS, SKY = 16, (640., 546., 452., 352.)                             # 裙子：每列三节的上端高度，最后一个是下摆
HAZ, HLY = (66., 100., 138., 180., 222., 260., 294.), (846., 804., 758., 710., 660., 606.)
HLO = (846., 766., 680., 592., 500., 402.)                         # 长发时的分节，权重按它换算
RIB = [(-150., 470, 92), (-206., 385, 116), (-196., 318, 140)]                                      # 飘带垂下来那段


def skirt_pt(th, y):
    """裙子表面：绕身子的角度（0 正前，朝她左手为正）、高度。"""
    row = 1006. - np.asarray(y, float)
    a = dress.rad(row)
    t = np.radians(th)
    return np.stack(np.broadcast_arrays(a * np.sin(t), y, dress.ZC + a * dress.DP(row) * np.cos(t)), -1)


def hair_pt(az, y):
    return tress.shell(np.asarray(az, float), np.asarray(y, float))[0]


def skeleton():
    b = [('root', None, (0, 0, 0))]
    b += [(n, 'root' if i == 0 else SPINE[i - 1][0], p) for i, (n, p) in enumerate(SPINE)]
    fj = FG.finger_joints()
    for s, k in (('l', 1), ('r', -1)):
        m = lambda p: tuple(np.array(p, float) * (k, 1, 1))
        b += [(f'clavicle_{s}', 'spine_05', m((8, 788, 4))), (f'upperarm_{s}', f'clavicle_{s}', m(SHO)), (f'lowerarm_{s}', f'upperarm_{s}', m(ELB)), (f'hand_{s}', f'lowerarm_{s}', m(WRI))]
        for f in ('thumb', 'index', 'middle', 'ring', 'pinky'):
            for i in range(3):
                b.append((f'{f}_0{i + 1}_{s}', f'hand_{s}' if i == 0 else f'{f}_0{i}_{s}', m(fj[f][i])))
        b += [(f'thigh_{s}', 'pelvis', m(HIP)), (f'calf_{s}', f'thigh_{s}', m(KNEE)), (f'foot_{s}', f'calf_{s}', m(ANK)), (f'ball_{s}', f'foot_{s}', m(BALL))]
    P = {n: np.array(p, float) for n, _, p in b}
    b += [('ik_foot_root', 'root', (0, 0, 0)), ('ik_foot_l', 'ik_foot_root', tuple(P['foot_l'])), ('ik_foot_r', 'ik_foot_root', tuple(P['foot_r'])),
          ('ik_hand_root', 'root', (0, 0, 0)), ('ik_hand_gun', 'ik_hand_root', tuple(P['hand_r'])), ('ik_hand_l', 'ik_hand_gun', tuple(P['hand_l'])), ('ik_hand_r', 'ik_hand_gun', tuple(P['hand_r']))]
    for j in range(NS):
        for i in range(3):
            b.append((f'skirt_{j:02d}_{i + 1}', 'pelvis' if i == 0 else f'skirt_{j:02d}_{i}', tuple(skirt_pt(j * 360 / NS, SKY[i]))))
    for j, a in enumerate(HAZ):
        for i in range(5):
            b.append((f'hair_{j}_{i + 1}', 'head' if i == 0 else f'hair_{j}_{i}', tuple(hair_pt(a if a <= 180 else a - 360, HLY[i]))))
    b += [('ribbon_1', f'skirt_{NS - 2:02d}_2', RIB[0]), ('ribbon_2', 'ribbon_1', RIB[1]), ('ribbon_3', 'ribbon_2', RIB[2]), ('dangle', 'head', (-85, 908, 12))]
    return b


BONES = skeleton()
NAMES = [n for n, _, _ in BONES]
IX = {n: i for i, n in enumerate(NAMES)}
PAR = np.array([-1 if p is None else IX[p] for _, p, _ in BONES])
POS = np.array([p for _, _, p in BONES], float)
SW = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], float)            # 模型 ↔ 虚幻：交换 y、z
MOC = GEN / 'mocap'


def q2m(q):
    """四元数 (x,y,z,w) → 矩阵，可成批。"""
    x, y, z, w = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(np.shape(q)[:-1] + (3, 3))


def m2q(m):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(np.reshape(m, (-1, 3, 3))).as_quat().reshape(np.shape(m)[:-2] + (4,))


def minrot(a, b):
    """把方向 a 转到方向 b 的最小旋转，可成批。"""
    a, b = a / np.linalg.norm(a, axis=-1, keepdims=True), b / np.linalg.norm(b, axis=-1, keepdims=True)
    v, c = np.cross(a, b), (a * b).sum(-1)
    k = np.zeros(v.shape[:-1] + (3, 3))
    k[..., 0, 1], k[..., 0, 2], k[..., 1, 0], k[..., 1, 2], k[..., 2, 0], k[..., 2, 1] = -v[..., 2], v[..., 1], v[..., 2], -v[..., 0], -v[..., 1], v[..., 0]
    return np.eye(3) + k + k @ k / (1 + c + 1e-9)[..., None, None]


def source():
    """假人的参考姿势（虚幻坐标、厘米）：{骨头: (位置, 旋转矩阵)}。"""
    r = np.fromfile(MOC / '_ref.bin', 'f4').reshape(-1, 7).astype(float)
    return {n: (r[i, :3], q2m(r[i, 3:])) for i, n in enumerate(json.load(open(MOC / '_info.json'))['bones'])}


TIP = {'spine_05': 'neck_01', 'neck_01': 'neck_02', 'neck_02': 'head', **{f'hand_{s}': f'middle_01_{s}' for s in 'lr'}}


def child(n):
    return TIP.get(n) or next((m for m, p, _ in BONES if p == n and not m.startswith(('skirt', 'hair', 'dangle', 'ribbon', 'clavicle', 'thigh'))), None)


def orient():
    """每根骨头的朝向（虚幻坐标）：照假人的轴，按她自己的骨头方向转过去，这样动作里的朝向可以直接用。"""
    ref = source()
    P = POS[:, [0, 2, 1]]
    D, out = {}, []
    for i, (n, p, _) in enumerate(BONES):
        if n.startswith(('skirt', 'hair', 'ribbon', 'dangle')):
            c = child(n)
            if n.startswith('hair_') and n.endswith('_5'):
                e = hair_pt(HAZ[int(n[5])] - (360 if HAZ[int(n[5])] > 180 else 0), HLY[5])[[0, 2, 1]]
            elif n.startswith('skirt') and n.endswith('_3'):
                e = skirt_pt(int(n[6:8]) * 360 / NS, SKY[3])[[0, 2, 1]]
            elif c:
                e = P[IX[c]]
            else:
                e = P[i] + (0, 0, -40)
            d = e - P[i]
            d = d / np.linalg.norm(d)
            o = np.array([P[i][0], P[i][1] - 3, 0.]) + 1e-6
            o = o - d * (o @ d)
            o /= np.linalg.norm(o)
            out.append(np.stack([d, o, np.cross(d, o)], 1))
            continue
        if n not in ref:
            b = n.replace('ik_', '').replace('gun', 'r')
            out.append(out[IX[b]] if b in IX else np.eye(3))
            D[n] = np.eye(3)
            continue
        c = child(n)
        D[n] = np.eye(3) if n == 'root' else minrot(ref[c][0] - ref[n][0], P[IX[c]] - P[i]) if c and c in ref else D[p]
        out.append(D[n] @ ref[n][1])
    return np.stack(out)


# ------------------------------------------------ 权重
class W:
    def __init__(self, n):
        self.w = np.zeros((n, len(BONES)))

    def chain(self, names, t, k=1.):
        """t：每个点在骨头序列里的连续位置（0 = 第一根），相邻两根线性混合。"""
        t = np.clip(t, 0, len(names) - 1)
        i = np.minimum(t.astype(int), len(names) - 2)
        f = t - i
        for j, n in enumerate(names):
            self.w[:, IX[n]] += k * (np.where(i == j, 1 - f, 0) + np.where(i == j - 1, f, 0))
        return self


# 高度 → 脊椎序号
SPY = [856, 832, 806, 780, 740, 706, 684, 662, 640, 610, 580]
SPI = [0, 0, 1, 2, 2.6, 3.1, 3.8, 4.4, 5.0, 6.0, 7.0]
SPN = ['neck_02', 'neck_01', 'spine_05', 'spine_04', 'spine_03', 'spine_02', 'spine_01', 'pelvis']
torso = lambda w, y, k=1.: w.chain(SPN, np.interp(-y, [-a for a in SPY], SPI), k)


def skirt_w(P):
    """绕身子的角度 × 高度，双向混合。"""
    row = 1006 - P[:, 1]
    th = np.degrees(np.arctan2(P[:, 0], (P[:, 2] - dress.ZC) / dress.DP(row))) % 360
    j = th / (360 / NS)
    j0 = np.floor(j).astype(int)
    f = j - j0
    f = f * f * (3 - 2 * f)
    w = W(len(P))
    t = np.interp(-P[:, 1], [-660, -632, -575, -520, -480, -425], [0, 1, 1, 2, 2, 3])
    for q in range(NS):
        k = np.where(j0 % NS == q, 1 - f, 0) + np.where((j0 + 1) % NS == q, f, 0)
        if k.any():
            w.chain(['pelvis'] + [f'skirt_{q:02d}_{i}' for i in (1, 2, 3)], t, k)
    return w


def hair_w(P):
    a = np.degrees(np.arctan2(P[:, 0], P[:, 2] - tress.ZS(np.clip(P[:, 1], 385, 995)))) % 360
    w = W(len(P))
    k = np.stack([np.interp(a, HAZ, np.eye(7)[j]) for j in range(7)])
    hy = np.array([875, 838, 790, 745, 703, 658, 615, 570, 525, 478, 435.])
    hy = np.where(hy > HLY[0], hy, np.interp(hy, HLO[::-1], HLY[::-1]))
    t = np.interp(-P[:, 1], -hy, [0, .7, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5])
    for j in range(7):
        w.chain(['head'] + [f'hair_{j}_{i}' for i in range(1, 6)], t, k[j])
    return w


def arm_w(P, k, hand=False):
    """一只胳膊（k=1 左）：沿肩→肘→腕投影。"""
    s = 'l' if k > 0 else 'r'
    Q = P * (k, 1, 1)
    d1, d2 = ELB - SHO, WRI - ELB
    l1, l2 = np.linalg.norm(d1), np.linalg.norm(d2)
    mid = d1 / l1 + d2 / l2
    c = (Q - ELB) @ (mid / np.linalg.norm(mid))                                                  # 离肘的远近
    t = smooth(-15, 15, c) + smooth(l2 - 22, l2 + 6, (Q - ELB) @ (d2 / l2)) * (1. if hand else .45)
    return W(len(P)).chain([f'upperarm_{s}', f'lowerarm_{s}', f'hand_{s}'], t)


def hand_w(P, k):
    s = 'l' if k > 0 else 'r'
    Q = P * (k, 1, 1)
    fj = {f: np.array(p) for f, p in FG.finger_joints().items()}
    D, names = [], []
    for f, j in fj.items():
        for i in range(3):
            d = j[i + 1] - j[i]
            t = np.clip(((Q - j[i]) @ d) / (d @ d), 0, 1)
            D.append(np.linalg.norm(Q - j[i] - t[:, None] * d, axis=1))
            names.append(f'{f}_0{i + 1}_{s}')
    D = np.array(D)
    own = np.argmin(D, 0) // 3
    a = np.exp(-(D - D.min(0)) / 1.1) * (np.arange(15)[:, None] // 3 == own)
    a /= a.sum(0)
    fs = list(fj)
    base, axis = np.stack([fj[f][0] for f in fs]), np.stack([fj[f][1] - fj[f][0] for f in fs])
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    along = ((Q - base[own]) * axis[own]).sum(1)
    fin = smooth(-3.5, 4.5, along)
    w = arm_w(P, k, True)
    w.w *= (1 - fin)[:, None]
    for i, n in enumerate(names):
        w.w[:, IX[n]] += a[i] * fin
    return w


def weights(m):
    P, n = m.P, len(m.P)
    x, y, z = P.T
    ax, side = np.abs(x), [(k, (x >= 0) if k > 0 else (x < 0)) for k in (1, -1)]
    pt = m.part
    w = W(n)
    if pt in ('Hairpin', 'Bang') or (pt == 'Head' and m.mat == 'Lash'):
        w.w[:, IX['head']] = 1
    elif pt == 'Dangle':
        t = smooth(912, 902, y)
        w.w[:, IX['dangle']], w.w[:, IX['head']] = t, 1 - t
    elif pt == 'Head':                                             # 分界面前低后高：下巴、嘴全跟头，后颈跟脖子（这里正负号写反过，一转头嘴就歪）
        w.chain(['head', 'neck_02', 'neck_01', 'spine_05'], np.interp(-(y + (z + 8) * .42), [-862, -846, -826, -808, -792], [0, .4, 1.2, 2, 3]))
    elif pt == 'Collar':
        torso(w, y - z * .1)
    elif pt in ('Chest', 'Bow') or (pt == 'Waist' and m.mat in ('BodT', 'Sky')):
        torso(w, y)
        if pt == 'Chest':
            for k, on in side:
                s = 'l' if k > 0 else 'r'
                c = smooth(18, 58, ax) * smooth(735, 785, y) * .55 * on
                a = smooth(50, 64, ax) * smooth(745, 785, y) * .30 * on
                w.w *= (1 - c - a)[:, None]
                w.w[:, IX[f'clavicle_{s}']] += c
                w.w[:, IX[f'upperarm_{s}']] += a
    elif pt in ('Waist', 'Pelvis'):                                 # 腰带、结、蝴蝶
        torso(w, y)
    elif pt == 'Bloomer':
        for k, on in side:
            s = 'l' if k > 0 else 'r'
            t = np.interp(-y, [-545, -500, -440, -385], [0, .3, 1, 1])
            w.w[:, IX[f'thigh_{s}']] += t * on
            w.w[:, IX['pelvis']] += (1 - t) * on
    elif pt == 'Skirt':
        w = skirt_w(P)
    elif pt == 'Ribbon':
        w = skirt_w(P)
        t = np.interp(-y, [-490, -440, -400, -370, -335, -300], [0, 1, 1.5, 2, 2.6, 3]) * smooth(-120, -150, x)
        k = np.clip(t, 0, 1)
        r = W(n).chain(['ribbon_1', 'ribbon_2', 'ribbon_3'], t - 1)
        w.w = w.w * (1 - k)[:, None] + r.w * k[:, None]
    elif pt == 'Hair':
        w = hair_w(P)
    elif pt in ('UpperArm', 'LowerArm', 'Cuff'):
        for k, on in side:
            s = 'l' if k > 0 else 'r'
            q = arm_w(P, k)
            if pt == 'UpperArm':
                c = smooth(84, 58, ax) * smooth(752, 790, y) * .6
                b = smooth(70, 56, ax) * .4
                q.w *= (1 - c - b)[:, None]
                q.w[:, IX[f'clavicle_{s}']] += c
                q.w[:, IX['spine_05']] += b
            w.w += q.w * on[:, None]
    elif pt == 'Hand':
        for k, on in side:
            w.w += hand_w(P, k).w * on[:, None]
    elif pt == 'Leg':
        for k, on in side:
            s = 'l' if k > 0 else 'r'
            c = np.interp(-y, [-500, -430, -336, -306, -276, -110, -70], [.4, 1, 1, 1.5, 2, 2, 3])
            w.w += W(n).chain(['pelvis', f'thigh_{s}', f'calf_{s}', f'foot_{s}'], c).w * on[:, None]
    elif pt == 'Foot':
        for k, on in side:
            s = 'l' if k > 0 else 'r'
            w.w += W(n).chain([f'foot_{s}', f'ball_{s}'], smooth(22, 46, z)).w * on[:, None]
    else:
        raise KeyError((pt, m.mat))
    bad = w.w.sum(1) < 1e-6
    assert not bad.any(), (pt, m.mat, bad.sum())
    k = np.argsort(-w.w, 1)[:, :4]
    v = np.take_along_axis(w.w, k, 1)
    return k, v / v.sum(1, keepdims=True)


# ------------------------------------------------ 摆姿势：G = 每根骨头 (旋转, 位置)，模型坐标
def fk(L, root=(0, 0, 0)):
    """L：每根骨头相对静止姿势、在父骨头坐标里的旋转 (骨头数,3,3)。返回世界旋转和位置。"""
    R, T = np.zeros((len(BONES), 3, 3)), np.zeros((len(BONES), 3))
    for i, p in enumerate(PAR):
        if p < 0:
            R[i], T[i] = L[i], POS[i] + root
        else:
            R[i], T[i] = R[p] @ L[i], T[p] + R[p] @ (POS[i] - POS[p])
    return R, T


def skin(ms, ws, R, T):
    out = []
    for m, (k, v) in zip(ms, ws):
        M = np.einsum('na,naij->nij', v, R[k])
        o = T[k] - np.einsum('naij,naj->nai', R[k], POS[k])
        P = np.einsum('nij,nj->ni', M, m.P) + np.einsum('na,nai->ni', v, o)
        N = np.einsum('nij,nj->ni', M, m.N)
        q = Mesh.__new__(Mesh)
        q.__dict__.update(m.__dict__)
        q.P, q.N = P, N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-9)
        out.append(q)
    return out


def load(slim=None):
    ms, tex = pickle.load(open(GEN / 'pk_all.pkl', 'rb'))
    ms = [m for m in ms if m.part in slim] if slim else ms
    return ms, tex, [weights(m) for m in ms]
