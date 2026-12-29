"""动作：把动作包里真人动捕的走跑跳，逐帧重做到她身上。
身子按「和站立时差多少」转，她自己的挺拔站姿不变；腿用脚底落点反算，脚踩实、步子收窄；手臂绕开裙摆。
坐标都是模型坐标（u，y 朝上，z 朝前）。"""
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Ro

import dress
import rig
from kit import smooth, unit
from rig import ANK, BALL, HIP, IX, KNEE, MOC, NAMES, PAR, POS, SW, U

INFO = json.load(open(MOC / '_info.json'))
SB = {n: i for i, n in enumerate(INFO['bones'])}
FPS = 30
TORSO = ('pelvis', 'spine_01', 'spine_02', 'spine_03', 'spine_04', 'spine_05', 'neck_01', 'neck_02', 'head')
S = np.linalg.norm(HIP - KNEE) + np.linalg.norm(KNEE - ANK)
tr = lambda m: np.swapaxes(m, -1, -2)
yaw_m = lambda a: Ro.from_euler('y', np.reshape(a, (-1, 1))).as_matrix().reshape(np.shape(a) + (3, 3))
rv = lambda v: Ro.from_rotvec(np.reshape(v, (-1, 3))).as_matrix().reshape(np.shape(v) + (3,))


def raw(n):
    """→ (位置 u, 旋转)，(帧, 骨头, …)，模型坐标。"""
    a = np.fromfile(MOC / f'{n}.bin', 'f4').reshape(-1, len(SB), 7).astype(float)
    return a[..., [0, 2, 1]] / U, SW @ rig.q2m(a[..., 3:]) @ SW


def mean_rot(R):
    u, _, v = np.linalg.svd(R.mean(0))
    return u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v


_r = np.fromfile(MOC / '_ref.bin', 'f4').reshape(-1, 7).astype(float)
P0, R0 = _r[:, [0, 2, 1]] / U, SW @ rig.q2m(_r[:, 3:]) @ SW
_s = np.linalg.norm(P0[SB['thigh_l']] - P0[SB['calf_l']]) + np.linalg.norm(P0[SB['calf_l']] - P0[SB['foot_l']])
SC = S / _s                                                        # 她的腿长 / 假人的腿长
_ip, _ir = raw('Neutral_Stand_Idle_Loop')
IDR = {n: mean_rot(_ir[:, SB[n]]) for n in SB}                       # 站着时每根骨头的平均朝向
IDP = _ip[:, SB['pelvis']].mean(0)
for n in TORSO:                                                    # 站姿里往一边拧的那一点去掉，只留前后倾
    f = IDR[n] @ tr(R0[SB[n]])
    IDR[n] = yaw_m(-np.arctan2(f[0, 2], f[2, 2])) @ IDR[n]


def slerp_id(R, k):
    """旋转按比例缩小：k=1 原样，0 不转。"""
    v = Ro.from_matrix(R.reshape(-1, 3, 3)).as_rotvec().reshape(R.shape[:-2] + (3,))
    return rv(v * np.asarray(k)[..., None] if np.ndim(k) else v * k)


def heading(R):
    """朝向角（绕竖轴）。"""
    return np.unwrap(np.arctan2(R[..., 0, 2], R[..., 2, 2]))


def ik(hip, tgt, pole, l1, l2):
    """两节腿/胳膊：返回中间关节位置、末端位置。"""
    d = tgt - hip
    L = np.linalg.norm(d, axis=-1, keepdims=True)
    r = np.clip(L, abs(l1 - l2) + 1, (l1 + l2) * .9985)
    d = d / L
    a = (l1 * l1 - l2 * l2 + r * r) / (2 * r)
    h = np.sqrt(np.maximum(l1 * l1 - a * a, 0))
    q = unit(pole - d * (pole * d).sum(-1, keepdims=True))
    return hip + d * a + q * h, hip + d * r


def frame(d, p):
    """d 沿骨头、p 大致朝前 → 正交基（列）。"""
    d = unit(d)
    p = unit(p - d * (p * d).sum(-1, keepdims=True))
    return np.stack([d, p, np.cross(d, p)], -1)


def limb(rest_dir, rest_pole, d, p):
    return frame(d, p) @ tr(frame(rest_dir, rest_pole))


SOLE_S = lambda s: np.array([[P0[SB[f'foot_{s}'], 0], 0, P0[SB[f'foot_{s}'], 2] - 5.6 / U], [P0[SB[f'ball_{s}'], 0], 0, P0[SB[f'ball_{s}'], 2]]])
SOLE_T = np.array([[50., 0, -47], [52, 0, 34]])                     # 鞋跟、前掌着地点
TOE_S, TOE_T = 7.2 / U, 38.


class Style:
    """女孩子的步态。每一项都是对动捕的修正量。"""
    track = ([0, 50, 160, 420, 700], [.50, .52, .50, .62, .70])       # 两脚左右间距缩到几成（按速度 厘米/秒）
    stride = ([0, 200, 500, 700], [.88, .88, .82, .85])                # 步幅再收几成
    curl = ([0, 250, 480, 700], [9, 11, 32, 40])                       # 跑起来手指收拢多少度
    toe = .35                                                      # 外八留几成
    lean = ([0, 250, 700], [1., .8, .62])                          # 上身前倾留几成
    sway = 1.35                                                    # 胯左右摆放大
    arm_out = 0.                                                   # 胳膊额外张开（度）
    elbow = 0.
    swing = 1.


def retarget(n, st=Style, cyc=False):
    P, R = raw(n)
    F = len(P)
    g = lambda b: SB[b]
    ry = heading(R[:, 0] @ tr(R0[0]))
    Y = yaw_m(ry)
    v = np.gradient(P[:, 0], 1 / FPS, axis=0) * U
    sp = np.linalg.norm(v[:, [0, 2]], axis=1)
    sp = gaussian_filter1d(sp, 5, mode='nearest') if F > 10 else sp
    H = np.interp(sp, *st.stride)[:, None]
    dp = np.diff(P[:, 0], axis=0, prepend=P[:1, 0]) * SC
    rp = np.cumsum(dp * np.where([True, False, True], H, 1), 0)
    rp[:, 1] = P[:, 0, 1] * SC                                         # 离地高度照动捕原样
    loc = lambda q: np.einsum('fji,fj->fi', Y, q - P[:, 0])                            # 世界 → 根骨头坐标（没缩放）
    wld = lambda q: np.einsum('fij,fj->fi', Y, q) + rp                               # 根骨头坐标（她的尺寸）→ 世界
    Yi = tr(Y)
    G, T = np.tile(np.eye(3), (F, len(NAMES), 1, 1)), np.zeros((F, len(NAMES), 3))
    lean = np.interp(sp, *st.lean) * (.55 if '_Land_' in n else 1)              # 落地时腰别弯得太深
    # 身子
    for b in TORSO:
        D = Yi @ R[:, g(b)] @ tr(IDR[b])
        e = Ro.from_matrix(D).as_euler('YXZ')
        k = lean if b != 'pelvis' else .5 + .5 * lean
        e[:, 1] *= np.where(e[:, 1] > 0, k, 1) * (1 if not b.startswith(('neck', 'head')) else .55)      # 前倾收一点；头抬着看前面
        if b == 'pelvis':
            e[:, 2] *= st.sway
        G[:, IX[b]] = Y @ Ro.from_euler('YXZ', e).as_matrix()
    q = loc(P[:, g('pelvis')])
    q[:, 0] *= 1.0
    T[:, IX['root']], G[:, IX['root']] = rp, Y
    T[:, IX['pelvis']] = wld((q - IDP) * SC + POS[IX['pelvis']] - (0, 6., 0))
    # 脚
    k = np.interp(sp, *st.track)[:, None]
    foot, toe_yaw = {}, {}
    for s, sg in (('l', 1), ('r', -1)):
        D = Yi @ R[:, g(f'foot_{s}')] @ tr(R0[g(f'foot_{s}')])
        # 先朝向、再侧倾、最后勾绷：脚后跟甩到最高时脚尖垂直朝下，勾绷放最后才不会翻面
        e = Ro.from_matrix(D).as_euler('YZX')
        e[:, 0] = np.clip(e[:, 0], -1.2, 1.2) * st.toe + sg * .04
        e[:, 1] *= .6
        e[:, 2] = np.unwrap(e[:, 2])
        Df = Ro.from_euler('YZX', e).as_matrix()
        toe_yaw[s] = yaw_m(e[:, 0])[:, :, 2]
        b, a = loc(P[:, g(f'ball_{s}')]), loc(P[:, g(f'foot_{s}')])
        # 动捕里脚底最低点离地多高
        low = np.min([a[:, 1] + np.einsum('fj,j->f', D[:, 1], c - P0[g(f'foot_{s}')]) for c in SOLE_S(s)], 0)
        Q = b * SC
        Q[:, 0] = Q[:, 0] * k[:, 0]
        Q[:, 2] = Q[:, 2] * H[:, 0]
        rest = np.array([sg, 1, 1])
        an = Q - np.einsum('fij,j->fi', Df, (BALL - ANK) * rest)
        mine = np.min([an[:, 1] + np.einsum('fj,j->f', Df[:, 1], (c - ANK) * rest) for c in SOLE_T], 0)
        an[:, 1] += np.maximum(low, 0) * SC - mine
        kn = loc(P[:, g(f'calf_{s}')]) - (loc(P[:, g(f'thigh_{s}')]) + a) / 2
        foot[s] = (an, Df, unit(kn))
    # 腿：脚够不着就把胯放低一点
    hip = {s: T[:, IX['pelvis']] + np.einsum('fij,j->fi', G[:, IX['pelvis']], HIP * (sg, 1, 1) - POS[IX['pelvis']]) for s, sg in (('l', 1), ('r', -1))}
    l1, l2 = np.linalg.norm(KNEE - HIP), np.linalg.norm(ANK - KNEE)
    over = np.zeros(F)
    for s in 'lr':
        d = wld(foot[s][0]) - hip[s]
        hz = np.linalg.norm(d[:, [0, 2]], axis=1)
        need = -d[:, 1] - np.sqrt(np.maximum(((l1 + l2) * .9965) ** 2 - hz ** 2, 1))
        over = np.maximum(over, need)
    over = np.maximum(gaussian_filter1d(np.maximum(over, 0), 1.6, mode='wrap' if cyc else 'nearest'), over * .7)
    T[:, IX['pelvis'], 1] -= over
    for s, sg in (('l', 1), ('r', -1)):
        an, Df, kn = foot[s]
        rest = np.array([sg, 1, 1])
        h = hip[s] - (0, 1, 0) * over[:, None]
        fw = toe_yaw[s]                                            # 膝盖只跟脚的朝向走，不跟勾绷走
        pole = np.einsum('fij,fj->fi', Y, unit(kn * (.45, 1, 1) * .5 + unit(fw) * .5))
        K, A = ik(h, wld(an), pole, l1, l2)
        side = np.cross(unit(A - h), pole)
        for b, x, y_, r0, r1 in (('thigh', h, K, HIP, KNEE), ('calf', K, A, KNEE, ANK)):
            G[:, IX[f'{b}_{s}']] = limb(((r1 - r0) * rest)[None], np.array([[0, 0, 1.]]), y_ - x, np.cross(side, y_ - x))
            T[:, IX[f'{b}_{s}']] = x
        G[:, IX[f'foot_{s}']], T[:, IX[f'foot_{s}']] = Y @ Df, A
        D = Yi @ R[:, g(f'ball_{s}')] @ tr(R0[g(f'ball_{s}')])
        rel = Ro.from_matrix(tr(Yi @ R[:, g(f'foot_{s}')] @ tr(R0[g(f'foot_{s}')])) @ D).as_euler('YXZ')
        rel[:, [0, 2]] = 0
        rel[:, 1] = np.clip(rel[:, 1], -.7, .1)
        G[:, IX[f'ball_{s}']] = G[:, IX[f'foot_{s}']] @ Ro.from_euler('YXZ', rel).as_matrix()
    c = Clip(n, G, T, rp, ry, sp, cyc)
    c.body()
    arms(c, R, Y, st)
    c.body()
    return c


CHAINS = [(n, NAMES[p]) for n, p in zip(NAMES, PAR) if p >= 0]


class Clip:
    def __init__(s, n, G, T, rp, ry, sp, cyc):
        s.n, s.G, s.T, s.rp, s.ry, s.sp, s.cyc, s.F = n, G, T, rp, ry, sp, cyc, len(G)

    def body(s):
        """位置沿骨架往下传（根、胯、腿的位置已经定好）。"""
        for n, p in CHAINS:
            if n in ('pelvis',) or n.startswith(('skirt', 'hair', 'ribbon', 'dangle', 'ik_')):
                continue
            i, j = IX[n], IX[p]
            s.T[:, i] = s.T[:, j] + np.einsum('fij,j->fi', s.G[:, j], POS[i] - POS[j])

    def ride(s, only=('skirt', 'hair', 'ribbon', 'dangle')):
        """裙子头发先跟着父骨头走。"""
        for n, p in CHAINS:
            if n.startswith(only):
                i, j = IX[n], IX[p]
                s.G[:, i] = s.G[:, j]
                s.T[:, i] = s.T[:, j] + np.einsum('fij,j->fi', s.G[:, j], POS[i] - POS[j])


def arms(c, R, Y, st):
    """胳膊：上身坐标里取动捕的方向，前后摆保留，往外张开绕过裙子，手腕放松。"""
    F = c.F
    top = c.G[:, IX['spine_05']]
    src_top = R[:, SB['spine_05']] @ tr(IDR['spine_05'])
    l1, l2 = np.linalg.norm(rig.ELB - rig.SHO), np.linalg.norm(rig.WRI - rig.ELB)
    for s, sg in (('l', 1), ('r', -1)):
        m = np.array([sg, 1, 1])
        cl = tr(src_top) @ R[:, SB[f'clavicle_{s}']] @ tr(tr(IDR['spine_05'] @ tr(IDR['spine_05'])) @ IDR[f'clavicle_{s}'])
        c.G[:, IX[f'clavicle_{s}']] = top @ slerp_id(cl, .7)
        ax = lambda b, e: (R0[SB[b]].T @ unit(P0[SB[e]] - P0[SB[b]]))
        up = tr(src_top) @ R[:, SB[f'upperarm_{s}']] @ ax(f'upperarm_{s}', f'lowerarm_{s}')
        lo = tr(src_top) @ R[:, SB[f'lowerarm_{s}']] @ ax(f'lowerarm_{s}', f'hand_{s}')
        up, lo = up * m, lo * m                                                                 # 都换成左手来算
        fore = np.arcsin(np.clip(up[:, 2], -1, 1)) * st.swing                                      # 上臂前后摆角
        out = np.arctan2(up[:, 0], -up[:, 1])                                                     # 往外张角
        bend = np.arccos(np.clip((up * lo).sum(1), -1, 1))
        c.arm = getattr(c, 'arm', {})
        c.arm[s] = np.degrees(np.stack([fore, out, bend], 1))
        out = np.maximum(out, 0) * .5 + np.radians(20 + st.arm_out)
        bend = bend + np.radians(st.elbow)
        u = np.stack([np.sin(out) * np.cos(fore), -np.cos(out) * np.cos(fore), np.sin(fore)], 1)
        # 前臂朝向：动捕的前臂相对上臂往前弯的方向，少往里收
        q = lo - up * (lo * up).sum(1, keepdims=True)
        q = unit(q + np.array([.02, 0, .05]))
        q[:, 0] = np.where(q[:, 0] < 0, q[:, 0] * .45, q[:, 0])
        q = unit(q - u * (q * u).sum(1, keepdims=True))
        f = u * np.cos(bend)[:, None] + q * np.sin(bend)[:, None]
        # 手不进裙子：手腕离裙面不够远就把胳膊整个再张开
        for _ in range(6):
            W = rig.SHO + u * l1 + f * l2 + unit(f) * 40
            W1 = np.einsum('fij,fj->fi', top, W * m - POS[IX['spine_05']]) + c.T[:, IX['spine_05']]
            d = clear(c, W1)
            a = np.clip((14 - d) / 200, 0, .15) * (d < 14)
            if a.max() < .004:
                break
            a = gaussian_filter1d(a, 2.5, mode='wrap' if c.cyc else 'nearest')
            Z = rv(np.stack([0 * a, 0 * a, a], 1))
            u, f, q = np.einsum('fij,fj->fi', Z, u), np.einsum('fij,fj->fi', Z, f), np.einsum('fij,fj->fi', Z, q)
        q0 = unit(np.cross(np.cross(rig.ELB - rig.SHO, rig.WRI - rig.ELB), rig.ELB - rig.SHO))
        fr = np.array([0, 0, 1.])
        up_m = top @ limb(((rig.ELB - rig.SHO) * m)[None], (fr * m)[None], u * m, bendpole(u, f, fr) * m)
        lo_m = top @ limb(((rig.WRI - rig.ELB) * m)[None], (fr * m)[None], f * m, bendpole(u, f, fr) * m)
        c.G[:, IX[f'upperarm_{s}']], c.G[:, IX[f'lowerarm_{s}']] = up_m, lo_m
        c.G[:, IX[f'hand_{s}']] = lo_m
        for b in ('thumb', 'index', 'middle', 'ring', 'pinky'):
            for i in (1, 2, 3):
                p_ = c.G[:, IX[f'hand_{s}' if i == 1 else f'{b}_0{i - 1}_{s}']]
                a = np.radians(np.interp(c.sp, *st.curl)) * ((.25, .25, .2)[i - 1] if b == 'thumb' else (.8, 1.05, .7)[i - 1])
                ax = np.array(CURL[b == 'thumb']) * (1, -sg, -sg) * (1 if s == 'l' else 1)
                c.G[:, IX[f'{b}_0{i}_{s}']] = p_ @ rv(ax[None] * a[:, None] * CURLS)


_F = rig.FG.hand_frame()                                          # 列：拇指侧、指尖方向、手背
CURLS = -1.
CURL = (_F[:, 0] * (1, -1, -1), _F[:, 0] * (1, -1, -1) * .5 + _F[:, 2] * (1, -1, -1) * .4)


def bendpole(u, f, fr):
    """胳膊绕自己转多少：肘弯朝哪边，袖子和手心就跟着转；弯得少时朝前。"""
    n = f - u * (f * u).sum(1, keepdims=True)
    k = smooth(.10, .5, np.linalg.norm(n, axis=1))[:, None]
    return unit(unit(fr * (1, 1, 1) + 0 * u) * (1 - k * .5) + unit(n + 1e-6) * k * .5)


def clear(c, P):
    """点离静止裙面有多远（在外面为正）。"""
    i = IX['pelvis']
    q = np.einsum('fji,fj->fi', c.G[:, i], P - c.T[:, i]) + POS[i]
    row = np.clip(1006 - q[:, 1], 357, 654)
    a = dress.rad(row)
    k = dress.DP(row)
    r = np.hypot(q[:, 0], (q[:, 2] - dress.ZC) / k)
    return np.where(q[:, 1] > 655, 99, r - a)
