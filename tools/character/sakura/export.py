"""导出给虚幻：模型 SK_Sakura.glb、贴图 ue/tex、动作 ue/anim/*.bin。
python export.py mesh | tex | anim（可以同时跑）。动作文件：float32，(帧, 骨头, 7)，每根骨头相对父骨头的位置（厘米）和四元数，虚幻坐标。"""
import json
import pickle
import struct
import sys

import cv2
import numpy as np

import rig
from kit import GEN, raster
from rig import BONES, IX, NAMES, PAR, POS, SW, U

OUT = GEN / 'ue'
POT = {'ArtF': (2048, 4096), 'ArtB': (2048, 4096), 'Art7': (4096, 2048), 'HairA': (4096, 4096), 'HairB': (2048, 4096), 'HairS': (1024, 2048), 'HairF': (2048, 2048), 'OutF': (2048, 2048), 'OutB': (2048, 2048),
       'DarkF': (2048, 1024), 'DarkB': (2048, 1024), 'LiteF': (2048, 1024), 'LiteB': (2048, 1024), 'LaceF': (2048, 1024), 'LaceB': (2048, 1024), 'BodS': (2048, 2048), 'BodT': (2048, 1024), 'Sky': (1024, 1024),
       'ShoeA': (1024, 512), 'Art6': (512, 512)}                                                  # 宽、高


def mesh():
    ms, _ = pickle.load(open(GEN / 'pk_all.pkl', 'rb'))
    by = {}
    for m in ms:
        by.setdefault(m.mat, []).append(m)
    buf, views, acc, pr = bytearray(), [], [], []

    def put(a, comp, typ, target=None, mm=False, norm=False):
        while len(buf) % 4:
            buf.append(0)
        views.append({'buffer': 0, 'byteOffset': len(buf), 'byteLength': a.nbytes, **({'target': target} if target else {})})
        buf.extend(a.tobytes())
        d = {'bufferView': len(views) - 1, 'componentType': comp, 'count': len(a), 'type': typ}
        if mm:
            d['min'], d['max'] = a.min(0).tolist(), a.max(0).tolist()
        if norm:
            d['normalized'] = True
        acc.append(d)
        return len(acc) - 1
    mats = sorted(by)
    for i, k in enumerate(mats):
        q = by[k]
        n0 = np.cumsum([0] + [len(m.P) for m in q])
        P, N, T = (np.concatenate([getattr(m, a) for m in q]) for a in 'PNT')
        C = np.concatenate([np.broadcast_to(m.C, m.P.shape) for m in q])
        F = np.concatenate([m.I + o for m, o in zip(q, n0)])
        J, V = (np.concatenate(x) for x in zip(*[rig.weights(m) for m in q]))
        a = np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1)
        F = F[a > 1e-5]
        used = np.unique(F)
        re = -np.ones(len(P), int)
        re[used] = np.arange(len(used))
        N = N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)
        N[np.linalg.norm(N, axis=1) < .5] = (0, 1, 0)
        col = np.clip(C, 0, 1)                                                                   # 颜色放在第 2、3 套贴图坐标里：虚拟几何不带骨骼模型的顶点颜色
        c1, c2 = col[:, :2], np.stack([col[:, 2], 0 * col[:, 2]], 1)
        pr.append({'attributes': {'POSITION': put((P[used] * U / 100).astype('<f4'), 5126, 'VEC3', 34962, True), 'NORMAL': put(N[used].astype('<f4'), 5126, 'VEC3', 34962), 'TEXCOORD_0': put(T[used].astype('<f4'), 5126, 'VEC2', 34962),
                                  'TEXCOORD_1': put(c1[used].astype('<f4'), 5126, 'VEC2', 34962), 'TEXCOORD_2': put(c2[used].astype('<f4'), 5126, 'VEC2', 34962), 'JOINTS_0': put(J[used].astype('<u2'), 5123, 'VEC4', 34962), 'WEIGHTS_0': put(V[used].astype('<f4'), 5126, 'VEC4', 34962)},
                   'indices': put(re[F].astype('<u4').reshape(-1), 5125, 'SCALAR', 34963), 'material': i})
    R = np.stack([SW @ r @ SW for r in rig.orient()])
    nodes = []
    for i, p in enumerate(PAR):
        Rp, tp = (R[p], POS[p]) if p >= 0 else (np.eye(3), 0)
        nodes.append({'name': NAMES[i], 'translation': (Rp.T @ (POS[i] - tp) * U / 100).tolist(), 'rotation': rig.m2q(Rp.T @ R[i]).tolist()})
        ch = np.nonzero(PAR == i)[0].tolist()
        if ch:
            nodes[-1]['children'] = ch
    ib = np.tile(np.eye(4), (len(BONES), 1, 1))
    ib[:, :3, :3] = R.transpose(0, 2, 1)
    ib[:, :3, 3] = -np.einsum('nji,nj->ni', R, POS * U / 100)
    ibm = put(ib.transpose(0, 2, 1).astype('<f4').reshape(-1, 16), 5126, 'MAT4')
    nodes.append({'name': 'SK_Sakura', 'mesh': 0, 'skin': 0})
    js = {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0, len(nodes) - 1]}], 'nodes': nodes, 'meshes': [{'name': 'SK_Sakura', 'primitives': pr}],
          'skins': [{'joints': list(range(len(BONES))), 'inverseBindMatrices': ibm, 'skeleton': 0}], 'materials': [{'name': f'M_{k}', 'doubleSided': True, 'pbrMetallicRoughness': {'baseColorFactor': [1, 1, 1, 1]}} for k in mats],
          'buffers': [{'byteLength': len(buf)}], 'bufferViews': views, 'accessors': acc}
    j = json.dumps(js).encode()
    j += b' ' * (-len(j) % 4)
    buf.extend(b'\0' * (-len(buf) % 4))
    with open(OUT / 'SK_Sakura.glb', 'wb') as f:
        f.write(struct.pack('<III', 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(buf), 0x004E4942) + bytes(buf))
    print('mesh', len(mats), 'mats', sum(acc[p['indices']]['count'] for p in pr) // 3, 'tris', round(len(buf) / 1e6, 1), 'MB')


def bleed(im, ms):
    """没用到的地方用最近的颜色铺满，远看时边上不会混进底色。"""
    h, w = im.shape[:2]
    zb, fid, pid, bc = np.full((h, w), -1e9, np.float32), np.full((h, w), -1, np.int32), np.zeros((h, w), np.int32), np.zeros((h, w, 2), np.float32)
    for k, m in enumerate(ms):
        T = np.concatenate([m.T % 1.0000001 * (w, h), np.zeros((len(m.T), 1))], 1)
        for F in (m.I, m.I[:, ::-1]):
            raster(w, h, T.astype(np.float64), F, zb, fid, pid, bc, k + 1)
    u = cv2.erode((pid > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    if u.mean() < .01:
        return im
    _, lab = cv2.distanceTransformWithLabels(1 - u, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(u)
    idx = np.zeros(lab.max() + 1, int)
    idx[lab[ys, xs]] = np.arange(len(ys))
    k = idx[lab]
    return im[ys[k], xs[k]]


def tex():
    ms, t = pickle.load(open(GEN / 'pk_all.pkl', 'rb'))
    d = OUT / 'tex'
    d.mkdir(exist_ok=True)
    wr = lambda n, im: cv2.imwrite(str(d / f'T_{n}.png'), im, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    for n, (w, h) in POT.items():
        im = bleed(t[n], [m for m in ms if m.mat == n])
        big = w * h > im.shape[0] * im.shape[1]
        wr(n, cv2.resize(im, (w, h), interpolation=cv2.INTER_CUBIC if big else cv2.INTER_AREA)[..., ::-1])
    q = lambda n: cv2.imread(str(GEN / f'tex/{n}.png'), -1)
    half = lambda a: cv2.resize(a, (2048, 2048), interpolation=cv2.INTER_AREA)
    f = q('Face')
    wr('Face', f)
    wr('FaceShut', half(q('FaceShut')))
    b, ir = q('FaceBase'), q('Iris')
    a = (ir[..., 3] > 8).astype(np.uint8)                                                         # 眼珠外面铺成眼珠边的颜色
    _, lab = cv2.distanceTransformWithLabels(1 - cv2.erode(a, np.ones((5, 5), np.uint8)), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(cv2.erode(a, np.ones((5, 5), np.uint8)))
    idx = np.zeros(lab.max() + 1, int)
    idx[lab[ys, xs]] = np.arange(len(ys))
    ir[..., :3] = ir[ys[idx[lab]], xs[idx[lab]], :3]
    wr('Iris', half(ir)), wr('FaceBase', half(b))
    L = t['Lash']
    s = (L[..., 3] > 40).astype(np.uint8)
    _, lab = cv2.distanceTransformWithLabels(1 - s, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(s)
    idx = np.zeros(lab.max() + 1, int)
    idx[lab[ys, xs]] = np.arange(len(ys))
    wr('Lash', half(np.dstack([L[ys[idx[lab]], xs[idx[lab]], :3][..., ::-1], L[..., 3]])))
    print('tex', len(list(d.iterdir())))


def anim(names):
    d = OUT / 'anim'
    d.mkdir(exist_ok=True)
    O = rig.orient()
    src = {'ik_foot_root': 'root', 'ik_hand_root': 'root', 'ik_hand_gun': 'hand_r', **{f'ik_{b}_{s}': f'{b}_{s}' for b in ('foot', 'hand') for s in 'lr'}}
    I = [IX[src.get(n, n)] for n in NAMES]
    pa = np.where(PAR < 0, 0, PAR)
    for n in names:
        c = pickle.load(open(GEN / f'clips/{n}.pkl', 'rb'))
        G = np.einsum('ij,fbjk,kl,blm->fbim', SW, c['G'], SW, O[I] if False else O)[:, I]
        T = c['T'][:, I][..., [0, 2, 1]] * U
        G = G.copy()
        l = np.einsum('fbji,fbjk->fbik', G[:, pa], G)
        p = np.einsum('fbji,fbj->fbi', G[:, pa], T - T[:, pa])
        l[:, 0], p[:, 0] = G[:, 0], T[:, 0]
        q = rig.m2q(l)
        s = np.sign((q[1:] * q[:-1]).sum(-1))
        q[1:] *= np.cumprod(np.where(s == 0, 1, s), 0)[..., None]
        np.concatenate([p, q], -1).astype('<f4').tofile(d / f'{n}.bin')
    json.dump(dict(bones=NAMES), open(OUT / 'bones.json', 'w'))
    print('anim', len(names))


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    k = sys.argv[1]
    if k == 'mesh':
        mesh()
    elif k == 'tex':
        tex()
    else:
        anim((GEN / 'clips.txt').read_text().split())
