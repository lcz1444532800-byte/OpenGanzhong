"""把各部件拼成一个人。三块互不依赖，可以分开并行：python build.py dress|hair|body，再 python build.py all。"""
import pickle
import sys
import time

import cv2

from kit import GEN, bake, compact

PK = lambda k: GEN / f'pk_{k}.pkl'


def part(k):
    """返回 (部件, 贴图)。"""
    pic = lambda *n: {i: cv2.imread(str(GEN / f'tex/{i}.png'))[..., ::-1] for i in n}
    if k == 'dress':
        import dress
        m, t = dress.build()
        return m, {**t, **pic('Sky', 'Lace')}
    if k == 'hair':
        import tress
        return tress.build()
    import figure
    import head
    import shoes
    return figure.build() + shoes.build() + head.build(), {**head.textures(), **shoes.textures()}


def build(n=24, res=640):
    ms, tex = [], {}
    for k in ('dress', 'hair', 'body'):
        m, t = pickle.load(open(PK(k), 'rb'))
        ms, tex = ms + m, {**tex, **t}
    ms = compact(ms)
    bake(ms, tex, n, res)
    return ms, tex


if __name__ == '__main__':
    t0, k = time.time(), sys.argv[1]
    m, t = build() if k == 'all' else part(k)
    pickle.dump((compact(m), t), open(PK(k), 'wb'), 4)
    print(k, round(time.time() - t0, 1), sum(len(x.I) for x in m), len(compact(m)))
