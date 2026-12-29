"""把 film.py 录下的一帧帧图剪成手机能放的 mp4（Windows 自带的转码，不装别的）。

看样：python tools/film_cut.py sheet 录像名 [章名…]     每段抽几张拼成 generated/video/sheet_<录像名>.jpg
剪辑：python tools/film_cut.py cut 成片名 录像名:章名[:去头帧数[:去尾帧数]] …   （只写录像名就是整条）
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

import screen_rec

DIR = screen_rec.DIR
W, H, FPS, MIX = 1920, 1080, 30, 9          # MIX：两段之间叠化几帧


def marks(take):
    m = json.load(open(f"{DIR}/{take}/marks.json"))
    out = []
    if m[-1][1] == m[-1][2]:                    # 还在录：先看录到的这些
        m[-1][2] = sum(1 for f in os.scandir(f"{DIR}/{take}") if f.name.endswith(".jpg")) - 2
    for tag, a, b in m:
        if b - a > 5:
            n = sum(1 for q in out if q[0].split("#")[0] == tag)
            out.append((tag if not n else f"{tag}#{n + 1}", a + 2, b))   # 头两帧还是切镜头前的画面
    return out


def load(take, i):
    im = cv2.imread(f"{DIR}/{take}/{i:06d}.jpg")
    if im is None:
        return None
    h, w = im.shape[:2]
    k = w * 9 // 16
    im = im[(h - k) // 2:(h - k) // 2 + k] if k <= h else im[:, (w - h * 16 // 9) // 2:][:, :h * 16 // 9]
    return cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)


def sheet(take, names=(), n=6):
    rows = []
    for tag, a, b in marks(take):
        if names and tag not in names:
            continue
        r = [cv2.resize(x if (x := load(take, int(i))) is not None else np.zeros((H, W, 3), np.uint8), (480, 270)) for i in np.linspace(a, b - 2, n)]
        cv2.putText(r[0], f"{tag} {a}-{b} {(b - a) / FPS:.1f}s", (6, 22), 0, .6, (0, 0, 255), 2)
        rows.append(np.hstack(r))
    for k in range(0, len(rows), 7):
        cv2.imwrite(f"{DIR}/sheet_{take}_{k // 7}.jpg", np.vstack(rows[k:k + 7]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(len(rows), "段", sum(b - a for _, a, b in marks(take)) / FPS, "秒")


def stray(take, a, b):
    """截图偶尔会截到编辑器的另一个空窗口，只有一帧：和前后都差很远、前后两帧却很像。"""
    def small(i):
        im = cv2.imread(f"{DIR}/{take}/{i:06d}.jpg", cv2.IMREAD_REDUCED_COLOR_8)
        return np.zeros((40, 64, 3), np.float32) if im is None else cv2.resize(im, (64, 40), interpolation=cv2.INTER_AREA).astype(np.float32)
    with ThreadPoolExecutor(16) as ex:
        T = list(ex.map(small, range(a, b)))
    d = lambda i, j: float(np.abs(T[i] - T[j]).mean())  # noqa: E731
    return {(take, a + i) for i in range(1, len(T) - 1) if min(d(i, i - 1), d(i, i + 1)) > 60 and d(i - 1, i + 1) < 32}


def cut(name, parts, kbps=6000):
    segs = []
    for p in parts:
        q = p.split(":")
        m = marks(q[0])
        if len(q) == 1:
            segs += [(q[0], a, b) for _, a, b in m]
            continue
        a, b = next((a, b) for t, a, b in m if t == q[1])
        segs.append((q[0], a + int(q[2] if len(q) > 2 else 0), b - int(q[3] if len(q) > 3 else 0)))
    out, prev = [], None                        # 每一帧 = [(图, 权重)…]
    for take, a, b in segs:
        f = [(take, i) for i in range(a, b)]
        if prev:
            for k in range(MIX):
                t = (k + 1) / (MIX + 1)
                out[-MIX + k] = [(out[-MIX + k][0][0], 1 - t), (f[k], t)]
            f = f[MIX:]
        out += [[(x, 1.)] for x in f]
        prev = True

    bad = set().union(*(stray(*g) for g in segs))
    print("补掉截错的帧", sorted(bad), flush=True)

    def frame(q):
        q = [y for (x, w) in q for y in ([((x[0], x[1] - 1), w / 2), ((x[0], x[1] + 1), w / 2)] if x in bad else [(x, w)])]
        im = [(load(*x), w) for x, w in q]
        if any(x is None for x, _ in im):
            return None
        return im[0][0] if len(im) == 1 else np.clip(sum(x.astype(np.float32) * w for x, w in im), 0, 255).astype(np.uint8)
    size = 1500
    part = (len(out) + size - 1) // size

    def piece(p):                               # 每 50 秒一段，几段同时写
        vw = cv2.VideoWriter(f"{DIR}/{name}_{p:02d}.avi", cv2.CAP_OPENCV_MJPEG, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
        vw.set(cv2.VIDEOWRITER_PROP_QUALITY, 93)
        last, end = None, min((p + 1) * size, len(out))
        with ThreadPoolExecutor(5) as ex:
            for c in range(p * size, end, 20):
                for im in ex.map(frame, out[c:min(c + 20, end)]):
                    last = im if im is not None else last
                    vw.write(last)
        vw.release()
    cv2.setNumThreads(2)
    with ThreadPoolExecutor(5) as ex:
        list(ex.map(piece, range(part)))
    json.dump(dict(parts=part, sec=len(out) / FPS), open(f"{DIR}/{name}.json", "w"))
    print(name, len(out) / FPS, "秒", part, "段", flush=True)
    t = 0
    for take, a, b in segs:                     # 每段从第几秒开始，查片子用
        print(f"{t / FPS:6.1f}  {take} {a}-{b}")
        t += b - a - MIX * (t > 0)
    with ThreadPoolExecutor(2) as ex:            # 大的给电脑看，小的给手机看
        list(ex.map(lambda q: screen_rec.mp4(name, *q), ((kbps, "HD1080p", name), (2400, "HD720p", name + "_phone"))))
    for i in range(part):
        os.remove(f"{DIR}/{name}_{i:02d}.avi")


if __name__ == "__main__":
    a = sys.argv
    sheet(a[2], a[3:]) if a[1] == "sheet" else cut(a[2], a[3:])
