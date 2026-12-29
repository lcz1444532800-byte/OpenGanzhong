"""从入库的视频里取几帧拼成一张图，方便对照。

用法：python tools/frames.py 输出.jpg 列数 编号:秒 编号:秒 …   （编号写照片号 P0002 也行，不用写秒）
图里可能有真人，只存到临时目录或 generated/，不要进 Git。
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

REF = Path(__file__).resolve().parent.parent / "reference"


def grab(files, spec, w):
    n, _, t = spec.partition(":")
    f = REF / files[n]
    if n[0] == "P":
        im = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
    else:
        c = cv2.VideoCapture(str(f))
        c.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000)
        im = c.read()[1]
    im = cv2.resize(im, (w, round(im.shape[0] * w / im.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.putText(im, spec, (6, 24), 0, .7, (0, 255, 255), 2)
    return im


if __name__ == "__main__":
    files = {r["编号"]: r["文件"] for r in csv.DictReader(open(REF / "photo_index.csv", encoding="utf-8-sig"))}
    out, cols, specs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    ims = [grab(files, s, 1900 // cols) for s in specs]
    rows = []
    for i in range(0, len(ims), cols):
        r = ims[i:i + cols]
        h = max(x.shape[0] for x in r)
        r = [cv2.copyMakeBorder(x, 0, h - x.shape[0], 0, 0, cv2.BORDER_CONSTANT) for x in r]
        r += [np.zeros_like(r[0])] * (cols - len(r))
        rows.append(np.hstack(r))
    cv2.imencode(".jpg", np.vstack(rows), [1, 88])[1].tofile(out)
