"""从照片、视频帧和对应的游戏截图里，取同一种东西的颜色来比。python tools/color_targets.py → 逐项列出 照片 / 游戏 / 差。
方框按画面比例写（左, 上, 右, 下），照片一份、游戏一份；取中位数，叶子另外列最暗和最亮。"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from frames import REF, grab
from ref_views import VIEWS

# 名: (机位, 照片里的框, 游戏里的框)
SPOTS = {}
if __name__ == "__main__":
    files = {r["编号"]: r["文件"] for r in csv.DictReader(open(REF / "photo_index.csv", encoding="utf-8-sig"))}
    for a in sys.argv[1:]:  # 临时取色：V0001:44@.8,.3,.9,.4 或 rv_road.png@…
        src, q = a.split("@")
        im = cv2.imread(str(REF.parent / "generated/shots" / src)) if src.endswith("png") else grab(files, src, 1600)
        h, w = im.shape[:2]
        x0, y0, x1, y1 = [float(v) for v in q.split(",")]
        p = im[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w), ::-1].reshape(-1, 3)
        L = p @ [.3, .59, .11]
        print("%-46s 中位 %s  暗10%% %s  亮10%% %s" % (a, np.median(p, 0).astype(int), np.median(p[L <= np.percentile(L, 10)], 0).astype(int), np.median(p[L >= np.percentile(L, 90)], 0).astype(int)))
