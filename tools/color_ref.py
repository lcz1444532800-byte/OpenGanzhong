"""照片里的绿有多暗、多黄，和渲染图比。用法：python tools/color_ref.py 渲染图…（generated/shots 下的文件名）"""
import glob
import sys

import numpy as np
from PIL import Image


def green(f):
    a = np.asarray(Image.open(f).convert("RGB").resize((800, 600)), float) / 255
    m = (a[..., 1] > a[..., 2] * 1.12) & (a[..., 1] >= a[..., 0] * .98)
    q, c = np.percentile(a.mean(-1)[m], [5, 25, 50, 75, 95]).round(2), a[m]
    return "绿%2d%%  亮度分布 %s  红/绿 %.2f  蓝/绿 %.2f" % (100 * m.mean(), q, np.median(c[:, 0] / c[:, 1]), np.median(c[:, 2] / c[:, 1]))


for n in ("P0001", "P0004", "P0010", "P0012", "P0018", "P0020", "P0021", "P0022", "P0024", "P0025", "P0026"):
    print("照片", n, green(glob.glob("reference/previews/*/%s.jpg" % n)[0]))
for n in sys.argv[1:]:
    print("渲染", n, green("generated/shots/" + n))
