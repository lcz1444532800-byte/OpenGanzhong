"""把 shoot.py 拍的图还原颜色，存成 <名字>.jpg，并拼成 generated/shots/sheet.jpg。用法：python tools/shoot_fix.py gate wc_front"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

D = Path(__file__).resolve().parents[1] / "generated" / "shots"
v = np.arange(256) / 255
LUT = (np.where(v < .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4) * 255 + .5).astype("uint8")
names, w, h = sys.argv[1:], 1000, 543
sheet = Image.new("RGB", (w * 2, h * ((len(names) + 1) // 2)))
for i, n in enumerate(names):
    im = Image.fromarray(LUT[np.asarray(Image.open(D / f"{n}.png").convert("RGB"))]).resize((1520, 826), Image.LANCZOS)
    im.save(D / f"{n}.jpg", quality=92)
    sheet.paste(im.resize((w, h)), (w * (i % 2), h * (i // 2)))
sheet.save(D / "sheet.jpg", quality=90)
