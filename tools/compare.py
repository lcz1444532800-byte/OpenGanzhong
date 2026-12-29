"""照片和渲染图左右并排：python tools/compare.py P0014=c3.jpg P0004=br_s.jpg …  → generated/cmp/cmp.jpg

照片只在本机看，成品图不要提交（里面有原图）。
"""
import glob
import sys
from pathlib import Path

from PIL import Image

R = Path(__file__).resolve().parents[1]
pairs = [a.split("=") for a in sys.argv[1:]]
W = Image.new("RGB", (2000, 670 * ((len(pairs) + 1) // 2)))


def put(im, x, y, w=495, h=660):
    k = max(w / im.size[0], h / im.size[1])
    im = im.convert("RGB").resize((int(im.size[0] * k) + 1, int(im.size[1] * k) + 1))
    a, b = (im.size[0] - w) // 2, (im.size[1] - h) // 2
    W.paste(im.crop((a, b, a + w, b + h)), (x, y))


for i, (r, n) in enumerate(pairs):
    x, y = i % 2 * 1000, i // 2 * 670
    put(Image.open(glob.glob(str(R / "reference/previews/*" / (r + ".jpg")))[0]), x, y)
    put(Image.open(R / "generated/shots" / n), x + 500, y)
(R / "generated/cmp").mkdir(exist_ok=True)
W.save(R / "generated/cmp/cmp.jpg", quality=88)
