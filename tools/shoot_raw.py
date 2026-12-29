"""把 play_shot.py 拍的图拼成一张 generated/shots/sheet_raw.jpg（颜色不动，游戏里就是这样）。"""
import sys
from pathlib import Path

from PIL import Image

D = Path(__file__).resolve().parents[1] / "generated" / "shots"
ims = [Image.open(D / (n + ".png")).convert("RGB").resize((1000, 544)) for n in sys.argv[1:]]
W = Image.new("RGB", (2000, 544 * ((len(ims) + 1) // 2)))
for i, im in enumerate(ims):
    W.paste(im, (i % 2 * 1000, i // 2 * 544))
W.save(D / "sheet_raw.jpg", quality=88)
