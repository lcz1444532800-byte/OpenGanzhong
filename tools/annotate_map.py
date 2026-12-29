"""给校园底图画编号：python tools/annotate_map.py
编号和像素位置在 reference/map_labels.csv，名称确认后改 CSV 再运行一次。"""
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
MAPS = ROOT / "reference" / "maps"


def main():
    im = Image.open(MAPS / "satellite_mosaic.png").convert("RGB")
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype("arialbd.ttf", 22)
    with open(ROOT / "reference" / "map_labels.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            x, y = int(r["x"]), int(r["y"])
            draw.ellipse((x - 17, y - 17, x + 17, y + 17), fill=(255, 220, 0), outline="black", width=2)
            draw.text((x, y), r["编号"], fill="black", font=font, anchor="mm")
    im.crop((120, 330, 860, 1698)).save(MAPS / "campus_numbered.png")


if __name__ == "__main__":
    main()
