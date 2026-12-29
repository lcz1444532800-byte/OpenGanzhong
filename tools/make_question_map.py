"""生成给用户标注的校园图：python tools/make_question_map.py
红圈 = 还没回答的问题（reference/map_questions.csv），黄圈 = 已确认的编号（map_labels.csv）。
格子每格 50 米，用户可以说「C5 格」。输出北、南两张图到 reference/maps/，不进 Git。"""
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
MAPS = ROOT / "reference" / "maps"
M_PER_PX = 0.602
LEFT, TOP, RIGHT, BOTTOM = 160, 340, 830, 1698  # 校园范围，底图像素
SCALE, MARGIN = 2, 44
PARTS = {"north": (340, 1040), "south": (1000, 1698)}


def rows(name):
    with open(ROOT / "reference" / name, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    base = Image.open(MAPS / "satellite_mosaic.png").convert("RGB")
    cell = 50 / M_PER_PX
    big = ImageFont.truetype("arialbd.ttf", 30)
    small = ImageFont.truetype("arialbd.ttf", 20)
    for part, (y0, y1) in PARTS.items():
        crop = base.crop((LEFT, y0, RIGHT, y1))
        crop = crop.resize((crop.width * SCALE, crop.height * SCALE), Image.LANCZOS)
        im = Image.new("RGB", (crop.width + MARGIN, crop.height + MARGIN), "white")
        im.paste(crop, (MARGIN, MARGIN))
        layer = Image.new("RGBA", im.size)
        d = ImageDraw.Draw(layer)

        def pos(x, y):
            return (x - LEFT) * SCALE + MARGIN, (y - y0) * SCALE + MARGIN

        for i in range(int((RIGHT - LEFT) / cell) + 1):
            x, _ = pos(LEFT + i * cell, y0)
            d.line((x, MARGIN, x, im.height), fill=(255, 255, 255, 90), width=1)
            cx = min(x + cell * SCALE / 2, (x + im.width) / 2)
            d.text((cx, MARGIN / 2), chr(65 + i), fill="black", font=big, anchor="mm")
        for j in range(int((BOTTOM - TOP) / cell) + 1):
            top, bottom = TOP + j * cell, TOP + (j + 1) * cell
            if y0 <= top <= y1:
                y = pos(LEFT, top)[1]
                d.line((MARGIN, y, im.width, y), fill=(255, 255, 255, 90), width=1)
            mid = (max(top, y0) + min(bottom, y1)) / 2
            if min(bottom, y1) - max(top, y0) > 15:
                d.text((MARGIN / 2, pos(LEFT, mid)[1]), str(j + 1), fill="black", font=big, anchor="mm")
        for name, r, fill, ink, font in (
            ("map_labels.csv", 17, (255, 220, 0, 235), "black", small),
            ("map_questions.csv", 25, (225, 20, 30, 245), "white", big),
        ):
            for row in rows(name):
                if name == "map_labels.csv" and row["状态"].startswith("待"):
                    continue
                if name == "map_questions.csv" and row["回答"]:
                    continue
                if not y0 <= int(row["y"]) <= y1:
                    continue
                x, y = pos(int(row["x"]), int(row["y"]))
                d.ellipse((x - r, y - r, x + r, y + r), fill=fill, outline="white", width=2)
                d.text((x, y), row["编号"], fill=ink, font=font, anchor="mm")
        out = MAPS / f"question_{part}.png"
        Image.alpha_composite(im.convert("RGBA"), layer).convert("RGB").save(out)
        print(out.relative_to(ROOT), im.size)


if __name__ == "__main__":
    main()
