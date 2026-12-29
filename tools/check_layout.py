"""把白模布局叠回卫星图，检查对不对齐：python tools/check_layout.py
黄线 = 描的屋顶，红线 = 修正后的墙脚。输出 reference/maps/layout_check.png（不进 Git）。"""
from pathlib import Path

from PIL import Image, ImageDraw

import campus_layout as c

MAPS = Path(__file__).resolve().parent.parent / "reference" / "maps"
K = 2


def main():
    im = Image.open(MAPS / "satellite_mosaic.png").convert("RGB")
    im = im.resize((im.width * K, im.height * K), Image.BICUBIC)
    d = ImageDraw.Draw(im, "RGBA")

    def line(p, color, w=2):
        p = [(x * K, y * K) for x, y in p]
        d.line(p + p[:1], fill=color, width=w)

    for _, _, p, _, color in c.SURFACES:
        line(p, (0, 220, 255, 200), 1)
    for p in [c.RIVER] + [p for _, p in c.PONDS]:
        line(p, (60, 120, 255, 255))
    for _, _, p, *_ in c.STRUCTURES:
        line(p, (255, 0, 255, 255), 1)
    for _, _, p, *_ in c.BUILDINGS:
        line(p, (255, 230, 0, 255), 1)
    for _, _, p, h0, *_ in c.ground_buildings():
        if h0 == 0:
            line(p, (255, 40, 40, 255))
    line(c.BOUNDARY, (255, 255, 255, 255), 1)
    ts = c.trees()
    for x, y, r, _ in ts:
        q = r * 100 / c.CM_PER_PX * K
        d.ellipse((x * K - q, y * K - q, x * K + q, y * K + q), outline=(0, 255, 90, 160))
    im.crop((170 * K, 340 * K, 820 * K, 1700 * K)).save(MAPS / "layout_check.png")
    print("楼", len(c.BUILDINGS), "地面", len(c.SURFACES), "小件", len(c.STRUCTURES), "树", len(ts))


if __name__ == "__main__":
    main()
