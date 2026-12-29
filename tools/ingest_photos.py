"""整理新照片：把 reference/inbox/<地点>/ 里的照片和视频编号归档，并登记到索引。

用法：
    python tools/ingest_photos.py            整理
    python tools/ingest_photos.py --dry-run  只看会做什么，不动文件

原文件只改名、换位置，内容不变。重复的文件留在 inbox，由用户决定是否删除。
"""
import argparse
import csv
import hashlib
import re
import sys
from datetime import date
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
PHOTO_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".dng"}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv"}
FIELDS = ["编号", "类型", "地点", "文件", "预览", "宽", "高", "拍摄时间", "设备",
          "等效焦距", "有GPS", "提醒", "内容描述", "原文件名", "入库日期", "sha256"]
PREVIEW_SIZE = 1600

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_index(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_index(path, rows):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def next_number(rows, prefix):
    nums = [int(m[1]) for r in rows if (m := re.fullmatch(prefix + r"(\d+)", r["编号"]))]
    return max(nums, default=0) + 1


def inspect_photo(path, preview):
    """读取照片信息；preview 不为 None 时同时生成预览图。"""
    with Image.open(path) as im:
        exif = im.getexif()
        detail = exif.get_ifd(0x8769)
        upright = ImageOps.exif_transpose(im)
        w, h = upright.size
        focal = detail.get(0xA405)
        info = {
            "宽": w, "高": h,
            "拍摄时间": str(detail.get(0x9003, "")),
            "设备": str(exif.get(0x0110, "")).strip("\x00 "),
            "等效焦距": focal or "",
            "有GPS": "是" if exif.get_ifd(0x8825) else "否",
        }
        notes = []
        if max(w, h) < 2500:
            notes.append("分辨率低，可能被聊天软件压缩")
        if not info["拍摄时间"]:
            notes.append("没有拍摄信息，可能不是原图")
        if focal and focal < 20:
            notes.append("超广角，不要用来推算尺寸")
        info["提醒"] = "；".join(notes)
        if preview is not None:
            upright.thumbnail((PREVIEW_SIZE, PREVIEW_SIZE))
            preview.parent.mkdir(parents=True, exist_ok=True)
            upright.convert("RGB").save(preview, "JPEG", quality=85)
    return info


def ingest(root, dry_run=False):
    ref = root / "reference"
    inbox, index_path = ref / "inbox", ref / "photo_index.csv"
    rows = read_index(index_path)
    seen = {r["sha256"]: r["编号"] for r in rows}
    result = {"added": [], "duplicate": [], "skipped": []}

    files = sorted(p for p in inbox.rglob("*") if p.is_file() and p.name != ".gitkeep")
    for src in files:
        ext = src.suffix.lower()
        rel = src.relative_to(inbox)
        if ext not in PHOTO_EXT | VIDEO_EXT:
            result["skipped"].append((str(rel), "不是照片或视频"))
            continue
        digest = sha256(src)
        if digest in seen:
            result["duplicate"].append((str(rel), seen[digest]))
            continue

        is_photo = ext in PHOTO_EXT
        area = rel.parts[0] if len(rel.parts) > 1 else "未分类"
        prefix = "P" if is_photo else "V"
        number = f"{prefix}{next_number(rows, prefix):04d}"
        dest = ref / ("photos" if is_photo else "videos") / area / f"{number}{ext}"
        row = dict.fromkeys(FIELDS, "")
        if is_photo:
            preview = ref / "previews" / area / f"{number}.jpg"
            try:
                row.update(inspect_photo(src, None if dry_run else preview))
                row["预览"] = preview.relative_to(ref).as_posix()
            except Exception as e:  # 坏图或缺少解码器：留在 inbox，不影响其他照片
                preview.unlink(missing_ok=True)
                hint = "，HEIC 需要先安装 pillow-heif" if ext in {".heic", ".heif"} else ""
                result["skipped"].append((str(rel), f"打不开（{type(e).__name__}）{hint}"))
                continue
        row.update({"编号": number, "类型": "照片" if is_photo else "视频", "地点": area,
                    "文件": dest.relative_to(ref).as_posix(), "原文件名": src.name,
                    "入库日期": date.today().isoformat(), "sha256": digest})
        rows.append(row)
        seen[digest] = number
        if not dry_run:
            if dest.exists():
                raise FileExistsError(f"{dest} 已存在，但索引里没有它，请先检查索引")
            # 先写索引再移动。移动失败就撤回这一行，索引和文件始终一致。
            write_index(index_path, rows)
            try:
                dest.parent.mkdir(parents=True, exist_ok=True)
                src.rename(dest)
            except OSError:
                rows.pop()
                write_index(index_path, rows)
                raise
        result["added"].append((number, str(rel), row["提醒"]))
    return result


def main():
    parser = argparse.ArgumentParser(description="整理 reference/inbox 里的新照片")
    parser.add_argument("--dry-run", action="store_true", help="只显示结果，不动文件")
    args = parser.parse_args()
    result = ingest(ROOT, args.dry_run)
    print(("【试运行】" if args.dry_run else "") + f"入库 {len(result['added'])}，"
          f"重复 {len(result['duplicate'])}，跳过 {len(result['skipped'])}")
    for number, name, note in result["added"]:
        print(f"  {number}  {name}" + (f"  ⚠ {note}" if note else ""))
    for name, number in result["duplicate"]:
        print(f"  重复  {name}（和 {number} 相同，留在 inbox）")
    for name, why in result["skipped"]:
        print(f"  跳过  {name}：{why}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
