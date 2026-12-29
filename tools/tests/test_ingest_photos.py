import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ingest_photos as ip


@pytest.fixture
def root(tmp_path):
    (tmp_path / "reference/inbox/走廊").mkdir(parents=True)
    return tmp_path


def photo(path, size=(4000, 3000), color="red", focal=None, orientation=None, when=None):
    exif = Image.Exif()
    if orientation:
        exif[0x0112] = orientation
    detail = exif.get_ifd(0x8769)
    if focal:
        detail[0xA405] = focal
    if when:
        detail[0x9003] = when
    Image.new("RGB", size, color).save(path, exif=exif)


def test_archives_and_indexes(root):
    src = root / "reference/inbox/走廊/a.jpg"
    photo(src, focal=24, when="2026:12:20 10:00:00")
    original = src.read_bytes()
    result = ip.ingest(root)
    assert result["added"] == [("P0001", str(Path("走廊/a.jpg")), "")]
    assert not src.exists()
    assert (root / "reference/photos/走廊/P0001.jpg").read_bytes() == original
    with Image.open(root / "reference/previews/走廊/P0001.jpg") as im:
        assert max(im.size) == ip.PREVIEW_SIZE
    row = ip.read_index(root / "reference/photo_index.csv")[0]
    assert (row["地点"], row["宽"], row["等效焦距"]) == ("走廊", "4000", "24")


def test_rotated_photo_reports_upright_size(root):
    photo(root / "reference/inbox/走廊/a.jpg", orientation=6)
    ip.ingest(root)
    row = ip.read_index(root / "reference/photo_index.csv")[0]
    assert (row["宽"], row["高"]) == ("3000", "4000")


def test_duplicate_stays_in_inbox_and_numbers_continue(root):
    inbox = root / "reference/inbox/走廊"
    photo(inbox / "a.jpg")
    ip.ingest(root)
    photo(inbox / "again.jpg")
    photo(inbox / "b.jpg", color="blue")
    result = ip.ingest(root)
    assert [d[1] for d in result["duplicate"]] == ["P0001"]
    assert (inbox / "again.jpg").exists()
    assert result["added"][0][0] == "P0002"


def test_bad_file_does_not_stop_the_rest(root):
    inbox = root / "reference/inbox/走廊"
    (inbox / "a.heic").write_bytes(b"broken")
    (inbox / "note.txt").write_text("x")
    photo(inbox / "b.jpg")
    result = ip.ingest(root)
    assert len(result["skipped"]) == 2 and len(result["added"]) == 1
    assert (inbox / "a.heic").exists()


def test_warns_on_compressed_and_ultrawide(root):
    photo(root / "reference/inbox/走廊/a.jpg", size=(1440, 1080), focal=13)
    note = ip.ingest(root)["added"][0][2]
    assert "压缩" in note and "超广角" in note and "没有拍摄信息" in note


def test_video_and_unsorted(root):
    (root / "reference/inbox/walk.mp4").write_bytes(b"video")
    ip.ingest(root)
    assert (root / "reference/videos/未分类/V0001.mp4").exists()


def test_dry_run_changes_nothing(root):
    photo(root / "reference/inbox/走廊/a.jpg")
    before = sorted(root.rglob("*"))
    assert len(ip.ingest(root, dry_run=True)["added"]) == 1
    assert sorted(root.rglob("*")) == before
