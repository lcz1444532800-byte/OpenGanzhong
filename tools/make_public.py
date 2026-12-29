"""导出能公开的版本（推到 GitHub 的那份）：python tools/make_public.py [--assets]

文本取自最近一次提交，写到 generated/public/（自己是一个独立的 Git 仓库，不带开发历史）；
加 --assets 再把自制的虚幻资产打成 generated/OpenGanzhong-Content.zip，放到 GitHub 的 Releases。
不能公开的：Epic 模板、Fab 扫描树和用它拼的树、动捕改来的动作（决定 40、52）、照片索引、别人的帖子编号、本机信息。
"""
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "generated" / "public"
ZIP = ROOT / "generated" / "OpenGanzhong-Content.zip"
TEXT = {".py", ".md", ".csv", ".txt", ".html", ".ini", ".json", ".cpp", ".sh", ".uproject", ""}

SKIP = ("Campus/Content/", ".gitattributes", "reference/photo_index.csv",
        "reference/character/default_girl_turnaround.webp", "docs/images/girl_compare.jpg")  # 来源说不清的旧人物图
DROP = ("旧文件夹", "以后只用新文件夹", "上海服务器的配置")  # 整行去掉
SWAP = [(r"C:\\Users\\[^\\`]+", r"%USERPROFILE%"), (r"(?<!\d)[67]\d{18}(?!\d)", "（编号略）"),
        (r"很可能是代理软件[^。]*。", "原因没有查明。"), ("上海服务器", "云服务器"),
        (r"`?D:\\Unreal Engine\\Engine\\Config\\UserEngine\.ini`?", "用户目录下的 `Unreal Engine/Engine/Config/UserEngine.ini`"),
        (r"（本机「文档」文件夹就是[^）]*）", "")]
BAD = [r"\b1\d{4}\\", r"Users[\\/]\w", r"[\w.]+@(?!localhost)[\w-]+\.\w+", r"SecurityToken=", r"gh[pousr]_\w{20}", r"(?<!\d)[67]\d{18}(?!\d)", "FlClash"]

NOT_OURS = ("Campus/Content/Campus/Character/Sakura/Anim/", "Campus/Content/Campus/Character/Sakura/Motion/",
            "Campus/Content/Campus/Character/Sakura/ABP_Sakura", "Campus/Content/Campus/Env/AS_Swim")
KIT = ("CedarA", "CedarB", "Mound", "TreeA", "TreeB", "TreeC", "TreeD", "TreeE", "TreeG", "TreeH", "TreeI", "TreeJ")  # import_detail.kit() 用扫描枝叶拼的
OURS = ("Campus/Content/Campus/", "Campus/Content/Maps/", "Campus/Content/__ExternalActors__/Maps/", "Campus/Content/__ExternalObjects__/Maps/")


def git(*a):
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, check=True).stdout


def clean(text):
    text = "".join(s for s in text.splitlines(True) if not any(d in s for d in DROP))
    for a, b in SWAP:
        text = re.sub(a, b, text)
    return text


def tracked():
    return [f for f in git("ls-tree", "-r", "-z", "--name-only", "HEAD").decode("utf-8").split("\0") if f]


def source():
    old = [p for p in OUT.rglob("*") if p.is_file() and ".git" not in p.relative_to(OUT).parts] if OUT.exists() else []
    new, bad = set(), []
    for f in tracked():
        if f.startswith(SKIP):
            continue
        p = OUT / f
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix in TEXT:
            raw = git("show", "HEAD:" + f).decode("utf-8")
            t = raw if f == "tools/make_public.py" else clean(raw)
            bad += [(f, m.group()) for b in BAD for m in re.finditer(b, t) if f != "tools/make_public.py"]
            p.write_bytes(t.encode("utf-8"))
        else:
            p.write_bytes((ROOT / f).read_bytes())  # 图片走 LFS，取工作区里的真文件
        new.add(p)
    p = OUT / ".gitattributes"
    p.write_text("* text=auto\n*.png binary\n*.jpg binary\n", encoding="utf-8", newline="\n")
    new.add(p)
    for p in old:  # 只删这个脚本以前导出、现在不该有的
        if p not in new:
            p.unlink()
    print("文件", len(new), "共 %.1f MB" % (sum(p.stat().st_size for p in new) / 1e6))
    if bad:
        sys.exit("还有不该公开的内容：%s" % bad[:20])


def assets():
    n, skipped = 0, []
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for f in tracked():
            if not f.startswith(OURS):
                continue
            data, name = (ROOT / f).read_bytes(), Path(f).stem
            theirs = f.startswith(NOT_OURS) or name in {"SM_" + k for k in KIT} or "Himalayan_Cedar" in name
            if "/__External" not in f:  # 摆在关卡里的物体只是引用，不含素材本身
                theirs = theirs or b"Megaplant_Library" in data
            if theirs:
                skipped.append(f)
            else:
                z.write(ROOT / f, f)
                n += 1
        z.write(ROOT / "LICENSE", "LICENSE-OpenGanzhong.txt")
    print("资产", n, "跳过", len(skipped), "压缩包 %.0f MB" % (ZIP.stat().st_size / 1e6))
    print("\n".join(s for s in skipped if "/Anim/" not in s))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    source()
    if "--assets" in sys.argv:
        assets()
