"""检查电脑是否准备好：python tools/check_env.py（只读，不改任何东西）"""
import ctypes
import json
import os
import shutil
import socket
import subprocess
import sys
import winreg
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UE_VERSION = "5.9"


def run(*cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=20,
                           encoding="utf-8", errors="replace")
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def ram_gb():
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in
            ("total", "avail", "tpage", "apage", "tvirt", "avirt", "ext")]
    s = Status()
    s.length = ctypes.sizeof(s)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.total / 2**30


def has_editor(folder):
    return bool(folder) and Path(folder, "Engine/Binaries/Win64/UnrealEditor.exe").exists()


def find_engine():
    """新版启动器把引擎位置记在注册表，旧版记在 LauncherInstalled.dat"""
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Epic Games\Unreal Engine\Builds") as key:
            folder = winreg.QueryValueEx(key, UE_VERSION)[0]
        if has_editor(folder):
            return folder
    except OSError:
        pass
    dat = Path(os.environ.get("PROGRAMDATA", "C:/ProgramData"),
               "Epic/UnrealEngineLauncher/LauncherInstalled.dat")
    try:
        apps = json.loads(dat.read_text(encoding="utf-8-sig"))["InstallationList"]
    except (OSError, ValueError, KeyError):
        return ""
    return next((a["InstallLocation"] for a in apps
                 if a.get("AppName") == f"UE_{UE_VERSION}"
                 and has_editor(a.get("InstallLocation"))), "")


def find_visual_studio():
    base = os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")
    return run(str(Path(base, "Microsoft Visual Studio/Installer/vswhere.exe")),
               "-latest", "-products", "*", "-property", "displayName")


def port_open(port):
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def checks():
    """逐项返回（状态, 名称, 说明）。状态：好 / 注意 / 缺"""
    ascii_path = str(ROOT).isascii()
    yield ("好" if ascii_path else "缺", "文件夹路径",
           str(ROOT) if ascii_path else f"{ROOT} 含中文，建工程前要改成英文名")
    ram = ram_gb()
    yield "好" if ram > 28 else "注意", "内存", f"{ram:.0f} GB（低于 32 GB 时，按 docs/方案.md 的省内存做法来）"
    gpu = run("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader")
    yield "好" if gpu else "注意", "显卡", gpu or "没有检测到 NVIDIA 显卡"
    free = shutil.disk_usage(ROOT).free / 2**30
    yield "好" if free > 150 else "注意", "本盘剩余空间", f"{free:.0f} GB"
    lfs = run("git", "lfs", "version")
    yield "好" if lfs else "缺", "Git LFS", lfs.split(" ")[0] or "未安装"
    engine = find_engine()
    yield "好" if engine else "缺", f"虚幻 {UE_VERSION}", engine or "未安装"
    vs = find_visual_studio()
    yield "好" if vs else "注意", "Visual Studio", vs or "未安装（写 C++ 时才需要）"
    project = ROOT / "Campus" / "Campus.uproject"
    yield "好" if project.exists() else "缺", "虚幻工程", (
        "Campus/Campus.uproject" if project.exists() else "还没有创建")
    online = port_open(8000)
    yield "好" if online else "注意", "8000 端口（MCP）", (
        "有程序在监听" if online else "没有响应：编辑器没开，或 MCP 没启动")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    for state, name, detail in checks():
        print(f"[{state}] {name}：{detail}")


if __name__ == "__main__":
    main()
