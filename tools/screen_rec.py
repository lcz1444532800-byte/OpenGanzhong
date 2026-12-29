"""录游戏窗口（只录这一个窗口，别的窗口不会被录进去），转成手机能放的 mp4。只用 Windows 自带的功能，不装别的。

录：python tools/screen_rec.py rec 名字 [最多几秒]   看到 generated/video/名字.stop 就停
转：python tools/screen_rec.py mp4 名字 [码率 kbps]
"""
import ctypes
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes as W

import cv2
import numpy as np

DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "generated", "video")
FPS, SIZE = 30, (1280, 720)
u, g = ctypes.windll.user32, ctypes.windll.gdi32
for f, r, a in ((u.GetWindowDC, W.HDC, [W.HWND]), (g.CreateCompatibleDC, W.HDC, [W.HDC]), (g.CreateCompatibleBitmap, W.HBITMAP, [W.HDC, ctypes.c_int, ctypes.c_int]), (g.SelectObject, W.HGDIOBJ, [W.HDC, W.HGDIOBJ]),
                (u.PrintWindow, W.BOOL, [W.HWND, W.HDC, W.UINT]), (g.GetDIBits, ctypes.c_int, [W.HDC, W.HBITMAP, W.UINT, W.UINT, ctypes.c_void_p, ctypes.c_void_p, W.UINT])):
    f.restype, f.argtypes = r, a


def find(key):
    """标题里带 key 的最大的可见窗口。"""
    out = []

    def each(h, _):
        n = ctypes.create_unicode_buffer(300)
        u.GetWindowTextW(W.HWND(h), n, 300)
        r = W.RECT()
        u.GetClientRect(W.HWND(h), ctypes.byref(r))
        if key.lower() in n.value.lower() and u.IsWindowVisible(W.HWND(h)):
            out.append((r.right * r.bottom, h, n.value, (r.right, r.bottom)))
        return True
    u.EnumWindows(ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)(each), 0)
    return max(out) if out else None


class Grab:
    def __init__(s, h):
        s.h = h
        r = W.RECT()
        u.GetClientRect(W.HWND(h), ctypes.byref(r))
        s.w, s.H = r.right, r.bottom
        d = u.GetWindowDC(h)
        s.dc = g.CreateCompatibleDC(d)
        s.bm = g.CreateCompatibleBitmap(d, s.w, s.H)
        g.SelectObject(s.dc, s.bm)
        s.buf = np.empty((s.H, s.w, 4), np.uint8)
        s.hd = (ctypes.c_int32 * 10)(40, s.w, -s.H, 1 | (32 << 16), 0, 0, 0, 0, 0, 0)

    def __call__(s):
        u.PrintWindow(s.h, s.dc, 3)              # 3 = 只要窗口里面 + 连显卡画的也要
        g.GetDIBits(s.dc, s.bm, 0, s.H, s.buf.ctypes.data, ctypes.byref(s.hd), 0)
        return s.buf[..., :3]


def fit(im):
    """裁成 16:9 再缩小。"""
    h, w = im.shape[:2]
    if w * 9 > h * 16:
        x = (w - h * 16 // 9) // 2
        im = im[:, x:x + h * 16 // 9]
    else:
        y = (h - w * 9 // 16) // 2
        im = im[y:y + w * 9 // 16]
    return cv2.resize(im, SIZE, interpolation=cv2.INTER_AREA)


def rec(name, key="开放赣中录屏", limit=900):
    stop = f"{DIR}/{name}.stop"
    if os.path.exists(stop):
        os.remove(stop)
    t0 = time.time()
    while not (q := find(key)) and time.time() - t0 < 120:
        time.sleep(.3)
    if not q:
        return print("没找到窗口", key)
    print("录", q[2], q[3], flush=True)
    grab, k, n, part, vw = Grab(q[1]), 0, 0, 0, None
    t0 = time.perf_counter()
    while not os.path.exists(stop) and k < limit * FPS:
        if k % (60 * FPS) == 0 or vw is None:
            if vw:
                vw.release()
            vw = cv2.VideoWriter(f"{DIR}/{name}_{part:02d}.avi", cv2.CAP_OPENCV_MJPEG, cv2.VideoWriter_fourcc(*"MJPG"), FPS, SIZE)
            vw.set(cv2.VIDEOWRITER_PROP_QUALITY, 88)
            part += 1
        im = fit(grab())
        n += 1
        due = int((time.perf_counter() - t0) * FPS) + 1
        for _ in range(max(1, min(due - k, 30))):          # 来不及就重复上一张，时间不走样
            vw.write(im)
            k += 1
        d = t0 + k / FPS - time.perf_counter()
        if d > 0:
            time.sleep(d)
    vw.release()
    json.dump(dict(frames=k, real=n, parts=part, sec=k / FPS), open(f"{DIR}/{name}.json", "w"))
    print("录完", k / FPS, "秒，真正抓到每秒", round(n / (k / FPS), 1), "张", flush=True)


PS = r"""
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null=[Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime]; $null=[Windows.Media.Editing.MediaComposition,Windows.Media.Editing,ContentType=WindowsRuntime]
$null=[Windows.Media.Editing.MediaClip,Windows.Media.Editing,ContentType=WindowsRuntime]; $null=[Windows.Media.MediaProperties.MediaEncodingProfile,Windows.Media.MediaProperties,ContentType=WindowsRuntime]
$null=[Windows.Media.Transcoding.TranscodeFailureReason,Windows.Media.Transcoding,ContentType=WindowsRuntime]
$M=[System.WindowsRuntimeSystemExtensions].GetMethods()
$op=($M | ?{$_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'})[0]
$pg=($M | ?{$_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperationWithProgress`2'})[0]
function Wait-Op($t,$o){$k=$op.MakeGenericMethod($t).Invoke($null,@($o)); $k.Wait(); $k.Result}
$c=New-Object Windows.Media.Editing.MediaComposition
$add=[System.Collections.Generic.ICollection[Windows.Media.Editing.MediaClip]].GetMethod('Add')
foreach($f in 'FILES'.Split('|')){ $s=Wait-Op ([Windows.Storage.StorageFile]) ([Windows.Storage.StorageFile]::GetFileFromPathAsync($f)); $q=Wait-Op ([Windows.Media.Editing.MediaClip]) ([Windows.Media.Editing.MediaClip]::CreateFromFileAsync($s)); [void]$add.Invoke($c.Clips,@($q)) }
$d=Wait-Op ([Windows.Storage.StorageFolder]) ([Windows.Storage.StorageFolder]::GetFolderFromPathAsync('OUTDIR'))
$o=Wait-Op ([Windows.Storage.StorageFile]) ($d.CreateFileAsync('OUTNAME',[Windows.Storage.CreationCollisionOption]::ReplaceExisting))
$p=[Windows.Media.MediaProperties.MediaEncodingProfile]::CreateMp4([Windows.Media.MediaProperties.VideoEncodingQuality]::SIZE)
$p.Video.Bitrate=RATE; $p.Video.FrameRate.Numerator=30; $p.Video.FrameRate.Denominator=1; $p.Audio=$null
$k=$pg.MakeGenericMethod([Windows.Media.Transcoding.TranscodeFailureReason],[double]).Invoke($null,@($c.RenderToFileAsync($o,[Windows.Media.Editing.MediaTrimmingPreference]::Fast,$p))); $k.Wait(); $k.Result
"""


def mp4(name, kbps=2200, size="HD720p", out=None):
    out = out or name
    n = json.load(open(f"{DIR}/{name}.json"))["parts"]
    d = os.path.abspath(DIR)
    s = PS.replace("FILES", "|".join(os.path.join(d, f"{name}_{i:02d}.avi") for i in range(n))).replace("OUTDIR", d).replace("OUTNAME", out + ".mp4").replace("RATE", str(int(kbps) * 1000)).replace("::SIZE", "::" + size)
    p = f"{d}/_{out}.ps1"
    open(p, "w", encoding="utf-8-sig").write(s)
    r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", p], capture_output=True, text=True, errors="replace")
    print(r.stdout[-300:], r.stderr[-900:])
    os.remove(p)
    print(out + ".mp4", os.path.getsize(f"{d}/{out}.mp4") // 1024, "KB", flush=True)


def split(name, at, size="HD720p", mb=26.5):
    """把成片按时间点切成几份，每份不超过 mb 兆：手机端一次只收 30 MB。at = 各份的起点（秒），末尾再放总长。"""
    d = os.path.abspath(DIR)

    def one(k):
        a, b = at[k], at[k + 1]
        out = f"{name}_{k + 1}"
        trim = f"$q.TrimTimeFromStart=[TimeSpan]::FromSeconds({a}); $q.TrimTimeFromEnd=[TimeSpan]::FromSeconds([Math]::Max(0,$q.OriginalDuration.TotalSeconds-{b})); [void]$add.Invoke"
        s = PS.replace("FILES", os.path.join(d, name + ".mp4")).replace("OUTDIR", d).replace("OUTNAME", out + ".mp4").replace("[void]$add.Invoke", trim).replace("]::Fast", "]::Precise")
        s = s.replace("RATE", str(int(min(3200, mb * 8000 / (b - a)) * 1000))).replace("::SIZE", "::" + size)
        p = f"{d}/_{out}.ps1"
        open(p, "w", encoding="utf-8-sig").write(s)
        r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", p], capture_output=True, text=True, errors="replace")
        os.remove(p)
        print(out, b - a, "秒", os.path.getsize(f"{d}/{out}.mp4") // 1024, "KB", r.stderr[-500:], flush=True)
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(one, range(len(at) - 1)))


if __name__ == "__main__":
    a = sys.argv
    rec(a[2], limit=int(a[3]) if len(a) > 3 else 900) if a[1] == "rec" else mp4(a[2], *(a[3:4]))
