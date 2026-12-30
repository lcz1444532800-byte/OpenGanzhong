"""竖屏短片（抖音用，1080×1920）：从 film.py 录下的帧里挑镜头，配字幕和自己合成的音乐，只用 Windows 自带的转码。

python tools/film_short.py sheet   每个镜头抽几张看样 → generated/video/short_sheet.jpg
python tools/film_short.py         出片 → generated/video/ganzhong_open.mp4
字幕用 Noto Sans SC（开源字体）。镜头和字都在 SHOTS、TEXT 里改；一小节 72 帧（2.4 秒），镜头切在小节上。
"""
import os
import subprocess
import sys
import wave
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import film_cut
import screen_rec

DIR, NAME, W, H, FPS, BAR, MIX = screen_rec.DIR, "ganzhong_open", 1080, 1920, 30, 72, 8
# 录像名, 从哪帧, 到哪帧, 占几小节（帧数和时长对不上就是快放或慢放）
SHOTS = [("t6", 328, 408, 1), ("t4", 2413, 2493, 1), ("t4", 7500, 7668, 2), ("t5", 1310, 1390, 1), ("t4", 3428, 3508, 1),
         ("t6", 440, 520, 1), ("t5", 4356, 4436, 1), ("t4", 3980, 4060, 1), ("t4", 7680, 7831, 2)]   # 用户要求：不出现人物
# 第几小节起, 到第几小节, [(字, 字号, 字重)…]
TEXT = [(.15, 1.9, [("开放赣中", 132, "Black"), ("赣榆高级中学虚幻引擎复刻项目", 56, "Bold")]),
        (2.5, 3.9, [("现已开源", 190, "Black")]),
        (4.1, 6.9, [("自制代码、模型、贴图", 78, "Bold"), ("可自由使用与二次开发", 78, "Bold")]),
        (7.1, 8.9, [("欢迎共同开发", 118, "Black")]),
        (9.15, 11, [("GitHub 搜索", 64, "Medium"), ("OpenGanzhong", 102, "Black"), ("项目仍在开发中，暂无可直接游玩的版本", 42, "Bold"), ("校友个人项目，非学校官方", 42, "Bold")])]
N = sum(s[3] for s in SHOTS) * BAR


def crop(take, i):
    im = cv2.imread(f"{DIR}/{take}/{i:06d}.jpg")
    h, w = im.shape[:2]
    k = h * W // H
    return cv2.resize(im[:, (w - k) // 2:(w - k) // 2 + k], (W, H), interpolation=cv2.INTER_CUBIC)


def plan():
    """每一帧 = [(录像, 帧号, 权重)…]。镜头之间短叠化。"""
    out = []
    for take, a, b, bars in SHOTS:
        n = bars * BAR + MIX
        f = [(take, int(round(a + (b - a) * k / (n - 1)))) for k in range(n)]
        if out:
            for k in range(MIX):
                t = (k + 1) / (MIX + 1)
                out[k - MIX] = [(*out[k - MIX][0][:2], 1 - t), (*f[k], t)]
            f = f[MIX:]
        out += [[(*x, 1.)] for x in f]
    return out[:N]


def card(rows):
    """一屏字：白字加柔影。放在中间偏下，躲开抖音底部的文案和右边的按钮。"""
    m, y = Image.new("L", (W, H)), 1080
    d = ImageDraw.Draw(m)
    y -= sum(int(s * 1.42) for _, s, _ in rows) // 2 - 130
    for t, s, wt in rows:
        f = ImageFont.truetype("C:/Windows/Fonts/NotoSansSC-VF.ttf", s)
        f.set_variation_by_name(wt)
        if d.textlength(t, font=f) > W - 110:
            sys.exit("字太宽：" + t)
        d.text((W / 2, y + s * .71), t, font=f, fill=255, anchor="mm")
        y += int(s * 1.42)
    a = np.asarray(m, np.float32) / 255
    sh = np.clip(cv2.GaussianBlur(a, (0, 0), 7) * .75 + cv2.GaussianBlur(a, (0, 0), 38) * .95, 0, .72)
    return a[..., None], sh[..., None]


def frames():
    seq = plan()
    bad = set().union(*(film_cut.stray(t, a, b + 1) for t, a, b, _ in SHOTS))
    print("截错的帧", sorted(bad), flush=True)
    cards = [[a * BAR, b * BAR, *card(r)] for a, b, r in TEXT]
    cards[-1][3] = np.maximum(cards[-1][3], .62)        # 最后一屏整个压暗，小字才看得清

    def one(k):
        q = [(t, i - 1 if (t, i) in bad else i, w) for t, i, w in seq[k]]
        im = sum(crop(t, i).astype(np.float32) * w for t, i, w in q)
        for a, b, tx, sh in cards:
            o = min((k - a) / 9, 1 if b * 1. >= N else (b - k) / 9, 1)
            if o > 0:
                o = o * o * (3 - 2 * o)
                im = im * (1 - sh * o) * (1 - tx * o) + 252 * tx * o
        im *= min(1, (k + 4) / 10, (N - k) / 20)
        return np.clip(im, 0, 255).astype(np.uint8)
    return one


def music(path):
    """柔和的钢琴、铺底、低音，C 大调，每小节一个和弦；「现已开源」那一下加重。"""
    sr = 48000
    L = int(N / FPS * sr)
    out, rng = np.zeros((L + sr * 4, 2)), np.random.default_rng(5)

    def add(t, y, v, pan=0.):
        i = int(t * sr)
        y = y[:max(0, len(out) - i)]
        out[i:i + len(y)] += y[:, None] * v * np.array([1 - pan, 1 + pan])

    def hz(m):
        return 440 * 2 ** ((m - 69) / 12)

    def key(m, sec=2.6):
        t = np.arange(int(sec * sr)) / sr
        y = sum(np.sin(2 * np.pi * hz(m) * h * (1 + 2e-4 * h * h) * t) * np.exp(-t * (1.3 + .9 * h)) / h ** 1.7 for h in range(1, 8))
        return y * np.minimum(t / .004, 1) * np.minimum((sec - t) / .2, 1)

    def pad(m, sec):
        t = np.arange(int(sec * sr)) / sr
        y = sum(np.sin(2 * np.pi * hz(m) * (1 + d) * t + p) for d, p in ((-.0017, 0), (0, 1), (.0019, 2)))
        return y * np.minimum(1, np.minimum(t / .7, (sec - t) / .7))
    bar = BAR / FPS
    ch = [(41, 60, 64, 69), (43, 59, 62, 67), (40, 59, 64, 67), (45, 60, 64, 72)] * 2 + [(41, 60, 65, 69), (43, 59, 62, 67), (48, 60, 64, 67)]
    for b, c in enumerate(ch):
        t, full = b * bar, 2 <= b < 10
        for m in c[1:]:
            add(t, pad(m, bar + .7), .020 if full else .014)
        add(t, key(c[0], 3), .20)
        last = b == len(ch) - 1
        for k, j in enumerate((1, 2, 3, 2, 1, 2, 3, 2) if full else (1, 2, 3, 2)):
            if last and k:
                break
            s = bar / (8 if full else 4)
            add(t + k * s + rng.uniform(0, .006), key(c[j] + (12 if k % 4 == 2 else 0)), .11 * rng.uniform(.8, 1), (-.25, .25)[k % 2])
        if full:
            for k in range(4):
                x = np.arange(int(.32 * sr)) / sr
                if k % 2 == 0:
                    add(t + k * bar / 4, np.sin(2 * np.pi * (48 * x + 5 * (1 - np.exp(-x * 30)))) * np.exp(-x * 13), .30)
                e = np.diff(rng.normal(size=len(x)), prepend=0) * np.exp(-x * 70)
                add(t + (k + .5) * bar / 4, e, .018, .2)
    for m, v in ((36, .3), (72, .16), (76, .14), (79, .14), (84, .1)):
        add(2.5 * bar, key(m, 3.5), v)
    from scipy.signal import fftconvolve
    x = np.arange(int(1.9 * sr)) / sr
    ir = np.stack([fftconvolve(rng.normal(size=len(x)), np.ones(9) / 9, "same") * np.exp(-x * 3.6) for _ in "lr"], 1)
    ir /= np.sqrt((ir ** 2).sum(0))
    wet = np.stack([fftconvolve(out[:, i], ir[:, i])[:len(out)] for i in (0, 1)], 1)
    y = (out + wet * .28)[:L]
    y = np.tanh(y / np.abs(y).max() * 1.25) * .82
    y *= np.minimum(1, (L - np.arange(L)) / (1.2 * sr))[:, None]
    with wave.open(path, "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes((y * 32767).astype("<i2").tobytes())


def encode(kbps=8000):
    d = os.path.abspath(DIR)
    s = screen_rec.PS.replace("FILES", f"{d}\\{NAME}.avi").replace("OUTDIR", d).replace("OUTNAME", NAME + ".mp4").replace("RATE", str(kbps * 1000)).replace("::SIZE", "::HD1080p")
    s = s.replace("$p.Audio=$null", rf"""$p.Video.Width={W}; $p.Video.Height={H}
$null=[Windows.Media.Editing.BackgroundAudioTrack,Windows.Media.Editing,ContentType=WindowsRuntime]
$w=Wait-Op ([Windows.Storage.StorageFile]) ([Windows.Storage.StorageFile]::GetFileFromPathAsync('{d}\{NAME}.wav'))
$t=Wait-Op ([Windows.Media.Editing.BackgroundAudioTrack]) ([Windows.Media.Editing.BackgroundAudioTrack]::CreateFromFileAsync($w))
[void][System.Collections.Generic.ICollection[Windows.Media.Editing.BackgroundAudioTrack]].GetMethod('Add').Invoke($c.BackgroundAudioTracks,@($t))""")
    p = f"{d}/_{NAME}.ps1"
    open(p, "w", encoding="utf-8-sig").write(s)
    r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", p], capture_output=True, text=True, errors="replace")
    os.remove(p)
    print(r.stdout[-300:], r.stderr[-900:])
    print(NAME + ".mp4", os.path.getsize(f"{d}/{NAME}.mp4") / 1e6, "MB")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cv2.setNumThreads(2)
    one = frames()
    with ThreadPoolExecutor(8) as ex:
        if sys.argv[1:] == ["sheet"]:
            r = list(ex.map(lambda k: cv2.resize(one(k), (270, 480), interpolation=cv2.INTER_AREA), np.linspace(20, N - 30, 18).astype(int)))
            cv2.imwrite(f"{DIR}/short_sheet.jpg", np.vstack([np.hstack(r[i:i + 9]) for i in (0, 9)]))
            sys.exit()
        music(f"{DIR}/{NAME}.wav")
        vw = cv2.VideoWriter(f"{DIR}/{NAME}.avi", cv2.CAP_OPENCV_MJPEG, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
        vw.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
        for c in range(0, N, 24):
            for im in ex.map(one, range(c, min(c + 24, N))):
                vw.write(im)
        vw.release()
    encode()
    os.remove(f"{DIR}/{NAME}.avi")
