"""大面积取色：框住一整面墙，自动去掉窗、树、天，算这面墙的平均颜色和「旧不旧」的几个数，拿照片和游戏截图比。

用法：python tools/wall_area.py 输出.jpg 名字:x0,y0,x1,y1[,类] …        框是 0～1 的比例；类 = 白（默认，浅色墙）/ 砖（红砖橙砖）/ 灰
名字：P0004 这类是仓库照片；rv_xx 是 generated/shots 里的截图；其余当文件路径或 --cache 目录里的文件名后缀。
每面墙输出：亮度（线性，中位数）、暗处/亮处（10%、90% 分位和中位数的比）、r/g、b/g（大于 1 偏红/偏蓝）、大片不匀（模糊后的起伏）、细处花（去掉大片后的起伏）。
校庆片 V0001 调过色，不许拿来取色。"""
import glob, os, sys
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = os.environ.get("WALL_CACHE", "")


def load(k):
    if k.startswith("rv_"):
        f = ROOT / "generated/shots" / (k + ".png")
    elif k[0] == "P" and k[1:].isdigit():
        f = glob.glob(str(ROOT / "reference/photos/**" / (k + ".*")), recursive=True)[0]
    else:
        f = k if os.path.exists(k) else glob.glob(os.path.join(CACHE, "*-" + k + ".*"))[0]
    a = cv2.imdecode(np.fromfile(str(f), np.uint8), 1)
    if not k.startswith("rv_"):
        m = np.nonzero(a.max(2) > 30)
        a = a[m[0].min():m[0].max() + 1, m[1].min():m[1].max() + 1]
    return a


def lin(c):
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def wall(a, kind):
    """墙的像素：先按类挑颜色，再只留离主色近的，最后去掉窗框一类的碎块。"""
    p = lin(a[..., ::-1] / 255.)
    Y = p @ [.2126, .7152, .0722]
    rg, bg = p[..., 0] / (p[..., 1] + 1e-4), p[..., 2] / (p[..., 1] + 1e-4)
    m = {"白": (rg > .85) & (rg < 1.45) & (bg > .5) & (bg < 1.45), "灰": (rg > .7) & (rg < 1.3) & (bg > .6) & (bg < 1.7), "砖": (rg > 1.35) & (bg < 1.0)}[kind]
    top = np.percentile(Y[m], 75) if m.any() else 1
    m &= (Y > top * .38) & (Y < top * 1.9)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    return p, Y, m


def stats(k, box, kind):
    a = load(k)
    h, w = a.shape[:2]
    a = a[int(box[1] * h):int(box[3] * h), int(box[0] * w):int(box[2] * w)]
    s = 640 / max(a.shape[:2])
    a = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    p, Y, m = wall(a, kind)
    c = np.median(p[m], 0)
    y = float(np.median(Y[m]))
    lo, hi = np.percentile(Y[m], (10, 90)) / y
    W = m.astype(np.float32)
    bl = cv2.GaussianBlur((Y * W).astype(np.float32), (0, 0), 22) / (cv2.GaussianBlur(W, (0, 0), 22) + 1e-3)
    big = float(bl[m].std() / y)
    fine = float((Y - bl)[m].std() / y)
    v = a.copy()
    v[~m] = (v[~m] * .25).astype(np.uint8)
    t = np.zeros((260, 330, 3), np.uint8)
    q = min(330 / v.shape[1], 225 / v.shape[0])
    v = cv2.resize(v, None, fx=q, fy=q, interpolation=cv2.INTER_AREA)
    t[:v.shape[0], :v.shape[1]] = v
    cv2.rectangle(t, (270, 228), (329, 259), tuple(int(x) for x in np.median(a[m], 0)), -1)
    cv2.putText(t, k, (3, 252), 0, .55, (0, 255, 255), 1)
    return (k, m.mean(), y, lo, hi, c[0] / c[1], c[2] / c[1], big, fine), t


def main():
    T = []
    print("%-9s %5s %6s %5s %5s %6s %6s %6s %6s" % ("图", "墙占", "亮度", "暗处", "亮处", "r/g", "b/g", "大片", "细处"))
    for q in sys.argv[2:]:
        k, _, r = q.rpartition(":")
        v = r.split(",")
        o, t = stats(k, [float(x) for x in v[:4]], v[4] if len(v) > 4 else "白")
        print("%-9s %5.2f %6.3f %5.2f %5.2f %6.3f %6.3f %6.3f %6.3f" % ((o[0][-9:],) + o[1:]))
        T.append(t)
    T += [np.zeros_like(T[0])] * (-len(T) % 6)
    cv2.imencode(".jpg", np.vstack([np.hstack(T[i:i + 6]) for i in range(0, len(T), 6)]))[1].tofile(sys.argv[1])


main()
