"""把南区本地坐标（米）的机位和目标点换成截图工具要的参数。用法：python tools/cam.py x y z tx ty tz"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campus_layout as c  # noqa: E402

p = [float(v) for v in sys.argv[1:7]]
a, (ox, oy) = math.radians(3.0), c.to_world([(500, 1524)])[0]


def w(x, y, z):
    return ox + (x * math.cos(a) - y * math.sin(a)) * 100, oy + (x * math.sin(a) + y * math.cos(a)) * 100, z * 100


s, t = w(*p[:3]), w(*p[3:])
d = [q - k for q, k in zip(t, s)]
print(json.dumps({"captureTransform": {
    "translation": dict(zip("xyz", (round(v, 1) for v in s))),
    "rotation": {"pitch": round(math.degrees(math.atan2(d[2], math.hypot(d[0], d[1]))), 2), "yaw": round(math.degrees(math.atan2(d[1], d[0])), 2), "roll": 0},
    "scale3D": {"x": 1, "y": 1, "z": 1}}}))
