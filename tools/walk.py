"""不进游戏也能试走：用和角色一样大的胶囊体沿路线一步步扫，碰撞用的是关卡里真实的模型。

编辑器里：import walk; walk.go({"名字": [(x, y), (x, y), …]})，南区本地坐标（米）。
返回每条路走到哪、最高最低踩到多高、被什么挡住。它不能代替真角色试走（没有惯性、跳跃和坡度限制）。
"""
import math

import unreal

import shoot

R, HALF, STEP = 42, 96, 45  # 厘米：胶囊半径、半高、能抬多高的脚


def _hit(w, a, b, r=R, h=HALF):
    t = unreal.SystemLibrary.capsule_trace_single(w, a, b, r, h, unreal.TraceTypeQuery.TRACE_TYPE_QUERY1, False, [], unreal.DrawDebugTrace.NONE, True)
    return t.to_tuple() if t else None


def go(paths, z0=1.5):
    w = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    V, out = unreal.Vector, {}
    for name, pts in paths.items():
        p = shoot._world(*pts[0], z0)
        h = _hit(w, V(p.x, p.y, p.z + 100), V(p.x, p.y, p.z - 600))
        if not h:
            out[name] = "起点脚下没有地面"
            continue
        z, zs, stop, n = h[4].z, [], None, 0
        for a, b in zip(pts, pts[1:]):
            A, B = shoot._world(*a, 0), shoot._world(*b, 0)
            k = max(1, int(math.dist((A.x, A.y), (B.x, B.y)) / 10))
            for i in range(1, k + 1):
                q = [(A.x + (B.x - A.x) * j / k, A.y + (B.y - A.y) * j / k) for j in (i - 1, i)]
                up = z + STEP
                f = _hit(w, V(*q[0], up), V(*q[1], up))
                if f:
                    stop = ("挡住", str(f[9].get_actor_label()) if f[9] else "?")
                    break
                d = _hit(w, V(*q[1], up), V(*q[1], z - 200))
                if not d:
                    stop = ("踏空", "")
                    break
                z, n = d[4].z, n + 1
                zs.append(z - HALF)
            if stop:
                x = round(a[0] + (b[0] - a[0]) * (i - 1) / k, 1), round(a[1] + (b[1] - a[1]) * (i - 1) / k, 1)
                stop = stop + (x,)
                break
        out[name] = dict(米=round(n / 10, 1), 脚下=(round(min(zs), 1), round(max(zs), 1), round(z - HALF, 1)) if zs else None, 停=stop or "走完")
    return out
