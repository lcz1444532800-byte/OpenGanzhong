"""查「看得见却踩不住」的地面：沿路线往下打射线，报告每点踩到的高度和物体。

编辑器里：import check_floor; check_floor.go({"名字": [(x, y, 应有高度), …]}, 容差米)，南区本地坐标。只返回不对的点。
"""
import unreal

import shoot


def go(routes, tol=.12, top=1.2):
    w = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    out = {}
    for name, pts in routes.items():
        bad, n = [], 0
        for (x0, y0, z0), (x1, y1, z1) in zip(pts, pts[1:]):
            k = max(1, int((((x1 - x0) ** 2 + (y1 - y0) ** 2) ** .5) / .25))
            for i in range(k + 1):
                f = i / k
                x, y, z = x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, z0 + (z1 - z0) * f
                t = unreal.SystemLibrary.line_trace_single(w, shoot._world(x, y, z + top), shoot._world(x, y, z - 4), unreal.TraceTypeQuery.TRACE_TYPE_QUERY1, True, [], unreal.DrawDebugTrace.NONE, True)
                q = t.to_tuple() if t else None
                h = q[4].z / 100 if q else None
                n += 1
                if h is None or h < z - tol:
                    bad.append((round(x, 1), round(y, 1), None if h is None else round(h, 2), str(q[9].get_actor_label()) if q and q[9] else None))
        out[name] = dict(点数=n, 踩空=len(bad), 例子=bad[:4])
    return out
