"""用真角色试走试跳（会自己进、出「播放」模式）。

编辑器里：import play_walk; await play_walk.go({"名字": [(x, y), (x, y, 2.5), …]})，南区本地坐标（米）。
第一个点是起点（直接放过去），后面依次朝每个点走；点后面的第三个数表示离它还有几米时起跳。
返回：走到哪、脚最高和最低多少、终点脚多高、哪一段卡住。「走完」只说明平面上到了终点，一定要对照脚的高度，防止是从桥板里漏下去走完的。编辑器窗口最小化时游戏时间不走，会报「游戏时间没走」。
"""
import asyncio
import math

import unreal

import campus_layout as c
import shoot


def _local(p):
    a, (ox, oy) = math.radians(3), c.to_world([(500, 1524)])[0]
    u, v = (p.x - ox) / 100, (p.y - oy) / 100
    return u * math.cos(a) + v * math.sin(a), -u * math.sin(a) + v * math.cos(a)


async def go(routes, limit=14):
    les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    if les.is_in_play_in_editor():
        return "正在播放（可能有人在逛），没有打断"
    les.editor_request_begin_play()
    out = {}
    try:
        ch = None
        for _ in range(100):
            await asyncio.sleep(.1)
            w = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world()
            ch = unreal.GameplayStatics.get_player_character(w, 0) if w else None
            if ch:
                break
        if not ch:
            return "没有进入播放"
        now = lambda: unreal.GameplayStatics.get_time_seconds(w)
        for name, pts in routes.items():
            ch.set_actor_location(shoot._world(*pts[0][:2], 1.3), False, True)
            await asyncio.sleep(.8)
            top, low, res = 0, 999, "走完"
            for q in pts[1:]:
                t0, clock, jumped, real, last = now(), 0, False, 0, None
                goal = shoot._world(q[0], q[1], 0)
                while True:
                    p = ch.get_actor_location()
                    d = math.hypot(goal.x - p.x, goal.y - p.y)
                    top, low = max(top, p.z - shoot.HALF), min(low, p.z - shoot.HALF)
                    if d < 40:
                        break
                    if now() - t0 > limit or real > limit * 60:
                        x, y = _local(p)
                        res = ("游戏时间没走" if now() - t0 < 1 else "卡住", round(x, 1), round(y, 1), "目标", q[:2])
                        break
                    ch.add_movement_input(unreal.Vector((goal.x - p.x) / d, (goal.y - p.y) / d, 0), 1.0, True)
                    if len(q) > 2 and not jumped and d < q[2] * 100:
                        ch.jump()
                        jumped = True
                    real += 1
                    await asyncio.sleep(.01)
                if res != "走完":
                    break
            out[name] = dict(结果=res, 脚最高厘米=round(top), 脚最低厘米=round(low), 终点脚高厘米=round(ch.get_actor_location().z - shoot.HALF))
            ch.stop_jumping()
    finally:
        les.editor_request_end_play()
        while les.is_in_play_in_editor():  # 没退干净就拍照会失败
            await asyncio.sleep(.1)
        await asyncio.sleep(.5)
    return out
