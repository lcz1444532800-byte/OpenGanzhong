"""在播放模式里拍照（真角色、真蓝图），看编辑器截图看不到的东西：游泳动作、按键切换后的早晚四季、屏幕文字。

编辑器里：import play_shot; await play_shot.go([(名, 时段0-2, 季节0-3, (人x, 人y, 人z), (镜头朝向俯仰, 偏航), 往前走或游几秒[, 走的方向，不写就朝镜头方向]), …])，本地坐标（米）。
图在 generated/shots/，和 shoot.py 一样用 shoot_fix.py 整理。
"""
import asyncio
import math
import os

import unreal

import shoot


async def go(views, w=1600, h=870, ui=False, hide=False):
    les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    if les.is_in_play_in_editor():
        return "正在播放（可能有人在逛），没有打断"
    shoot.awake()
    await asyncio.sleep(1)
    les.editor_request_begin_play()
    out, G = [], unreal.GameplayStatics
    try:
        ch = None
        for _ in range(150):
            await asyncio.sleep(.1)
            W = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world()
            ch = G.get_player_character(W, 0) if W else None
            if ch:
                break
        await asyncio.sleep(1.5)
        env = G.get_actor_of_class(W, unreal.load_asset("/Game/Campus/Env/BP_CampusEnv").generated_class())
        if hide:  # 只要风景，不要人
            ch.set_actor_hidden_in_game(True)
        for name, t, s, pos, cam, swim, *go_yaw in views:
            while env.get_editor_property("TimeIdx") != t:
                env.call_method("NextTime")
            while env.get_editor_property("SeasonIdx") != s:
                env.call_method("NextSeason")
            ch.set_actor_location(shoot._world(*pos), False, True)
            yaw = cam[1] + 3
            ch.get_controller().set_control_rotation(unreal.Rotator(pitch=cam[0], yaw=yaw, roll=0))
            m = math.radians(go_yaw[0] + 3 if go_yaw else yaw)
            d = unreal.Vector(math.cos(m), math.sin(m), 0)
            t0 = G.get_time_seconds(W)
            for _ in range(2000):
                if G.get_time_seconds(W) - t0 > max(2.5, swim):
                    break
                if swim:
                    ch.add_movement_input(d, 1.0, True)
                await asyncio.sleep(.01)
            f = os.path.join(shoot.OUT, name + ".png")
            if os.path.exists(f):
                os.remove(f)
            f_ = f.replace("\\", "/")
            unreal.SystemLibrary.execute_console_command(W, 'Shot showui filename="%s"' % f_ if ui else 'HighResShot %dx%d filename="%s"' % (w, h, f_))
            for _ in range(80):
                await asyncio.sleep(.1)
                g = f[:-4] + "00000.png"  # Shot showui 会在名字后面加编号
                if ui and os.path.exists(g):
                    os.replace(g, f)
                if os.path.exists(f):
                    break
            out.append((name, str(ch.character_movement.get_editor_property("movement_mode")).split(".")[-1].split(":")[0], round(ch.get_actor_location().z - shoot.HALF), os.path.exists(f), {k: round(ch.mesh.get_socket_location(k).z) for k in ("root", "pelvis", "spine_05", "head", "hand_l", "foot_l")}))
    finally:
        les.editor_request_end_play()
        while les.is_in_play_in_editor():
            await asyncio.sleep(.1)
    return out
