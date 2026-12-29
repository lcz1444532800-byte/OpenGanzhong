"""测帧率：真角色站到几个地方，转一圈，记平均和最差的一帧。编辑器里：import play_fps; print(await play_fps.go())。

只代表这台电脑、编辑器里这个窗口大小；同学的电脑和打包后的游戏要另测。
"""
import asyncio

import unreal

import shoot

SPOTS = {"主路": (-62.0, -30.6), "广场": (-6.0, -12.0), "北天井": (40.0, 45.0), "小报告厅前": (64.0, -10.0), "石板路": (84.0, 27.0), "主桥": (118.0, -30.6), "南门": (-90.0, -31.0), "体育馆前": (206.0, -65.0), "食堂路口": (247.0, -62.0)}


async def go(names=None, secs=4.0):
    les, G = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem), unreal.GameplayStatics
    if les.is_in_play_in_editor():
        return "正在播放（可能有人在逛），没有打断"
    ps = unreal.get_default_object(unreal.LevelEditorPlaySettings)      # 一定按一个人玩来量
    ps.set_editor_property("play_number_of_clients", 1), ps.set_editor_property("play_net_mode", unreal.PlayNetMode.PIE_STANDALONE)
    shoot.awake()
    les.editor_request_begin_play()
    out = {}
    try:
        ch = None
        for _ in range(200):
            await asyncio.sleep(.1)
            W = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world()
            ch = G.get_player_character(W, 0) if W else None
            if ch:
                break
        out["窗口"] = str(unreal.WidgetLayoutLibrary.get_viewport_size(W))[-60:]
        for n in names or SPOTS:
            ch.set_actor_location(shoot._world(*SPOTS[n], 2.2), False, True)
            await asyncio.sleep(1.5)
            dts, t0, last = [], G.get_real_time_seconds(W), None
            while G.get_real_time_seconds(W) - t0 < secs:
                await asyncio.sleep(0)
                now = unreal.SystemLibrary.get_frame_count()
                if now != last:
                    dts.append(G.get_world_delta_seconds(W))
                    last = now
                    ch.get_controller().set_control_rotation(unreal.Rotator(pitch=-5, yaw=(G.get_real_time_seconds(W) - t0) / secs * 360, roll=0))
            dts.sort()
            out[n] = "平均 %d 帧，最差百分之五 %d 帧" % (len(dts) / sum(dts), 1 / dts[int(len(dts) * .95)])
    finally:
        les.editor_request_end_play()
        while les.is_in_play_in_editor():
            await asyncio.sleep(.1)
    return out
