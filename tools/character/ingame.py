"""在校园里真玩起来拍她：站、走、跑、冲刺各定格一次，四个方向各一张。编辑器里：import ingame; print(await ingame.go('前缀'))。
图在 generated/shots/ig_前缀_状态_方位.png；外面跑 python tools/character/ingame.py 前缀 拼成一张。"""
import asyncio
import math
import os
import sys

OUT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "generated", "shots")).replace("\\", "/")
STATES = (("idle", 0, 1.6), ("walk", 160, 1.9), ("walk2", 160, .25), ("run", 395, 1.6), ("run2", 395, .17), ("sprint", 580, 1.5), ("sprint2", 580, .15))
AZ = (0, 50, 90, 180, 270)


async def go(name, states=STATES, az=AZ, at=(-22.0, -30.6, 2.2), heading=180.0, size=(620, 900), dist=300, fov=40, aim=4, bias=None, up=18):
    import unreal

    import shoot
    G = unreal.GameplayStatics
    les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    if les.is_in_play_in_editor():
        return "正在播放，没有打断"
    ps = unreal.get_default_object(unreal.LevelEditorPlaySettings)
    ps.set_editor_property("play_number_of_clients", 1), ps.set_editor_property("play_net_mode", unreal.PlayNetMode.PIE_STANDALONE)
    shoot.awake()
    ed = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    cam0 = ed.spawn_actor_from_class(unreal.SceneCapture2D, unreal.Vector(0, 0, 100))
    cam0.capture_component2d.set_editor_property("capture_every_frame", False)
    cam0.root_component.set_mobility(unreal.ComponentMobility.MOVABLE)
    cam0.tags = ["MOCAM"]
    les.editor_request_begin_play()
    n = 0
    try:
        for _ in range(300):
            await asyncio.sleep(.1)
            w = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world()
            ch = G.get_player_character(w, 0) if w else None
            if ch:
                break
        ch.set_actor_location(shoot._world(*at), False, True)
        ch.get_controller().set_control_rotation(unreal.Rotator(pitch=-6, yaw=heading, roll=0))
        mv = ch.character_movement
        cam = G.get_all_actors_with_tag(w, "MOCAM")[0]
        rt = unreal.RenderingLibrary.create_render_target2d(w, *size, unreal.TextureRenderTargetFormat.RTF_RGBA8_SRGB)
        k = cam.capture_component2d
        for p, v in dict(texture_target=rt, capture_source=unreal.SceneCaptureSource.SCS_FINAL_COLOR_LDR, capture_every_frame=False, capture_on_movement=False, always_persist_rendering_state=True, fov_angle=fov).items():
            k.set_editor_property(p, v)
        if bias is not None:
            s = k.get_editor_property("post_process_settings")
            s.set_editor_property("override_auto_exposure_bias", True), s.set_editor_property("auto_exposure_bias", bias)
            k.set_editor_property("post_process_settings", s)
        await asyncio.sleep(2)
        d = unreal.Vector(math.cos(math.radians(heading)), math.sin(math.radians(heading)), 0)
        for st, spd, sec in states:
            if not st.endswith('2'):                          # 每种动作都从原地出发
                ch.set_actor_location(shoot._world(*at), False, True)
            t0 = G.get_time_seconds(w)
            while G.get_time_seconds(w) - t0 < sec:
                if spd:
                    mv.set_editor_property("max_walk_speed", spd)
                    ch.add_movement_input(d, 1.0, True)
                await asyncio.sleep(0)
            G.set_global_time_dilation(w, .0001)
            L, yaw = ch.get_actor_location(), ch.get_actor_rotation().yaw
            for a in az:
                q = math.radians(yaw + a)
                c = unreal.Vector(L.x + math.cos(q) * dist, L.y + math.sin(q) * dist, L.z + up)
                cam.set_actor_location_and_rotation(c, unreal.MathLibrary.find_look_at_rotation(c, unreal.Vector(L.x, L.y, L.z + aim)), False, True)
                for _ in range(10):
                    k.capture_scene()
                    await asyncio.sleep(.02)
                unreal.RenderingLibrary.export_render_target(w, rt, OUT, f"ig_{name}_{st}_{a:03d}.png")
                n += 1
            G.set_global_time_dilation(w, 1.0)
    finally:
        les.editor_request_end_play()
        while les.is_in_play_in_editor():
            await asyncio.sleep(.1)
        ed.destroy_actor(cam0)
    return n


def sheet(name, states=[s[0] for s in STATES], az=AZ, k=.62):
    import cv2
    import numpy as np
    v = np.arange(256) / 255
    LUT = (np.where(v < .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4) * 255 + .5).astype("uint8")          # 离屏图偏白，还原
    R = []
    for s in states:
        r = [cv2.imread(f"{OUT}/ig_{name}_{s}_{a:03d}.png", cv2.IMREAD_UNCHANGED) for a in az]
        r = [x for x in r if x is not None]
        if r:
            R.append(np.hstack([LUT[x[:, :, :3]] for x in r]))
    m = len(R)
    h = (m + 1) // 2
    R += [np.full_like(R[0], 255)] * (2 * h - m)
    I = np.hstack([np.vstack(R[:h]), np.vstack(R[h:])]) if m > 2 else np.vstack(R[:m])
    cv2.imwrite(f"{OUT}/ig_{name}.jpg", cv2.resize(I, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), [1, 90])


if __name__ == "__main__":
    sheet(sys.argv[1], *([sys.argv[2].split(",")] if len(sys.argv) > 2 else []))
