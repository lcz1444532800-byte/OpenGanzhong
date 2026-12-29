"""在播放模式里让她按剧本走一遍，边走边拍，拼成连环画，再量脚底打滑。

编辑器里（空白图）：import motion_test as t; await t.go("名字", 剧本, 方位角)
剧本是 [(秒, 方向角或 None, 速度档, 动作或 None)]，动作："jump"；图在 generated/shots/mo_名字.jpg（外面跑 python tools/character/motion_test.py 名字 拼图）。
"""
import asyncio
import json
import math
import os
import sys

OUT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "generated", "shots")).replace("\\", "/")
W, H = 300, 420


async def go(name, script, az=90.0, step=.12, dil=.3, start=(0, 0, 1.2), floor=True, dist=330, aim=0.0, fov=36, size=(W, H)):
    import unreal

    import shoot
    G = unreal.GameplayStatics
    les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    if les.is_in_play_in_editor():
        return "正在播放，没有打断"
    shoot.awake()
    # 相机先放在编辑器场景里，进播放模式时会跟着复制一份；拍完就删
    ed = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    cam0 = ed.spawn_actor_from_class(unreal.SceneCapture2D, unreal.Vector(0, 0, 100))
    cam0.capture_component2d.set_editor_property("capture_every_frame", False)
    cam0.root_component.set_mobility(unreal.ComponentMobility.MOVABLE)
    if cam0.get_class().get_name() == "SceneCapture2D":
        cam0.tags = ["MOCAM"]
    les.editor_request_begin_play()
    log, n = [], 0
    try:
        ch = None
        for _ in range(200):
            await asyncio.sleep(.1)
            w = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world()
            ch = G.get_player_character(w, 0) if w else None
            if ch:
                break
        if floor:
            for a in G.get_all_actors_of_class(w, unreal.StaticMeshActor):
                if a.get_actor_label().startswith("Floor"):
                    a.root_component.set_mobility(unreal.ComponentMobility.MOVABLE)
                    a.set_actor_scale3d(unreal.Vector(400, 400, a.get_actor_scale3d().z))
                else:
                    a.set_actor_hidden_in_game(True), a.set_actor_enable_collision(False)
        m, mv = ch.mesh, ch.character_movement
        m.set_editor_property("visibility_based_anim_tick_option", unreal.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES)
        ch.set_actor_location(unreal.Vector(*[v * 100 for v in start]), False, True)
        cam = G.get_all_actors_with_tag(w, "MOCAM")[0]
        rt = unreal.RenderingLibrary.create_render_target2d(w, *size, unreal.TextureRenderTargetFormat.RTF_RGBA8_SRGB)
        k = cam.capture_component2d
        for p, v in dict(texture_target=rt, capture_source=unreal.SceneCaptureSource.SCS_FINAL_COLOR_LDR, capture_every_frame=False, capture_on_movement=False, always_persist_rendering_state=True, fov_angle=fov).items():
            k.set_editor_property(p, v)
        s = k.get_editor_property("post_process_settings")
        s.set_editor_property("override_auto_exposure_bias", True), s.set_editor_property("auto_exposure_bias", -1.3)
        k.set_editor_property("post_process_settings", s)
        await asyncio.sleep(1.0)
        G.set_global_time_dilation(w, dil)
        now = lambda: G.get_time_seconds(w)
        T0 = now(); nxt = T0; end = T0; last = None
        for sec, deg, spd, act in script:
            end += sec
            mv.set_editor_property("max_walk_speed", spd)
            if act == "jump":
                ch.jump()
            while now() < end:
                if deg is not None:
                    ch.add_movement_input(unreal.Vector(math.cos(math.radians(deg)), math.sin(math.radians(deg)), 0), 1.0, True)
                L = ch.get_actor_location()
                f = [m.get_socket_location(b) for b in ("foot_l", "foot_r", "ball_l", "ball_r", "pelvis", "root")]
                tt = now()
                if last is None or tt > last:
                    v = ch.get_velocity()
                    log.append([round(tt - T0, 4), round(math.hypot(v.x, v.y), 1), [[round(q, 2) for q in (p.x, p.y, p.z - L.z + 80)] for p in f], round(L.z, 1), round(ch.get_actor_rotation().yaw, 1)])
                    last = tt
                if tt >= nxt:
                    a = math.radians(az)
                    c = unreal.Vector(L.x + math.cos(a) * dist, L.y + math.sin(a) * dist, L.z + 25)
                    cam.set_actor_location_and_rotation(c, unreal.MathLibrary.find_look_at_rotation(c, unreal.Vector(L.x, L.y, L.z + 2 + aim)), False, True)
                    k.capture_scene()
                    unreal.RenderingLibrary.export_render_target(w, rt, OUT, f"mo_{name}_{n:03d}.png")
                    n += 1; nxt += step
                await asyncio.sleep(0)
        G.set_global_time_dilation(w, 1.0)
    finally:
        les.editor_request_end_play()
        while les.is_in_play_in_editor():
            await asyncio.sleep(.1)
        ed.destroy_actor(cam0)
    json.dump({"n": n, "step": step, "log": log}, open(f"{OUT}/mo_{name}.json", "w"))
    return n, len(log)


def sheet(name, cols=12):
    import cv2
    import numpy as np
    d = json.load(open(f"{OUT}/mo_{name}.json"))
    I = []
    for i in range(d["n"]):
        im = cv2.imread(f"{OUT}/mo_{name}_{i:03d}.png", cv2.IMREAD_UNCHANGED)
        im = im[:, :, :3].copy()
        q = min(d["log"], key=lambda r: abs(r[0] - i * d["step"]))
        cv2.putText(im, f"{i * d['step']:.2f}s {q[1]:.0f}", (6, 18), 0, .5, (0, 0, 255), 1, cv2.LINE_AA)
        I.append(im)
    while len(I) % cols:
        I.append(np.full_like(I[0], 255))
    cv2.imwrite(f"{OUT}/mo_{name}.jpg", np.vstack([np.hstack(I[i:i + cols]) for i in range(0, len(I), cols)]), [1, 88])
    # 脚底打滑：脚贴地（脚踝低于 13 厘米且几乎不上下动）时，水平移动的速度
    L = d["log"]
    out = []
    for s in (2, 3):
        for a, b in zip(L, L[1:]):
            dt = b[0] - a[0]
            if dt <= 0:
                continue
            p, q = a[2][s], b[2][s]
            if p[2] < 4.5 and q[2] < 4.5 and abs(q[2] - p[2]) / dt < 25:
                out.append((a[1], math.hypot(q[0] - p[0], q[1] - p[1]) / dt))
    for lo, hi in ((0, 20), (20, 250), (250, 550), (550, 900)):
        v = [x for s, x in out if lo <= s < hi]
        if v:
            print(f"速度 {lo}-{hi}：贴地时滑动 中位 {np.median(v):.0f}，90% {np.percentile(v, 90):.0f} 厘米/秒，样本 {len(v)}")
    print("最高速度", max(r[1] for r in L), "跳高", max(r[3] for r in L) - L[0][3])


if __name__ == "__main__":
    for x in sys.argv[1:]:
        print(x)
        sheet(x)
