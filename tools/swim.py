"""沙旺河能游泳：水体积、游泳动画、角色参数。编辑器里：import swim; swim.anim(); swim.volumes(); swim.character()"""
import json
import math
import os

import unreal

import build_blockout as b
import campus_layout as c

GEN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "generated")
SK = "/Game/Characters/Mannequins/Meshes/SK_Mannequin"
CHAR = "/Game/ThirdPerson/Blueprints/BP_ThirdPersonCharacter"


def anim():
    path, name = "/Game/Campus/Env", "AS_Swim"
    d = json.load(open(GEN + "/swim.json"))
    if unreal.EditorAssetLibrary.does_asset_exist(path + "/" + name):
        seq = unreal.load_asset(path + "/" + name)
    else:
        f = unreal.AnimSequenceFactory()
        f.set_editor_property("target_skeleton", unreal.load_asset(SK))
        seq = unreal.AssetToolsHelpers.get_asset_tools().create_asset(name, path, unreal.AnimSequence, f)
    k = seq.controller if hasattr(seq, "controller") else seq.get_editor_property("controller")
    k.open_bracket("swim")
    k.initialize_model() if hasattr(k, "initialize_model") else None
    k.set_frame_rate(unreal.FrameRate(d["fps"], 1))
    k.set_number_of_frames(unreal.FrameNumber(d["frames"]))
    k.remove_all_bone_tracks()
    for bone, v in d["bones"].items():
        k.add_bone_curve(bone)
        k.set_bone_track_keys(bone, [unreal.Vector(*p) for p in v["p"]], [unreal.Quat(*q) for q in v["q"]], [unreal.Vector(1, 1, 1)] * len(v["p"]))
    k.close_bracket()
    unreal.EditorAssetLibrary.save_loaded_asset(seq)
    return seq.get_play_length()


def volumes():
    """沿河放一串水体积，顶面就是水面。"""
    act = b._actors()
    for a in act.get_all_level_actors():
        if a.get_actor_label().startswith("DT_SwimVolume_"):
            act.destroy_actor(a)
    P = [c.to_world([p])[0] for p in c.RIVER]
    N, S = P[:7], P[7:][::-1]
    top, bot, n = c.RIVER_LEVEL_M * 100, (c.RIVER_LEVEL_M - c.RIVER_DEPTH_M) * 100 - 30, 0

    def south(y):  # 世界 y 朝东，两岸都从西往东排
        for p, q in zip(S, S[1:]):
            if p[1] <= y <= q[1]:
                return p[0] + (q[0] - p[0]) * (y - p[1]) / (q[1] - p[1])
        return S[0][0] if y < S[0][1] else S[-1][0]
    for p, q in zip(N, N[1:]):
        a, e = (p[0] + south(p[1])) / 2, (q[0] + south(q[1])) / 2
        yaw = math.atan2(q[1] - p[1], e - a)
        w = max(abs(p[0] - south(p[1])), abs(q[0] - south(q[1]))) * abs(math.sin(yaw)) + 60
        L = math.hypot(q[1] - p[1], e - a) + 500
        v = act.spawn_actor_from_class(unreal.PhysicsVolume, unreal.Vector((a + e) / 2, (p[1] + q[1]) / 2, (top + bot) / 2), unreal.Rotator(pitch=0, yaw=math.degrees(yaw), roll=0))
        o, x = v.get_actor_bounds(False)
        base = v.get_actor_local_bounds() if hasattr(v, "get_actor_local_bounds") else None
        v.set_actor_label("DT_SwimVolume_%d" % n)
        v.set_folder_path("Gameplay/Water")
        v.set_actor_scale3d(unreal.Vector(L / 200, w / 200, (top - bot) / 200))
        v.set_editor_property("water_volume", True), v.set_editor_property("terminal_velocity", 1200.0), v.set_editor_property("fluid_friction", .6), v.set_editor_property("priority", 5)
        v.set_editor_property("is_spatially_loaded", False)
        o, x = v.get_actor_bounds(False)
        print("SWIMVOL", n, [round(t) for t in (o.x, o.y, o.z, x.x, x.y, x.z)], round(top))
        n += 1
    return n


def character():
    """水里的参数；另外把能走的坡度放宽到 58 度：角色底部是半径 42 厘米的圆头，教学楼楼梯（踏步高 17.6、深 27.7 厘米）按默认 44.8 度会被判成太陡，走两步就卡住。"""
    k = unreal.get_default_object(unreal.load_asset(CHAR).generated_class()).get_editor_property("character_movement")
    for p, v in dict(buoyancy=1.5, max_swim_speed=260.0, braking_deceleration_swimming=220.0, jump_out_of_water_pitch=-1.0, walkable_floor_angle=58.0).items():
        k.set_editor_property(p, v)
    k.set_walkable_floor_angle(58.0)
    return k.get_editor_property("buoyancy"), k.get_editor_property("walkable_floor_angle"), k.get_editor_property("walkable_floor_z")
