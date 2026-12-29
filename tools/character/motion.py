"""动作匹配用的动作库。编辑器里：import motion as m; m.schema(); m.fill()

数据库的清单脚本里写不进去，走另一条路：在每段动作上放「PoseSearchBranchIn」标记，指明进哪个库、取哪一段，数据库会自己收进去。
"""
import unreal

ROOT = "/Game/Campus/Character/Sakura"
EAL = unreal.EditorAssetLibrary
TRACK = "MM"
# 名字: (起, 止)，止 = None 表示到结尾。起步只取前 1.3 秒，急停取到站稳，掉头取转身那段
GROUND = {
    "Neutral_Stand_Idle_Loop": (0, None), "Neutral_Walk_Loop_F": (0, None), "Neutral_Run_Loop_F": (0, None), "Neutral_Sprint_Loop_F": (0, None),
    "Neutral_Walk_Start_F_Lfoot": (0, 1.4), "Neutral_Walk_Start_F_Rfoot": (0, 1.4), "Neutral_Run_Start_F_Lfoot": (0, 1.5), "Neutral_Run_Start_F_Rfoot": (0, 1.5),
    "Neutral_Sprint_Start_F_Lfoot": (0, 1.5), "Neutral_Sprint_Start_F_Rfoot": (0, 1.5),
    "Neutral_Walk_Stop_F_Lfoot": (0, 2.6), "Neutral_Walk_Stop_F_Rfoot": (0, 2.6), "Neutral_Run_Stop_F_Lfoot": (0, 2.8), "Neutral_Run_Stop_F_Rfoot": (0, 2.8),
    "Neutral_Sprint_Stop_F_Lfoot": (0, 3.0), "Neutral_Sprint_Stop_F_Rfoot": (0, 3.0),
    **{f"Neutral_{g}_Turn_{d}_180_{f}foot": (0, 2.2) for g in ("Walk", "Run") for d in "LR" for f in "LR"},
}


def new(n, c):
    p = f"{ROOT}/Motion/{n}"
    if EAL.does_asset_exist(p):
        return unreal.load_asset(p)
    f = unreal.DataAssetFactory()
    f.set_editor_property("data_asset_class", c)
    return unreal.AssetToolsHelpers.get_asset_tools().create_asset(n, ROOT + "/Motion", c, f)


def schema():
    """和 Epic 示例一样：看过去 0.4 秒、将来 0.35/0.9 秒的位置、速度和朝向，再加两只脚的位置和速度。"""
    s = new("PSS_Sakura", unreal.PoseSearchSchema)
    r = unreal.PoseSearchRoledSkeleton()
    r.set_editor_property("skeleton", unreal.load_asset(ROOT + "/SK_Sakura_Skeleton"))
    s.set_editor_property("skeletons", [r])
    # 引擎源码里的位标记（Python 没有暴露这两个枚举）
    VEL, POS, FACE, BV, BP = 1 << 4, 1 << 5, 1 << 7, 1 << 0, 1 << 1
    t = unreal.new_object(unreal.PoseSearchFeatureChannel_Trajectory, s)
    a = []
    for off, fl, w in ((-.4, POS, .4), (0, VEL | FACE, 2.0), (.35, POS | FACE, .7), (.7, POS | VEL | FACE, .5)):
        x = unreal.PoseSearchTrajectorySample()
        x.set_editor_property("offset", off); x.set_editor_property("flags", fl); x.set_editor_property("weight", w)
        a.append(x)
    t.set_editor_property("samples", a); t.set_editor_property("weight", 7.0)
    p = unreal.new_object(unreal.PoseSearchFeatureChannel_Pose, s)
    b = []
    for bone, fl in (("foot_l", BV | BP), ("foot_r", BV | BP), ("pelvis", BV)):
        x = unreal.PoseSearchBone()
        k = unreal.BoneReference()
        k.set_editor_property("bone_name", bone)
        x.set_editor_property("reference", k); x.set_editor_property("flags", fl); x.set_editor_property("weight", 1.0)
        b.append(x)
    p.set_editor_property("sampled_bones", b)
    s.set_editor_property("channels", [t, p])
    s.set_editor_property("sample_rate", 30)
    EAL.save_loaded_asset(s)
    return s


def fill(name="PSD_Ground", clips=None):
    d = new(name, unreal.PoseSearchDatabase)
    d.set_editor_property("schema", unreal.load_asset(ROOT + "/Motion/PSS_Sakura"))
    d.set_editor_property("continuing_pose_cost_bias", -.01)
    d.set_editor_property("looping_cost_bias", -.005)
    e = d.get_editor_property("exclude_from_database_parameters")
    print("exclude", e)
    EAL.save_loaded_asset(d)
    L = unreal.AnimationLibrary
    for n, (a, z) in (clips or GROUND).items():
        s = unreal.load_asset(f"{ROOT}/Anim/A_{n}")
        if TRACK in [str(x) for x in L.get_animation_notify_track_names(s)]:
            L.remove_animation_notify_track(s, TRACK)
        L.add_animation_notify_track(s, TRACK, unreal.LinearColor(1, .5, 0, 1))
        k = L.add_animation_notify_state_event(s, TRACK, a, (z or s.get_play_length()) - a, unreal.AnimNotifyState_PoseSearchBranchIn)
        k.set_editor_property("database", d)
        EAL.save_loaded_asset(s, False)
    unreal.AssetRegistryHelpers.get_asset_registry().scan_paths_synchronous([ROOT], True)          # 先让资产登记处看到新引用
    # 数据库是存盘时去查「谁引用了我」才收片段的，所以片段先存，数据库最后再存
    EAL.save_loaded_asset(d, False)
    return d
