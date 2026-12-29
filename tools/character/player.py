"""把游戏里的默认人物换成她，并加走 / 跑 / 冲刺三档。编辑器里：import player; await player.setup(call_tool)

默认是小跑，按住左 Shift 冲刺，按住左 Ctrl 慢走。本机先改速度，同时告诉服务器，服务器限制范围后生效，别人那边看到的由服务器同步。
"""
import unreal

ROOT = "/Game/Campus/Character/Sakura"
CHAR = "/Game/ThirdPerson/Blueprints/BP_ThirdPersonCharacter"
EAL = unreal.EditorAssetLibrary
WALK, RUN, SPRINT = 160.0, 395.0, 580.0
HALF, RAD = 85.0, 30.0            # 她高 170 厘米（不算头饰）；胶囊体半高、半径

DSL = f"""
(event `ServerSetSpeed`
  (params (NewSpeed :type "Float (double-precision)"))
  (set `CharacterMovementComponent.MaxWalkSpeed` (`self.CharacterMovement`) (`KismetMathLibrary.FClamp` NewSpeed {WALK} {SPRINT})))

(event `Key|LeftShift`
  (params (Key :type "Key Structure"))
  (:`Pressed`
    (set `CharacterMovementComponent.MaxWalkSpeed` (`self.CharacterMovement`) {SPRINT})
    (`self.ServerSetSpeed` {SPRINT}))
  (:`Released`
    (set `CharacterMovementComponent.MaxWalkSpeed` (`self.CharacterMovement`) {RUN})
    (`self.ServerSetSpeed` {RUN})))

(event `Key|LeftControl`
  (params (Key :type "Key Structure"))
  (:`Pressed`
    (set `CharacterMovementComponent.MaxWalkSpeed` (`self.CharacterMovement`) {WALK})
    (`self.ServerSetSpeed` {WALK}))
  (:`Released`
    (set `CharacterMovementComponent.MaxWalkSpeed` (`self.CharacterMovement`) {RUN})
    (`self.ServerSetSpeed` {RUN})))
"""


async def setup(call):
    bp = unreal.load_asset(CHAR)
    p = CHAR + ".BP_ThirdPersonCharacter"
    W = "BlueprintToolsets.BlueprintDslToolset."
    r = await call(W + "Read", assetPath=p, scope="")
    d = r["dsl"]
    # 以前游泳是角色蓝图往假人身上播动作，现在动画蓝图自己管
    extra = "\n(event `self.K2_OnMovementModeChanged` :!delete)\n" if "K2_OnMovementModeChanged" in d else ""
    T = "BlueprintToolsets.BlueprintToolset."
    if "ServerSetSpeed" not in d:
        await call(W + "Write", assetPath=p, dsl=DSL.split("(event `Key|LeftShift`")[0], scope="")
    for g in await call(T + "ListGraphs", blueprint=bp):
        for n in await call(T + "FindNodes", graph=g, title="ServerSetSpeed", bEntryPointsOnly=True):
            await call(T + "SetEventReplication", eventNode=n, replication="RunOnServer", bReliable=True)
            print("rpc", await call(T + "GetEventReplication", eventNode=n))
    r = await call(W + "Write", assetPath=p, dsl="(event `Key|LeftShift`" + DSL.split("(event `Key|LeftShift`")[1] + extra, scope="")
    c = unreal.get_default_object(bp.generated_class())
    k = c.get_editor_property("character_movement")
    for a, v in dict(max_walk_speed=RUN, max_acceleration=1100.0, braking_deceleration_walking=1200.0, jump_z_velocity=620.0, rotation_rate=unreal.Rotator(pitch=0, yaw=440, roll=0)).items():
        k.set_editor_property(a, v)
    cap = c.get_editor_property("capsule_component")
    cap.set_editor_property("capsule_half_height", HALF), cap.set_editor_property("capsule_radius", RAD)
    m = c.get_editor_property("mesh")
    m.set_editor_property("skeletal_mesh_asset", unreal.load_asset(ROOT + "/SK_Sakura"))
    m.set_editor_property("anim_class", unreal.load_object(None, ROOT + "/ABP_Sakura.ABP_Sakura_C"))
    m.set_editor_property("relative_location", unreal.Vector(0, 0, -HALF - 1.5))
    m.set_editor_property("override_materials", [])
    print("compile", await call("BlueprintToolsets.BlueprintToolset.CompileBlueprint", blueprint=bp))
    EAL.save_asset(CHAR, False)
    c = unreal.get_default_object(unreal.load_asset(CHAR).generated_class())
    m = c.get_editor_property("mesh")
    print(m.get_editor_property("skeletal_mesh_asset"), m.get_editor_property("anim_class"), m.get_editor_property("relative_location"), m.get_editor_property("relative_rotation"),
          c.get_editor_property("capsule_component").get_editor_property("capsule_half_height"), c.get_editor_property("character_movement").get_editor_property("max_walk_speed"))
