"""人物的动画蓝图。编辑器里：import abp; await abp.build(call_tool)

地面用动作匹配（起步、急停、掉头都由引擎从真人动作里挑），起跳和落地按速度选片段，水里游泳；最后脚踩台阶。裙子、头发、飘带的飘动已经算进每段动作里（tools/character/sakura/flow.py）；站久了会随机看看四周、换换重心。
"""
import unreal

ROOT = "/Game/Campus/Character/Sakura"
EAL = unreal.EditorAssetLibrary
ABP = ROOT + "/ABP_Sakura"
AN = lambda n: f"{ROOT}/Anim/A_{n}.A_{n}"
VARS = (("Vel", "Vector"), ("Speed", "Float (double-precision)"), ("FallVz", "Float (double-precision)"), ("IsFalling", "Boolean"), ("IsSwimming", "Boolean"), ("HasAccel", "Boolean"),
        ("Seated", "Boolean"), ("Seat", "Integer"), ("RowT", "Float (double-precision)"), ("IdleT", "Float (double-precision)"), ("Pick", "Integer"))
BREAKS = ("Neutral_Stand_Idle_Break_v01", "Relaxed_Stand_Idle_Break_v01", "Relaxed_Stand_Idle_Break_v03", "Neutral_Stand_Idle_Break_v06", "Relaxed_Stand_Idle_Break_v07", "Neutral_Stand_Idle_Break_v03")
CHAR, BOAT = "/Game/ThirdPerson/Blueprints/BP_ThirdPersonCharacter", "/Game/Campus/Env/BP_RowBoat"

EVENTS = f"""
(event `self.BlueprintUpdateAnimation`
  (params (DeltaTimeX :type "Float (single-precision)"))
  (if (`KismetSystemLibrary.IsValid` (`self.Move`))
    (set `self.Vel` (`MovementComponent.Velocity` (`self.Move`)))
    (set `self.Speed` (`KismetMathLibrary.VSizeXY` (`self.Vel`)))
    (set `self.HasAccel` (> (`KismetMathLibrary.VSize` (`CharacterMovementComponent.GetCurrentAcceleration` (`self.Move`))) 1.0))
    (set `self.IsFalling` (`NavMovementComponent.IsFalling` (`self.Move`)))
    (set `self.IsSwimming` (`NavMovementComponent.IsSwimming` (`self.Move`)))
    (if (`self.IsFalling`)
      (set `self.FallVz` (.z (`self.Vel`))))
    ; 站着不动多久了；每 17 秒里做一次小动作，每次随机挑
    (if (and (< (`self.Speed`) 3.0) (not (or (`self.HasAccel`) (`self.IsFalling`))))
      (set `self.IdleT` (+ (`self.IdleT`) DeltaTimeX))
      (if (> (`self.IdleT`) 17.0)
        (set `self.IdleT` 0.0)
        (set `self.Pick` (`KismetMathLibrary.RandomInteger` 6)))
      (else
        (set `self.IdleT` 0.0))))
  ; 坐在小船上：哪个座位、桨划到哪了（见 tools/boat.py）
  (bind _girl (cast `{CHAR}` (`self.GetOwningActor`)))
  (bind _boat (`{CHAR}.Boat` _girl))
  (set `self.Seated` (`KismetSystemLibrary.IsValid` _boat))
  (if (`self.Seated`)
    (set `self.Seat` (`{CHAR}.SeatIdx` _girl))
    (set `self.RowT` (* (`{BOAT}.Phase` _boat) 1.6))))

(event `self.BlueprintInitializeAnimation`
  (bind _ascharacter (cast `Character` (`self.GetOwningActor`)))
  (set `self.Move` (`Character.CharacterMovement` _ascharacter)))
"""


def state(name, clip, start=0.0, rate=1.0, loop=False):
    return (f"  (state `{name}` :`bAlwaysResetOnEntry` true\n    (bind Clip (`SequencePlayer` :`Sequence` {AN(clip)} :`StartPosition` {start} :`PlayRate` {rate} :`bLoopAnimation` {'true' if loop else 'false'}))\n"
            f"    (bind Out (`StateResult` :`Result` Clip)))\n")


def graph(extra=True):
    ph = "G_"
    t = """(animgraph `AnimGraph`
  (bind Main (`StateMachine` :`Machine` `Main`))
  (bind Slot_0 (`Slot` :`Source` Main))
"""
    src = "Slot_0"
    if extra:
        t += f"""  (bind Offset (`OffsetRootBone` :`Source` {src} :`EvaluationMode` Graph :`RotationMode` Interpolate :`TranslationMode` Interpolate :`RotationHalfLife` 0.12 :`TranslationHalflife` 0.1 :`MaxTranslationError` 14.0 :`MaxRotationError` 100.0 :`bClampToTranslationVelocity` true :`bClampToRotationVelocity` false :`bOnGround` (not (`self.IsFalling`))))
"""
        src = "Offset"
    t += f"""  (bind History (`PoseSearchHistoryCollector` :`Source` {src} :`PoseCount` 6 :`SamplingInterval` 0.08 :`CollectedBones` [(struct :`BoneName` "foot_l") (struct :`BoneName` "foot_r") (struct :`BoneName` "pelvis")] :`bGenerateTrajectory` true :`TrajectoryHistoryCount` 10 :`TrajectoryPredictionCount` 10 :`PredictionSamplingInterval` 0.1))
  (bind Feet (`ControlRig` :`Source` History :`ControlRigAssetReference` (struct :`BlueprintRigClass` /Game/Characters/Mannequins/Rigs/CR_Mannequin_FootIK.CR_Mannequin_FootIK_C) :`AlphaInputType` Bool :`bAlphaBoolEnabled` (not (or (`self.IsFalling`) (`self.IsSwimming`))) :`AlphaBoolBlend` (struct :`BlendInTime` 0.15 :`BlendOutTime` 0.1 :`BlendOption` Linear)))
  (bind Row (`SequenceEvaluator` :`Sequence` {AN("BoatRow")} :`ExplicitTime` (`self.RowT`) :`bShouldLoop` true :`bTeleportToExplicitTime` true))
  (bind SitA (`SequencePlayer` :`Sequence` {AN("BoatSitA")} :`PlayRate` 0.35 :`bLoopAnimation` true))
  (bind SitB (`SequencePlayer` :`Sequence` {AN("BoatSitB")} :`PlayRate` 0.31 :`bLoopAnimation` true))
  (bind Sit (`BlendListByInt` :`BlendPose_0` Row :`BlendPose_1` SitA :`BlendPose_2` SitB :`ActiveChildIndex` (`self.Seat`) :`BlendTime` [0.2 0.2 0.2]))
  (bind Final (`BlendListByBool` :`BlendPose_0` Sit :`BlendPose_1` Feet :`bActiveValue` (`self.Seated`) :`BlendTime` [0.25 0.25]))
  (bind Out (`Root` :`Result` Final)))

(statemachine `Main`
  (entry `Ground`)
  (state `Ground`
    (bind MM (`MotionMatching` :`Database` {ROOT}/Motion/PSD_Ground.PSD_Ground :`BlendTime` 0.3 :`BlendOption` HermiteCubic :`PoseReselectHistory` 0.3 :`SearchThrottleTime` 0.1 :`PlayRate` (struct :`Min` 0.85 :`Max` 1.18) :`MaxActiveBlends` 4 :`PoseJumpThresholdTime` (struct :`Min` -0.3 :`Max` 0.3)))
    (bind Out (`StateResult` :`Result` MM)))
"""
    t += state("JumpStand", "Neutral_Jump_F_Start_Stand_Lfoot", .34, .82) + state("JumpRun", "Neutral_Jump_F_Start_Run_Lfoot", .22, .82)
    t += state("Fall", "Neutral_Jump_Loop_Fall", 0, .8, True)
    t += state("LandLight", "Neutral_Jump_F_Land_Stand_Light_Lfoot", .43, 1.15) + state("LandHeavy", "Neutral_Jump_F_Land_Stand_Heavy_Lfoot", .93, 1.2) + state("LandRun", "Neutral_Jump_F_Land_Run_Light_Lfoot", .45, 1.1)
    t += state("Swim", "Swim", 0, 1.0, True).replace(":`PlayRate` 1.0", ":`PlayRate` (`KismetMathLibrary.MapRangeClamped` (`self.Speed`) 0.0 220.0 0.45 1.05)")
    for i, n in enumerate(BREAKS):
        t += state(f"Break{i}", n)
    # 空中 → 落地；落地 → 走
    t += """  (alias `AnyLand` (of `Ground` `LandLight` `LandHeavy` `LandRun` BRK))
  (alias `AnyAir` (of `JumpStand` `JumpRun` `Fall`))
  (alias `AnyDry` (of `Ground` `JumpStand` `JumpRun` `Fall` `LandLight` `LandHeavy` `LandRun` BRK))
""".replace("BRK", " ".join(f"`Break{i}`" for i in range(6)))
    tr = lambda a, b, d, r, p=1: f"  (transition `{a}` `{b}` :`PriorityOrder` {p} :`CrossfadeDuration` {d} :`BlendMode` HermiteCubic (rule {r}))\n"
    t += tr("AnyDry", "Swim", .3, "(`self.IsSwimming`)", 1)
    t += tr("Swim", "JumpStand", .2, "(`self.IsFalling`)", 1) + tr("Swim", "Ground", .3, "(and (not (`self.IsSwimming`)) (not (`self.IsFalling`)))", 2)
    up = "(and (`self.IsFalling`) (> (.z (`self.Vel`)) 100.0))"
    t += tr("AnyLand", "JumpRun", .12, f"(and {up} (> (`self.Speed`) 280.0))", 2) + tr("AnyLand", "JumpStand", .12, up, 3) + tr("AnyLand", "Fall", .3, "(`self.IsFalling`)", 4)
    gnd = "(not (or (`self.IsFalling`) (`self.IsSwimming`)))"
    t += tr("AnyAir", "LandRun", .1, f"(and {gnd} (and (`self.HasAccel`) (> (`self.Speed`) 200.0)))", 2) + tr("AnyAir", "LandHeavy", .1, f"(and {gnd} (< (`self.FallVz`) -1050.0))", 3) + tr("AnyAir", "LandLight", .1, gnd, 4)
    for s, w in (("LandLight", .25), ("LandHeavy", .6)):
        t += tr(s, "Ground", .3, f"(and (`self.HasAccel`) (> (`TransitionGetter|ElapsedStateTime`) {w}))", 5)
        t += tr(s, "Ground", .4, "(< (`TransitionGetter|TimeRemaining@Clip`) 0.6)", 6)
    t += tr("LandRun", "Ground", .3, "(> (`TransitionGetter|ElapsedStateTime`) 0.42)", 5)
    for i in range(6):
        t += tr("Ground", f"Break{i}", .5, f"(and (and (> (`self.IdleT`) 7.0) (< (`self.IdleT`) 7.4)) (== (`self.Pick`) {i}))", 6 + i)
        t += tr(f"Break{i}", "Ground", .25, "(or (`self.HasAccel`) (> (`self.Speed`) 5.0))", 5) + tr(f"Break{i}", "Ground", .5, "(< (`TransitionGetter|TimeRemaining@Clip`) 0.6)", 6)
    return t + ")\n"


async def build(call, extra=True):
    if not EAL.does_asset_exist(ABP):
        f = unreal.AnimBlueprintFactory()
        f.set_editor_property("target_skeleton", unreal.load_asset(ROOT + "/SK_Sakura_Skeleton"))
        f.set_editor_property("parent_class", unreal.AnimInstance)
        unreal.AssetToolsHelpers.get_asset_tools().create_asset("ABP_Sakura", ROOT, unreal.AnimBlueprint, f)
    bp = unreal.load_asset(ABP)
    T = "BlueprintToolsets.BlueprintToolset."
    have = {v["name"] if "name" in v else str(v) for v in await call(T + "ListVariables", blueprint=bp)}
    for n, t in VARS:
        if n not in have:
            await call(T + "AddVariable", blueprint=bp, variableName=n, typeName=t)
    if "Move" not in have:
        await call(T + "AddObjectVariable", blueprint=bp, variableName="Move", objectClass=unreal.CharacterMovementComponent)
    p = ABP + ".ABP_Sakura"
    r = await call("BlueprintToolsets.BlueprintDslToolset.Write", assetPath=p, dsl=EVENTS, scope="")
    print("events ok", str(r)[:200])
    r = await call("AnimBlueprintToolset.AnimBlueprintDslToolset.Write", assetPath=p, dsl=graph(extra), scope="")
    print("graph ok", list(r["warnings"]) if "warnings" in r else "")
    print("compile", await call(T + "CompileBlueprint", blueprint=bp))
    EAL.save_asset(ABP, False)
