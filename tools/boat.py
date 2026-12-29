"""北池里能划的小船（用户要的，学校里没有）。编辑器里：import boat; await boat.build(call_tool); await boat.character(call_tool); await boat.anim_graph(call_tool); boat.place()

规矩：服务器说了算。船的位置、快慢只由服务器推算，再同步给每个人；每台电脑自己把位置抹平、摆桨、晃船身。
坐谁由服务器分配：第一个上来的划船，后面两个搭船。人坐在哪条船、哪个座位同步给所有人，每台电脑各自把人挂到座位上。
"""
import json
import math
import os

import unreal

import build_blockout as b

GEN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "generated")
EAL, BEL = unreal.EditorAssetLibrary, unreal.BlueprintEditorLibrary
BOAT = "/Game/Campus/Env/BP_RowBoat"
CHAR = "/Game/ThirdPerson/Blueprints/BP_ThirdPersonCharacter"
GIRL = "/Game/Campus/Character/Sakura"
MESH = "/Game/Campus/Detail/Meshes/"
MPC = "/Game/Campus/Detail/Materials/MPC_Campus.MPC_Campus"
T, W = "BlueprintToolsets.BlueprintToolset.", "BlueprintToolsets.BlueprintDslToolset."
# 座位：(船坐标 x, 朝向)；高度 = 坐板 20 + 人物网格往下偏的 81.5。和 tools/gen/row.py 里的 SEAT、HIP 一致
SEATS = ((10.0, 180.0), (-113.0, 0.0), (113.0, 180.0))
SEAT_Z = 106.5
LOCK = (-18.0, 65.5, 43.0)
REACH, NEAR = 400.0, 480.0         # 船中心离岸多远能下船、人离船中心多远能上船（厘米）


def obstacles():
    """船撞得到的东西，都当成圆：(x, y, 半径)。岸线往外挪一点排一圈，加圆石平台、踏石。再给一圈能下船的落脚点。"""
    q = json.load(open(GEN + "/boat.json"))
    E = [tuple(p) for p in q["edge"]]
    area = sum(a[0] * c[1] - c[0] * a[1] for a, c in zip(E, E[1:] + E[:1]))
    sg = 1 if area > 0 else -1
    walk, land, rest, step = [], [], 0.0, 150.0
    for a, c in zip(E, E[1:] + E[:1]):
        L = math.hypot(c[0] - a[0], c[1] - a[1])
        n = (sg * (c[1] - a[1]) / L, -sg * (c[0] - a[0]) / L)          # 朝岸上
        s = rest
        while s < L:
            p = (a[0] + (c[0] - a[0]) * s / L, a[1] + (c[1] - a[1]) * s / L)
            walk.append(unreal.Vector(p[0] + n[0] * 120, p[1] + n[1] * 120, 165))
            land.append(unreal.Vector(p[0] + n[0] * 130, p[1] + n[1] * 130, 0))
            s += step
        rest = s - L
    walk.append(unreal.Vector(q["disc"][0], q["disc"][1], q["disc"][2] + 10))
    walk += [unreal.Vector(x, y, 75) for x, y in q["chain"]]
    land.append(unreal.Vector(q["disc"][0], q["disc"][1], 0)), land.append(unreal.Vector(q["dock"][0], q["dock"][1], 0))
    return walk, land


def _comp(bp, cls, name, parent=None):
    """给蓝图加一个组件（有了就不加），返回它的模板。"""
    S = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
    L = unreal.SubobjectDataBlueprintFunctionLibrary
    have = {}
    for h in S.k2_gather_subobject_data_for_blueprint(bp):
        o = L.get_object(L.get_data(h))
        if o:
            have[o.get_name().replace("_GEN_VARIABLE", "")] = (h, o)
    if name in have:
        return have[name][1]
    hs = S.k2_gather_subobject_data_for_blueprint(bp)
    ph = have[parent][0] if parent else hs[0]
    p = unreal.AddNewSubobjectParams(parent_handle=ph, new_class=cls, blueprint_context=bp)
    h, fail = S.add_new_subobject(p)
    assert str(fail) == "", str(fail)
    S.rename_subobject(h, unreal.Text(name))
    if parent:
        S.attach_subobject(ph, h)
    return L.get_object(L.get_data(h))


VARS = (("Seat0", "Character Object Reference"), ("Seat1", "Character Object Reference"), ("Seat2", "Character Object Reference"), ("Walls", "Array of Vector Structure"), ("Land", "Array of Vector Structure"),
        ("NetPos", "Vector Structure"), ("NetYaw", "Float"), ("Speed", "Float"), ("YawRate", "Float"), ("Stroke", "Float"), ("Manned", "Boolean"),
        ("Fwd", "Float"), ("Turn", "Float"), ("Vel", "Vector Structure"), ("Pos", "Vector Structure"), ("Yaw", "Float"), ("Phase", "Float"), ("Hold", "Float"), ("LastYaw", "Float"), ("Ready", "Boolean"), ("Clock", "Float"))
NET = ("NetPos", "NetYaw", "Speed", "YawRate", "Stroke", "Manned")
FNS = {"Take": ([("Who", "Character Object Reference")], [("Seat", "Integer")]), "Release": ([("Who", "Character Object Reference")], []), "Shore": ([], [("Ok", "Boolean"), ("Spot", "Vector Structure")]),
       "Drive": ([("Dt", "Float")], []), "Bump": ([("Ahead", "Float")], []), "Show": ([("Dt", "Float")], []), "Hint": ([], [])}

R2D = 57.29578


def dsl():
    lx, ly, lz = LOCK
    return f"""
(fn `Take`
  (params (Who :type "Character Object Reference"))
  (returns (Seat :type Integer))
  (locals (Got :type Integer :default -1))
  (if (not (`KismetSystemLibrary.IsValid` (`self.Seat0`)))
    (set `self.Seat0` Who)
    (set `local.Got` 0)
    (elif (not (`KismetSystemLibrary.IsValid` (`self.Seat1`)))
      (set `self.Seat1` Who)
      (set `local.Got` 1)
      (elif (not (`KismetSystemLibrary.IsValid` (`self.Seat2`)))
        (set `self.Seat2` Who)
        (set `local.Got` 2))))
  (return (`local.Got`)))

(fn `Release`
  (params (Who :type "Character Object Reference"))
  (if (== Who (`self.Seat0`))
    (set `self.Seat0` null)
    (set `self.Fwd` 0.0)
    (set `self.Turn` 0.0))
  (if (== Who (`self.Seat1`))
    (set `self.Seat1` null))
  (if (== Who (`self.Seat2`))
    (set `self.Seat2` null)))

(fn `Shore`
  (returns (Ok :type Boolean) (Spot :type "Vector Structure"))
  (locals (Best :type "Float (double-precision)") (At :type "Vector Structure"))
  (set `local.Best` {REACH})
  (for _p (`self.Land`)
    (bind _d (`KismetMathLibrary.VSizeXY` (- _p (`self.Pos`))))
    (if (< _d (`local.Best`))
      (set `local.Best` _d)
      (set `local.At` _p)))
  (return (< (`local.Best`) {REACH - .5}) (`local.At`)))

(fn `Bump`
  (params (Ahead :type "Float (double-precision)"))
  ; 船头、船身、船尾各是一个圆，碰到岸边的圆就推出来，顺便把船头顶偏
  (for _w (`self.Walls`)
    (bind _c (+ (`self.Pos`) (* (`KismetMathLibrary.Conv_RotatorToVector` (`KismetMathLibrary.MakeRotator` 0.0 0.0 (`self.Yaw`))) Ahead)))
    (bind _v (`KismetMathLibrary.MakeVector` (- (.x _c) (.x _w)) (- (.y _c) (.y _w)) 0.0))
    (bind _in (- (+ (.z _w) 58.0) (`KismetMathLibrary.VSizeXY` _v)))
    (if (> _in 0.0)
      (bind _n (`KismetMathLibrary.Normal` _v))
      (bind _hit (`KismetMathLibrary.Dot_VectorVector` _n (`self.Vel`)))
      (bind _side (- (* (`KismetMathLibrary.DegCos` (`self.Yaw`)) (.y _n)) (* (`KismetMathLibrary.DegSin` (`self.Yaw`)) (.x _n))))
      (set `self.Pos` (+ (`self.Pos`) (* _n (`KismetMathLibrary.FMin` _in 12.0))))
      (set `self.Vel` (- (`self.Vel`) (* _n (* (`KismetMathLibrary.FMin` _hit 0.0) 1.15))))
      (set `self.YawRate` (`KismetMathLibrary.FClamp` (+ (`self.YawRate`) (* _side (* (/ Ahead 115.0) (`KismetMathLibrary.FMin` (+ _in 1.0) 4.0)))) -30.0 30.0)))))

(fn `Drive`
  (params (Dt :type "Float (double-precision)"))
  ; 只在服务器上跑：划水那半圈才使得上劲，横着走的阻力大，竖着走能滑出去一段
  (set `self.Manned` (`KismetSystemLibrary.IsValid` (`self.Seat0`)))
  (if (not (`self.Manned`))
    (set `self.Fwd` 0.0)
    (set `self.Turn` 0.0))
  (bind _f (`KismetMathLibrary.Conv_RotatorToVector` (`KismetMathLibrary.MakeRotator` 0.0 0.0 (`self.Yaw`))))
  (bind _pull (+ 0.35 (* 1.30 (`KismetMathLibrary.FMax` (`KismetMathLibrary.DegSin` (* (`self.Phase`) 360.0)) 0.0))))
  (bind _along (`KismetMathLibrary.Dot_VectorVector` (`self.Vel`) _f))
  (bind _side (- (`self.Vel`) (* _f _along)))
  (bind _go (- (* (* (`self.Fwd`) _pull) (select `bool` (> (`self.Fwd`) 0.0) :`true` 92.0 :`false` 58.0)) (* _along (+ 0.26 (* 0.0016 (`KismetMathLibrary.Abs` _along))))))
  (set `self.Vel` (+ (* _f (+ _along (* _go Dt))) (* _side (`KismetMathLibrary.FMax` (- 1.0 (* 1.7 Dt)) 0.0))))
  (set `self.YawRate` (+ (`self.YawRate`) (* Dt (- (* (* (`self.Turn`) _pull) 30.0) (* (`self.YawRate`) 1.05)))))
  (set `self.Yaw` (+ (`self.Yaw`) (* (`self.YawRate`) Dt)))
  (set `self.Pos` (+ (`self.Pos`) (* (`self.Vel`) Dt)))
  (if (or (> (`KismetMathLibrary.VSizeXY` (`self.Vel`)) 0.6) (> (`KismetMathLibrary.Abs` (`self.YawRate`)) 0.3))
    (`self.Bump` 115.0)
    (`self.Bump` 0.0)
    (`self.Bump` -115.0))
  (set `self.NetPos` (`self.Pos`))
  (set `self.NetYaw` (`self.Yaw`))
  (set `self.Speed` (`KismetMathLibrary.Dot_VectorVector` (`self.Vel`) _f))
  (set `self.Stroke` (`KismetMathLibrary.FClamp` (+ (`self.Fwd`) (* (`KismetMathLibrary.Abs` (`self.Turn`)) (select `bool` (< (`self.Fwd`) 0.0) :`true` -0.8 :`false` 0.8))) -1.0 1.0)))

(fn `Show`
  (params (Dt :type "Float (double-precision)"))
  ; 每台电脑都跑：桨、船身的起伏、荷叶和水纹要用的位置
  (set `self.Clock` (+ (`self.Clock`) Dt))
  (bind _busy (> (`KismetMathLibrary.Abs` (`self.Stroke`)) 0.05))
  (bind _rest (`KismetMathLibrary.InRange_FloatFloat` (`self.Phase`) 0.70 0.79))
  (bind _pace (* 0.43 (select `bool` (< (`self.Phase`) 0.5) :`true` 1.12 :`false` 0.90)))
  (if _busy
    (set `self.Phase` (`KismetMathLibrary.Fraction` (+ (+ (`self.Phase`) 1.0) (* (* _pace (`KismetMathLibrary.SignOfFloat` (`self.Stroke`))) Dt))))
    (elif (and (`self.Manned`) (not _rest))
      (set `self.Phase` (`KismetMathLibrary.Fraction` (+ (`self.Phase`) (* 0.36 Dt))))))
  (set `self.Hold` (`KismetMathLibrary.FInterpTo` (`self.Hold`) (select `bool` (`self.Manned`) :`true` 1.0 :`false` 0.0) Dt 4.0))
  ; 和 tools/gen/row.py 的 stroke() 是同一条公式，手才握得住桨柄
  (bind _a (* (`self.Phase`) 360.0))
  (bind _sweep (`KismetMathLibrary.Lerp` 72.0 (+ 10.0 (* 19.0 (`KismetMathLibrary.DegCos` _a))) (`self.Hold`)))
  (bind _dip (`KismetMathLibrary.Lerp` 13.0 (+ 12.7 (* 4.2 (`KismetMathLibrary.FClamp` (* 1.7 (`KismetMathLibrary.DegSin` (+ _a 12.6))) -1.0 1.0))) (`self.Hold`)))
  (bind _flat (* (`KismetMathLibrary.FClamp` (* -2.2 (`KismetMathLibrary.DegSin` _a)) 0.0 1.0) 70.0))
  (`SceneComponent.K2_SetRelativeRotation` (`self.OarR`) (`KismetMathLibrary.ComposeRotators` (`KismetMathLibrary.MakeRotator` 0.0 _flat 0.0) (`KismetMathLibrary.MakeRotator` _dip 0.0 (- 0.0 _sweep))) false false)
  (`SceneComponent.K2_SetRelativeRotation` (`self.OarL`) (`KismetMathLibrary.ComposeRotators` (`KismetMathLibrary.MakeRotator` 0.0 (- 0.0 _flat) 0.0) (`KismetMathLibrary.MakeRotator` _dip 0.0 (+ 180.0 _sweep))) false false)
  (bind _t (* (`self.Clock`) {R2D}))
  (bind _work (* (`KismetMathLibrary.Abs` (`self.Stroke`)) (`KismetMathLibrary.DegSin` _a)))
  (`SceneComponent.K2_SetRelativeLocationAndRotation` (`self.Hull`)
    (`KismetMathLibrary.MakeVector` 0.0 0.0 (+ (* 1.1 (`KismetMathLibrary.DegSin` (* _t 1.13))) (* 0.6 (`KismetMathLibrary.DegSin` (* _t 1.9)))))
    (`KismetMathLibrary.MakeRotator` (+ (* 0.9 (`KismetMathLibrary.DegSin` (* _t 0.93))) (* (`self.YawRate`) 0.07)) (+ (* 0.45 (`KismetMathLibrary.DegSin` (+ 40.0 (* _t 0.71)))) (* 0.8 _work)) 0.0) false false)
  (`KismetMaterialLibrary.SetVectorParameterValue` :`Collection` "{MPC}" :`ParameterName` "Boat" :`ParameterValue` (`KismetMathLibrary.MakeColor` (.x (`self.K2_GetActorLocation`)) (.y (`self.K2_GetActorLocation`)) (/ (.yaw (`self.K2_GetActorRotation`)) {R2D}) 1.0))
  (`KismetMaterialLibrary.SetScalarParameterValue` :`Collection` "{MPC}" :`ParameterName` "BoatV" :`ParameterValue` (`KismetMathLibrary.FClamp` (/ (+ (`KismetMathLibrary.Abs` (`self.Speed`)) (* 25.0 (`KismetMathLibrary.Abs` (`self.Stroke`)))) 170.0) 0.0 1.0)))

(fn `Hint`
  ; 本机的人站在船边：提示能上船。已经在船上：镜头跟着船转
  (bind _me (`GameplayStatics.GetPlayerPawn` 0))
  (if (`KismetSystemLibrary.IsValid` _me)
    (if (== (`Actor.GetAttachParentActor` _me) self)
      (bind _pc (`GameplayStatics.GetPlayerController` 0))
      (bind (_r _p _y) (`KismetMathLibrary.BreakRotator` (`Controller.GetControlRotation` _pc)))
      (`Controller.SetControlRotation` _pc (`KismetMathLibrary.MakeRotator` 0.0 _p (+ _y (- (.yaw (`self.K2_GetActorRotation`)) (`self.LastYaw`)))))
      (else
        (if (< (`KismetMathLibrary.VSizeXY` (- (`Actor.K2_GetActorLocation` _me) (`self.K2_GetActorLocation`))) {NEAR})
          (`KismetSystemLibrary.PrintString` :`InString` "按 E 上船" :`bPrintToScreen` true :`bPrintToLog` false :`TextColor` (struct :`R` 1.0 :`G` 0.95 :`B` 0.8 :`A` 1.0) :`Duration` 0.4 :`Key` "Boat")))))
  (set `self.LastYaw` (.yaw (`self.K2_GetActorRotation`))))

(event `self.ReceiveBeginPlay`
  (set `self.Pos` (`self.K2_GetActorLocation`))
  (set `self.Yaw` (.yaw (`self.K2_GetActorRotation`)))
  (set `self.LastYaw` (`self.Yaw`))
  (set `self.Phase` 0.75)
  (if (`self.HasAuthority`)
    (set `self.NetPos` (`self.Pos`))
    (set `self.NetYaw` (`self.Yaw`)))
  (set `self.Ready` true))

(event `self.ReceiveTick`
  (params (DeltaSeconds :type "Float (single-precision)"))
  (bind _dt (`KismetMathLibrary.FMin` DeltaSeconds 0.05))
  (if (`self.Ready`)
    (if (`self.HasAuthority`)
      (`self.Drive` _dt)
      (else
        (if (> (`KismetMathLibrary.VSizeXY` (`self.NetPos`)) 1.0)
          ; 收到的位置是几十毫秒前的，按当时的速度往前估一点，再慢慢追上去
          (bind _aim (+ (`self.NetPos`) (* (`KismetMathLibrary.Conv_RotatorToVector` (`KismetMathLibrary.MakeRotator` 0.0 0.0 (`self.NetYaw`))) (* (`self.Speed`) 0.06))))
          (set `self.Pos` (`KismetMathLibrary.VInterpTo` (+ (`self.Pos`) (* (`KismetMathLibrary.Conv_RotatorToVector` (`KismetMathLibrary.MakeRotator` 0.0 0.0 (`self.Yaw`))) (* (`self.Speed`) _dt))) _aim _dt 5.0))
          (set `self.Yaw` (.yaw (`KismetMathLibrary.RInterpTo` (`KismetMathLibrary.MakeRotator` 0.0 0.0 (+ (`self.Yaw`) (* (`self.YawRate`) _dt))) (`KismetMathLibrary.MakeRotator` 0.0 0.0 (`self.NetYaw`)) _dt 5.0))))))
    (`self.K2_SetActorLocationAndRotation` (`self.Pos`) (`KismetMathLibrary.MakeRotator` 0.0 0.0 (`self.Yaw`)) false true)
    (`self.Show` _dt)
    (`self.Hint`)))
"""


def _compile(bp):
    try:
        BEL.compile_blueprint(bp)
    except RuntimeError as e:                             # 动画蓝图预览里还抓着旧的人物，回收掉再编一次就好
        print("再编一次：", str(e)[:80])
        unreal.SystemLibrary.collect_garbage()
        BEL.compile_blueprint(bp)


async def _shape(call, bp, variables, net, fns):
    have = {str(v["name"]) if not hasattr(v, "name") else str(v.name) for v in await call(T + "ListVariables", blueprint=bp)}
    for n, t in variables:
        if n not in have:
            await call(T + "AddVariable", blueprint=bp, variableName=n, typeName=t)
    for n, how in net:
        await call(T + "SetVariableReplication", blueprint=bp, variableName=n, replication=how)
    for f, (ins, outs) in fns.items():
        await call(T + "AddFunctionGraph", blueprint=bp, graphName=f)
    _compile(bp)


async def build(call):
    """建船的蓝图。"""
    if not EAL.does_asset_exist(BOAT):
        f = unreal.BlueprintFactory()
        f.set_editor_property("parent_class", unreal.Actor)
        unreal.AssetToolsHelpers.get_asset_tools().create_asset("BP_RowBoat", "/Game/Campus/Env", unreal.Blueprint, f)
    bp = unreal.load_asset(BOAT)
    hull = _comp(bp, unreal.SceneComponent, "Hull")
    body = _comp(bp, unreal.StaticMeshComponent, "Body", "Hull")
    body.set_editor_property("static_mesh", unreal.load_asset(MESH + "SM_RowBoat"))
    ol, orr = _comp(bp, unreal.StaticMeshComponent, "OarL", "Hull"), _comp(bp, unreal.StaticMeshComponent, "OarR", "Hull")
    for o, sg in ((ol, -1), (orr, 1)):
        o.set_editor_property("static_mesh", unreal.load_asset(MESH + "SM_Oar"))
        o.set_editor_property("relative_location", unreal.Vector(LOCK[0], sg * LOCK[1], LOCK[2]))
        o.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
    body.set_collision_profile_name("BlockAll"), body.set_collision_response_to_channel(unreal.CollisionChannel.ECC_CAMERA, unreal.CollisionResponseType.ECR_IGNORE)
    for c in (hull, body, ol, orr):
        c.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
    BEL.compile_blueprint(bp)
    await _shape(call, bp, VARS, [(n, "Replicated") for n in NET], FNS)
    r = await call(W + "Write", assetPath=BOAT + ".BP_RowBoat", dsl=dsl(), scope="")
    print("船 warnings", list(r["warnings"]) if "warnings" in r else "")
    print("compile", await call(T + "CompileBlueprint", blueprint=bp))
    d = unreal.get_default_object(bp.generated_class())
    walls, land = obstacles()
    for k, v in dict(Walls=walls, Land=land, replicates=True, always_relevant=True, net_update_frequency=30.0, min_net_update_frequency=10.0).items():
        d.set_editor_property(k, v)
    BEL.compile_blueprint(bp)
    EAL.save_asset(BOAT, False)
    d = unreal.get_default_object(unreal.load_asset(BOAT).generated_class())
    return len(d.get_editor_property("Walls")), len(d.get_editor_property("Land"))


CHAR_DSL = f"""
(event `ServerBoat`
  (if (`KismetSystemLibrary.IsValid` (`self.Boat`))
    (bind (_ok _spot) (`{BOAT}.Shore` (`self.Boat`)))
    (if _ok
      (bind _boat (`self.Boat`))
      (`{BOAT}.Release` _boat self)
      (bind (_hit _on) (`KismetSystemLibrary.LineTraceSingle` :`Start` (+ _spot (0.0 0.0 130.0)) :`End` (- _spot (0.0 0.0 190.0)) :`bTraceComplex` true))
      (bind (_b0 _b1 _t0 _d0 _l0 _ip) (`GameplayStatics.BreakHitResult` _hit))
      (bind _z (select `bool` _on :`true` (.z _ip) :`false` 10.0))
      (set `self.Spot` (`KismetMathLibrary.MakeVector` (.x _spot) (.y _spot) (+ _z 86.0)))
      (set `self.Boat` null)
      (else
        (`self.TellMe` "离岸边太远了，先划过去再按 E 下船")))
    (else
      (bind _find (`GameplayStatics.GetActorOfClass` "{BOAT}.BP_RowBoat_C"))
      (if (`KismetSystemLibrary.IsValid` _find)
        (if (< (`KismetMathLibrary.VSizeXY` (- (`Actor.K2_GetActorLocation` _find) (`self.K2_GetActorLocation`))) {NEAR + 40})
          (bind _seat (`{BOAT}.Take` _find self))
          (if (>= _seat 0)
            (set `self.SeatIdx` _seat)
            (set `self.Boat` _find)
            (else
              (`self.TellMe` "船上坐满了"))))))))

(event `ServerRow`
  (params (X :type "Float (double-precision)") (Y :type "Float (double-precision)"))
  (if (and (`KismetSystemLibrary.IsValid` (`self.Boat`)) (== (`self.SeatIdx`) 0))
    (set `{BOAT}.Fwd` (`self.Boat`) (`KismetMathLibrary.FClamp` Y -1.0 1.0))
    (set `{BOAT}.Turn` (`self.Boat`) (`KismetMathLibrary.FClamp` X -1.0 1.0))))

(event `TellMe`
  (params (Words :type String))
  (`KismetSystemLibrary.PrintString` :`InString` Words :`bPrintToScreen` true :`bPrintToLog` false :`TextColor` (struct :`R` 1.0 :`G` 0.95 :`B` 0.8 :`A` 1.0) :`Duration` 5.0 :`Key` "Boat"))
"""

CHAR_DSL2 = f"""
(fn `RowInput`
  (params (X :type "Float (double-precision)") (Y :type "Float (double-precision)"))
  ; 按键有变化才告诉服务器
  (if (> (+ (`KismetMathLibrary.Abs` (- X (`self.RowX`))) (`KismetMathLibrary.Abs` (- Y (`self.RowY`)))) 0.05)
    (set `self.RowX` X)
    (set `self.RowY` Y)
    (`self.ServerRow` X Y)))

(fn `OnRep_Boat`
  ; 每台电脑都跑：上船就把人挂到座位上、关掉走路和碰撞；下船再还原
  (set `self.RowX` 0.0)
  (set `self.RowY` 0.0)
  (if (`KismetSystemLibrary.IsValid` (`self.Boat`))
    (`CharacterMovementComponent.DisableMovement` (`self.CharacterMovement`))
    ; 走路组件不能停：划船人的动作在服务器那边是跟着「走路数据」一起更新的。只让服务器别去纠正位置（人是挂在船上的）
    (set `CharacterMovementComponent.bIgnoreClientMovementErrorChecksAndCorrection` (`self.CharacterMovement`) true)
    (set `CharacterMovementComponent.bClientIgnoreMovementCorrections` (`self.CharacterMovement`) true)
    (`self.SetActorEnableCollision` false)
    (`self.K2_AttachToComponent` (`{BOAT}.Hull` (`self.Boat`)) "None" "KeepRelative" "KeepRelative" "KeepRelative" false)
    (`self.K2_SetActorRelativeLocation` (`KismetMathLibrary.MakeVector` (select `int` (`self.SeatIdx`) :`0` {SEATS[0][0]} :`1` {SEATS[1][0]} :`2` {SEATS[2][0]}) 0.0 {SEAT_Z}) false true)
    (`self.K2_SetActorRelativeRotation` (`KismetMathLibrary.MakeRotator` 0.0 0.0 (select `int` (`self.SeatIdx`) :`0` {SEATS[0][1]} :`1` {SEATS[1][1]} :`2` {SEATS[2][1]})) false true)
    (`SceneComponent.K2_SetRelativeLocationAndRotation` (`self.Mesh`) (0.0 0.0 -81.5) (struct :`Yaw` -90.0) false true)
    (if (`self.IsLocallyControlled`)
      (`Controller.SetControlRotation` (`self.GetController`) (`KismetMathLibrary.MakeRotator` 0.0 -14.0 (.yaw (`Actor.K2_GetActorRotation` (`self.Boat`)))))
      (bind _tip (select `bool` (== (`self.SeatIdx`) 0) :`true` "W / S 往前往后划    A / D 转弯    靠岸按 E 下船" :`false` "你在搭船。靠岸按 E 下船"))
      (`self.TellMe` _tip))
    (else
      (`self.K2_DetachFromActor` "KeepWorld" "KeepWorld" "KeepWorld")
      ; 下船的落脚点跟着「不在船上了」一起到，每台电脑都自己站过去
      (`self.K2_SetActorLocationAndRotation` (`self.Spot`) (`KismetMathLibrary.MakeRotator` 0.0 0.0 (.yaw (`self.K2_GetActorRotation`))) false true)
      (`self.SetActorEnableCollision` true)
      (set `CharacterMovementComponent.bIgnoreClientMovementErrorChecksAndCorrection` (`self.CharacterMovement`) false)
      (set `CharacterMovementComponent.bClientIgnoreMovementCorrections` (`self.CharacterMovement`) false)
      (`CharacterMovementComponent.SetMovementMode` :`self` (`self.CharacterMovement`) :`NewMovementMode` "MOVE_Falling"))))

(event `Key|E`
  (params (Key :type "Key Structure"))
  (:`Pressed`
    (`self.ServerBoat`)))

(event `EnhancedInput|/Game/Input/Actions/IA_Move`
  (params (ActionValue :type "Vector2D Structure") (ElapsedSeconds :type "Float (double-precision)") (TriggeredSeconds :type "Float (double-precision)") (InputAction :type "InputAction Object Reference" :default "/Game/Input/Actions/IA_Move.IA_Move"))
  (:`Triggered`
    (if (`KismetSystemLibrary.IsValid` (`self.Boat`))
      (`self.RowInput` ActionValue_X ActionValue_Y)
      (else
        (`self.Move` ActionValue_X ActionValue_Y))))
  (:`Completed`
    (if (`KismetSystemLibrary.IsValid` (`self.Boat`))
      (`self.RowInput` 0.0 0.0))))
"""


async def character(call):
    """人物这边：E 上下船、船上按键变成划桨。"""
    bp = unreal.load_asset(CHAR)
    p = CHAR + ".BP_ThirdPersonCharacter"
    await _shape(call, bp, (("Boat", BOAT + " Object Reference"), ("SeatIdx", "Integer"), ("RowX", "Float"), ("RowY", "Float"), ("Spot", "Vector Structure")), (("SeatIdx", "Replicated"), ("Spot", "Replicated"), ("Boat", "RepNotify")), {"RowInput": ([], [])})
    r = await call(W + "Write", assetPath=p, dsl=CHAR_DSL, scope="")
    for g in await call(T + "ListGraphs", blueprint=bp):
        for title, how in (("ServerBoat", "RunOnServer"), ("ServerRow", "RunOnServer"), ("TellMe", "RunOnOwningClient")):
            for n in await call(T + "FindNodes", graph=g, title=title, bEntryPointsOnly=True):
                await call(T + "SetEventReplication", eventNode=n, replication=how, bReliable=True)
    _compile(bp)
    r = await call(W + "Write", assetPath=p, dsl=CHAR_DSL2, scope="")
    print("人 warnings", list(r["warnings"]) if "warnings" in r else "")
    print("compile", await call(T + "CompileBlueprint", blueprint=bp))
    EAL.save_asset(CHAR, False)


def place():
    """把船放到西南角码头边。"""
    b._need_level()
    q = json.load(open(GEN + "/boat.json"))
    act = b._actors()
    for a in act.get_all_level_actors():
        if a.get_actor_label() == "DT_RowBoat":
            act.destroy_actor(a)
    a = act.spawn_actor_from_class(unreal.load_asset(BOAT).generated_class(), unreal.Vector(*q["at"]), unreal.Rotator(pitch=0, yaw=q["yaw"], roll=0))
    a.set_actor_label("DT_RowBoat"), a.set_folder_path("Gameplay"), a.set_editor_property("is_spatially_loaded", False)
    return a.get_actor_location(), a.get_actor_rotation()
