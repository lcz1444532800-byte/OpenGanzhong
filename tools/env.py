"""早中晚、春夏秋冬。数值只写在这里：编辑器里预览用 apply()，游戏里用的蓝图 BP_CampusEnv 由 dsl() 按同一份数值生成。

编辑器里：import env; env.lamps(); env.apply("evening", "winter")；看完一定 env.apply("noon", "spring") 再存盘。
"""
import json
import os

import unreal

import build_blockout as b

TIMES, SEASONS = ("morning", "noon", "evening", "night"), ("spring", "summer", "autumn", "winter")
# 太阳朝向 (pitch, yaw)、强度、色温；天光倍数；雾浓度；曝光补偿、白平衡；夜灯 0～1；天空三色倍数（中午照 P0002、P0004、P0018 的天空量的；校庆片调过色，不能照它；傍晚要留红才有晚霞）
TIME = {
    "morning": dict(pitch=-17.0, yaw=-70.0, sun=5.6, temp=4300.0, sky=4.6, fog=.006, bias=.45, white=6000.0, night=0.0, lum=(.34, .62, 1.0)),
    "noon": dict(pitch=-44.0, yaw=48.0, sun=6.0, temp=5500.0, sky=4.4, fog=.0012, bias=b.EXPOSURE_BIAS, white=5750.0, night=0.0, lum=(.50, .585, 1.0)),
    "evening": dict(pitch=-3.2, yaw=78.0, sun=3.4, temp=6300.0, sky=4.2, fog=.002, bias=.20, white=5500.0, night=1.0, lum=(.42, .54, .95), bloom=.6),
    "night": dict(pitch=-36.0, yaw=150.0, sun=.017, temp=8000.0, sky=5.0, fog=.0024, bias=.45, white=5700.0, night=1.0, lum=(.42, .56, 1.0), bloom=1.3),      # 真正的晚上：「太阳」当月亮用
}
# 四季对上面那些数的改动：太阳抬高几度、强度倍数、色温加减；天光倍数、天空三色倍数；雾加多少；曝光、白平衡加减；饱和度；用哪种云
# 春天中午是照照片校准过的，所以春天一律不动
SEAS = {
    "spring": dict(up=0.0, sun=1.0, temp=0.0, sky=1.0, lum=(1.0, 1.0, 1.0), fog=0.0, bias=0.0, white=0.0, sat=1.0, cloud=0),
    "summer": dict(up=20.0, sun=1.22, temp=150.0, sky=.90, lum=(.86, .94, 1.05), fog=0.0, bias=-.04, white=-60.0, sat=1.08, cloud=0),
    "autumn": dict(up=-15.0, sun=1.02, temp=-650.0, sky=.86, lum=(1.03, 1.0, .98), fog=.0016, bias=.04, white=180.0, sat=1.0, cloud=1),
    "winter": dict(up=-20.0, sun=.20, temp=900.0, sky=1.16, lum=(2.35, 1.36, .92), fog=.0060, bias=.16, white=-330.0, sat=.80, cloud=2),
}
CLOUDS = ["/Engine/EngineSky/VolumetricClouds/m_SimpleVolumetricCloud_Inst"] + ["/Game/Campus/Env/MI_Cloud_" + k for k in ("Autumn", "Winter")]
MPC = "/Game/Campus/Detail/Materials/MPC_Campus"


def _one(cls):
    return [a for a in b._actors().get_all_level_actors() if isinstance(a, cls)]


def lamps():
    """路灯真的发光：位置来自 south_site.py 等写的 generated/lamps.json。不投影子，省显卡。平时关着，晚上由蓝图打开。"""
    act = b._actors()
    for a in act.get_all_level_actors():
        if a.get_actor_label().startswith("DT_LampLight_"):
            act.destroy_actor(a)
    gen = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(b.__file__))), "generated")
    data = [q for f in ("lamps.json", "lamps_North.json", "lamps_Sports.json", "lamps_Grounds.json", "lamps_History.json", "lamps_CampusN.json", "lamps_NorthGate.json", "lamps_Ponds.json", "lamps_Wenchang.json") if os.path.exists(os.path.join(gen, f)) for q in json.load(open(os.path.join(gen, f)))]
    for i, (x, y, z, r, k_, *tube) in enumerate(data):       # 第六个数：灯管多长（厘米），文昌楼的金色灯带用
        a = act.spawn_actor_from_class(unreal.PointLight, unreal.Vector(x, y, z - 25))
        a.set_actor_label("DT_LampLight_%02d" % i)
        a.set_folder_path("Lighting/Lamps")
        k = a.point_light_component
        k.set_mobility(unreal.ComponentMobility.MOVABLE)
        for p, v in dict(intensity_units=unreal.LightUnits.LUMENS, intensity=1500.0 * k_, attenuation_radius=float(r), source_radius=12.0, use_temperature=True, temperature=6300.0 if k_ == 1 else 3600.0, cast_shadows=False,
                         max_draw_distance=9000.0, max_distance_fade_range=1500.0, volumetric_scattering_intensity=0.0).items():
            k.set_editor_property(p, v)
        if tube:
            for p, v in dict(source_length=float(tube[0]), source_radius=4.0, use_temperature=False, light_color=unreal.Color(r=255, g=136, b=30), max_draw_distance=45000.0).items():
                k.set_editor_property(p, v)
        k.set_visibility(False)
    return len(data)


def clouds():
    """秋天云更薄更碎，冬天满天灰云。"""
    mel, EAL = unreal.MaterialEditingLibrary, unreal.EditorAssetLibrary
    base = unreal.load_asset(CLOUDS[0])
    for p, scal in zip(CLOUDS[1:], CLOUD_SET):
        m = unreal.load_asset(p) if EAL.does_asset_exist(p) else unreal.AssetToolsHelpers.get_asset_tools().create_asset(p.rsplit("/", 1)[1], p.rsplit("/", 1)[0], unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
        mel.set_material_instance_parent(m, base)
        for k, v in scal.items():
            mel.set_material_instance_scalar_parameter_value(m, k, v)
        mel.update_material_instance(m), EAL.save_loaded_asset(m)
    return {str(n): round(mel.get_material_instance_scalar_parameter_value(base, n), 4) for n in mel.get_scalar_parameter_names(base)}


CLOUD_SET = ({"Cloud_GlobalCoverage": -.30}, {"Cloud_GlobalCoverage": .42, "Cloud_GlobalDensity": .006})


def overrides():
    """后期体积里要用到的几项打开开关（只做一次）。"""
    pv = [a for a in _one(unreal.PostProcessVolume) if a.get_actor_label() == "BO_PostProcess"][0]
    pp = pv.get_editor_property("settings")
    for k, v in dict(white_temp=5750.0, auto_exposure_bias=b.EXPOSURE_BIAS, color_saturation=unreal.Vector4(1, 1, 1, 1)).items():
        pp.set_editor_property("override_" + k, True), pp.set_editor_property(k, v)
    pv.set_editor_property("settings", pp)


def look(time, season):
    """某个时段 + 某个季节的全部数值。apply() 和 dsl() 用的是同一套算法。"""
    t, q = TIME[time], SEAS[season]
    k = min(1.0, abs(t["pitch"]) / 44.0)                  # 早晚太阳本来就低，抬高、压低按比例来
    return dict(pitch=t["pitch"] - q["up"] * k, yaw=t["yaw"], sun=t["sun"] * q["sun"], temp=t["temp"] + q["temp"], sky=t["sky"] * q["sky"], fog=t["fog"] + q["fog"], bias=t["bias"] + q["bias"], white=t["white"] + q["white"],
                night=t["night"], bloom=t.get("bloom", .35), lum=tuple(x * y for x, y in zip(t["lum"], q["lum"])), sat=q["sat"], cloud=q["cloud"])


def apply(time="noon", season="spring"):
    """编辑器里预览，和蓝图里的 Apply 做同样的事。"""
    t, w = look(time, season), unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    sun = _one(unreal.DirectionalLight)[0]
    sun.set_actor_rotation(unreal.Rotator(pitch=t["pitch"], yaw=t["yaw"], roll=0), False)
    sun.light_component.set_intensity(t["sun"]), sun.light_component.set_temperature(t["temp"])
    _one(unreal.SkyLight)[0].light_component.set_intensity(t["sky"]), _one(unreal.SkyLight)[0].light_component.set_light_color(unreal.LinearColor(1.0, .855, .50, 1))      # 背阴面照食堂、体育馆照片量过：偏中性，不发紫
    _one(unreal.ExponentialHeightFog)[0].component.set_fog_density(t["fog"])
    _one(unreal.SkyAtmosphere)[0].get_component_by_class(unreal.SkyAtmosphereComponent).set_editor_property("sky_luminance_factor", unreal.LinearColor(*t["lum"], 1))
    _one(unreal.VolumetricCloud)[0].get_component_by_class(unreal.VolumetricCloudComponent).set_material(unreal.load_asset(CLOUDS[t["cloud"]]))
    pv = [a for a in _one(unreal.PostProcessVolume) if a.get_actor_label() == "BO_PostProcess"][0]
    pp = pv.get_editor_property("settings")
    pp.set_editor_property("override_bloom_intensity", True), pp.set_editor_property("bloom_intensity", t["bloom"]), pp.set_editor_property("auto_exposure_bias", t["bias"]), pp.set_editor_property("white_temp", t["white"]), pp.set_editor_property("color_saturation", unreal.Vector4(1, 1, 1, t["sat"]))
    pv.set_editor_property("settings", pp)
    for a in _one(unreal.PointLight):
        a.point_light_component.set_visibility(t["night"] > .5)
    m, s = unreal.load_asset(MPC), SEASONS.index(season)
    for i, n in enumerate(SEASONS):
        unreal.MaterialLibrary.set_scalar_parameter_value(w, m, n.capitalize(), 1.0 if i == s else 0.0)
    unreal.MaterialLibrary.set_scalar_parameter_value(w, m, "Snow", 1.0 if s == 3 else 0.0)
    unreal.MaterialLibrary.set_scalar_parameter_value(w, m, "Night", t["night"])
    return time, season


def dsl():
    """BP_CampusEnv 的蓝图文字版。数值全部来自上面的 TIME，改完数值重新生成再写进去。"""
    L = [look(t, s) for t in TIMES for s in SEASONS]
    sel = lambda v: "(select `int` _k %s)" % " ".join(":`%d` %s" % (i, repr(round(float(x), 5))) for i, x in enumerate(v)) if len(set(v)) > 1 else repr(float(v[0]))
    pick = lambda k: sel([q[k] for q in L])
    rgb = lambda c: sel([q["lum"][c] for q in L])
    mpc = lambda n, v: '(`KismetMaterialLibrary.SetScalarParameterValue` :`Collection` "%s.MPC_Campus" :`ParameterName` "%s" :`ParameterValue` %s)' % (MPC, n, v)
    on = lambda i: "(select `bool` (== _s %d) :`true` 1.0 :`false` 0.0)" % i
    act = lambda c: '(`GameplayStatics.GetActorOfClass` :`ActorClass` "/Script/Engine.%s")' % c
    rows = ["(bind _t (`self.TimeIdx`))", "(bind _s (`self.SeasonIdx`))", "(bind _k (+ (* _t 4) _s))",
            "(bind _sun %s)" % act("DirectionalLight"),
            "(if (`KismetSystemLibrary.IsValid` _sun)",
            "  (`Actor.K2_SetActorRotation` _sun (`KismetMathLibrary.MakeRotator` :`Roll` 0.0 :`Pitch` %s :`Yaw` %s) false)" % (pick("pitch"), pick("yaw")),
            "  (`LightComponent.SetIntensity` (`Light.LightComponent` _sun) %s)" % pick("sun"),
            "  (`LightComponent.SetTemperature` (`Light.LightComponent` _sun) %s))" % pick("temp"),
            "(bind _sky %s)" % act("SkyLight"),
            "(if (`KismetSystemLibrary.IsValid` _sky) (`SkyLightComponent.SetIntensity` (`SkyLight.LightComponent` _sky) %s))" % pick("sky"),
            "(bind _atm %s)" % act("SkyAtmosphere"),
            "(if (`KismetSystemLibrary.IsValid` _atm) (`SkyAtmosphereComponent.SetSkyLuminanceFactor` (`SkyAtmosphere.SkyAtmosphereComponent` _atm) (`KismetMathLibrary.MakeColor` :`R` %s :`G` %s :`B` %s :`A` 1.0)))" % tuple(rgb(i) for i in range(3)),
            "(bind _fog %s)" % act("ExponentialHeightFog"),
            "(if (`KismetSystemLibrary.IsValid` _fog) (`ExponentialHeightFogComponent.SetFogDensity` (`ExponentialHeightFog.Component` _fog) %s))" % pick("fog"),
            "(bind _pp %s)" % act("PostProcessVolume"),
            "(if (`KismetSystemLibrary.IsValid` _pp) (setmembers `PostProcessSettings` :`StructRef` (`PostProcessVolume.Settings` _pp) :`AutoExposureBias` %s :`WhiteTemp` %s :`BloomIntensity` %s :`ColorSaturation` (`KismetMathLibrary.MakeVector4` 1.0 1.0 1.0 %s)))" % (pick("bias"), pick("white"), pick("bloom"), pick("sat")),
            "(bind _cl %s)" % act("VolumetricCloud"),
            "(if (`KismetSystemLibrary.IsValid` _cl) (`VolumetricCloudComponent.SetMaterial` (`VolumetricCloud.VolumetricCloudComponent` _cl) (select `int` _s :!type \"MaterialInterface Object Reference\" %s)))" % " ".join(':`%d` "%s.%s"' % (i, CLOUDS[SEAS[n]["cloud"]], CLOUDS[SEAS[n]["cloud"]].rsplit("/", 1)[1]) for i, n in enumerate(SEASONS)),
            *[mpc(n.capitalize(), on(i)) for i, n in enumerate(SEASONS)], mpc("Snow", on(3)), mpc("Night", pick("night")),
            '(bind _lamps (`GameplayStatics.GetAllActorsOfClass` :`ActorClass` "/Script/Engine.PointLight"))',
            "(for _lamp _lamps (`SceneComponent.SetVisibility` (`Light.LightComponent` _lamp) (> %s 0.5) false))" % pick("night")]
    body = "\n  ".join(rows)
    return """(fn `Apply`
  %s)
(fn `Say`
  (bind _a (select `int` (`self.TimeIdx`) :`0` "早晨" :`1` "中午" :`2` "傍晚" :`3` "晚上"))
  (bind _b (select `int` (`self.SeasonIdx`) :`0` "春天" :`1` "夏天" :`2` "秋天" :`3` "冬天"))
  (`KismetSystemLibrary.PrintString` :`InString` (`KismetStringLibrary.Concat_StrStr` (`KismetStringLibrary.Concat_StrStr` _b _a) "    按 T 换早中晚夜，按 Y 换四季") :`bPrintToScreen` true :`bPrintToLog` false :`Duration` 6.0 :`Key` "CampusEnv"))
(fn `OnRep_TimeIdx` (`self.Apply`) (`self.Say`))
(fn `OnRep_SeasonIdx` (`self.Apply`) (`self.Say`))
(event `self.ReceiveBeginPlay` (`self.Apply`) (`self.Say`))
(event `self.ReceiveTick`
  (params (DeltaSeconds :type "Float (single-precision)"))
  ; 头顶有屋檐就不飘雪、不飘花瓣；树冠不算
  (bind _cam (`GameplayStatics.GetPlayerCameraManager` :`PlayerIndex` 0))
  (if (`KismetSystemLibrary.IsValid` _cam)
    (bind _p (`PlayerCameraManager.GetCameraLocation` _cam))
    (bind (_hit _on) (`KismetSystemLibrary.LineTraceSingle` :`Start` _p :`End` (+ _p (0.0 0.0 2500.0)) :`bTraceComplex` true))
    (bind (_b0 _b1 _t0 _d0 _l0 _ip _n0 _in _pm _ha) (`GameplayStatics.BreakHitResult` _hit))
    (bind _tree (`KismetMathLibrary.ClassIsChildOf` (`GameplayStatics.GetObjectClass` _ha) "/Script/Foliage.InstancedFoliageActor"))
    (set `self.OpenSky` (`KismetMathLibrary.FInterpTo` (`self.OpenSky`) (select `bool` (and _on (not _tree)) :`true` 0.0 :`false` 1.0) DeltaSeconds 2.5))
    (`KismetMaterialLibrary.SetScalarParameterValue` :`Collection` "%s.MPC_Campus" :`ParameterName` "Open" :`ParameterValue` (`self.OpenSky`))))
(event `NextTime` (if (`Actor.HasAuthority`) (set `self.TimeIdx` (mod (+ (`self.TimeIdx`) 1) 4))))
(event `NextSeason` (if (`Actor.HasAuthority`) (set `self.SeasonIdx` (mod (+ (`self.SeasonIdx`) 1) 4))))
""" % (body, MPC)


def _has(bp, name):
    try:
        unreal.get_default_object(unreal.load_asset(bp).generated_class()).get_editor_property(name)
        return True
    except Exception:
        return False


def write():
    """把 dsl() 写进蓝图并存盘（和 MCP 的 BlueprintDslToolset.Write 是同一个功能）。游戏里的光线听蓝图的，改完 TIME 一定要跑。"""
    bp = "/Game/Campus/Env/BP_CampusEnv"
    if not _has(bp, "OpenSky"):
        unreal.BlueprintEditorLibrary.add_member_variable(unreal.load_asset(bp), "OpenSky", unreal.BlueprintEditorLibrary.get_basic_type_by_name("real"))
        unreal.BlueprintEditorLibrary.compile_blueprint(unreal.load_asset(bp))
    t = unreal.get_default_object(unreal.BlueprintDslToolset.static_class())
    r = t.call_method("Write", (bp + ".BP_CampusEnv", dsl()))
    unreal.BlueprintEditorLibrary.compile_blueprint(unreal.load_asset(bp))
    unreal.EditorAssetLibrary.save_asset(bp, False)
    return str(r)[:300]


def place():
    """把 BP_CampusEnv 放进关卡（只放一个），并设好联机同步。"""
    cls = unreal.load_asset("/Game/Campus/Env/BP_CampusEnv").generated_class()
    d = unreal.get_default_object(cls)
    d.set_editor_property("replicates", True), d.set_editor_property("always_relevant", True)
    # 默认只同步 150 米内的人，校园里一眼能看 300 米，远处的同学会凭空消失；人少，直接全校同步
    who = unreal.load_asset(CHAR)
    c = unreal.get_default_object(who.generated_class())
    c.modify(), c.set_editor_property("always_relevant", True), c.set_editor_property("net_cull_distance_squared", 1.0e10)
    unreal.BlueprintEditorLibrary.compile_blueprint(who)  # 不编译，游戏里不生效（tools/play_far.py 可以验证）
    act = b._actors()
    for a in act.get_all_level_actors():
        if a.get_actor_label() == "DT_CampusEnv":
            act.destroy_actor(a)
    a = act.spawn_actor_from_class(cls, unreal.Vector(0, 0, 200))
    a.set_actor_label("DT_CampusEnv"), a.set_folder_path("Gameplay"), a.set_editor_property("is_spatially_loaded", False), a.set_replicates(True)
    for n in ("/Game/Campus/Env/BP_CampusEnv", CHAR):
        unreal.EditorAssetLibrary.save_asset(n, False)
    return [a.get_editor_property(k) for k in ("replicates", "always_relevant", "TimeIdx", "SeasonIdx")]


CHAR = "/Game/ThirdPerson/Blueprints/BP_ThirdPersonCharacter"
