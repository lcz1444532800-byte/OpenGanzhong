"""在虚幻编辑器里生成全校白模。只能在编辑器的 Python 里跑，数据来自 campus_layout.py。

通过 MCP 的 execute_python 分几次调用（单次约 120 秒超时）：
    先把 tools 目录加进 sys.path，再 import build_blockout as b
    b.materials(); b.ground(); b.buildings(0, 20) ...; b.trees(); b.lights(); b.save()
重复运行会覆盖旧的，不会越堆越多。只动名字以 BO_ 开头的东西。
"""
import importlib

import unreal

import campus_layout as c

importlib.reload(c)

LEVEL = "/Game/Maps/L_Campus"
ROOT = "/Game/Campus/Blockout"
COLORS = {
    "orange": (.55, .20, .08), "brick": (.33, .10, .06), "white": (.62, .62, .60), "cream": (.60, .52, .38),
    "grey": (.38, .42, .45), "blue": (.08, .20, .45), "red": (.38, .06, .04), "glass": (.12, .28, .30),
    "stone": (.42, .41, .38), "wood": (.25, .10, .05), "asphalt": (.06, .06, .065), "paving": (.30, .27, .23),
    "green": (.06, .20, .13), "track": (.35, .07, .05), "grass": (.10, .17, .05), "ground": (.13, .16, .07),
    "water": (.015, .04, .04), "leaf": (.05, .13, .03), "trunk": (.10, .06, .035), "wall": (.45, .42, .38),
}
EXPOSURE_EV = -1.2  # 固定曝光（EV100），越大越暗
EXPOSURE_BIAS = 0.22  # 负数变暗；默认曝光下浅色楼会发白
Prim = unreal.GeometryScript_Primitives
OPT = unreal.GeometryScriptPrimitiveOptions()
mel = unreal.MaterialEditingLibrary


def _actors():
    return unreal.get_editor_subsystem(unreal.EditorActorSubsystem)


def _need_level():
    w = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world().get_path_name()
    if not w.startswith(LEVEL + "."):
        raise RuntimeError("当前关卡不是 %s，而是 %s" % (LEVEL, w))
    load_all()


def load_all():
    """分区地图重开编辑器后只载入一小部分；不全载入，脚本就找不到旧物体，会摆出重复的。"""
    d = unreal.WorldPartitionBlueprintLibrary.get_actor_descs()
    d = d[-1] if isinstance(d, tuple) else d
    unreal.WorldPartitionBlueprintLibrary.load_actors([x.guid for x in d])
    return len(d)


def materials():
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    path = ROOT + "/Materials"
    master = unreal.load_asset(path + "/M_Blockout") if unreal.EditorAssetLibrary.does_asset_exist(path + "/M_Blockout") else None
    if not master:
        master = tools.create_asset("M_Blockout", path, unreal.Material, unreal.MaterialFactoryNew())
        col = mel.create_material_expression(master, unreal.MaterialExpressionVectorParameter, -400, 0)
        col.set_editor_property("parameter_name", "Color")
        col.set_editor_property("default_value", unreal.LinearColor(.5, .5, .5, 1))
        rough = mel.create_material_expression(master, unreal.MaterialExpressionScalarParameter, -400, 250)
        rough.set_editor_property("parameter_name", "Roughness")
        rough.set_editor_property("default_value", .85)
        mel.connect_material_property(col, "", unreal.MaterialProperty.MP_BASE_COLOR)
        mel.connect_material_property(rough, "", unreal.MaterialProperty.MP_ROUGHNESS)
        mel.recompile_material(master)
    for name, rgb in COLORS.items():
        full = path + "/MI_" + name
        if unreal.EditorAssetLibrary.does_asset_exist(full):
            mi = unreal.load_asset(full)
        else:
            mi = tools.create_asset("MI_" + name, path, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
            mel.set_material_instance_parent(mi, master)
        mel.set_material_instance_vector_parameter_value(mi, "Color", unreal.LinearColor(rgb[0], rgb[1], rgb[2], 1))
        mel.set_material_instance_scalar_parameter_value(mi, "Roughness", .12 if name == "water" else .35 if name == "glass" else .85)
    return len(COLORS)


def _extrude(mesh, world_pts, z0, z1, ox=0.0, oy=0.0):
    area = sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(world_pts, world_pts[1:] + world_pts[:1]))
    pts = world_pts if area > 0 else world_pts[::-1]
    Prim.append_simple_extrude_polygon(mesh, OPT, unreal.Transform(location=[0, 0, z0]),
                                       [unreal.Vector2D(x - ox, y - oy) for x, y in pts], z1 - z0)


def _place(name, folder, mesh, mats, ox=0.0, oy=0.0):
    """把网格存成资产，放进关卡；已有同名的就覆盖。"""
    path = "%s/Meshes/SM_%s" % (ROOT, name)
    if mats != ["leaf"]:  # 楼要棱角分明，树冠保持圆滑
        split = unreal.GeometryScriptSplitNormalsOptions()
        split.set_editor_property("split_by_opening_angle", True)
        split.set_editor_property("opening_angle_deg", 20.0)
        split.set_editor_property("split_by_face_group", False)
        unreal.GeometryScript_Normals.compute_split_normals(mesh, split, unreal.GeometryScriptCalculateNormalsOptions())
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        sm = unreal.load_asset(path)
        unreal.GeometryScript_AssetUtils.copy_mesh_to_static_mesh(
            mesh, sm, unreal.GeometryScriptCopyMeshToAssetOptions(), unreal.GeometryScriptMeshWriteLOD())
    else:
        o = unreal.GeometryScriptCreateNewStaticMeshAssetOptions()
        o.set_editor_property("enable_recompute_normals", False)
        o.set_editor_property("enable_nanite", False)
        o.set_editor_property("collision_mode", unreal.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
        sm = unreal.GeometryScript_NewAssetUtils.create_new_static_mesh_asset_from_mesh(mesh, path, o)
        sm = sm[0] if isinstance(sm, tuple) else sm
    if not sm:
        raise RuntimeError("没能生成 " + path)
    # 大块地面不开 Nanite 的话，一投影就会让阴影的标记队列溢出；人要踩，后备模型保留全部面
    ns = sm.get_editor_property("nanite_settings")
    for k, v in dict(enabled=True, fallback_target=unreal.NaniteFallbackTarget.PERCENT_TRIANGLES, fallback_percent_triangles=1.0, fallback_relative_error=0.0).items():
        ns.set_editor_property(k, v)
    sm.set_editor_property("nanite_settings", ns)
    label = "BO_" + name
    for a in _actors().get_all_level_actors():
        if a.get_actor_label() == label:
            _actors().destroy_actor(a)
    a = _actors().spawn_actor_from_object(sm, unreal.Vector(ox, oy, 0))
    a.set_actor_label(label)
    a.set_folder_path("Blockout/" + folder)
    for i, m in enumerate(mats):
        a.static_mesh_component.set_material(i, unreal.load_asset("%s/Materials/MI_%s" % (ROOT, m)))
    return a


def _solid(name, folder, pts, z0_m, z1_m, color):
    w = c.to_world(pts)
    ox, oy = round(sum(p[0] for p in w) / len(w)), round(sum(p[1] for p in w) / len(w))
    mesh = unreal.DynamicMesh()
    _extrude(mesh, w, z0_m * 100, z1_m * 100, ox, oy)
    return _place(name, folder, mesh, [color], ox, oy)


def ground():
    _need_level()
    slab = unreal.DynamicMesh()
    _extrude(slab, c.to_world(c.GROUND), -400, 0)
    water = [("River", c.RIVER)] + c.PONDS
    for name, p in water:
        bottom = 100 * (c.RIVER_LEVEL_M - c.RIVER_DEPTH_M if name == "River" else c.WATER_LEVEL_M - c.WATER_DEPTH_M)
        cut = unreal.DynamicMesh()
        _extrude(cut, c.to_world(p), bottom, 200)
        unreal.GeometryScript_MeshBooleans.apply_mesh_boolean(
            slab, unreal.Transform(), cut, unreal.Transform(), unreal.GeometryScriptBooleanOperation.SUBTRACT,
            unreal.GeometryScriptMeshBooleanOptions())
        if "Water_" + name in c.DETAILED:
            continue
        _solid("Water_" + name, "Water", p, c.WATER_LEVEL_M - .05, c.WATER_LEVEL_M, "water")
    _place("Ground", "Ground", slab, ["ground"])
    # 校外什么都不放，就是虚空（2026-12-22 用户定）；边上有看不见的墙挡人，见 trunks.py
    for a in _actors().get_all_level_actors():
        if a.get_actor_label() in ("BO_GroundFar", "DT_Skyline"):
            _actors().destroy_actor(a)
    return unreal.GeometryScript_MeshQueries.get_num_triangle_i_ds(slab)


def surfaces():
    _need_level()
    for name, _, p, h, color in c.SURFACES:
        if name in c.DETAILED:
            continue
        _solid(name, "Surfaces", p, -.02, h, color)
    for name, _, p, z0, z1, color in c.STRUCTURES:
        if name in c.DETAILED:
            continue
        _solid(name, "Structures", p, z0, z1, color)
    mesh = unreal.DynamicMesh()
    for run in c.walls():
        _extrude(mesh, c.to_world(c.strip(run, .25)), -20, c.WALL_HEIGHT_M * 100)
    _place("Wall", "Structures", mesh, ["wall"])
    return len(c.SURFACES) + len(c.STRUCTURES) + 1


def buildings(start, end):
    _need_level()
    todo = [t for t in c.ground_buildings()[start:end] if t[0] not in c.DETAILED]
    for name, _, p, z0, z1, color in todo:
        _solid(name, "Buildings", p, z0, z1, color)
    return len(todo)


def trees():
    """树按 100 米见方合并成块，方便以后分块加载。"""
    _need_level()
    chunks = {}
    for x, y, r, h in c.trees():
        wx, wy = c.to_world([(x, y)])[0]
        chunks.setdefault((int(wx // 10000), int(wy // 10000)), []).append((wx, wy, r * 100, h * 100))
    for (i, j), items in chunks.items():
        crown, trunk, ox, oy = unreal.DynamicMesh(), unreal.DynamicMesh(), i * 10000 + 5000, j * 10000 + 5000
        for x, y, r, h in items:
            Prim.append_cylinder(trunk, OPT, unreal.Transform(location=[x - ox, y - oy, 0]), 14, h * .5, 6)
            Prim.append_sphere_lat_long(crown, OPT, unreal.Transform(location=[x - ox, y - oy, h - r * 1.2], scale=[1, 1, 1.2]), r, 6, 8)
        tag = "%s%d_%s%d" % ("N" if i >= 0 else "S", abs(i), "E" if j >= 0 else "W", abs(j))
        _place("TreeCrown_" + tag, "Trees", crown, ["leaf"], ox, oy)
        _place("TreeTrunk_" + tag, "Trees", trunk, ["trunk"], ox, oy)
    return {str(k): len(v) for k, v in chunks.items()}


def lights():
    _need_level()
    wanted = {
        "BO_Sun": (unreal.DirectionalLight, [0, 0, 5000], unreal.Rotator(pitch=-44, yaw=48, roll=0)),
        "BO_SkyAtmosphere": (unreal.SkyAtmosphere, [0, 0, 0], unreal.Rotator()),
        "BO_SkyLight": (unreal.SkyLight, [0, 0, 3000], unreal.Rotator()),
        "BO_Clouds": (unreal.VolumetricCloud, [0, 0, 0], unreal.Rotator()),  # 照片里几乎张张有云，空的渐变天一看就是假的（V0001:44、224，V0002:18）
        "BO_Fog": (unreal.ExponentialHeightFog, [0, 0, 0], unreal.Rotator()),
        "BO_PostProcess": (unreal.PostProcessVolume, [0, 0, 0], unreal.Rotator()),
        "BO_PlayerStart": (unreal.PlayerStart, [300, 0, 110], unreal.Rotator(pitch=0, yaw=3, roll=0)),
    }
    for a in _actors().get_all_level_actors():
        if a.get_actor_label() in wanted:
            _actors().destroy_actor(a)
    for label, (cls, loc, rot) in wanted.items():
        a = _actors().spawn_actor_from_class(cls, unreal.Vector(*loc), rot)
        a.set_actor_label(label)
        a.set_folder_path("Lighting" if label != "BO_PlayerStart" else "Gameplay")
        if cls is unreal.DirectionalLight:
            a.light_component.set_mobility(unreal.ComponentMobility.MOVABLE)
            a.light_component.set_editor_property("intensity", 6.0)
            a.light_component.set_editor_property("indirect_lighting_intensity", 1.6)
            a.light_component.set_editor_property("atmosphere_sun_light", True)
            a.light_component.set_editor_property("use_temperature", True)
            a.light_component.set_editor_property("temperature", 5500.0)
            a.light_component.set_editor_property("light_source_angle", .7)
        elif cls is unreal.SkyLight:
            a.light_component.set_mobility(unreal.ComponentMobility.MOVABLE)
            a.light_component.set_editor_property("real_time_capture", True)
            a.light_component.set_editor_property("intensity", 4.4)  # 照片里走廊地面是院子的 0.57 倍亮、窄道 0.8 倍（P0014、P0016），按这个比例定的。调之前先确认编辑器窗口没有最小化，否则天光不更新
            a.light_component.set_editor_property("light_color", unreal.Color(b=188, g=238, r=255, a=255))  # 天空的颜色调得很蓝，这里抵掉，影子才是照片里的中性灰
        elif cls is unreal.SkyAtmosphere:  # 平原城市的薄雾，天边发白
            comp = a.get_component_by_class(unreal.SkyAtmosphereComponent)
            comp.set_editor_property("mie_scattering_scale", .008)
            comp.set_editor_property("rayleigh_scattering_scale", .034)
            comp.set_editor_property("sky_luminance_factor", unreal.LinearColor(.34, .62, 1.0, 1))  # 实拍天空更蓝更深（P0001～P0004）
            comp.set_editor_property("aerial_pespective_view_distance_scale", .35)
        elif cls is unreal.VolumetricCloud:
            comp = a.get_component_by_class(unreal.VolumetricCloudComponent)
            comp.set_editor_property("layer_bottom_altitude", 4.0), comp.set_editor_property("layer_height", 5.0)
            comp.set_editor_property("material", unreal.load_asset("/Engine/EngineSky/VolumetricClouds/m_SimpleVolumetricCloud_Inst"))
        elif cls is unreal.PostProcessVolume:
            a.set_editor_property("unbound", True)
            pp = a.get_editor_property("settings")
            pp.set_editor_property("override_auto_exposure_bias", True)
            pp.set_editor_property("auto_exposure_bias", EXPOSURE_BIAS)
            for k in ("min", "max"):  # 上下限相同=固定曝光。自动曝光会把调暗的材质又提亮回来，颜色永远对不准
                pp.set_editor_property("override_auto_exposure_%s_brightness" % k, True)
                pp.set_editor_property("auto_exposure_%s_brightness" % k, EXPOSURE_EV)
            for k, v in {"motion_blur_amount": 0.0, "bloom_intensity": .35, "vignette_intensity": .12, "film_slope": .88, "film_toe": .44, "lumen_skylight_leaking": .08, "local_exposure_shadow_contrast_scale": .82, "local_exposure_highlight_contrast_scale": .90, "local_exposure_detail_strength": 1.0, "film_grain_intensity": .10, "scene_fringe_intensity": .20, "color_saturation_shadows": unreal.Vector4(1, 1, 1, .78), "color_saturation": unreal.Vector4(1, 1, 1, 1.0), "color_contrast": unreal.Vector4(1, 1, 1, 1.0),
                         "white_temp": 5750.0, "lumen_scene_lighting_quality": 1.5, "lumen_final_gather_quality": 1.5}.items():
                pp.set_editor_property("override_" + k, True)
                pp.set_editor_property(k, v)
            a.set_editor_property("settings", pp)
        elif cls is unreal.ExponentialHeightFog:
            a.component.set_editor_property("fog_density", .0012)
            a.component.set_editor_property("fog_inscattering_luminance", unreal.LinearColor(.30, .40, .55, 1))
            a.component.set_editor_property("fog_height_falloff", .06)
            a.component.set_editor_property("start_distance", 16000.0)
    return list(wanted)


def save():
    _need_level()
    ok = unreal.EditorAssetLibrary.save_directory(ROOT, only_if_is_dirty=True, recursive=True)
    return ok, unreal.EditorLoadingAndSavingUtils.save_dirty_packages(True, True)
