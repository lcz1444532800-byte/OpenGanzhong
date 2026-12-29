"""把 generated/sakura/ue 里的人物导进虚幻。编辑器里依次：
import sakura_ue as s; s.textures(); s.materials(); s.mesh(); s.assign(); s.anims(['Neutral_Walk_Loop_F', …])
衣服、头发、鞋的明暗已经画在贴图里，材质只加很轻的真实光影：法线往镜头方向收一点、背光面透一点光，颜色才干净。"""
import array
import json
import os

import unreal

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.normpath(os.path.join(HERE, "..", "..", "generated", "sakura", "ue"))
ROOT = "/Game/Campus/Character/Sakura"
EAL, mel, MP = unreal.EditorAssetLibrary, unreal.MaterialEditingLibrary, unreal.MaterialProperty
ART = ("Art6", "Art7", "ArtB", "ArtF", "BodS", "BodT", "DarkB", "DarkF", "HairA", "HairB", "HairF", "HairS", "LaceB", "LaceF", "LiteB", "LiteF", "OutB", "OutF", "ShoeA", "Sky")
FLAT = ("Gem", "Gold", "Liner", "Satin", "Shoe", "Sock")


def _task(f, folder):
    t = unreal.AssetImportTask()
    for k, v in dict(filename=f, destination_path=folder, automated=True, replace_existing=True, save=False).items():
        t.set_editor_property(k, v)
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([t])


def textures(only=None):
    d = os.path.join(GEN, "tex")
    for f in sorted(os.listdir(d)):
        n = f[:-4]
        if only and n not in only:
            continue
        _task(os.path.join(d, f), ROOT + "/Tex")
        a = unreal.load_asset(f"{ROOT}/Tex/{n}")
        a.set_editor_property("srgb", True)
        a.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_BC7)
        a.set_editor_property("lod_group", unreal.TextureGroup.TEXTUREGROUP_CHARACTER)
        a.set_editor_property("address_x", unreal.TextureAddress.TA_CLAMP), a.set_editor_property("address_y", unreal.TextureAddress.TA_CLAMP)
        EAL.save_loaded_asset(a)
    print("tex", len(EAL.list_assets(ROOT + "/Tex")))


class G:
    """省事的材质节点图。"""

    def __init__(self, name, **props):
        p = f"{ROOT}/Mat/{name}"
        if EAL.does_asset_exist(p):
            self.m = unreal.load_asset(p)
            mel.delete_all_material_expressions(self.m)
        else:
            self.m = unreal.AssetToolsHelpers.get_asset_tools().create_asset(name, ROOT + "/Mat", unreal.Material, unreal.MaterialFactoryNew())
        for k, v in props.items():
            self.m.set_editor_property(k, v)
        self.i = 0

    def n(self, kind, *ins, **kw):
        self.i += 1
        e = mel.create_material_expression(self.m, getattr(unreal, "MaterialExpression" + kind), -1700 + (self.i % 8) * 200, self.i * 45)
        for k, v in kw.items():
            e.set_editor_property(k, v)
        for (src, pin) in ins:
            s, o = src if isinstance(src, tuple) else (src, "")
            assert mel.connect_material_expressions(s, o, e, pin), (kind, pin)
        return e

    def c(self, v):
        return self.n("Constant", r=v) if isinstance(v, (int, float)) else self.n("Constant3Vector", constant=unreal.LinearColor(*v, 1))

    def p(self, name, v):
        if isinstance(v, (int, float)):
            return self.n("ScalarParameter", parameter_name=name, default_value=float(v))
        return self.n("VectorParameter", parameter_name=name, default_value=unreal.LinearColor(*v, 1))

    def op(self, kind, a, b):
        a = self.c(a) if isinstance(a, (int, float)) else a
        b = self.c(b) if isinstance(b, (int, float)) else b
        return self.n(kind, (a, "A"), (b, "B"))

    def lerp(self, a, b, t):
        return self.n("LinearInterpolate", (a, "A"), (b, "B"), (t, "Alpha"))

    def tex(self, name, uv=None, param=None):
        kw = dict(texture=unreal.load_asset(f"{ROOT}/Tex/{name}"), sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_COLOR)
        if param:
            kw["parameter_name"] = param
        return self.n("TextureSampleParameter2D" if param else "TextureSample", *([(uv, "UVs")] if uv else []), **kw)

    def code(self, text, ins, kind="FLOAT3"):
        a = []
        for k in ins:
            i = unreal.CustomInput()
            i.set_editor_property("input_name", k)
            a.append(i)
        e = self.n("Custom", code=text, output_type=getattr(unreal.CustomMaterialOutputType, "CMOT_" + kind), inputs=a)
        for k, src in ins.items():
            s, o = src if isinstance(src, tuple) else (src, "")
            assert mel.connect_material_expressions(s, o, e, k), k
        return e

    def out(self, a, prop):
        s, o = a if isinstance(a, tuple) else (a, "")
        assert mel.connect_material_property(s, o, prop), prop

    def done(self):
        self.m.set_editor_property("used_with_skeletal_mesh", True)
        self.m.set_editor_property("used_with_nanite", True)
        mel.recompile_material(self.m)
        EAL.save_loaded_asset(self.m)
        return self.m


THIN = unreal.MaterialShadingModel.MSM_TWO_SIDED_FOLIAGE
NORMAL = """float3 n = normalize(N); float3 v = normalize(V); n = dot(n, v) < 0 ? -n : n; return normalize(lerp(n, normalize(v + float3(0, 0, U)), K));"""
BLINK = """float p = 3.9; float k = floor(t / p); float h = frac(sin(k * 12.9898) * 43758.5453);
float x = t - k * p - h * 2.8; float a = saturate(1 - abs(x - .07) / .07 * .9);
float y = x - .32; a = max(a, step(.72, frac(h * 7.13)) * saturate(1 - abs(y - .07) / .07 * .9));
return smoothstep(.15, .6, a);"""
MOUTH = """float p = 11.0; float k = floor(t / p); float h = frac(sin(k * 78.233) * 43758.5453); float x = t - k * p;
return (h > .3 ? 1 : 0) * smoothstep(1.0, 1.35, x) * (1 - smoothstep(6.6, 7.0, x));"""


def shade(g, col, flat, thin=True, tint=(1, 1, 1), glow=.30, deep=1.0, bright=.62, up=0.0, fill=0.0):
    """公用的明暗：颜色压到真实布料的反照率；法线往镜头收；背光面透一点光。"""
    tint = g.p("Tint", tint)
    col = g.code("return pow(max(C, 1e-4), D);", dict(C=col, D=g.p("Deep", deep)))                    # 太阳底下曝光会把中间调抬亮，先压深，出来才和原画一样
    # 自带一层底色：光只管明暗，不许把皮肤照得发黄、发灰。晚上收掉，免得发光
    night = g.n("CollectionParameter", collection=unreal.load_asset("/Game/Campus/Detail/Materials/MPC_Campus"))
    night.set_editor_property("parameter_name", "Night")
    g.out(g.code("return C * T * F * lerp(1, .15, N);", dict(C=col, T=g.p("FillCol", (1, .84, .84)), F=g.p("Fill", fill), N=night)), MP.MP_EMISSIVE_COLOR)
    col = g.op("Multiply", col, tint)
    base = g.op("Multiply", col, g.p("Bright", bright))
    g.out(base, MP.MP_BASE_COLOR)
    if thin:
        g.out(g.op("Multiply", col, g.p("Glow", glow)), MP.MP_SUBSURFACE_COLOR)
    g.m.set_editor_property("tangent_space_normal", False)
    g.out(g.code(NORMAL, dict(N=g.n("VertexNormalWS"), V=g.n("CameraVectorWS"), K=g.p("Flat", flat), U=g.p("Up", up))), MP.MP_NORMAL)
    g.out(g.p("Rough", .82), MP.MP_ROUGHNESS)
    g.out(g.p("Spec", .18), MP.MP_SPECULAR)
    return col


def vcol(g):
    """每个点的颜色放在第 2、3 套贴图坐标里（虚拟几何不带骨骼模型的顶点颜色），按屏幕颜色存的，换成线性。"""
    return g.code("return pow(saturate(float3(A.x, A.y, B.x)), 2.2);", dict(A=g.n("TextureCoordinate", coordinate_index=1), B=g.n("TextureCoordinate", coordinate_index=2)))


def materials():
    # 直接用原画笔触的料子
    g = G("M_Art", shading_model=THIN, two_sided=True)
    t = g.tex("T_OutF", param="Art")
    shade(g, g.op("Multiply", (t, "RGB"), vcol(g)), .45, deep=1.32, glow=.24)
    g.done()
    # 刘海：不往脸上投影子（原画的脸是干净的）
    g = G("M_Bang", shading_model=THIN, two_sided=True, blend_mode=unreal.BlendMode.BLEND_MASKED, opacity_mask_clip_value=.5)
    t = g.tex("T_HairF", param="Art")
    shade(g, g.op("Multiply", (t, "RGB"), vcol(g)), .45, deep=1.32, glow=.24)
    g.out(g.n("ShadowReplace", (g.c(1.0), "Default"), (g.c(0.0), "Shadow")), MP.MP_OPACITY_MASK)
    g.done()
    # 没有贴图的：金属边、宝石、里衬、丝袜、鞋底
    g = G("M_Flat", two_sided=True)
    edge = g.n("Fresnel", exponent=2.6, base_reflect_fraction=0.0)
    col = vcol(g)
    line = g.lerp(g.c(1.0), g.op("Add", g.op("Multiply", g.p("Line", (.35, .20, .38)), 1.0), 0.0), g.op("Multiply", edge, g.p("LineAmt", .5)))
    shade(g, g.op("Multiply", col, line), .15, False)
    g.out(g.p("Metal", 0.0), MP.MP_METALLIC)
    g.done()
    # 皮肤和脸：睁眼、闭眼、张嘴、抿嘴笑，眼珠会慢慢移动
    g = G("M_Skin", shading_model=THIN, blend_mode=unreal.BlendMode.BLEND_MASKED, opacity_mask_clip_value=.5)
    tm = g.op("Add", g.n("Time"), g.p("BlinkOffset", 0.0))
    uv = g.n("TextureCoordinate")
    face, shut, base = g.tex("T_Face"), g.tex("T_FaceShut"), g.tex("T_FaceBase")
    look = g.code("""float k = floor(t / 2.3); float f = smoothstep(0, .06, frac(t / 2.3)); float2 a = frac(sin(float2(k, k + 1) * 91.7) * 4375.5); float2 b = frac(sin(float2(k, k + 1) * 37.3) * 7531.3);
return uv - float2((lerp(a.x, a.y, f) - .5) * .0052, (lerp(b.x, b.y, f) - .5) * .0022) - L.xy;""", dict(uv=uv, t=tm, L=(g.p("Look", (0, 0, 0)), "")), "FLOAT2")
    iris = g.tex("T_Iris", look)
    eyes = g.code("float3 e = lerp(B, I, Ia); return lerp(F, e, O);", dict(F=(face, "RGB"), B=(base, "RGB"), O=(base, "A"), I=(iris, "RGB"), Ia=(iris, "A")))
    blink = g.op("Max", g.code(BLINK, dict(t=tm), "FLOAT1"), g.p("Blink", 0.0))
    smile = g.op("Max", g.code(MOUTH, dict(t=tm), "FLOAT1"), g.p("Mouth", 0.0))
    # 03 图的行：眼睛在 400 以上，嘴在 405 以下
    f = g.code("float row = 150 + uv.y * 409.6; return lerp(E, S, row < 402 ? B : 1 - M) * (1 + Y * O * (1 - B));", dict(O=(base, "A"), Y=g.p("Eye", .2), E=eyes, S=(shut, "RGB"), uv=uv, B=blink, M=smile))
    edge = g.n("Fresnel", exponent=3.2, base_reflect_fraction=0.0)
    line = g.lerp(g.c(1.0), g.p("Line", (.62, .26, .30)), g.op("Multiply", edge, g.p("LineAmt", .55)))
    shade(g, g.op("Multiply", g.op("Multiply", f, vcol(g)), line), .72, True, (1, .80, .745), .62, 1.0, .78, .55)
    g.out(g.n("ShadowReplace", (g.c(1.0), "Default"), (g.c(0.0), "Shadow")), MP.MP_OPACITY_MASK)              # 鼻子不往脸上投三角影子
    g.done()
    g = G("M_Lash", shading_model=THIN, two_sided=True, blend_mode=unreal.BlendMode.BLEND_MASKED, opacity_mask_clip_value=.35)
    t = g.tex("T_Lash")
    shade(g, g.op("Multiply", (t, "RGB"), vcol(g)), .6)
    g.out(g.op("Multiply", (t, "A"), g.op("Subtract", 1.0, g.code(BLINK, dict(t=g.op("Add", g.n("Time"), g.p("BlinkOffset", 0.0))), "FLOAT1"))), MP.MP_OPACITY_MASK)
    g.done()
    inst()


P = {"Skin": dict(Bright=.30, Glow=.12, Tint=(1, .80, .74), Flat=.6, Up=.35, Fill=.26, FillCol=(1, .80, .75), Deep=1.45, Eye=.1), **{n: dict(Fill=.06, FillCol=(1, .95, .96), Bright=.56) for n in ART + FLAT}, **{n: dict(Bright=.42, Glow=.12, Fill=.10, FillCol=(1, .95, 1), Deep=1.25) for n in ("HairF", "HairA", "HairB", "HairS")}, **{n: dict(Deep=1.08, Tint=(1, .975, .94), Bright=.52, Fill=.10, FillCol=(1, .94, .93)) for n in ("BodS", "BodT", "LaceF", "LaceB")}, "ShoeA": dict(Rough=.42, Spec=.4, Flat=.2), "Gold": dict(Rough=.34, Metal=.75, Bright=.95, LineAmt=.25, Flat=.0, Spec=.5), "Gem": dict(Rough=.12, Spec=.6, Bright=.9, LineAmt=.2),
     "Shoe": dict(Rough=.40, Spec=.4), "Sock": dict(LineAmt=.62, Flat=.35, Up=.4, Bright=.52, Tint=(1, .90, .885), Fill=.14, FillCol=(1, .90, .89)), "Satin": dict(LineAmt=.4), "Liner": dict(LineAmt=.0, Bright=.5)}


def inst(only=None):
    for n, v in P.items():
        if only and n not in only:
            continue
        p = f"{ROOT}/Mat/MI_{n}"
        m = unreal.load_asset(p) if EAL.does_asset_exist(p) else unreal.AssetToolsHelpers.get_asset_tools().create_asset(f"MI_{n}", ROOT + "/Mat", unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
        mel.set_material_instance_parent(m, unreal.load_asset(f"{ROOT}/Mat/" + ("M_Skin" if n == "Skin" else "M_Bang" if n == "HairF" else "M_Art" if n in ART else "M_Flat")))
        if n in ART:
            mel.set_material_instance_texture_parameter_value(m, "Art", unreal.load_asset(f"{ROOT}/Tex/T_{n}"))
        for k, x in v.items():
            if isinstance(x, tuple):
                mel.set_material_instance_vector_parameter_value(m, k, unreal.LinearColor(*x, 1))
            else:
                mel.set_material_instance_scalar_parameter_value(m, k, float(x))
        mel.update_material_instance(m)
        EAL.save_loaded_asset(m)


def mesh():
    p = unreal.InterchangeGenericAssetsPipeline()
    p.material_pipeline.set_editor_property("import_materials", False)
    p.material_pipeline.texture_pipeline.set_editor_property("import_textures", False)
    c = p.common_meshes_properties
    c.set_editor_property("recompute_normals", False), c.set_editor_property("recompute_tangents", False)
    try:
        c.set_editor_property("vertex_color_import_option", unreal.InterchangeVertexColorImportOption.IVCIO_REPLACE)
    except Exception as e:
        print("vcol", e, [x for x in dir(unreal.InterchangeVertexColorImportOption) if x.isupper()])
    p.mesh_pipeline.set_editor_property("import_static_meshes", False)
    p.mesh_pipeline.set_editor_property("create_physics_asset", False)
    sk = f"{ROOT}/SK_Sakura_Skeleton"
    if EAL.does_asset_exist(sk):
        p.common_skeletal_meshes_and_animations_properties.set_editor_property("skeleton", unreal.load_asset(sk))
    a = unreal.ImportAssetParameters()
    a.set_editor_property("is_automated", True), a.set_editor_property("replace_existing", True)
    o = unreal.InterchangePipelineStackOverride()
    o.add_pipeline(p)
    a.set_editor_property("override_pipelines", o.get_editor_property("override_pipelines"))
    r = unreal.InterchangeManager.get_interchange_manager_scripted().import_asset(ROOT, unreal.InterchangeManager.create_source_data(os.path.join(GEN, "SK_Sakura.glb")), a)
    EAL.save_directory(ROOT, only_if_is_dirty=True, recursive=False)
    print("mesh", r, EAL.list_assets(ROOT, False))


def assign():
    sm = unreal.load_asset(ROOT + "/SK_Sakura")
    out = []
    for m in sm.get_editor_property("materials"):
        n = str(m.get_editor_property("material_slot_name"))
        k = n.split("_")[-1]
        m.set_editor_property("material_interface", unreal.load_asset(f"{ROOT}/Mat/" + {"Lash": "M_Lash"}.get(k, "MI_" + k)))
        out.append(m)
    sm.set_editor_property("materials", out)
    EAL.save_loaded_asset(sm)
    b = sm.get_bounds()
    print("assign", len(out), b.origin, b.box_extent)


def nanite(on=True):
    """89 万面，用虚拟几何画，人多也不卡。"""
    sm = unreal.load_asset(ROOT + "/SK_Sakura")
    n = sm.get_editor_property("nanite_settings")
    n.set_editor_property("enabled", on)
    sm.set_editor_property("nanite_settings", n)
    EAL.save_loaded_asset(sm, False)
    print("nanite", sm.get_editor_property("nanite_settings").get_editor_property("enabled"))


def anims(names):
    """逐帧写进动作资产。根骨头带位移，游戏里锁住（人往哪走由角色说了算）。"""
    B = json.load(open(os.path.join(GEN, "bones.json")))["bones"]
    sk = unreal.load_asset(ROOT + "/SK_Sakura_Skeleton")
    V, Q, one = unreal.Vector, unreal.Quat, unreal.Vector(1, 1, 1)
    for n in names:
        a = array.array("f")
        with open(os.path.join(GEN, "anim", n + ".bin"), "rb") as f:
            a.frombytes(f.read())
        W = len(B) * 7
        F = len(a) // W
        p = f"{ROOT}/Anim/A_{n}"
        if EAL.does_asset_exist(p):
            s = unreal.load_asset(p)
        else:
            f = unreal.AnimSequenceFactory()
            f.set_editor_property("target_skeleton", sk)
            f.set_editor_property("preview_skeletal_mesh", unreal.load_asset(ROOT + "/SK_Sakura"))
            s = unreal.AssetToolsHelpers.get_asset_tools().create_asset("A_" + n, ROOT + "/Anim", unreal.AnimSequence, f)
        k = s.controller if hasattr(s, "controller") else s.get_editor_property("controller")
        k.open_bracket(n)
        k.initialize_model() if hasattr(k, "initialize_model") else None
        k.set_frame_rate(unreal.FrameRate(30, 1))
        k.set_number_of_frames(unreal.FrameNumber(F - 1))
        k.remove_all_bone_tracks()
        S = [one] * F
        for i, b in enumerate(B):
            r = [a[j * W + i * 7:j * W + i * 7 + 7] for j in range(F)]
            k.add_bone_curve(b)
            k.set_bone_track_keys(b, [V(*x[:3]) for x in r], [Q(*x[3:]) for x in r], S)
        k.close_bracket()
        s.set_editor_property("enable_root_motion", True)
        s.set_editor_property("force_root_lock", True)
        s.set_editor_property("loop", "Loop" in n or n == "Swim" or n.startswith("Boat"))
        EAL.save_loaded_asset(s)
        print("anim", n, F, round(s.get_play_length(), 2))
