"""在编辑器里离屏拍照，带 Lumen 全局光照。

编辑器里：import shoot; await shoot.go({"gate": (x, y, z, 看向x, y, z, 视角)})，坐标是南区本地坐标（米）。
图存到 generated/shots/<名字>.png（不进 Git），颜色偏白，要在外面跑 python tools/shoot_fix.py 名字… 还原并拼图。相机是临时的，拍完就删。
"""
import asyncio
import math
import os

import unreal

import campus_layout as c

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "generated", "shots").replace("\\", "/")
HALF = 85  # 角色胶囊体半高（厘米），见 tools/character/player.py


def _world(x, y, z):
    a, (ox, oy) = math.radians(3), c.to_world([(500, 1524)])[0]
    return unreal.Vector(ox + (x * math.cos(a) - y * math.sin(a)) * 100, oy + (x * math.sin(a) + y * math.cos(a)) * 100, z * 100)


def awake():
    """编辑器窗口最小化时引擎不更新天光（天光设 0 和 200 拍出来一样），游戏里也不出图；这里把它恢复出来，但不抢焦点。"""
    import ctypes
    u, me = ctypes.windll.user32, os.getpid()

    def each(h, _):
        pid = ctypes.c_ulong()
        u.GetWindowThreadProcessId(ctypes.c_void_p(h), ctypes.byref(pid))
        if pid.value == me and u.IsIconic(ctypes.c_void_p(h)):
            u.ShowWindowAsync(ctypes.c_void_p(h), 4)
        return True
    u.EnumWindows(ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)(each), None)


async def go(views, w=2560, h=1392, frames=40):
    os.makedirs(OUT, exist_ok=True)
    awake()
    await asyncio.sleep(1.5)  # 等天光重新采一遍天空
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    acts, res = unreal.get_editor_subsystem(unreal.EditorActorSubsystem), []
    lib = unreal.RenderingLibrary
    rt = lib.create_render_target2d(world, w, h, unreal.TextureRenderTargetFormat.RTF_RGBA8_SRGB)
    cam = acts.spawn_actor_from_class(unreal.SceneCapture2D, unreal.Vector(), transient=True)
    try:
        k = cam.capture_component2d
        k.set_editor_property("texture_target", rt)
        k.set_editor_property("capture_source", unreal.SceneCaptureSource.SCS_FINAL_COLOR_LDR)
        k.set_editor_property("capture_every_frame", False)
        k.set_editor_property("capture_on_movement", False)
        k.set_editor_property("always_persist_rendering_state", True)
        s = k.get_editor_property("post_process_settings")
        for n, v in (("dynamic_global_illumination_method", unreal.DynamicGlobalIlluminationMethod.LUMEN), ("reflection_method", unreal.ReflectionMethod.LUMEN)):
            s.set_editor_property("override_" + n, True)
            s.set_editor_property(n, v)
        k.set_editor_property("post_process_settings", s)
        for name, v in views.items():
            a, b = _world(*v[:3]), _world(*v[3:6])
            cam.set_actor_location_and_rotation(a, unreal.MathLibrary.find_look_at_rotation(a, b), False, False)
            k.set_editor_property("fov_angle", v[6] if len(v) > 6 else 75)
            for _ in range(frames):  # 光照要几十帧才稳定
                k.capture_scene()
                await asyncio.sleep(.02)
            lib.export_render_target(world, rt, OUT, name + ".png")
            res.append(name)
    finally:
        acts.destroy_actor(cam)
        lib.release_render_target2d(rt)
    return res
