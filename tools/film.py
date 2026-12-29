"""操作者视角跑全校并逐帧录像（播放模式里真人物、真碰撞、游戏自己的跟随镜头）。

编辑器里：import film; film.start(镜头表)，马上返回，进度看日志里的 FILM 行。
时间按每帧 1/30 秒固定走，画面一帧一帧存成 generated/video/<名字>/000000.jpg，
所以成片是流畅的，但不代表这台电脑实时跑的帧率。拼成视频：python tools/film_cut.py。

镜头表是一个生成器函数 f(s)，里面 yield 一次就是过一帧；常用的动作都在 Stage 里（跑、站、看、上船、游）。
坐标都是全校本地坐标（米，x 朝北、y 朝东）。
"""
import ctypes
import json
import math
import os
import random
import traceback

import unreal

import shoot
from play_walk import _local

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN = os.path.join(ROOT, "generated", "video").replace("\\", "/")
FPS = 30
WALK, RUN, SPRINT = 160., 395., 580.
G, SL, ML = unreal.GameplayStatics, unreal.SystemLibrary, unreal.MathLibrary
_run = {}


def mem_gb():
    """(内存条还空多少, 全机一共要走多少)，GB。虚拟内存由系统自动扩，所以看总量，不看「还能给多少」。"""
    b = (ctypes.c_ulonglong * 8)(64)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(b)
    return b[2] / 2 ** 30, (b[3] - b[4]) / 2 ** 30


def _wrap(a):
    return (a + 180) % 360 - 180


class Stage:
    def __init__(s, w, ch, name):
        s.w, s.ch, s.pc, s.name = w, ch, ch.get_controller(), name
        s.sp, s.eye = ch.get_component_by_class(unreal.SpringArmComponent), ch.get_component_by_class(unreal.CameraComponent)
        s.env = G.get_actor_of_class(w, unreal.load_asset("/Game/Campus/Env/BP_CampusEnv").generated_class())
        SL.execute_console_command(w, "summon /Script/Engine.CameraActor", s.pc)
        s.cam = G.get_all_actors_of_class(w, unreal.CameraActor)[-1]
        s.cam.set_actor_enable_collision(False)
        SL.execute_console_command(w, "Trace.Disable Screenshot")   # 不然每张图还要另压一份进性能记录
        s.yaw, s.pitch, s.vy, s.vp = 0., -8., 0., 0.
        s.arm, s.va, s.arm_to, s.hid = 400., 0., 400., False
        s.look, s.soft, s.rolling, s.marks, s.log, s.t = ("fwd", 0, -8), .42, False, [], [], 0
        s.head, s.rng = 0., random.Random(7)

    # —— 录和停 ——
    def rec(s, on, tag=""):
        if on == s.rolling:
            return
        s.rolling = on
        if on:
            s.marks.append([tag, s.t, s.t])
        else:
            s.marks[-1][2] = s.t
            print("FILM", s.name, s.marks[-1], "内存空 %.1f 总用 %.1f GB" % mem_gb())
        json.dump(s.marks, open(os.path.join(GEN, s.name, "marks.json"), "w"), ensure_ascii=False)

    def grab(s):
        """把下一帧存成图（不带屏幕文字）。"""
        SL.execute_console_command(s.w, 'Shot filename="%s/%s/%06d.jpg" -nosuffix' % (GEN, s.name, s.t))
        s.t += 1

    # —— 每帧：镜头像手拿鼠标一样慢慢跟过去 ——
    def _aim(s):
        k, dt = s.look, 1 / FPS
        if k[0] == "fwd":
            ty, tp = s.head + k[1], k[2]
        elif k[0] == "at":
            a = s.sp.get_world_location() + s.sp.target_offset
            r = ML.find_look_at_rotation(a, shoot._world(*k[1:4]))
            ty, tp = r.yaw, max(-50., min(38., r.pitch + (k[4] if len(k) > 4 else 0)))
        elif k[0] == "spin":
            ty, tp = s.yaw + k[1] * max(s.soft, .2) * 1.0, k[2]
        else:                                     # ("yaw", 朝向, 俯仰)：本地朝向，0 是北
            ty, tp = k[1] + 3, k[2]
        if s.arm > 75 or s.arm_to > s.arm + 1:        # 跟随镜头不低于人物胸口、不往上仰；要抬头看就用 eyes
            tp = min(tp, -3.)
        w = 2 / s.soft
        for a, v, t in (("yaw", "vy", _wrap(ty - s.yaw)), ("pitch", "vp", tp - s.pitch)):
            acc = w * w * t - 2 * w * getattr(s, v)
            setattr(s, v, max(-170., min(170., getattr(s, v) + acc * dt)))
            setattr(s, a, getattr(s, a) + getattr(s, v) * dt)
        s.pc.set_control_rotation(unreal.Rotator(pitch=s.pitch, yaw=s.yaw, roll=0))
        if s.arm < 75 and s.arm_to > 75 and s.pitch > 0:
            s.va = 0.                                 # 先把头低下来，镜头再往后退
        else:
            s.va += (9 * (s.arm_to - s.arm) - 6 * s.va) * dt
            s.arm += s.va * dt
        s.sp.target_arm_length = s.arm
        s.sp.target_offset = unreal.Vector(0, 0, 55 * max(0., min(1., (400 - s.arm) / 325)))   # 越近越往脸的高度抬，贴近时就是眼睛的高度
        if (s.arm < 75) != s.hid:                 # 镜头钻进脑袋之前先把人藏起来
            s.hid = s.arm < 75
            s.ch.mesh.set_visibility(not s.hid, True)

    def snap(s, look=None):
        """镜头直接到位（切镜头用）。"""
        s.look = look or s.look
        old, s.soft = s.soft, .08
        for _ in range(40):
            s._aim()
        s.soft, s.vy, s.vp, s.arm, s.va = old, 0, 0, s.arm_to, 0

    def pos(s):
        p = s.ch.get_actor_location()
        return (*_local(p), p.z / 100)

    # —— 动作 ——
    def wait(s, sec, looks=()):
        looks, n = sorted(looks, key=lambda q: q[0]), int(sec * FPS)
        for i in range(n):
            while looks and i >= looks[0][0] * FPS:
                s.look = looks.pop(0)[1]
            s._aim()
            yield

    def put(s, x, y, face, settle=2.6, z=None):
        """剪一刀：把人放到新地方，等周围的楼、树、光加载稳（这段不录）。face 是人的朝向，0 是北。"""
        s.rec(False)
        SL.collect_garbage()
        s.ch.set_actor_location_and_rotation(shoot._world(x, y, z if z is not None else 1.6), unreal.Rotator(yaw=face + 3, pitch=0, roll=0), False, True)
        s.head = face + 3
        yield from s.wait(settle)

    def speed(s, v):
        s.ch.character_movement.max_walk_speed = v      # 不能用 set_editor_property：会把人物的镜头臂等部件拆了重装
        s.ch.call_method("ServerSetSpeed", (float(v),))

    def go(s, path, v=RUN, looks=(), jumps=(), stop=False, until=None):
        """沿折线跑。looks：[(跑出多少米, 看哪)]；jumps：跑出多少米时起跳；until：跑出多少米就算完（人不停）。"""
        P = [shoot._world(*p[:2], 0) for p in path]
        L = [0.]
        for a, b in zip(P, P[1:]):
            L.append(L[-1] + math.hypot(b.x - a.x, b.y - a.y) / 100)
        looks, jumps = sorted(looks, key=lambda q: q[0]), sorted(jumps)
        s.speed(v)

        def at(d):
            d = max(0, min(L[-1], d))
            i = max(0, min(len(L) - 2, next((k for k in range(len(L) - 1) if L[k + 1] >= d), len(L) - 2)))
            t = (d - L[i]) / max(1e-6, L[i + 1] - L[i])
            return P[i].x + (P[i + 1].x - P[i].x) * t, P[i].y + (P[i + 1].y - P[i].y) * t
        done, best, still, end = 0., 0., 0, until or L[-1]
        while done < end - .25:
            p = s.ch.get_actor_location()
            c = min((math.hypot(q[0] - p.x, q[1] - p.y), d) for d in [done + k * .1 for k in range(-2, 25)] for q in [at(d)])
            done = max(done, min(c[1], L[-1]))
            g, far = at(done + .5 + v / 420), at(done + 3.5)
            d = math.hypot(g[0] - p.x, g[1] - p.y) or 1
            if math.hypot(far[0] - p.x, far[1] - p.y) > 60:
                s.head = math.degrees(math.atan2(far[1] - p.y, far[0] - p.x))
            while looks and done >= looks[0][0]:
                s.look = looks.pop(0)[1]
            if jumps and done >= jumps[0]:
                jumps.pop(0)
                s.ch.jump()
            k = 1.0 if not stop or L[-1] - done > .8 else .45
            s.ch.add_movement_input(unreal.Vector((g[0] - p.x) / d, (g[1] - p.y) / d, 0), k, True)
            s._aim()
            yield
            still = still + 1 if done - best < .05 else 0
            best = max(best, done)
            if still > 70:
                x, y, z = s.pos()
                s.log.append(("卡住", s.marks[-1][0] if s.marks else "", round(x, 1), round(y, 1), round(z, 2), "跑了", round(done, 1), "共", round(L[-1], 1)))
                print("FILM", s.name, s.log[-1])
                break
        s.ch.stop_jumping()

    def shot(s, a, b, la, lb, sec, fov=50):
        """外面的机位：从 a 慢慢移到 b，视线从 la 移到 lb。"""
        s.cam.camera_component.set_field_of_view(fov) if hasattr(s.cam.camera_component, "set_field_of_view") else None
        s.cam.camera_component.set_constraint_aspect_ratio(False)

        def put(t):
            A, B = [shoot._world(*[p + (q - p) * t for p, q in zip(u, v)]) for u, v in ((a, b), (la, lb))]
            s.cam.set_actor_location_and_rotation(A, ML.find_look_at_rotation(A, B), False, True)
        put(0)
        s.pc.set_view_target_with_blend(s.cam, 0)
        n = int(sec * FPS)
        return s._shot(put, n)

    def _shot(s, put, n):
        for i in range(n + 1):
            t = i / n
            put(t * t * (3 - 2 * t) * .5 + t * .5)
            yield

    def back(s):
        s.pc.set_view_target_with_blend(s.ch, 0)

    def eyes(s, on, now=False):
        """贴近看细节：镜头推到人物眼睛的位置（再推回去）。"""
        s.arm_to = -12. if on else 400.
        if now:
            s.arm, s.va = s.arm_to, 0.

    def wall(s, yaw, keep=1.15, far=14, up=.55):
        """从人站的地方朝 yaw（0 是北）看，最近的墙在哪：返回 (墙上的点, 停下的点, 横着的方向)；没有墙就是 None。"""
        x, y, z = s.pos()
        m = math.radians(yaw)
        dx, dy = math.cos(m), math.sin(m)
        h = SL.line_trace_single(s.w, shoot._world(x, y, z + up), shoot._world(x + dx * far, y + dy * far, z + up), unreal.TraceTypeQuery.TRACE_TYPE_QUERY1, True, [s.ch], unreal.DrawDebugTrace.NONE, True)
        if h is None:
            return None
        p = h.to_tuple()[5]
        hx, hy = _local(p)
        return (hx, hy, p.z / 100), (hx - dx * keep, hy - dy * keep), (-dy, dx)

    def sky(s, time=None, season=None):
        for k, f, v in (("TimeIdx", "NextTime", time), ("SeasonIdx", "NextSeason", season)):
            for _ in range(4):
                if v is None or s.env.get_editor_property(k) == v:
                    break
                s.env.call_method(f)


def _engine(on):
    e = unreal.find_object(None, "/Engine/Transient.UnrealEdEngine_0")
    e.set_editor_property("FixedFrameRate", float(FPS))
    e.set_editor_property("bUseFixedFrameRate", on)


def start(play, name="a"):
    les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    if les.is_in_play_in_editor() or _run:
        print("FILM", name, "正在播放，没有打断")
        return
    ps = unreal.get_default_object(unreal.LevelEditorPlaySettings)
    ps.set_editor_property("play_number_of_clients", 1), ps.set_editor_property("play_net_mode", unreal.PlayNetMode.PIE_STANDALONE)
    d = os.path.join(GEN, name)
    os.makedirs(d, exist_ok=True)
    for f in os.scandir(d):                         # 同名的上一条录像
        os.remove(f.path)
    shoot.awake()
    les.editor_request_begin_play()
    _run.update(gen=None, n=0)

    def end(why):
        unreal.unregister_slate_post_tick_callback(_run["cb"])
        s = _run.get("s")
        try:
            if s:
                s.rec(False)
            _engine(False)
        finally:
            les.editor_request_end_play()
            _run.clear()
            print("FILM", name, "收工", why, s.log if s else "")

    def tick(_):
        try:
            _run["n"] += 1
            if _run["gen"] is None:
                w = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world()
                ch = G.get_player_character(w, 0) if w else None
                if not ch or _run["n"] < 60:
                    if _run["n"] > 3000:
                        end("进不去播放")
                    return
                _engine(True)
                _run["s"] = Stage(w, ch, name)
                _run["gen"] = play(_run["s"])
            next(_run["gen"])
            if _run["s"].rolling:
                _run["s"].grab()
            if _run["n"] % 100 == 0 and (mem_gb()[0] < .25 or mem_gb()[1] > 50):
                end("内存快满了，先停 空 %.2f 总用 %.1f" % mem_gb())
        except StopIteration:
            end("录完")
        except Exception:
            for x in traceback.format_exc().splitlines()[-12:]:
                print("FILM", x)
            end("出错")
    _run["cb"] = unreal.register_slate_post_tick_callback(tick)
    print("FILM", name, "开始")


def stop():
    if _run.get("gen"):
        _run["gen"].close()
        _run["gen"] = iter(())
