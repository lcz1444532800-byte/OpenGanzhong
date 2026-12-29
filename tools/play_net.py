"""两个客户端的联机测试：切早晚/四季、下河游泳、跳上岸，看两边是否一致。

编辑器里：import play_net; print(await play_net.go())。测完会把播放设置改回去。
"""
import asyncio
import traceback

import unreal

import shoot

CHAR = "/Game/ThirdPerson/Blueprints/BP_ThirdPersonCharacter"
ENV = "/Game/Campus/Env/BP_CampusEnv"
SHOT = None


def _worlds():
    """正在玩的世界。上一次播放留下、还没清掉的旧世界里没有角色，要排除。"""
    return [w for w in unreal.ObjectIterator(unreal.World) if "UEDPIE_" in w.get_path_name() and w.get_name() == "L_Campus" and unreal.GameplayStatics.get_all_actors_of_class(w, unreal.Character)]


def _state(cls_e, cls_c):
    G, M, out = unreal.GameplayStatics, unreal.load_asset("/Game/Campus/Detail/Materials/MPC_Campus"), {}
    for w in _worlds():
        e = G.get_all_actors_of_class(w, cls_e)
        chars = [(c.get_name()[-1], "有人" if c.is_locally_controlled() else "别人", str(c.character_movement.get_editor_property("movement_mode")).split(".")[-1].split(":")[0], round(c.get_actor_location().z - shoot.HALF),
                  bool(c.mesh.get_anim_instance() and c.mesh.get_anim_instance().get_editor_property("IsSwimming")), round(c.character_movement.get_editor_property("max_walk_speed"))) for c in G.get_all_actors_of_class(w, cls_c)]
        out[w.get_path_name().split("UEDPIE_")[1][:1]] = dict(服务器=unreal.SystemLibrary.is_server(w), 时段=[a.get_editor_property("TimeIdx") for a in e], 季节=[a.get_editor_property("SeasonIdx") for a in e],
                                                              材质=[round(unreal.MaterialLibrary.get_scalar_parameter_value(w, M, n), 2) for n in ("Spring", "Summer", "Autumn", "Winter", "Snow", "Night")],
                                                              角色=sorted(chars))
    return out


async def go(clients=2, water=(None, None), bank=None):
    """water / bank：河中间、岸上的本地坐标（米）。bank 可以是一串点：木栈道比岸低 1.5 米，得先上栈道、再走台阶上去。"""
    les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    if les.is_in_play_in_editor():
        return "正在播放（可能有人在逛），没有打断"
    s = unreal.get_default_object(unreal.LevelEditorPlaySettings)
    # 测完一律改回「一个人玩」。以前是记下旧值再还原，中途断过一次以后旧值就成了两个人，之后每次测帧率都在同时画两份（2026-12-24）
    old = dict(play_net_mode=unreal.PlayNetMode.PIE_STANDALONE, play_number_of_clients=1, run_under_one_process=True)
    s.set_editor_property("play_net_mode", unreal.PlayNetMode.PIE_LISTEN_SERVER if clients > 1 else old["play_net_mode"])
    s.set_editor_property("play_number_of_clients", clients), s.set_editor_property("run_under_one_process", True)
    ce, cc, log = unreal.load_asset(ENV).generated_class(), unreal.load_asset(CHAR).generated_class(), []
    G = unreal.GameplayStatics
    les.editor_request_begin_play()
    try:
        for _ in range(300):
            await asyncio.sleep(.1)
            if len(_worlds()) >= clients and all(len(G.get_all_actors_of_class(w, cc)) >= clients for w in _worlds()):
                break
        await asyncio.sleep(1.5)
        log.append(("开始", _state(ce, cc)))
        if len(log[0][1]) < clients or any(len(v["角色"]) < clients for v in log[0][1].values()):
            return log + ["没有 %d 个人都进来" % clients]
        ws = _worlds()
        cl = [w for w in ws if not unreal.SystemLibrary.is_server(w)] or ws
        srv = [w for w in ws if unreal.SystemLibrary.is_server(w)][0]
        me = [c for c in G.get_all_actors_of_class(cl[0], cc) if c.is_locally_controlled()][0]
        # 冲刺：本机改速度并告诉服务器，看服务器那边跟不跟、跑完两边位置差多少
        me.character_movement.set_editor_property("max_walk_speed", 580.0)
        me.call_method("ServerSetSpeed", (580.0,))
        a = me.get_actor_location()
        for i in range(120):
            me.add_movement_input(unreal.Vector(1, 0, 0), 1.0, True)
            await asyncio.sleep(.01)
        twin = [c for c in G.get_all_actors_of_class(srv, cc) if (not c.is_locally_controlled() if clients > 1 else True)][0]
        log.append(("冲刺：客户端跑了 %d 厘米，速度 %d，服务器上差 %d 厘米" % ((me.get_actor_location() - a).length(), me.get_velocity().length(), (me.get_actor_location() - twin.get_actor_location()).length()), _state(ce, cc)))
        me.character_movement.set_editor_property("max_walk_speed", 395.0)
        me.call_method("ServerSetSpeed", (395.0,))
        seen = []
        for _ in range(4):      # 早、中、傍晚、晚上转一圈，两边每一步都要一样
            me.call_method("ServerNextTime")
            await asyncio.sleep(1.2)
            seen.append([[a.get_editor_property("TimeIdx") for a in G.get_all_actors_of_class(w, ce)] for w in _worlds()])
        log.append(("客户端按 T 四次，每次各世界的时段", seen))
        me.call_method("ServerNextSeason")
        await asyncio.sleep(1.2)
        log.append(("客户端按 Y 一次", _state(ce, cc)))
        # 服务器把客户端的人放到河里（传送只能由服务器做）
        twin = [c for c in G.get_all_actors_of_class(srv, cc) if (not c.is_locally_controlled() if clients > 1 else True)][0]
        twin.set_actor_location(shoot._world(water[0], water[1], .5), False, True)
        await asyncio.sleep(2.5)
        log.append(("下河 2.5 秒", _state(ce, cc)))
        way = [shoot._world(x, y, 0) for x, y in ([bank] if isinstance(bank[0], (int, float)) else bank)]
        t0, lw, i = G.get_time_seconds(cl[0]), 0.0, 0          # 按秒算，不按帧数：两个画面一起开时帧率低，按帧数会错过上岸的时机
        while G.get_time_seconds(cl[0]) - t0 < 25:
            i += 1
            now = G.get_time_seconds(cl[0]) - t0
            g, p = way[0], me.get_actor_location()
            d = ((g.x - p.x) ** 2 + (g.y - p.y) ** 2) ** .5
            if d < 60:
                way.pop(0)
                if not way:
                    break
                continue
            me.add_movement_input(unreal.Vector((g.x - p.x) / d, (g.y - p.y) / d, 0), 1.0, True)
            if now - lw > .8:
                me.call_method("ServerLeaveWater")
                lw = now
            if i == 30:
                log.append(("游着", _state(ce, cc)))
            await asyncio.sleep(.02)
        await asyncio.sleep(1)
        log.append(("上岸，用了 %.1f 秒，还剩 %d 个路口" % (G.get_time_seconds(cl[0]) - t0, len(way)), _state(ce, cc)))
    except Exception:
        log.append(traceback.format_exc())
    finally:
        les.editor_request_end_play()
        while les.is_in_play_in_editor():
            await asyncio.sleep(.1)
        for k, v in old.items():
            s.set_editor_property(k, v)
    return log
