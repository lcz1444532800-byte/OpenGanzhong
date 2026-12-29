"""两个人划船的联机测试。编辑器里：import play_boat; print(await play_boat.go())

服务器那个人和客户端那个人都走到船边，客户端先上（划船），服务器后上（搭船）；客户端划一段、转弯、靠岸、下船；
每一步都比两台电脑上看到的船和人差多少，并各拍一张。
"""
import asyncio
import json
import os
import traceback

import unreal

import shoot
from play_net import CHAR, _worlds

BOAT = "/Game/Campus/Env/BP_RowBoat"
GEN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "generated")


def _see(cls_b, cls_c):
    G, out = unreal.GameplayStatics, {}
    for w in _worlds():
        s = "服务器" if unreal.SystemLibrary.is_server(w) else "客户端"
        for o in G.get_all_actors_of_class(w, cls_b):
            p, r = o.get_actor_location(), o.get_actor_rotation()
            out[s] = dict(船=[round(p.x), round(p.y), round(r.yaw, 1)], 快=round(o.get_editor_property("Speed")), 桨=round(o.get_editor_property("Phase"), 2), 有人划=o.get_editor_property("Manned"), 人={})
        for c in G.get_all_actors_of_class(w, cls_c):
            q, a = c.get_actor_location(), c.mesh.get_anim_instance()
            out[s]["人"]["自己" if c.is_locally_controlled() else "别人"] = [round(q.x), round(q.y), round(q.z), "座%d" % c.get_editor_property("SeatIdx") if c.get_editor_property("Boat") else "岸上",
                                                                       bool(a and a.get_editor_property("Seated")), str(c.character_movement.get_editor_property("movement_mode")).split(".")[-1].split(":")[0]]
    return out


async def _shot(w, yaw, pitch, arm, name):
    """本机那个人的镜头转到 yaw、拉到 arm 厘米远，拍一张。"""
    G = unreal.GameplayStatics
    pc, me = G.get_player_controller(w, 0), G.get_player_pawn(w, 0)
    sp = me.get_component_by_class(unreal.SpringArmComponent)
    old = sp.target_arm_length
    sp.target_arm_length = arm  # 不能用 set_editor_property：那会触发「编辑器改了属性」，把人物的变量重置掉
    pc.set_control_rotation(unreal.Rotator(pitch=pitch, yaw=yaw, roll=0))
    await asyncio.sleep(1.0)
    f = os.path.join(shoot.OUT, "rv_%s.png" % name)
    if os.path.exists(f):
        os.remove(f)
    unreal.SystemLibrary.execute_console_command(w, 'HighResShot 1600x900 filename="%s"' % f.replace("\\", "/"))
    for _ in range(60):
        await asyncio.sleep(.1)
        if os.path.exists(f):
            break
    sp.target_arm_length = old


async def go(clients=2, shots=True):
    les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    if les.is_in_play_in_editor():
        return "正在播放（可能有人在逛），没有打断"
    s = unreal.get_default_object(unreal.LevelEditorPlaySettings)
    old = {k: s.get_editor_property(k) for k in ("play_net_mode", "play_number_of_clients", "run_under_one_process")}
    if clients > 1:
        s.set_editor_property("play_net_mode", unreal.PlayNetMode.PIE_LISTEN_SERVER)
    s.set_editor_property("play_number_of_clients", clients), s.set_editor_property("run_under_one_process", True)
    cb, cc, log = unreal.load_asset(BOAT).generated_class(), unreal.load_asset(CHAR).generated_class(), []
    G, dock = unreal.GameplayStatics, json.load(open(GEN + "/boat.json"))["dock"]
    les.editor_request_begin_play()
    try:
        for _ in range(400):
            await asyncio.sleep(.1)
            if len(_worlds()) >= clients and all(len(G.get_all_actors_of_class(w, cc)) >= clients for w in _worlds()):
                break
        await asyncio.sleep(1.5)
        ws = _worlds()
        srv = [w for w in ws if unreal.SystemLibrary.is_server(w)][0]
        cl = ([w for w in ws if not unreal.SystemLibrary.is_server(w)] or [srv])[0]
        me = [c for c in G.get_all_actors_of_class(cl, cc) if c.is_locally_controlled()][0]
        host = [c for c in G.get_all_actors_of_class(srv, cc) if c.is_locally_controlled()][0]
        for i, c in enumerate(G.get_all_actors_of_class(srv, cc)):
            c.set_actor_location(unreal.Vector(dock[0] + 60 * i, dock[1] + 60 * i, 160), False, True)
        await asyncio.sleep(2)
        log.append(("站到码头上", _see(cb, cc)))
        me.call_method("ServerBoat")
        await asyncio.sleep(1.2)
        if clients > 1:
            host.call_method("ServerBoat")
        await asyncio.sleep(1.5)
        log.append(("上船", _see(cb, cc)))
        boat = lambda w: G.get_all_actors_of_class(w, cb)[0]  # noqa: E731

        async def snap(tag):
            if not shots:
                return
            for n, w in (("c", cl), ("s", srv)) if clients > 1 else (("c", cl),):
                await _shot(w, boat(w).get_actor_rotation().yaw + (-38 if n == "c" else 120), -16, 430.0, "boat_%s_%s" % (tag, n))
                if tag == "row":
                    await _shot(w, boat(w).get_actor_rotation().yaw + (-70 if n == "c" else 20), -22, 210.0, "boat_near_%s" % n)
        await snap("sit")
        for tag, x, y, t in (("往前", 0, 1, 7), ("左转", -1, 1, 4), ("右转", 1, 1, 4), ("只转弯", 1, 0, 3), ("倒划", 0, -1, 4)):
            me.call_method("RowInput", (float(x), float(y)))
            for i in range(t):
                await asyncio.sleep(1)
                if tag == "往前" and i == 3:
                    await snap("row")
            log.append((tag, _see(cb, cc)))
        me.call_method("ServerBoat")
        await asyncio.sleep(1)
        log.append(("池子当中按 E（应该下不去）", _see(cb, cc)))
        # 往最近的岸撞
        me.call_method("RowInput", (0.0, 1.0))
        for i in range(30):
            await asyncio.sleep(1)
            if i > 5 and abs(boat(srv).get_editor_property("Speed")) < 8:
                break
        log.append(("一直往前划 %d 秒，撞到岸" % (i + 1), _see(cb, cc)))
        await snap("bank")
        me.call_method("RowInput", (0.0, 0.0))
        me.call_method("ServerBoat")
        await asyncio.sleep(2)
        log.append(("客户端下船", _see(cb, cc)))
        if clients > 1:
            host.call_method("ServerBoat")
            await asyncio.sleep(2)
            log.append(("服务器那个人也下船", _see(cb, cc)))
        for _ in range(60):                               # 下来以后还能走
            me.add_movement_input(unreal.Vector(0, -1, 0), 1.0, True)
            await asyncio.sleep(.03)
        await asyncio.sleep(1)
        log.append(("走两步", _see(cb, cc)))
        await snap("off")
    except Exception:
        log.append(traceback.format_exc())
    finally:
        les.editor_request_end_play()
        while les.is_in_play_in_editor():
            await asyncio.sleep(.1)
        for k, v in old.items():
            s.set_editor_property(k, v)
    for x in log:
        print("BOAT", x)
    return len(log)
