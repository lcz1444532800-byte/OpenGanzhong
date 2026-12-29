"""查「离远了别人会不会从画面里消失」：把客户端的人放到不同距离，看两边各能看到谁。

编辑器里：import play_far; print(await play_far.go([(30, -30), (100, -30)]))，坐标是本地米。
"""
import asyncio
import traceback

import unreal

import play_net as n
import shoot


async def go(spots, wait=4.0):
    les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    if les.is_in_play_in_editor():
        return "正在播放，没有打断"
    s, G, out = unreal.get_default_object(unreal.LevelEditorPlaySettings), unreal.GameplayStatics, []
    old = {k: s.get_editor_property(k) for k in ("play_net_mode", "play_number_of_clients", "run_under_one_process")}
    for k, v in (("play_net_mode", unreal.PlayNetMode.PIE_LISTEN_SERVER), ("play_number_of_clients", 2), ("run_under_one_process", True)):
        s.set_editor_property(k, v)
    cc = unreal.load_asset(n.CHAR).generated_class()
    les.editor_request_begin_play()
    try:
        for _ in range(300):
            await asyncio.sleep(.1)
            if len(n._worlds()) >= 2 and all(len(G.get_all_actors_of_class(w, cc)) >= 2 for w in n._worlds()):
                break
        await asyncio.sleep(1.5)
        ws = n._worlds()
        srv = [w for w in ws if unreal.SystemLibrary.is_server(w)][0]
        cli = [w for w in ws if not unreal.SystemLibrary.is_server(w)][0]

        def see(w):
            return [("自己" if c.is_locally_controlled() else "别人", c.get_editor_property("always_relevant"), round(c.get_actor_location().x), round(c.get_actor_location().y), round(c.get_actor_location().z)) for c in G.get_all_actors_of_class(w, cc)]
        out.append(("开始", see(srv), see(cli)))
        for x, y in spots:
            twin = [c for c in G.get_all_actors_of_class(srv, cc) if not c.is_locally_controlled()][0]
            twin.set_actor_location(shoot._world(x, y, 1.5), False, True)
            for t in (1, wait):
                await asyncio.sleep(t)
                out.append(((x, y, t), "服务器", see(srv), "客户端", see(cli)))
    except Exception:
        out.append(traceback.format_exc())
    finally:
        les.editor_request_end_play()
        while les.is_in_play_in_editor():
            await asyncio.sleep(.1)
        for k, v in old.items():
            s.set_editor_property(k, v)
    return out
