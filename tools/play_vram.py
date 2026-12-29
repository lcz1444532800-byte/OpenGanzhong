"""量显存：真角色在校园里转一圈，用引擎自己的性能记录读「用了多少 / 预算多少」，再数阴影警告出现几次。

编辑器里：import play_vram; print(await play_vram.go('记号'))，外面：python tools/play_vram.py 记号。
在编辑器里播放时，编辑器和游戏各占一套光照、阴影缓存，所以这里的数比打包后的游戏高。
"""
import asyncio
import csv
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "..", "Campus", "Saved", "Profiling", "CSV")
SPOTS = {"广场": (-6.0, -12.0), "主路": (-62.0, -30.6), "北天井": (40.0, 45.0), "主桥": (118.0, -30.6), "体育馆前": (206.0, -65.0), "食堂路口": (247.0, -62.0), "高三楼前": (330.0, -40.0), "北操场": (500.0, 40.0)}


async def go(tag, cvars=(), secs=4.0):
    import unreal

    import shoot
    les, G, sl = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem), unreal.GameplayStatics, unreal.SystemLibrary
    if les.is_in_play_in_editor():
        return "正在播放（可能有人在逛），没有打断"
    ps = unreal.get_default_object(unreal.LevelEditorPlaySettings)
    ps.set_editor_property("play_number_of_clients", 1), ps.set_editor_property("play_net_mode", unreal.PlayNetMode.PIE_STANDALONE)
    ed = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    for c in cvars:
        sl.execute_console_command(ed.get_editor_world(), c)
    shoot.awake()
    print("VRAMRUN", tag, list(cvars))
    les.editor_request_begin_play()
    try:
        for _ in range(300):
            await asyncio.sleep(.1)
            W = ed.get_game_world()
            ch = G.get_player_character(W, 0) if W else None
            if ch:
                break
        sl.execute_console_command(W, "csvprofile start")
        for n, p in SPOTS.items():
            ch.set_actor_location(shoot._world(*p, 2.2), False, True)
            t0 = G.get_real_time_seconds(W)
            while G.get_real_time_seconds(W) - t0 < secs:
                ch.get_controller().set_control_rotation(unreal.Rotator(pitch=-5, yaw=(G.get_real_time_seconds(W) - t0) / secs * 360, roll=0))
                await asyncio.sleep(.02)
        sl.execute_console_command(W, "csvprofile stop")
        await asyncio.sleep(2)
    finally:
        les.editor_request_end_play()
        while les.is_in_play_in_editor():
            await asyncio.sleep(.1)
    f = max(glob.glob(os.path.join(CSV, "Profile*.csv")), key=os.path.getmtime)
    os.replace(f, os.path.join(CSV, "vram_%s.csv" % tag))
    print("VRAMRUN_END", tag)
    return len(SPOTS)


def read(tag):
    f = sorted(glob.glob(os.path.join(CSV, "vram_%s*.csv" % tag)), key=os.path.getmtime)[-1]
    R = list(csv.reader(open(f, encoding="utf-8", errors="ignore")))
    H = R[0]
    B = []
    for r in R[1:]:
        try:
            B.append([float(x or 0) if i < len(H) else 0 for i, x in enumerate(r)])
        except ValueError:
            pass
    k = [i for i, h in enumerate(H) if "GPUMem" in h or h in ("FrameTime", "GPUTime")]
    m = len(B) // len(SPOTS)
    print(os.path.basename(f), len(B), "帧")
    for i in k:
        v = [b[i] for b in B if len(b) > i]
        print("  %-28s 平均 %.1f  最大 %.1f | 各处 %s" % (H[i], sum(v) / len(v), max(v), " ".join("%.0f" % (sum(v[j * m:(j + 1) * m]) / m) for j in range(len(SPOTS)))))


if __name__ == "__main__":
    for t in sys.argv[1:]:
        read(t)
