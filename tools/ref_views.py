"""固定的对照机位：照片（或视频某一秒）和游戏里同一个位置、同一个朝向的画面，左右并排。

编辑器里：import ref_views; await ref_views.go([...名字，不写就全部...])，在游戏里拍，存 generated/shots/rv_<名>.png
命令行：  python tools/ref_views.py [名字…] → generated/cmp/rv.jpg（左照片右游戏；里面有原图，不提交）
机位是按画面里已知尺寸的东西反推的，本地坐标（米）：x 北，y 东，z 高；朝向 0 是北、90 是东。
"""
import math
import os
import sys

VIEWS = {  # 名: (照片或视频秒, (x, y, z), 俯仰, 朝向, 水平视角, 时段, 季节)
    "road": ("V0001:44", (-62.0, -30.6, 5.1), -2.4, -3.2, 74, 1, 1),
    "bridge": ("V0001:589", (27.5, -31.5, 4.6), -8.4, -1.6, 74, 1, 1),
    "flag": ("V0001:224", (-6.3, -62.0, 2.5), 9.5, 90, 74, 1, 1),
    "hall": ("V0001:514", (82.0, -40.0, 20.0), -24, 118, 74, 1, 1),
    "aerial": ("V0001:584", (62.0, -75.0, 32.0), -16, 118, 74, 1, 1),
    "yard1": ("V0002:1", (27.0, 30.9, 2.5), 2, 72, 98, 1, 1),
    "yard3": ("V0002:3", (30.0, 30.9, 2.5), 2, 24, 98, 1, 1),
    "yard7": ("V0002:7", (33.5, 30.8, 2.5), 0, 14, 98, 1, 1),
    "hall23": ("V0002:23", (52.0, 25.0, 2.0), 2, 5, 98, 1, 1),
    "tech": ("V0001:300", (90.0, -34.0, 14.0), 2, 14, 74, 1, 1),
    "gym1": ("V0001:302", (83.7, 15.2, 37.8), -14.7, -28.8, 58.0, 1, 1), "gym2": ("V0001:296", (104.1, -154.9, 28.8), -7.5, 33.1, 56.3, 1, 1),
    "cant": ("V0001:512", (231.0, -60.9, 1.45), 15.5, -12.9, 90.6, 1, 1),
    "ngym": ("V0001:302", (180.6, -77.0, 1.7), 6, -52, 80, 1, 1), "ngyme": ("V0001:302", (203.0, -65.0, 1.7), 4, -62, 80, 1, 1), "nisle": ("V0001:296", (166.0, -80.0, 1.7), -4, -62, 80, 1, 1),
    "nkang": ("V0001:511", (246.0, -62.0, 1.7), -10, -88, 80, 1, 1), "nhole": ("V0001:511", (247.2, -114.5, 1.7), -30, -72, 60, 1, 1), "ncwall": ("V0001:512", (246.0, -99.0, 1.7), 14, 22, 80, 1, 1), "neat": ("V0001:512", (255.6, -97.5, 2.6), 2, 62, 85, 1, 1),
    "even": ("V0001:44", (-62.0, -30.6, 5.1), -2.4, -3.2, 74, 2, 1), "morn": ("V0001:224", (-6.0, -14.0, 1.8), 6, 90, 80, 0, 0), "wint": ("V0001:589", (27.5, -31.5, 4.6), -8.4, -1.6, 74, 1, 3),
    "autu": ("P0006", (84.0, 27.0, 1.8), 0, 88, 80, 1, 2), "gate": ("P0001", (-118.0, -30.0, 2.0), 4, 0, 74, 1, 1), "river": ("P0004", (100.0, -34.0, 3.0), -6, 60, 74, 1, 1), "nspr": ("P0006", (84.0, 27.0, 1.8), 0, 88, 80, 1, 0), "nigh": ("V0001:224", (-6.0, -14.0, 1.8), 6, 90, 80, 2, 1),
    # 近看细节用的，照片只是同类东西，不是同一处
    "nlamp": ("P0001", (-33.0, -35.0, 1.8), -12, 250, 60, 1, 1), "ntree": ("P0002", (-41.0, -36.6, 1.7), -8, 190, 70, 1, 1),
    "nclass": ("V0002:20", (45.0, 31.0, 2.6), 14, 205, 90, 1, 1), "ngall": ("V0002:7", (46.0, 50.0, 1.8), 14, 20, 74, 1, 1),
    "nplaza": ("V0001:224", (-6.0, -12.0, 1.8), 6, 90, 80, 1, 1), "nhall": ("P0009", (72.0, -14.0, 1.8), 10, 130, 80, 1, 1), "nriver": ("P0012", (81.0, 30.0, 1.7), 0, 80, 80, 1, 1),
    "court": ("P0014", (26.0, 28.4, 2.3), 4, 90, 58, 1, 1),
}


async def go(names=None, size=(1600, 900), wait=2.6):
    import asyncio

    import unreal

    import shoot
    les, G = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem), unreal.GameplayStatics
    if les.is_in_play_in_editor():
        return "正在播放（可能有人在逛），没有打断"
    shoot.awake()
    await asyncio.sleep(1)
    les.editor_request_begin_play()
    done = []
    try:
        ch = None
        for _ in range(200):
            await asyncio.sleep(.1)
            W = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world()
            ch = G.get_player_character(W, 0) if W else None
            if ch:
                break
        await asyncio.sleep(1.2)
        env = G.get_actor_of_class(W, unreal.load_asset("/Game/Campus/Env/BP_CampusEnv").generated_class())
        ch.set_actor_hidden_in_game(True), ch.set_actor_enable_collision(False)
        ch.character_movement.set_movement_mode(unreal.MovementMode.MOVE_FLYING)
        cam = ch.get_component_by_class(unreal.CameraComponent)
        arm = ch.get_component_by_class(unreal.SpringArmComponent)
        arm.target_arm_length, arm.do_collision_test = 0.0, False    # 直接赋值；用 set_editor_property 会把人身上的组件重造一遍，镜头就丢了
        await asyncio.sleep(.8)
        cam = ch.get_component_by_class(unreal.CameraComponent)
        off = cam.get_world_location() - ch.get_actor_location()  # 相机比人高多少
        for n in names or VIEWS:
            _, p, pitch, yaw, fov, t, s = VIEWS[n]
            for k, v, f in (("TimeIdx", t, "NextTime"), ("SeasonIdx", s, "NextSeason")):
                while env.get_editor_property(k) != v:
                    env.call_method(f)
            ch.get_controller().set_control_rotation(unreal.Rotator(pitch=pitch, yaw=yaw + 3, roll=0))
            for k in ch.get_components_by_class(unreal.CameraComponent):  # 人身上不止一个镜头，只设第一个不起作用
                k.set_field_of_view(fov)
            want = shoot._world(*p)
            ch.set_actor_location(want - off, False, True)
            pcm = G.get_player_camera_manager(W, 0)
            for _ in range(8):                            # 引擎忙着加载时一帧能卡一两秒：等它真走了几帧再量，量准了才算数
                fc = unreal.SystemLibrary.get_frame_count()
                while unreal.SystemLibrary.get_frame_count() < fc + 5:
                    await asyncio.sleep(.05)
                err = pcm.get_camera_location() - want    # 组件自己报的位置是旧的，要问镜头管理器
                if err.length() < 2:
                    break
                ch.set_actor_location(ch.get_actor_location() - err, False, True)
            t0 = G.get_time_seconds(W)
            while G.get_time_seconds(W) - t0 < wait:
                await asyncio.sleep(.05)
            f = os.path.join(shoot.OUT, "rv_%s.png" % n)
            if os.path.exists(f):
                os.remove(f)
            unreal.SystemLibrary.execute_console_command(W, 'HighResShot %dx%d filename="%s"' % (*size, f.replace("\\", "/")))
            for _ in range(80):
                await asyncio.sleep(.1)
                if os.path.exists(f):
                    break
            c_ = pcm.get_camera_location() - want
            done.append((n, os.path.exists(f), round(c_.length()), round(pcm.get_fov_angle())))
    finally:
        les.editor_request_end_play()
        while les.is_in_play_in_editor():
            await asyncio.sleep(.1)
    return done


if __name__ == "__main__":
    import csv
    from pathlib import Path

    import cv2
    import numpy as np
    from frames import REF, grab
    files = {r["编号"]: r["文件"] for r in csv.DictReader(open(REF / "photo_index.csv", encoding="utf-8-sig"))}
    R, rows, W = REF.parent, [], 940
    for n in sys.argv[1:] or VIEWS:
        f = R / "generated" / "shots" / ("rv_%s.png" % n)
        if not f.exists():
            continue
        a, b = grab(files, VIEWS[n][0], W), cv2.imread(str(f))
        ha, wb = a.shape[0], b.shape[1]
        if ha > W:  # 竖拍的照片：游戏画面也裁成竖的
            a = a[:, :]
            w = round(b.shape[0] * W / ha)
            b = b[:, (wb - w) // 2:(wb + w) // 2]
            a, b = cv2.resize(a, (round(W * 700 / ha), 700)), cv2.resize(b, (round(W * 700 / ha), 700))
            pad = np.zeros((700, 2 * W - a.shape[1] - b.shape[1], 3), np.uint8)
            rows.append(np.hstack([a, b, pad]))
            continue
        rows.append(np.hstack([a, cv2.resize(b, (W, ha), interpolation=cv2.INTER_AREA)]))
    (R / "generated/cmp").mkdir(exist_ok=True)
    cv2.imencode(".jpg", np.vstack(rows), [1, 88])[1].tofile(R / "generated/cmp/rv.jpg")
    print(math.floor(sum(r.shape[0] for r in rows)))
