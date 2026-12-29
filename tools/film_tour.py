"""从北门跑到南门的镜头表：一章一个地方，film.py 照着跑。编辑器里：import film_tour; film_tour.go("a", ["gate", "dock"])；不写章名就是全部。

以操作者视角为主：镜头就是游戏里的跟随镜头，转视角用 look；贴近看细节时镜头推到人眼的位置。时段 0 早 1 中 2 傍晚 3 晚；季节 0 春 1 夏 2 秋 3 冬。
"""
import json
import math
import os

import unreal

import film
from film import G, RUN, SPRINT, WALK

R = {}


def route(n):
    if not R:
        R.update(json.load(open(os.path.join(film.ROOT, "generated", "film_route.json"))))
    return R[n]


def face(n):
    """这段路开头朝哪。"""
    p = route(n)
    q = p[min(4, len(p) - 1)]
    return math.degrees(math.atan2(q[1] - p[0][1], q[0] - p[0][0]))


def begin(s, n, tag, look=None, settle=2.6):
    """放到路的起点，镜头摆在身后，开录。"""
    p = route(n)[0]
    yield from s.put(*p, face(n), .3)
    s.eyes(False, True)
    s.snap(look or ("fwd", 0, -8))
    yield from s.wait(settle, [(0, s.look)])
    s.rec(True, tag)


def detail(s, yaw, sec=3.2, up=.55, slide=.5, rise=0., far=14, keep=1.15):
    """走到 yaw 方向的墙跟前，贴近看：视线慢慢横着扫过去。没有墙就原地朝那边看。"""
    q = s.wall(yaw, keep, far, up)
    if not q:
        print("FILM", s.name, "没有墙", s.pos(), yaw)
        yield from s.wait(1, [(0, ("yaw", yaw, 0))])
        return
    (hx, hy, hz), (tx, ty), (nx, ny) = q
    x, y, _ = s.pos()
    s.eyes(True)
    if math.hypot(tx - x, ty - y) > .4:
        yield from s.go([(x, y), (tx, ty)], WALK, [(0, ("at", hx, hy, hz))], stop=True)
    old, s.soft = s.soft, .7
    n = int(sec * film.FPS)
    for i in range(n):
        t = i / n
        k = (t * 2 - 1) * slide
        s.look = ("at", hx + nx * k, hy + ny * k, hz + rise * t)
        s._aim()
        yield
    s.soft = old
    s.eyes(False)


def gaze(s, sec, looks, back=.9):
    """站住，换成人眼视角抬头看，看完退回跟随镜头。"""
    old, s.soft = s.soft, .62
    s.eyes(True)
    yield from s.wait(sec, looks)
    s.eyes(False)
    s.soft = old
    yield from s.wait(back, [(0, ("yaw", s.yaw - 3, -7))])


# —— 各章 ——
def gate(s):
    yield from s.put(688, 19, 180, .3)               # 门外：大铁门关着，看一圈再切到门里
    s.snap(("yaw", 25, -3))
    yield from s.wait(3)
    s.rec(True, "gate_out")
    yield from s.wait(5.6, [(.8, ("yaw", 95, 2)), (1.9, ("yaw", 176, 7)), (3.4, ("yaw", 188, 5)), (4.6, ("yaw", 180, -6))])
    yield from begin(s, "gate", "gate", ("yaw", 20, -4))
    yield from s.wait(2.0, [(.5, ("fwd", 0, -9))])
    yield from s.go(route("gate"), SPRINT, [(0, ("fwd", 0, -9)), (12, ("fwd", 62, -2)), (28, ("fwd", 10, 4)), (38, ("fwd", -62, -2)), (52, ("fwd", 0, -9))], until=62)
    s.rec(False)


def dock(s):
    yield from begin(s, "dock", "dock", ("fwd", 35, -10))
    yield from s.go(route("dock"), RUN, [(2, ("fwd", 60, -9)), (15, ("fwd", 35, -14)), (28, ("fwd", 12, -14))], stop=True)
    boat = G.get_all_actors_of_class(s.w, unreal.load_asset("/Game/Campus/Env/BP_RowBoat").generated_class())[0]
    by = lambda: boat.get_actor_rotation().yaw - 3   # noqa: E731
    yield from s.wait(.7, [(0, ("yaw", by() - 12, -18))])
    s.ch.call_method("ServerBoat")
    yield from s.wait(1.6)

    def row(x, y, sec, off, pitch, d_off=0.):
        s.ch.call_method("RowInput", (float(x), float(y)))
        for i in range(int(sec * film.FPS)):
            s.look = ("yaw", by() + off + d_off * i / film.FPS, pitch)
            s._aim()
            yield
    s.soft = .7
    yield from row(0, 1, 4, 0, -16)
    yield from row(0, 1, 9.5, 0, -13, 38)            # 绕着船转一整圈
    yield from row(-.6, 1, 3.5, -35, -6)
    s.arm_to = 230
    yield from row(0, 1, 5, -140, -14, 10)           # 近一点看划桨
    s.arm_to = 400
    yield from row(0, 1, 2.5, -60, -30)              # 低头看荷叶和水
    s.soft = .42
    s.rec(False)
    # 划回去靠岸（这段不录），再录下船
    for k in range(60 * film.FPS):
        q, d = film._local(boat.get_actor_location()), (572.0, -104.6)
        want = math.degrees(math.atan2(d[1] - q[1], d[0] + 2.2 - q[0]))
        e = film._wrap(want - by())
        far = math.dist(q, d)
        if far < 4.2:
            break
        s.ch.call_method("RowInput", (max(-1., min(1., e / 25)), 1. if abs(e) < 50 else .15))
        s.look = ("yaw", by(), -14)
        s._aim()
        yield
    print("FILM", s.name, "靠岸", [round(v, 1) for v in q], round(far, 1), k / film.FPS)
    s.ch.call_method("RowInput", (0., 0.))
    yield from s.wait(1.0, [(0, ("yaw", by() + 70, -12))])
    s.rec(True, "land")
    yield from s.wait(1.0)
    s.ch.call_method("ServerBoat")
    yield from s.wait(1.6)
    x, y, _ = s.pos()
    print("FILM", s.name, "下船后", round(x, 1), round(y, 1), s.ch.get_editor_property("Boat"))
    yield from s.go([(x, y), (568.5, -99), (568.5, -88)], RUN, [(0, ("fwd", 0, -8))], until=10)
    s.rec(False)


def g3(s):
    yield from begin(s, "g3", "g3", ("fwd", 0, -4))
    yield from s.go(route("g3"), RUN, [(6, ("at", 503, -78, 8)), (30, ("at", 505, -62, 10)), (50, ("at", 505, -56, 8))], stop=True)
    yield from gaze(s, 5.4, [(0, ("at", 505, -72, 9)), (1.6, ("at", 505, -46, 11)), (3.6, ("at", 486, -64, .8))])
    s.rec(False)
    yield from s.put(495.6, -58, 0, .3)
    s.eyes(True, True)
    s.snap(("at", 500.6, -58.9, 2.2))
    yield from s.wait(2.4)
    s.rec(True, "g3_near")
    s.soft = .7
    yield from s.go([(495.6, -58), (498.7, -57.7)], WALK, [(0, ("at", 500.6, -58.9, 2.3))], stop=True)
    yield from s.wait(4.6, [(0, ("at", 500.6, -59.0, 1.6)), (1.4, ("at", 500.6, -56.1, 2.5)), (3.2, ("at", 499.6, -57.4, .9))])
    s.soft = .42
    s.eyes(False)
    s.rec(False)


def wenyuan(s):
    yield from begin(s, "wenyuan", "wenyuan", ("fwd", 0, -8))
    yield from s.go(route("wenyuan"), SPRINT, [(8, ("fwd", 50, 0)), (26, ("fwd", -45, 0)), (44, ("fwd", 0, -6))], until=78)
    s.rec(False)


def lotus(s):
    yield from begin(s, "lotus", "lotus", ("fwd", 0, -10))
    yield from s.go(route("lotus"), RUN, [(12, ("fwd", 60, -16)), (26, ("fwd", 0, -8))], until=32)
    x, y, _ = s.pos()
    s.eyes(True)
    yield from s.wait(4.6, [(0, ("yaw", -70, -24)), (2.2, ("yaw", -110, -14)), (3.4, ("yaw", -140, -4))])
    s.eyes(False)
    yield from s.go([(x, y), (369, 40.5)], RUN, [(0, ("fwd", -60, -12)), (10, ("fwd", 0, -8))])
    s.rec(False)


def history(s):
    yield from begin(s, "history", "history", ("fwd", 0, -6))
    yield from s.go(route("history"), RUN, [(10, ("at", 387, 104, 6)), (40, ("at", 387, 100, 6))], stop=True)
    yield from gaze(s, 3.6, [(0, ("at", 387, 112, 8)), (1.8, ("at", 387, 92, 5))])
    s.rec(False)


def shops(s):
    yield from begin(s, "shops", "shops", ("fwd", 0, -6))
    yield from s.go(route("shops"), RUN, [(6, ("at", 360, -78, 7)), (34, ("fwd", -20, -4)), (50, ("fwd", -70, -4))], stop=True)
    yield from gaze(s, 6, [(0, ("at", 374, -88, 6)), (2.0, ("at", 398, -88, 7)), (4.2, ("at", 388, -88, 3))])
    s.rec(False)


def shops2(s):
    yield from s.put(371, -62, 270, .3)
    s.eyes(True, True)
    s.snap(("at", 377, -88, 4))
    yield from s.wait(2.6)
    s.rec(True, "shops2")
    s.soft = .7
    yield from s.go([(371, -62), (370.5, -74), (373, -80)], WALK * 1.5, [(0, ("at", 377, -88, 4)), (9, ("at", 380, -88, 3.4))], stop=True)
    yield from s.wait(3.4, [(0, ("at", 383, -88, 3.2)), (1.7, ("at", 375, -88, 2.6))])
    s.soft = .42
    s.eyes(False)
    s.rec(False)


def canteen(s):
    yield from begin(s, "canteen", "canteen", ("fwd", 20, 0))
    yield from s.go(route("canteen"), SPRINT, [(8, ("at", 290, -80, 10)), (36, ("at", 286, -80, 9))], stop=True)
    yield from gaze(s, 3.6, [(0, ("at", 296, -80, 13)), (1.7, ("at", 276, -80, 11))])
    yield from detail(s, -90, 2.8, rise=.5)
    yield from begin(s, "dorm", "dorm", ("fwd", 0, -5))
    yield from s.go(route("dorm"), RUN, [(12, ("at", 295, 10, 10)), (30, ("at", 263, 14, 10)), (48, ("fwd", 0, -4))], stop=True)
    yield from s.wait(3.2, [(0, ("yaw", 180, 4)), (1.0, ("yaw", 270, 4))])
    s.rec(False)


def gym(s):
    yield from begin(s, "gym", "gym", ("fwd", 0, -4))
    yield from s.go(route("gym"), RUN, [(4, ("at", 236, -82, 13)), (26, ("at", 212, -82, 12))], until=40)
    yield from gaze(s, 4, [(0, ("at", 240, -82, 14)), (2.0, ("at", 200, -82, 8))])
    yield from detail(s, -90, 2.8, far=26, rise=.8)
    s.rec(False)


def wenchang(s):
    yield from begin(s, "wenchang", "wenchang", ("fwd", 0, 0))
    yield from s.go(route("wenchang"), RUN, [(4, ("at", 196, -28, 16)), (20, ("at", 196, -30, 14))], stop=True)
    s.eyes(True)
    s.soft = .8
    yield from s.wait(4.4, [(0, ("at", 196, -31, 24)), (2.4, ("at", 196, -31, 13))])
    s.sky(2)                                         # 按 T：傍晚
    yield from s.wait(3.4, [(0, ("at", 196, -22, 14)), (1.7, ("at", 196, -40, 14))])
    s.sky(3)                                         # 再按 T：晚上亮灯
    yield from s.wait(4.6, [(0, ("at", 196, -31, 15)), (2.4, ("at", 196, -31, 20))])
    s.eyes(False)
    s.soft = .6
    yield from s.wait(5.6, [(0, ("yaw", 50, -4)), (1.4, ("yaw", 140, -4)), (2.7, ("yaw", 230, -4)), (3.9, ("yaw", 352, -4))])
    s.soft = .42
    s.rec(False)
    s.sky(1)


def night(s):
    """晚上从主桥往文昌楼跑。"""
    s.sky(3)
    yield from s.put(104, -31, 0, .3)
    s.eyes(False, True)
    s.snap(("fwd", 0, -4))
    yield from s.wait(3)
    s.rec(True, "night")
    yield from s.go([(104, -31), (150, -31)], RUN, [(12, ("fwd", 35, -4)), (24, ("fwd", 0, 2))])
    s.rec(False)
    s.sky(1)


def river(s):
    yield from begin(s, "bridge", "bridge", ("fwd", 0, -6))
    yield from s.go(route("bridge"), RUN, [(8, ("fwd", -60, -10)), (24, ("fwd", -90, -12))], stop=True)
    yield from s.wait(2.6, [(0, ("yaw", 90, -12)), (1.2, ("yaw", 75, -4))])
    yield from detail(s, 90, 3.0, up=0., far=12)
    s.rec(False)


def swim(s):
    yield from begin(s, "plank", "swim", ("fwd", 0, -12))
    yield from s.go(route("plank"), RUN, [(6, ("fwd", 0, -16))])
    s.ch.jump()
    yield from s.go([(114.2, -4.4), (116.4, 4), (117, 14), (117.2, 24), (117.4, 38)], RUN, [(3, ("fwd", 0, -14)), (9, ("fwd", 55, -8)), (17, ("fwd", 150, -10)), (25, ("fwd", 20, -6)), (32, ("fwd", 0, -10))], until=39)
    print("FILM", s.name, "游到", [round(v, 2) for v in s.pos()])
    s.rec(False)


def ashore(s):
    """游到栈道跟前，正对着它按空格跳上去，再走石台阶上岸。斜着跳会撞在木栏杆上掉回水里。"""
    mv, water = s.ch.character_movement, unreal.MovementMode.MOVE_SWIMMING
    yield from s.put(117.6, 4.5, 270, 2.0, -1.0)
    s.snap(("yaw", 215, -13))
    s.rec(True, "ashore")
    for _ in s.go([(117.4, 4.5), (117.2, -4.4), (112.5, -4.4)], RUN, [(0, ("yaw", 205, -13))]):
        x, y, z = s.pos()
        if x < 116.45 and mv.movement_mode == water:
            s.ch.call_method("ServerLeaveWater")
        if mv.movement_mode != water and x < 114.0:
            break
        yield
    print("FILM", s.name, "上岸", [round(v, 2) for v in s.pos()], mv.movement_mode)
    yield from s.wait(1.0)
    yield from s.go([s.pos()[:2], (113.85, -5.2), (113.85, -8.9), (111, -9), (103, -9)], RUN, [(0, ("yaw", 215, -13)), (4.5, ("fwd", 0, -9))])
    s.rec(False)


def tech(s):
    yield from begin(s, "tech", "tech", ("fwd", 0, -4))
    yield from s.go(route("tech"), SPRINT, [(8, ("fwd", -40, 6)), (30, ("fwd", 0, -4)), (44, ("fwd", -30, 2)), (62, ("fwd", 0, -6))], until=74)
    s.rec(False)
    yield from begin(s, "gallery", "gallery", ("fwd", 0, -4))
    yield from s.go(route("gallery"), WALK * 1.4, [(3, ("fwd", 0, 12)), (9, ("fwd", 80, -10)), (18, ("fwd", 0, -4))], until=26)
    s.rec(False)


def seasons(s):
    s.sky(1, 0)
    yield from begin(s, "stone", "cherry", ("fwd", 0, 2), 3.5)
    yield from s.go(route("stone"), RUN, [(8, ("fwd", 45, 8)), (20, ("fwd", -45, 10)), (32, ("fwd", 0, 2))], until=38)
    s.rec(False)


def four(s):
    """樱花树下：先近看人物，再按 Y 把四季换一遍。"""
    s.sky(1, 0)
    yield from s.put(84.6, 47, 270, .3)
    s.eyes(False, True)
    s.arm_to = s.arm = 165.
    s.snap(("yaw", 62, -5))
    yield from s.wait(3.5)
    s.rec(True, "four")
    s.soft = 1.3
    yield from s.wait(5.4, [(0, ("yaw", 118, -5))])
    s.arm_to = 400.
    yield from s.wait(1.6, [(0, ("yaw", 95, -6))])
    for k in (1, 2, 3, 0):                           # 按 Y：夏秋冬春
        s.sky(None, k)
        yield from s.wait(2.7, [(0, ("yaw", 78 if k % 2 else 112, -5))])
    s.soft = .42
    s.rec(False)


CLOSE = [  # 贴近的细节：(名, 人站哪, 机位从, 到, 看哪从, 到, 几秒, 视角)
    ("c_gate", (690, 30), (677.5, 14.5, 2.0), (676.2, 19.5, 2.8), (668.6, 17.5, 5.0), (668.6, 20, 5.1), 3.4, 55),
    ("c_lotus", (571, -100), (572.7, -91.8, .15), (573.3, -89.4, -.15), (575.6, -91.6, -.7), (575.6, -89.6, -.7), 3.4, 50),
    ("c_statue", (466, -70), (471.0, -66.6, 1.7), (471.5, -63.2, 2.7), (474.5, -64.75, 2.2), (474.5, -64.75, 3.1), 3.6, 45),
    ("c_rock", (466, -60), (479.6, -57.8, 1.2), (479.4, -62.2, 1.35), (482.5, -60.4, .8), (482.3, -61.4, .8), 3.2, 48),
    ("c_ding", (352, 104), (358.6, 106.2, 1.8), (358.2, 112.8, 2.4), (366, 110.6, 2.2), (366, 111, 2.5), 3.8, 48),
    ("c_rail", (412, 40.5), (404.5, 39.6, 1.6), (400.5, 39.8, 1.9), (401.5, 38.3, 1.0), (397.5, 38.3, 1.3), 3.2, 50),
    ("c_eave", (106, 26), (98.6, 29.8, 1.8), (100.4, 32.6, 2.3), (93.6, 28.4, 3.9), (93.4, 28.6, 3.7), 3.6, 50),
    ("c_cherry", (84, 40), (83.2, 53.6, 2.3), (82.4, 51.2, 2.9), (80.2, 52.6, 3.4), (80.2, 51.4, 3.5), 3.6, 45),
    ("c_path", (84, 36), (84.6, 46.5, .5), (84.2, 43.6, .42), (83.6, 41.5, .05), (83.3, 38.6, .05), 3.2, 50),
]


def close(s, only=None):
    for name, me, a, b, la, lb, sec, fov in CLOSE:
        if only and name not in only:
            continue
        yield from s.put(*me, 0, .1)
        k = s.shot(a, b, la, lb, sec, fov)
        next(k)
        yield from s.wait(2.6)
        s.rec(True, name)
        yield from k
        s.rec(False)
        s.back()


def again(s):
    yield from close(s, ("c_gate", "c_ding", "c_eave"))


def hall(s):
    yield from begin(s, "hall", "hall", ("fwd", 0, -4))
    yield from s.go(route("hall"), RUN, [(6, ("at", 60, 8, 5)), (20, ("fwd", 0, -4)), (40, ("fwd", 50, 8)), (56, ("fwd", 0, 0))], until=74)
    s.rec(False)


def court(s):
    yield from s.put(-6.3, 56, 270, .3)
    s.eyes(True, True)
    s.snap(("yaw", 270, 6))
    yield from s.wait(2.8)
    s.rec(True, "court")
    s.soft = .7
    yield from s.wait(8.2, [(.5, ("spin", 48, 13)), (7.4, ("yaw", 270, -2))])
    s.soft = .42
    s.eyes(False)
    yield from s.go(route("court"), RUN, [(0, ("fwd", 0, -6))], until=30)
    s.rec(False)
    yield from begin(s, "court2", "court2", ("fwd", 0, -6), 2)
    yield from s.go(route("court2"), RUN, [(20, ("fwd", 30, 4)), (30, ("fwd", -30, 4))], until=40)
    s.rec(False)


def plaza(s):
    yield from begin(s, "plaza", "plaza", ("fwd", 0, -4))
    yield from s.go(route("plaza"), RUN, [(8, ("fwd", 60, 2)), (24, ("fwd", 0, -4))], until=44)
    s.rec(False)


def south(s):
    yield from begin(s, "south", "south", ("fwd", 0, -5), 3.5)
    yield from s.go(route("south"), SPRINT, [(8, ("fwd", 30, 2)), (26, ("fwd", 0, -5)), (52, ("fwd", 0, -8))])
    s.soft = .9
    s.arm_to = 520
    yield from s.wait(6.5, [(0, ("yaw", 60, 0)), (1.2, ("yaw", 5, 5))])
    s.soft = .42
    s.arm_to = 400
    s.rec(False)


ALL = ["gate", "dock", "g3", "wenyuan", "lotus", "history", "shops", "shops2", "canteen", "gym", "wenchang", "night", "river", "swim", "ashore", "tech", "seasons", "four", "hall", "court", "plaza", "south", "close"]


def go(name="a", names=None):
    R.clear()

    def play(s):
        t, y = s.env.get_editor_property("TimeIdx"), s.env.get_editor_property("SeasonIdx")
        print("FILM", name, "开头的时段季节", t, y, [round(v, 2) for v in s.pos()])
        for n in names or ALL:
            s.sky(1, y if n not in ("seasons", "four") else None)
            yield from globals()[n](s)
            s.sky(1, y)
    film.start(play, name)
