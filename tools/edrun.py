"""在编辑器里跑一个脚本文件，出错也把错误打印到日志，方便外面用 wait_log.sh 等。用法：import edrun; await edrun.go("记号", "脚本路径")"""
import ast
import inspect
import traceback

import unreal


async def go(mark, path, **kw):
    print("BEGIN " + mark)
    try:
        src = open(path, encoding="utf-8").read()
        env = {"unreal": unreal, "__name__": "edrun_script", **kw}
        r = eval(compile(src, path, "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT), env)
        if inspect.iscoroutine(r):
            await r
    except BaseException as e:
        for x in traceback.format_exc().splitlines()[-14:]:
            print("  " + x)
    print("END " + mark)
