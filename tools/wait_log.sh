#!/bin/bash
# 等编辑器里的脚本打印出某个记号，然后只列出这段输出。用法：bash tools/wait_log.sh 记号 [最多秒数]
L="$(dirname "$0")/../Campus/Saved/Logs/Campus.log"; T=${2:-100}
for i in $(seq 1 $((T/2))); do grep -a -q "LogPython: BEGIN $1" "$L" && awk "/LogPython: BEGIN $1/{f=NR} END{exit !f}" "$L" && awk -v m="$1" 'index($0,"LogPython: BEGIN " m){buf="";on=1} on{buf=buf $0 "\n"} END{printf "%s",buf}' "$L" | grep -a -q -E "LogPython: (END $1|Error)|Traceback" && break; sleep 2; done
awk -v m="$1" 'index($0,"LogPython: BEGIN " m){buf="";on=1} on{buf=buf $0 "\n"} END{printf "%s",buf}' "$L" | grep -a -E "LogPython|Error:" | sed -E 's/^\[[^]]*\]\[[^]]*\]//' | cut -c1-${3:-300} | tail -${4:-60}
