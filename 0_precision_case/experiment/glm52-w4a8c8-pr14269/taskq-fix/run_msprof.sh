#!/bin/bash
# 用 msprof 包住整个服务，采一份 Insight 原生的完整 profiling
W=/a3_inference/itask/workdir/gch02599191/glm52ds
export PATH=/usr/local/Ascend/cann-9.1.0/bin:$PATH
LOG="$W/logs/msprof_run.out"
say() { echo "[$(date +%H:%M:%S)] $*" >> "$LOG"; }
source "$W/00_common.sh"
kill_all; cd "$W"; rm -rf ms_out prof_ms; mkdir -p ms_out
say "start msprof"
msprof --application="bash $W/serve_curl_exit.sh" --output="$W/ms_out" \
       --task-time=on --runtime-api=on --ai-core=off --aicpu=off --msproftx=on \
       --sys-hardware-mem=off --sys-cpu-profiling=off --sys-profiling=off \
       --sys-io-profiling=off --sys-interconnection-profiling=off \
       > "$W/logs/msprof_stdout.log" 2>&1
say "msprof done rc=$?"
find "$W/ms_out" -maxdepth 2 -type d | head -10 >> "$LOG"
say "MSPROF_DONE"
