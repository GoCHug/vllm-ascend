#!/bin/bash
# 试验 mssanitizer -t racecheck（只针对我们的 kernel，减少开销）
W=/a3_inference/itask/workdir/gch02599191/glm52ds
export PATH=/usr/local/Ascend/cann-9.1.0/bin:$PATH
source "$W/00_common.sh"
LOG="$W/logs/racecheck.out"
say() { echo "[$(date +%H:%M:%S)] $*" >> "$LOG"; }
kill_all; cd "$W"; rm -rf kernel_meta*
say "启动 racecheck（kernel=batch_matmul_transpose）"
mssanitizer -t racecheck --kernel-name=batch_matmul_transpose \
  bash "$W/serve_under_ms.sh" > "$W/serve_rc.log" 2>&1 &
wait_ready "$W/serve_rc.log" 2400 && curl_once req1 >> "$LOG" 2>&1
sleep 15; kill_all
say "=== racecheck 关键输出"
grep -cE "racecheck is not supported" "$W/serve_rc.log" >> "$LOG" 2>&1
grep -E "racecheck|No error|ERROR|RACE" "$W/serve_rc.log" | head -12 >> "$LOG" 2>&1
echo RC_DONE >> "$LOG"
