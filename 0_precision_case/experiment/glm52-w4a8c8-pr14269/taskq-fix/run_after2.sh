#!/bin/bash
# 等 afternoon 流水线结束后：用 op 级 trace 取证"方案C 的 tiling 拷贝排在 SFA 与 bmm 之间"
W=/a3_inference/itask/workdir/gch02599191/glm52ds
S=/vllm-workspace/vllm-ascend
export PATH=/usr/local/Ascend/cann-9.1.0/bin:$PATH
source "$W/00_common.sh"
LOG="$W/logs/after2.out"
say() { echo "[$(date +%H:%M:%S)] $*" >> "$LOG"; }

for i in $(seq 1 240); do
  grep -q AFTERNOON_DONE "$W/logs/afternoon.out" 2>/dev/null && break
  sleep 30
done
say "=== AFTER2 开始（op 级 trace，方案C 构建）"
kill_all; cd "$W"; rm -rf ms_fixop; mkdir -p ms_fixop
msmemscope --level=0 --events=launch --device=npu:0 --output="$W/ms_fixop" --data-format=csv \
  bash "$W/serve_under_ms.sh" > "$W/serve_fixop.log" 2>&1 &
wait_ready "$W/serve_fixop.log" 2400 && curl_once fixopreq >> "$LOG" 2>&1
sleep 10; kill_all
say "AFTER2_DONE"
