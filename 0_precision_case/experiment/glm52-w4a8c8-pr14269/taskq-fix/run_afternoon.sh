#!/bin/bash
# 下午流水线：①方案C 的修复机制取证 ②性能对比 ③稳定性补轮
W=/a3_inference/itask/workdir/gch02599191/glm52ds
S=/vllm-workspace/vllm-ascend
export PATH=/usr/local/Ascend/cann-9.1.0/bin:$PATH
source "$W/00_common.sh"
LOG="$W/logs/afternoon.out"
say() { echo "[$(date +%H:%M:%S)] $*" >> "$LOG"; }

deploy_c() {
  cp -f "$W/tiling.h.orig" "$S/csrc/batch_matmul_transpose/op_host/batch_matmul_transpose.h"
  python3 "$W/fix_tiling_streamordered.py" >> "$LOG" 2>&1
  bash "$W/build_deploy.sh" >> "$LOG" 2>&1
}
deploy_buggy() {
  cp -f "$W/tiling.h.orig" "$S/csrc/batch_matmul_transpose/op_host/batch_matmul_transpose.h"
  bash "$W/build_deploy.sh" >> "$LOG" 2>&1
}
serve() {  # $1 = logfile
  export VLLM_ASCEND_ENABLE_FLASHCOMM1=1 TASK_QUEUE_ENABLE=1
  vllm serve "$MODEL" --max_model_len 16384 --max-num-seqs 1 --tensor-parallel-size 8 \
    --enable-expert-parallel --quantization ascend --enforce-eager \
    --additional-config "{\"enable_dsa_cp\":true, \"enable_sparse_sfa_c8\": true}" > "$1" 2>&1 &
}

say "=== PHASE1 方案C 修复机制取证（msmemscope kernel 级）"
kill_all; cd "$W"; rm -rf ms_fix; mkdir -p ms_fix
deploy_c
msmemscope --level=1 --events=launch --device=npu:0 --output="$W/ms_fix" --data-format=csv \
  bash "$W/serve_under_ms.sh" > "$W/serve_fix_ms.log" 2>&1 &
wait_ready "$W/serve_fix_ms.log" 2400 && curl_once fixreq >> "$LOG" 2>&1
sleep 10; kill_all; say "PHASE1 done"

say "=== PHASE2 性能：方案C"
kill_all; cd "$W"; serve "$W/serve_perf_c.log"
if wait_ready "$W/serve_perf_c.log" 2400; then
  curl_once warmup1 >> "$LOG" 2>&1; curl_once warmup2 >> "$LOG" 2>&1
  python3 "$W/perf_bench.py" "$MODEL" C >> "$LOG" 2>&1
fi
kill_all; say "PHASE2 done"

say "=== PHASE3 性能：原始（buggy）"
kill_all; deploy_buggy; cd "$W"; serve "$W/serve_perf_b.log"
if wait_ready "$W/serve_perf_b.log" 2400; then
  curl_once warmup1 >> "$LOG" 2>&1; curl_once warmup2 >> "$LOG" 2>&1
  python3 "$W/perf_bench.py" "$MODEL" ORIG >> "$LOG" 2>&1
fi
kill_all; say "PHASE3 done"

say "=== PHASE4 稳定性：方案C 补 5 轮"
kill_all; deploy_c
for i in 5 6 7 8 9; do bash "$W/run_cold_round.sh" planC_r$i >> "$LOG" 2>&1; done
say "PHASE4 done"
echo AFTERNOON_DONE >> "$LOG"
