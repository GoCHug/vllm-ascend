#!/bin/bash
# A/B 交替测量：方案A(aclrtMalloc) vs 原始(buggy)，各两轮，抵消系统漂移
W=/a3_inference/itask/workdir/gch02599191/glm52ds
S=/vllm-workspace/vllm-ascend
source "$W/00_common.sh"
LOG="$W/logs/perfab.out"
say() { echo "[$(date +%H:%M:%S)] $*" >> "$LOG"; }
H="$S/csrc/batch_matmul_transpose/op_host/batch_matmul_transpose.h"

deploy_a() { cp -f "$W/tiling.h.orig" "$H"; python3 "$W/fix_tiling_malloc.py" >> "$LOG" 2>&1; bash "$W/build_deploy.sh" >> "$LOG" 2>&1; }
deploy_buggy() { cp -f "$W/tiling.h.orig" "$H"; bash "$W/build_deploy.sh" >> "$LOG" 2>&1; }
serve() {
  export VLLM_ASCEND_ENABLE_FLASHCOMM1=1 TASK_QUEUE_ENABLE=1
  vllm serve "$MODEL" --max_model_len 16384 --max-num-seqs 1 --tensor-parallel-size 8 \
    --enable-expert-parallel --quantization ascend --enforce-eager \
    --additional-config "{\"enable_dsa_cp\":true, \"enable_sparse_sfa_c8\": true}" > "$1" 2>&1 &
}
bench() {  # $1=tag $2=logfile
  if wait_ready "$2" 2400; then
    curl_once warmup1 >> "$LOG" 2>&1; curl_once warmup2 >> "$LOG" 2>&1
    python3 "$W/perf_bench.py" "$MODEL" "$1" >> "$LOG" 2>&1
  else
    say "READY TIMEOUT $1"
  fi
  kill_all
}

for round in 1 2; do
  say "=== A 轮$round"
  kill_all; deploy_a; cd "$W"; serve "$W/serve_pa_$round.log"; bench "A_r$round" "$W/serve_pa_$round.log"
  say "=== ORIG 轮$round"
  kill_all; deploy_buggy; cd "$W"; serve "$W/serve_pb_$round.log"; bench "ORIG_r$round" "$W/serve_pb_$round.log"
done
say "PERFAB_DONE"
