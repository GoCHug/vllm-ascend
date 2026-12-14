#!/bin/bash
# A: 方案C vs 原始 交替性能测量（各两轮）
# B: 方案C 构建下的两点校验（机制取证：AT_CALL / AT_LAUNCH 都应为 ok=1）
W=/a3_inference/itask/workdir/gch02599191/glm52ds
S=/vllm-workspace/vllm-ascend
source "$W/00_common.sh"
LOG="$W/logs/phase_ab.out"
H="$S/csrc/batch_matmul_transpose/op_host/batch_matmul_transpose.h"
A="$S/csrc/batch_matmul_transpose/batch_matmul_transpose_torch_adpt.h"
say() { echo "[$(date +%H:%M:%S)] $*" >> "$LOG"; }

deploy_c()      { cp -f "$W/tiling.h.orig" "$H"; python3 "$W/fix_tiling_streamordered.py" >> "$LOG" 2>&1; cp -f "$W/variants/adapter_v2_final.h" "$A"; bash "$W/build_deploy.sh" >> "$LOG" 2>&1; }
deploy_buggy()  { cp -f "$W/tiling.h.orig" "$H"; cp -f "$W/variants/adapter_v2_final.h" "$A"; bash "$W/build_deploy.sh" >> "$LOG" 2>&1; }
deploy_c_2p()   { cp -f "$W/tiling.h.orig" "$H"; python3 "$W/fix_tiling_streamordered.py" >> "$LOG" 2>&1; cp -f "$W/variants/adapter_2point.h" "$A"; bash "$W/build_deploy.sh" >> "$LOG" 2>&1; }
serve() {
  export VLLM_ASCEND_ENABLE_FLASHCOMM1=1 TASK_QUEUE_ENABLE=1
  vllm serve "$MODEL" --max_model_len 16384 --max-num-seqs 1 --tensor-parallel-size 8 \
    --enable-expert-parallel --quantization ascend --enforce-eager \
    --additional-config "{\"enable_dsa_cp\":true, \"enable_sparse_sfa_c8\": true}" > "$1" 2>&1 &
}
bench() {
  if wait_ready "$2" 2400; then
    curl_once warmup1 >> "$LOG" 2>&1; curl_once warmup2 >> "$LOG" 2>&1
    python3 "$W/perf_bench.py" "$MODEL" "$1" >> "$LOG" 2>&1
  else say "READY TIMEOUT $1"; fi
  kill_all
}

for r in 1 2; do
  say "=== C 轮$r";  kill_all; deploy_c;     cd "$W"; serve "$W/serve_pc_$r.log"; bench "C_r$r"    "$W/serve_pc_$r.log"
  say "=== ORIG 轮$r"; kill_all; deploy_buggy; cd "$W"; serve "$W/serve_po_$r.log"; bench "ORIG_r$r" "$W/serve_po_$r.log"
done
say "PHASE_A_DONE"

say "=== B 方案C + 两点校验"
kill_all; deploy_c_2p; cd "$W"; rm -rf kernel_meta*; serve "$W/serve_c2p.log"
if wait_ready "$W/serve_c2p.log" 2400; then
  curl_once req1 >> "$LOG" 2>&1
  grep -E "BMT_2P" "$W/serve_c2p.log" | head -8 >> "$LOG" 2>&1
fi
kill_all
say "PHASE_B_DONE"
echo AB_DONE >> "$LOG"
