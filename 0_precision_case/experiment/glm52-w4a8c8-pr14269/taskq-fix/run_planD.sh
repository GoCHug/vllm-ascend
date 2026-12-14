#!/bin/bash
# 方案 D（每次 at::empty + aclrtMemcpyAsync）：正确性 1 轮 + 性能 2 轮
W=/a3_inference/itask/workdir/gch02599191/glm52ds
S=/vllm-workspace/vllm-ascend
source "$W/00_common.sh"
LOG="$W/logs/planD.out"
H="$S/csrc/batch_matmul_transpose/op_host/batch_matmul_transpose.h"
A="$S/csrc/batch_matmul_transpose/batch_matmul_transpose_torch_adpt.h"
say() { echo "[$(date +%H:%M:%S)] $*" >> "$LOG"; }
kill_all; cd "$W"
cp -f "$W/tiling.h.orig" "$H"; python3 "$W/fix_tiling_asynccopy.py" >> "$LOG" 2>&1
cp -f "$W/variants/adapter_v2_final.h" "$A"
bash "$W/build_deploy.sh" >> "$LOG" 2>&1
say "deployed D: $(md5sum $S/vllm_ascend/vllm_ascend_C*.so | cut -c1-32)"
bash "$W/run_cold_round.sh" planD_r1 >> "$LOG" 2>&1
say "正确性 r1 完成"
for r in 1 2; do
  kill_all; cd "$W"; rm -rf kernel_meta*
  export VLLM_ASCEND_ENABLE_FLASHCOMM1=1 TASK_QUEUE_ENABLE=1
  vllm serve "$MODEL" --max_model_len 16384 --max-num-seqs 1 --tensor-parallel-size 8 \
    --enable-expert-parallel --quantization ascend --enforce-eager \
    --additional-config "{\"enable_dsa_cp\":true, \"enable_sparse_sfa_c8\": true}" > "$W/serve_pd_$r.log" 2>&1 &
  if wait_ready "$W/serve_pd_$r.log" 2400; then
    curl_once warmup1 >> "$LOG" 2>&1; curl_once warmup2 >> "$LOG" 2>&1
    python3 "$W/perf_bench.py" "$MODEL" "D_r$r" >> "$LOG" 2>&1
  else say "READY TIMEOUT D_r$r"; fi
done
kill_all
echo PLAND_DONE >> "$LOG"
