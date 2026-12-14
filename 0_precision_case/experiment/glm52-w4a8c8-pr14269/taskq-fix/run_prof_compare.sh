#!/bin/bash
# 采集两份 profiling（原始异常 / 方案A修复），开 memory 事件，导出 Insight 可读格式
W=/a3_inference/itask/workdir/gch02599191/glm52ds
S=/vllm-workspace/vllm-ascend
export PATH=/usr/local/Ascend/cann-9.1.0/bin:$PATH
source "$W/00_common.sh"
LOG="$W/logs/prof_cmp.out"
H="$S/csrc/batch_matmul_transpose/op_host/batch_matmul_transpose.h"
A="$S/csrc/batch_matmul_transpose/batch_matmul_transpose_torch_adpt.h"
say() { echo "[$(date +%H:%M:%S)] $*" >> "$LOG"; }

one() {  # $1=tag  $2=dir
  local tag="$1" dir="$2"
  rm -rf "$dir"; mkdir -p "$dir"
  export VLLM_ASCEND_ENABLE_FLASHCOMM1=1 TASK_QUEUE_ENABLE=1
  vllm serve "$MODEL" --max_model_len 16384 --max-num-seqs 1 --tensor-parallel-size 8 \
    --enable-expert-parallel --quantization ascend --enforce-eager \
    --additional-config "{\"enable_dsa_cp\":true, \"enable_sparse_sfa_c8\": true}" \
    --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$dir\",\"torch_profiler_with_stack\":false,\"torch_profiler_with_memory\":true}" \
    > "$W/serve_pc_$tag.log" 2>&1 &
  if ! wait_ready "$W/serve_pc_$tag.log" 2400; then say "READY TIMEOUT $tag"; return 1; fi
  curl -s -o /dev/null -w "start_profile=%{http_code}\n" --max-time 60 -X POST http://127.0.0.1:8000/start_profile >> "$LOG"
  sleep 2
  curl_once "req1_$tag" >> "$LOG" 2>&1
  sleep 3
  curl -s -o /dev/null -w "stop_profile=%{http_code}\n" --max-time 240 -X POST http://127.0.0.1:8000/stop_profile >> "$LOG"
  sleep 25
  kill_all
  # 导出 Insight 可读格式（每个 rank 的 PROF_* 目录）
  local n=0
  for P in $(find "$dir" -maxdepth 2 -type d -name "PROF_*" | head -8); do
    msprof --export=on --output="$P" >> "$LOG" 2>&1 && n=$((n+1))
  done
  say "$tag exported_prof_dirs=$n size=$(du -sh $dir | cut -f1)"
}

say "=== 原始异常场景"
kill_all; cd "$W"; rm -rf kernel_meta*
cp -f "$W/tiling.h.orig" "$H"; cp -f "$W/variants/adapter_v2_final.h" "$A"
bash "$W/build_deploy.sh" >> "$LOG" 2>&1
one buggy "$W/prof_buggy"

say "=== 方案A（aclrtMalloc）"
kill_all; cd "$W"; rm -rf kernel_meta*
cp -f "$W/tiling.h.orig" "$H"; python3 "$W/fix_tiling_malloc.py" >> "$LOG" 2>&1
cp -f "$W/variants/adapter_v2_final.h" "$A"
bash "$W/build_deploy.sh" >> "$LOG" 2>&1
one fixedA "$W/prof_fixedA"

say "=== 打包"
cd "$W"
tar -czf prof_buggy_rank1.tar.gz --exclude='*_tp[0234567]_*' prof_buggy 2>/dev/null || tar -czf prof_buggy_rank1.tar.gz prof_buggy
tar -czf prof_fixedA_rank1.tar.gz --exclude='*_tp[0234567]_*' prof_fixedA 2>/dev/null || tar -czf prof_fixedA_rank1.tar.gz prof_fixedA
ls -lh prof_buggy_rank1.tar.gz prof_fixedA_rank1.tar.gz >> "$LOG" 2>&1
echo PROFCMP_DONE >> "$LOG"
