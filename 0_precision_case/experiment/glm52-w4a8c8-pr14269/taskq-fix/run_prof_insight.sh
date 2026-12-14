#!/bin/bash
# 采一份 MindStudio Insight 可直接打开的 profiling（buggy 构建），并打包到 $W/prof_pack
W=/a3_inference/itask/workdir/gch02599191/glm52ds
S=/vllm-workspace/vllm-ascend
export PATH=/usr/local/Ascend/cann-9.1.0/bin:$PATH
source "$W/00_common.sh"
LOG="$W/logs/prof_insight.out"
say() { echo "[$(date +%H:%M:%S)] $*" >> "$LOG"; }

kill_all; cd "$W"; rm -rf prof_live prof_pack kernel_meta*; mkdir -p prof_live prof_pack
cp -f "$W/tiling.h.orig" "$S/csrc/batch_matmul_transpose/op_host/batch_matmul_transpose.h"
bash "$W/build_deploy.sh" >> "$LOG" 2>&1
say "deploy done"

export VLLM_ASCEND_ENABLE_FLASHCOMM1=1 TASK_QUEUE_ENABLE=1
vllm serve "$MODEL" --max_model_len 16384 --max-num-seqs 1 --tensor-parallel-size 8 \
  --enable-expert-parallel --quantization ascend --enforce-eager \
  --additional-config "{\"enable_dsa_cp\":true, \"enable_sparse_sfa_c8\": true}" \
  --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$W/prof_live\",\"torch_profiler_with_stack\":true}" \
  > "$W/serve_prof_live.log" 2>&1 &
wait_ready "$W/serve_prof_live.log" 2400 || { say "READY TIMEOUT"; exit 1; }
say "ready"
curl -s -o /dev/null -w "start_profile=%{http_code}\n" --max-time 60 -X POST http://127.0.0.1:8000/start_profile >> "$LOG"
sleep 3
curl_once req1 >> "$LOG" 2>&1
sleep 5
curl -s -o /dev/null -w "stop_profile=%{http_code}\n" --max-time 240 -X POST http://127.0.0.1:8000/stop_profile >> "$LOG"
sleep 30
kill_all
say "collected; dirs:"; ls "$W/prof_live" >> "$LOG" 2>&1

# 导出（每个 rank 一次）
for R in "$W"/prof_live/*_ascend_pt; do
  P=$(ls -d "$R"/PROF_* 2>/dev/null | head -1)
  [ -n "$P" ] && msprof --export=on --output="$P" >> "$LOG" 2>&1
done
say "export done"
# 打包：rank0 的 PROF 目录 + 全部 rank 的 mindstudio_profiler_output
R0=$(ls -d "$W"/prof_live/*_ascend_pt | head -1)
P0=$(ls -d "$R0"/PROF_* | head -1)
tar czf "$W/prof_pack/rank0_PROF.tar.gz" -C "$(dirname "$P0")" "$(basename "$P0")" 2>>"$LOG"
tar czf "$W/prof_pack/all_ranks_export.tar.gz" -C "$W/prof_live" $(cd "$W/prof_live" && ls -d *_ascend_pt/*/mindstudio_profiler_output 2>/dev/null) 2>>"$LOG"
ls -lh "$W/prof_pack" >> "$LOG" 2>&1
say "PROF_INSIGHT_DONE"
