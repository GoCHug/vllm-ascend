#!/bin/bash
# 采 TASK_QUEUE_ENABLE=0 的 profiling（未修复构建），用于和 TQ=1 对比
W=/a3_inference/itask/workdir/gch02599191/glm52ds
S=/vllm-workspace/vllm-ascend
export PATH=/usr/local/Ascend/cann-9.1.0/bin:$PATH
source "$W/00_common.sh"
LOG="$W/logs/prof_tq0.out"
H="$S/csrc/batch_matmul_transpose/op_host/batch_matmul_transpose.h"
A="$S/csrc/batch_matmul_transpose/batch_matmul_transpose_torch_adpt.h"
say() { echo "[$(date +%H:%M:%S)] $*" >> "$LOG"; }

kill_all; cd "$W"; rm -rf kernel_meta* prof_tq0; mkdir -p prof_tq0
cp -f "$W/tiling.h.orig" "$H"; cp -f "$W/variants/adapter_v2_final.h" "$A"
bash "$W/build_deploy.sh" >> "$LOG" 2>&1
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export TASK_QUEUE_ENABLE=0
vllm serve "$MODEL" --max_model_len 16384 --max-num-seqs 1 --tensor-parallel-size 8 \
  --enable-expert-parallel --quantization ascend --enforce-eager \
  --additional-config "{\"enable_dsa_cp\":true, \"enable_sparse_sfa_c8\": true}" \
  --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$W/prof_tq0\",\"torch_profiler_with_stack\":false,\"torch_profiler_with_memory\":true}" \
  > "$W/serve_tq0.log" 2>&1 &
wait_ready "$W/serve_tq0.log" 2400 || { say "READY TIMEOUT"; exit 1; }
say "TASK_QUEUE_ENABLE=$(grep -c . /dev/null)$TASK_QUEUE_ENABLE"
curl -s -o /dev/null -w "start_profile=%{http_code}\n" --max-time 60 -X POST http://127.0.0.1:8000/start_profile >> "$LOG"
sleep 2
T0=$(date +%s.%N); curl_once req1 >> "$LOG" 2>&1; T1=$(date +%s.%N)
say "首请求耗时=$(echo "$T1 - $T0" | bc)s"
sleep 3
curl -s -o /dev/null -w "stop_profile=%{http_code}\n" --max-time 240 -X POST http://127.0.0.1:8000/stop_profile >> "$LOG"
sleep 25
kill_all
for P in $(find "$W/prof_tq0" -maxdepth 2 -type d -name "PROF_*" | head -8); do msprof --export=on --output="$P" >> "$LOG" 2>&1; done
cd "$W"
tar -czf prof_tq0_rank1.tar.gz --exclude='*_tp[0234567]_*' prof_tq0 2>/dev/null || tar -czf prof_tq0_rank1.tar.gz prof_tq0
rm -f prof_tq0_rank1.tar.gz.part*
split -b 45m -d prof_tq0_rank1.tar.gz prof_tq0_rank1.tar.gz.part
ls -lh prof_tq0_rank1.tar.gz* | awk '{print $5, $9}' >> "$LOG" 2>&1
say "TQ0_DONE size=$(du -sh prof_tq0 | cut -f1)"
