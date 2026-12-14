#!/bin/bash
# 在 buggy 构建上采集首请求的 torch_npu profile（用于验证 host/device 时间线）
W=/a3_inference/itask/workdir/gch02599191/glm52ds
source "$W/00_common.sh"
kill_all; cd "$W"; rm -rf kernel_meta* prof; mkdir -p prof
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export TASK_QUEUE_ENABLE=1
export VLLM_TORCH_PROFILER_DIR="$W/prof"
vllm serve "$MODEL" --max_model_len 16384 --max-num-seqs 1 --tensor-parallel-size 8 \
  --enable-expert-parallel --quantization ascend --enforce-eager \
  --additional-config "{\"enable_dsa_cp\":true, \"enable_sparse_sfa_c8\": true}" > "$W/serve_prof.log" 2>&1 &
wait_ready "$W/serve_prof.log" 2400 || exit 1
echo "profiler_enabled_lines=$(grep -c 'Torch profiling enabled' "$W/serve_prof.log")"
curl -s --max-time 60 -X POST http://127.0.0.1:8000/start_profile; echo " <- start_profile"
sleep 2
curl_once req1
curl -s --max-time 180 -X POST http://127.0.0.1:8000/stop_profile; echo " <- stop_profile"
sleep 20
ls -la "$W/prof" | head -12
kill_all
echo PROF_DONE
