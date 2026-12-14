#!/bin/bash
# 用 --profiler-config 启用 /start_profile，采首请求 torch_npu profile（buggy 构建）
W=/a3_inference/itask/workdir/gch02599191/glm52ds
source "$W/00_common.sh"
kill_all; cd "$W"; rm -rf kernel_meta* prof3; mkdir -p prof3
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export TASK_QUEUE_ENABLE=1
vllm serve "$MODEL" --max_model_len 16384 --max-num-seqs 1 --tensor-parallel-size 8 \
  --enable-expert-parallel --quantization ascend --enforce-eager \
  --additional-config "{\"enable_dsa_cp\":true, \"enable_sparse_sfa_c8\": true}" \
  --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$W/prof3\",\"torch_profiler_with_stack\":true}" \
  > "$W/serve_prof3.log" 2>&1 &
wait_ready "$W/serve_prof3.log" 2400 || exit 1
echo "start_profile:"; curl -s -o /dev/null -w "%{http_code}\n" --max-time 60 -X POST http://127.0.0.1:8000/start_profile
sleep 2
curl_once req1
echo "stop_profile:"; curl -s -o /dev/null -w "%{http_code}\n" --max-time 180 -X POST http://127.0.0.1:8000/stop_profile
sleep 25
echo "=== 产出"; find "$W/prof3" -maxdepth 4 -type f | head -20
kill_all
echo PROF3_DONE
