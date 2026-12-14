#!/bin/bash
# 第4步工具C：torch profiler + msprof export（设备 kernel 时间线）
W=/a3_inference/itask/workdir/glm52dsh
export PATH=/usr/local/Ascend/cann-9.1.0/bin:$PATH
source "$W/00_common.sh"
TAG=${1:-prof}
DIR="$W/prof_$TAG"
kill_all; cd "$W"; rm -rf kernel_meta* "$DIR"; mkdir -p "$DIR"
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1 TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-1}
vllm serve "$MODEL" --max_model_len 16384 --max-num-seqs 1 --tensor-parallel-size 8 \
  --enable-expert-parallel --quantization ascend --enforce-eager \
  --additional-config "{\"enable_dsa_cp\":true, \"enable_sparse_sfa_c8\": true}" \
  --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$DIR\",\"torch_profiler_with_stack\":false,\"torch_profiler_with_memory\":true}" \
  > "$W/serve_$TAG.log" 2>&1 &
wait_ready "$W/serve_$TAG.log" 2400 || { echo "READY FAIL"; exit 1; }
curl -s -o /dev/null -w "start_profile=%{http_code}\n" --max-time 60 -X POST http://127.0.0.1:8000/start_profile
sleep 2
curl_once req1 | tee -a "$W/logs/$TAG.out"
sleep 3
curl -s -o /dev/null -w "stop_profile=%{http_code}\n" --max-time 240 -X POST http://127.0.0.1:8000/stop_profile
sleep 20
kill_all
for P in $(find "$DIR" -maxdepth 2 -type d -name "PROF_*" | head -8); do msprof --export=on --output="$P" > /dev/null 2>&1; done
echo "prof dirs: $(find "$DIR" -maxdepth 2 -type d -name 'PROF_*' | wc -l)" | tee -a "$W/logs/$TAG.out"
