#!/bin/bash
# 供 msprof --application 使用：起服务 → 等就绪 → 发一次请求 → 停服务 → 退出（让 msprof 收尾）
W=/a3_inference/itask/workdir/gch02599191/glm52ds
source "$W/00_common.sh"
cd "$W"; rm -rf kernel_meta*
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1 TASK_QUEUE_ENABLE=1
vllm serve "$MODEL" --max_model_len 16384 --max-num-seqs 1 --tensor-parallel-size 8 \
  --enable-expert-parallel --quantization ascend --enforce-eager \
  --additional-config "{\"enable_dsa_cp\":true, \"enable_sparse_sfa_c8\": true}" \
  > "$W/serve_msprof.log" 2>&1 &
wait_ready "$W/serve_msprof.log" 2400 || { kill_all; exit 1; }
curl_once req1 > "$W/logs/msprof_req.out" 2>&1
sleep 5
kill_all
sleep 8
exit 0
