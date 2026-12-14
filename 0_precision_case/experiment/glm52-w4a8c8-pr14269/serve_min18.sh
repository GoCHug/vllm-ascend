#!/bin/bash
# min18 最小复现配置；TASK_QUEUE_ENABLE 默认 1（镜像默认）
LOG=${1:-glm_base.log}
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-1}
vllm serve /home/admin/model-csi/models/modelhub_63200010_glm-5-2-w4a8c8-135400046_20260720103657/model \
    --max_model_len 16384 \
    --max-num-seqs 1 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --quantization ascend \
    --enforce-eager \
    --additional-config "{\"enable_dsa_cp\":true, \"enable_sparse_sfa_c8\": true}" > "./${LOG}" 2>&1 &
