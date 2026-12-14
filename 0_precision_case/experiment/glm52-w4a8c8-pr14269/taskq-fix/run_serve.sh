#!/bin/bash
# 用法: bash run_serve.sh <logfile> [额外 export 语句...]
# 最小复现配置（min18）+ TASK_QUEUE_ENABLE=1 基线
set -x
source "$(dirname "$0")/00_common.sh"
LOG="$1"; shift

export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-1}
# 允许调用方覆盖环境变量
for kv in "$@"; do export "$kv"; done

vllm serve "$MODEL" \
    --max_model_len 16384 \
    --max-num-seqs 1 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --quantization ascend \
    --enforce-eager \
    --additional-config "{\"enable_dsa_cp\":true, \"enable_sparse_sfa_c8\": true}" \
    > "$LOG" 2>&1 &
echo "serve pid=$!"