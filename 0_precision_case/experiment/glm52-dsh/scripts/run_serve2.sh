#!/bin/bash
# 同 run_serve.sh，但 additional-config 可由 ADD_CFG 覆盖（用于消融实验）
source "$(dirname "$0")/00_common.sh"
LOG="$1"; shift
export VLLM_ASCEND_ENABLE_FLASHCOMM1=${VLLM_ASCEND_ENABLE_FLASHCOMM1:-1}
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-1}
for kv in "$@"; do export "$kv"; done
ADD_CFG=${ADD_CFG:-'{"enable_dsa_cp":true, "enable_sparse_sfa_c8": true}'}
vllm serve "$MODEL" \
    --max_model_len 16384 --max-num-seqs 1 --tensor-parallel-size 8 \
    --enable-expert-parallel --quantization ascend --enforce-eager \
    --additional-config "$ADD_CFG" > "$LOG" 2>&1 &
echo "serve pid=$! ADD_CFG=$ADD_CFG FLASHCOMM1=$VLLM_ASCEND_ENABLE_FLASHCOMM1"
