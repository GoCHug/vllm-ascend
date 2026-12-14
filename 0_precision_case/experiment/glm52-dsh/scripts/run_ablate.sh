#!/bin/bash
# 消融：分别关掉三个特性之一，看是否仍复现（未修复构建）
W=/a3_inference/itask/workdir/glm52dsh
source "$W/00_common.sh"
LOG="$W/logs/ablate.out"
say() { echo "[$(date +%H:%M:%S)] $*" >> "$LOG"; }
round() {  # $1=tag $2=ADD_CFG $3...=exports
  local tag=$1 cfg=$2; shift 2
  kill_all; cd "$W"; rm -rf kernel_meta*
  mkdir -p "$W/logs"
  local SLOG="$W/serve_$tag.log"
  ADD_CFG="$cfg" bash "$W/run_serve2.sh" "$SLOG" "$@" > "$W/logs/$tag.start" 2>&1
  wait_ready "$SLOG" 2400 || { echo "ROUND $tag: SERVE FAILED" >> "$LOG"; tail -5 "$SLOG" >> "$LOG"; kill_all; return 1; }
  local R1; R1=$(curl_once req1 2>&1 | sed 's/^\[req1\] //')
  echo "ROUND $tag: req1=$R1" >> "$LOG"
  echo "ROUND $tag: $(judge "$R1")" >> "$LOG"
  kill_all
}
cd /vllm-workspace/vllm-ascend
git checkout -- csrc/batch_matmul_transpose/op_host/batch_matmul_transpose.h
bash "$W/build_deploy.sh" >> "$LOG" 2>&1
say "=== 基线（三特性全开）"
round abl_all '{"enable_dsa_cp":true, "enable_sparse_sfa_c8": true}' VLLM_ASCEND_ENABLE_FLASHCOMM1=1
say "=== 关 c8（dsa_cp+FC1 开）"
round abl_noc8 '{"enable_dsa_cp":true, "enable_sparse_sfa_c8": false}' VLLM_ASCEND_ENABLE_FLASHCOMM1=1
say "=== 关 dsa_cp（c8+FC1 开）"
round abl_nocp '{"enable_dsa_cp":false, "enable_sparse_sfa_c8": true}' VLLM_ASCEND_ENABLE_FLASHCOMM1=1
say "=== 关 FC1（c8+dsa_cp 开）"
round abl_nofc '{"enable_dsa_cp":true, "enable_sparse_sfa_c8": true}' VLLM_ASCEND_ENABLE_FLASHCOMM1=0
say "ABLATE_DONE"
