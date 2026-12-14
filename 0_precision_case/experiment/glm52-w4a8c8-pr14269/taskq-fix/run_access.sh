#!/bin/bash
# 用 ACCESS 事件直接取证：谁 WRITE / 谁 READ 了 tiling 地址（buggy 构建，首请求）
W=/a3_inference/itask/workdir/gch02599191/glm52ds
S=/vllm-workspace/vllm-ascend
export PATH=/usr/local/Ascend/cann-9.1.0/bin:$PATH
source "$W/00_common.sh"
LOG="$W/logs/access.out"
say() { echo "[$(date +%H:%M:%S)] $*" >> "$LOG"; }
kill_all; cd "$W"; rm -rf kernel_meta* ms_acc_req; mkdir -p ms_acc_req
cp -f "$W/tiling.h.orig" "$S/csrc/batch_matmul_transpose/op_host/batch_matmul_transpose.h"
python3 "$W/patch_ptrprobe.py" >> "$LOG" 2>&1
cp -f "$W/variants/adapter_v2_final.h" "$S/csrc/batch_matmul_transpose/batch_matmul_transpose_torch_adpt.h"
bash "$W/build_deploy.sh" >> "$LOG" 2>&1
msmemscope --level=0 --events=alloc,free,launch,access --device=npu:0 \
  --output="$W/ms_acc_req" --data-format=csv bash "$W/serve_under_ms.sh" > "$W/serve_acc.log" 2>&1 &
wait_ready "$W/serve_acc.log" 2400 && curl_once req1 >> "$LOG" 2>&1
sleep 10; kill_all
F=$(find "$W/ms_acc_req" -name "memscope_dump*.csv" | head -1)
say "dump=$F rows=$( [ -n "$F" ] && wc -l < "$F" )"
say "ACCESS 行数=$( [ -n "$F" ] && awk -F, '$2=="ACCESS"' "$F" | wc -l )"
say "tiling base: $(grep -o 'tiling_base=0x[0-9a-f]*' "$W/serve_acc.log" | head -1)"
echo ACCESS_DONE >> "$LOG"
