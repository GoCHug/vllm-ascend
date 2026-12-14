#!/bin/bash
# 第4步工具B：msmemscope 采集（alloc/free/launch/access + kernel 级时间线）
W=/a3_inference/itask/workdir/glm52dsh
export PATH=/usr/local/Ascend/cann-9.1.0/bin:$PATH
source "$W/00_common.sh"
TAG=${1:-ms}
kill_all; cd "$W"; rm -rf kernel_meta* ms_$TAG; mkdir -p ms_$TAG
msmemscope --level=0 --events=alloc,free,launch,access --device=npu:0 \
  --output="$W/ms_$TAG" --data-format=csv bash "$W/run_serve.sh" "$W/serve_$TAG.log" > "$W/logs/ms_$TAG.meta" 2>&1 &
wait_ready "$W/serve_$TAG.log" 2400 || { echo "READY FAIL"; exit 1; }
curl_once req1 | tee -a "$W/logs/ms_$TAG.out"
sleep 10
kill_all
F=$(find "$W/ms_$TAG" -name "memscope_dump*.csv" | head -1)
echo "dump=$F rows=$( [ -n "$F" ] && wc -l < "$F" )" | tee -a "$W/logs/ms_$TAG.out"
