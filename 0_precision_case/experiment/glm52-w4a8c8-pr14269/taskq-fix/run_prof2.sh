#!/bin/bash
# kernel 级 launch 时间线（host 提交时刻 + 设备执行时刻），buggy 构建，首请求
W=/a3_inference/itask/workdir/gch02599191/glm52ds
export PATH=/usr/local/Ascend/cann-9.1.0/bin:$PATH
source "$W/00_common.sh"
kill_all; cd "$W"; rm -rf kernel_meta* ms_prof; mkdir -p ms_prof
msmemscope --level=1 --events=launch --device=npu:0 --output="$W/ms_prof" --data-format=csv \
  bash "$W/serve_under_ms.sh" > "$W/serve_prof2.log" 2>&1 &
wait_ready "$W/serve_prof2.log" 2400 || exit 1
curl_once req1
sleep 10
kill_all
ls -la "$W/ms_prof" | head -6
echo PROF2_DONE
