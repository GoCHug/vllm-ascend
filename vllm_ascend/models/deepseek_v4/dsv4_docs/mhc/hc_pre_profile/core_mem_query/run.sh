#!/bin/bash
# 查 Ascend910_9382（A3）的片上存储：ini 规格 vs CANN 运行时可用量
set -e

CANN=${CANN_ROOT:-/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux}
DRIVER_LIB=${DRIVER_LIB:-/usr/local/Ascend/ascend-toolkit/latest/lib64}
export LD_LIBRARY_PATH="$CANN/lib64:$DRIVER_LIB:$LD_LIBRARY_PATH"
cd "$(dirname "$0")"

[ -x ./platform_probe ] || ./build.sh
./platform_probe