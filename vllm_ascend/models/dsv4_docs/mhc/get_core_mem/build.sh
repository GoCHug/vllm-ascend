#!/bin/bash
# 编译 platform_probe：先加载 CANN 环境，再按 ASCEND_HOME_PATH 拼头文件/库路径
set -e

source "${CANN_ENV:-/usr/local/Ascend/cann/set_env.sh}"

ROOT=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}
CANN="$ROOT/$(uname -m)-linux"
cd "$(dirname "$0")"

g++ -std=c++17 -O2 platform_probe.cpp -o platform_probe \
    -I"$CANN/asc/include/tiling" \
    -I"$CANN/include" \
    "$CANN/lib64/libtiling_api.a" \
    -L"$CANN/lib64" -L"$ROOT/lib64" \
    -lplatform -lunified_dlog -lascendcl -ldl -lpthread

echo "[build] ok -> $(pwd)/platform_probe"
