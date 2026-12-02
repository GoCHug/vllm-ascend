#!/bin/bash
# 编译 platform_probe
#
# 两个坑（都踩过）：
#   1. platform_ascendc::PlatformAscendC::GetCoreMemSize 的符号不在 libplatform.so 里，
#      而在静态库 libtiling_api.a 中 —— 只链 -lplatform 会 undefined reference。
#   2. libtiling_api.a 还依赖 libunified_dlog（CheckLogLevel），要显式补 -lunified_dlog。
set -e

CANN=${CANN_ROOT:-/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux}
DRIVER_LIB=${DRIVER_LIB:-/usr/local/Ascend/ascend-toolkit/latest/lib64}
cd "$(dirname "$0")"

g++ -std=c++17 -O2 platform_probe.cpp -o platform_probe \
    -I"$CANN/asc/include/tiling" \
    -I"$CANN/include" \
    "$CANN/lib64/libtiling_api.a" \
    -L"$CANN/lib64" -L"$DRIVER_LIB" \
    -lplatform -lunified_dlog -lascendcl -ldl -lpthread

echo "[build] ok -> $(pwd)/platform_probe"