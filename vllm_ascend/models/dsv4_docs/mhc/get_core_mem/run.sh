#!/bin/bash
# 运行探针：加载 CANN 环境（补齐 LD_LIBRARY_PATH），没有二进制就先编译
set -e

source "${CANN_ENV:-/usr/local/Ascend/cann/set_env.sh}"

cd "$(dirname "$0")"

[ -x ./platform_probe ] || ./build.sh
./platform_probe
