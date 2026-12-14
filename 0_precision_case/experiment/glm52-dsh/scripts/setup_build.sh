#!/bin/bash
# 在新容器里配置 cmake 构建目录 build_fix（只用于重编 vllm_ascend_C 扩展）
set -e
S=/vllm-workspace/vllm-ascend
cd "$S"
if [ ! -f build_fix/CMakeCache.txt ]; then
  TORCH_NPU_DIR="$(python3 -c 'import torch_npu,os;print(os.path.dirname(torch_npu.__file__))')"
  PY_INC="$(python3 -c 'import sysconfig;print(sysconfig.get_paths()["include"])')"
  PYBIND_DIR="$(python3 -m pybind11 --cmakedir)"
  cmake -S . -B build_fix \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=1 \
    -DASCEND_HOME_PATH=/usr/local/Ascend/cann-9.1.0 \
    -DSOC_VERSION=ascend910_9391 \
    -DPYTHON_EXECUTABLE="$(command -v python3)" \
    -DPYTHON_INCLUDE_PATH="$PY_INC" \
    -Dpybind11_DIR="$PYBIND_DIR" \
    -DTORCH_NPU_PATH="$TORCH_NPU_DIR" > /tmp/cmake_cfg.log 2>&1 || { tail -30 /tmp/cmake_cfg.log; exit 1; }
  echo "[setup_build] configured (torch_npu=$TORCH_NPU_DIR)"
else
  echo "[setup_build] already configured"
fi
# 链接需要的预编译 kernel 库
if [ ! -f build_fix/lib/libvllm_ascend_kernels.so ]; then
  mkdir -p build_fix/lib
  K=$(find "$S" -name "libvllm_ascend_kernels.so" | head -1)
  [ -n "$K" ] && cp -f "$K" build_fix/lib/ && echo "[setup_build] kernels lib <- $K"
fi
# 首次需要全量构建一次（否则后续增量链接会缺 .o）
if [ ! -f build_fix/vllm_ascend_C.cpython-312-aarch64-linux-gnu.so ]; then
  cmake --build build_fix -j 16 --target vllm_ascend_C > /tmp/full_build.log 2>&1 || { tail -20 /tmp/full_build.log; exit 1; }
  echo "[setup_build] full build done"
fi
