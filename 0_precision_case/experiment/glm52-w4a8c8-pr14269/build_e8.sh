#!/bin/bash
# E8: 重编 vllm_ascend_C.so（只重编 torch_binding.cpp + 手工 link，复用现成 kernels.so）
set -e
SRC=/vllm-workspace/vllm-ascend
cd "$SRC"
PB=$(python3 -c 'import pybind11;print(pybind11.get_cmake_dir())')
echo "[build_e8] pybind11_DIR=$PB"
cmake -S . -B build_e8 -DSOC_VERSION=ascend910_9391 \
      -DASCEND_HOME_PATH=/usr/local/Ascend/cann-9.1.0 \
      -Dpybind11_DIR="$PB" \
      -DTORCH_NPU_PATH="$(python3 -c 'import torch_npu,os;print(os.path.dirname(torch_npu.__file__))')" > /tmp/cmake_e8.log 2>&1 || { tail -30 /tmp/cmake_e8.log; exit 1; }
tail -3 /tmp/cmake_e8.log
echo "[build_e8] configure ok"
