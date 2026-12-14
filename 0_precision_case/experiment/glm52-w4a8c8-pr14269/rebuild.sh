#!/bin/bash
# 重建 vllm_ascend_C.so：cmake configure + 只编 6 个 TU + 手工 link + 安装
# 用法: bash rebuild.sh [--install]
set -e
SRC=/vllm-workspace/vllm-ascend
BD=$SRC/build_e8
cd "$SRC"
PB=$(python3 -c 'import pybind11;print(pybind11.get_cmake_dir())')
TN=$(python3 -c 'import torch_npu,os;print(os.path.dirname(torch_npu.__file__))')
cmake -S . -B build_e8 -DSOC_VERSION=ascend910_9391 \
      -DASCEND_HOME_PATH=/usr/local/Ascend/cann-9.1.0 \
      -Dpybind11_DIR="$PB" -DTORCH_NPU_PATH="$TN" > /tmp/cmake_e8.log 2>&1 || { tail -25 /tmp/cmake_e8.log; exit 1; }
echo "[rebuild] configure ok"
cd "$BD"
mkdir -p lib && cp -f "$SRC/vllm_ascend/libvllm_ascend_kernels.so" lib/
rm -f CMakeFiles/vllm_ascend_C.dir/csrc/torch_binding.cpp.o CMakeFiles/vllm_ascend_C.dir/csrc/torch_binding.cpp.o.d
make -j8 csrc/torch_binding.o csrc/torch_binding_meta.o csrc/camem_allocator.o \
     csrc/aclnn_torch_adapter/NPUBridge.o csrc/aclnn_torch_adapter/NPUStorageImpl.o \
     csrc/batch_matmul_transpose/op_host/tiling/tiling_data.o 2>&1 | grep -E "error|Error" | head -10
sh CMakeFiles/vllm_ascend_C.dir/link.txt
NEW=$(md5sum vllm_ascend_C.cpython-312-aarch64-linux-gnu.so | cut -d' ' -f1)
echo "[rebuild] built md5=$NEW"
if [ "$1" = "--install" ]; then
  cp -f vllm_ascend_C.cpython-312-aarch64-linux-gnu.so "$SRC/vllm_ascend/"
  echo "[rebuild] installed"
fi
md5sum "$SRC/vllm_ascend/vllm_ascend_C.cpython-312-aarch64-linux-gnu.so"
