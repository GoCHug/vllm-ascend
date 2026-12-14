#!/bin/bash
# 容器内构建+部署脚本：只重编 torch_binding.cpp 并重链接 vllm_ascend_C.so
# 说明：AscendC kernel 本体在镜像预编译的 libvllm_ascend_kernels.so 里，
#       这里不重编 kernel，只重编 C++ 绑定层（包含自定义算子适配器头文件）。
# 坑：cmake --build --target csrc/torch_binding.o 不会因头文件变化而重编，
#     必须显式删除 .o/.d 强制重编，否则改的代码不会进 .so。
set -e
SRC=/vllm-workspace/vllm-ascend
PKG=$SRC/vllm_ascend
SO=vllm_ascend_C.cpython-312-aarch64-linux-gnu.so
OBJ=$SRC/build_fix/CMakeFiles/vllm_ascend_C.dir/csrc/torch_binding.cpp.o

echo "[build] force-recompile torch_binding.cpp (rm .o)"
rm -f "$OBJ" "$OBJ.d"
cd $SRC
cmake --build build_fix -j 16 --target csrc/torch_binding.o > /tmp/build_obj.log 2>&1 || { tail -30 /tmp/build_obj.log; exit 1; }
if grep -qE " error:|Error [0-9]" /tmp/build_obj.log; then grep -E " error:|Error [0-9]" /tmp/build_obj.log | head; exit 1; fi
echo "[build] ok obj_mtime=$(stat -c %y "$OBJ" | cut -d. -f1)"

echo "[link]"
cd $SRC/build_fix
bash CMakeFiles/vllm_ascend_C.dir/link.txt
echo "[link] ok -> $(md5sum $SO | awk '{print $1}')"

echo "[deploy]"
[ -f $PKG/$SO.orig ] || cp -f $PKG/$SO $PKG/$SO.orig
cp -f $SO $PKG/$SO
echo "[deploy] installed md5=$(md5sum $PKG/$SO | awk '{print $1}')"
echo "[deploy] BMT_MODE strings count=$(strings $PKG/$SO | grep -c BMT_MODE || true)"
