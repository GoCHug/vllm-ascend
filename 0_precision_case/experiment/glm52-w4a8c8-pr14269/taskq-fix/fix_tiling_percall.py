#!/usr/bin/env python3
"""对照实验 F2：不换 allocator，仍用 at::empty，但改成
   「每次调用申请设备 tensor + 流内有序 copy_」+「host 源用常驻数组保活」。

目的：验证 bug 的归因到底是
  (a) at::empty（PyTorch 池）本身不能用，还是
  (b) "进程常驻 buffer + host 同步 aclrtMemcpy 写入" 这个组合不能用。

用法: python3 fix_tiling_percall.py [--revert]
"""
import sys

PATH = "/vllm-workspace/vllm-ascend/csrc/batch_matmul_transpose/op_host/batch_matmul_transpose.h"

OLD = """    static auto global_tiling_data = at::empty(
        {tilingSize * MAX_CAPTURE_NUM}, at::TensorOptions().dtype(at::kByte).device(tensor_a.options().device()));
    if (batchIdx >= 0 && batchIdx < MAX_CAPTURE_NUM) {
        aclrtMemcpy(global_tiling_data.data_ptr<uint8_t>() + (tilingSize * batchIdx), tilingSize, &matmulTilingData,
                    tilingSize, ACL_MEMCPY_HOST_TO_DEVICE);
    } else {
        // Handle the case where batchIdx is out of range
        TORCH_CHECK(false, "batchIdx is out of range: ", batchIdx);
    }
    at::Tensor tiling_tensor =
        at::from_blob(global_tiling_data.data_ptr<uint8_t>() + (tilingSize * batchIdx), tilingSize, at::kByte);
"""

NEW = """    // F2 对照实验：仍然用 at::empty（PyTorch 设备内存池），但
    //   - 设备 buffer 每次调用现申请（不常驻，不跨 worker 初始化阶段）
    //   - 写入改成流内有序的 copy_（而不是 host 同步 aclrtMemcpy 写共享常驻 buffer）
    //   - host 侧源数据放常驻数组里保活（异步 H2D 期间源内存必须有效）
    if (batchIdx < 0 || batchIdx >= MAX_CAPTURE_NUM) {
        TORCH_CHECK(false, "batchIdx is out of range: ", batchIdx);
    }
    static std::vector<uint8_t> host_tiling_slots;
    if (host_tiling_slots.empty()) {
        host_tiling_slots.resize(static_cast<size_t>(tilingSize) * MAX_CAPTURE_NUM, 0);
    }
    std::memcpy(host_tiling_slots.data() + static_cast<size_t>(tilingSize) * batchIdx, &matmulTilingData, tilingSize);
    at::Tensor tiling_tensor =
        at::empty({static_cast<int64_t>(tilingSize)}, at::TensorOptions().dtype(at::kByte).device(tensor_a.options().device()));
    tiling_tensor.copy_(at::from_blob(host_tiling_slots.data() + static_cast<size_t>(tilingSize) * batchIdx,
                                      {static_cast<int64_t>(tilingSize)}, at::kByte));
"""


def main():
    revert = "--revert" in sys.argv
    raw = open(PATH, "rb").read()
    had_crlf = b"\r\n" in raw
    src = raw.decode("utf-8").replace("\r\n", "\n")
    if revert:
        if NEW not in src:
            print("nothing to revert")
            return
        out = src.replace(NEW, OLD, 1)
        if had_crlf:
            out = out.replace("\n", "\r\n")
        open(PATH, "w", newline="").write(out)
        print("reverted")
        return
    if NEW in src:
        print("already applied")
        return
    if OLD not in src:
        print("ERROR: anchor not found", file=sys.stderr)
        sys.exit(1)
    src = src.replace(OLD, NEW, 1)
    if "#include <cstring>" not in src:
        src = src.replace("#include <iostream>", "#include <iostream>\n#include <cstring>\n#include <vector>", 1)
    if had_crlf:
        src = src.replace("\n", "\r\n")
    open(PATH, "w", newline="").write(src)
    print("applied F2")


if __name__ == "__main__":
    main()