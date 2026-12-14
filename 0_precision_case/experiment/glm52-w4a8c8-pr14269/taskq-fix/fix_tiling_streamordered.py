#!/usr/bin/env python3
"""方案 C（用户提议）：**保留**池内 `static at::empty` 设备 buffer，只把
"host 同步 aclrtMemcpy" 改成"入队的流内异步 H2D（tensor.copy_）"。

原理：torch_npu 在 TASK_QUEUE 下把 `copy_` 作为 ASYNC_MEMCPY 任务入队，
与 SFA 等算子的任务同队列 FIFO ⇒ 设备上"陈旧写"一定在"我们的 tiling 写"之前完成，
我们的 kernel 读到的就是刚写好的 tiling。

关键点：host 侧源数据必须常驻（异步拷贝完成前不能被回收），所以用 static host 缓冲。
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

NEW = """    // 方案 C：设备 buffer 仍在 PyTorch 池内（static 常驻），但写入改为
    // "入队的流内异步 H2D（copy_）"，与其它算子任务同队列 FIFO 排序，
    // 从而保证"别人对我们的陈旧写"一定发生在我们这次 tiling 写之前。
    static auto global_tiling_data = at::empty(
        {tilingSize * MAX_CAPTURE_NUM}, at::TensorOptions().dtype(at::kByte).device(tensor_a.options().device()));
    // host 侧源数据必须常驻：异步拷贝完成前不能被回收
    static std::vector<uint8_t> host_tiling_slots;
    if (host_tiling_slots.empty()) {
        host_tiling_slots.resize(static_cast<size_t>(tilingSize) * MAX_CAPTURE_NUM, 0);
    }
    if (batchIdx >= 0 && batchIdx < MAX_CAPTURE_NUM) {
        const size_t off = static_cast<size_t>(tilingSize) * batchIdx;
        std::memcpy(host_tiling_slots.data() + off, &matmulTilingData, tilingSize);
        auto dev_slot = global_tiling_data.narrow(0, static_cast<int64_t>(off), static_cast<int64_t>(tilingSize));
        dev_slot.copy_(at::from_blob(host_tiling_slots.data() + off, {static_cast<int64_t>(tilingSize)}, at::kByte));
    } else {
        // Handle the case where batchIdx is out of range
        TORCH_CHECK(false, "batchIdx is out of range: ", batchIdx);
    }
    at::Tensor tiling_tensor = at::from_blob(
        global_tiling_data.data_ptr<uint8_t>() + (tilingSize * batchIdx), tilingSize, at::kByte);
"""


def main():
    rev = "--revert" in sys.argv
    raw = open(PATH, "rb").read()
    crlf = b"\r\n" in raw
    s = raw.decode("utf-8").replace("\r\n", "\n")
    if rev:
        if NEW not in s:
            print("nothing to revert")
            return
        s = s.replace(NEW, OLD, 1)
    else:
        if NEW in s:
            print("already applied")
            return
        assert OLD in s, "anchor not found"
        s = s.replace(OLD, NEW, 1)
        if "#include <vector>" not in s:
            s = s.replace("#include <iostream>", "#include <iostream>\n#include <vector>\n#include <cstring>", 1)
    open(PATH, "w", newline="").write(s.replace("\n", "\r\n") if crlf else s)
    print("reverted" if rev else "applied 方案C (stream-ordered write)")


if __name__ == "__main__":
    main()
