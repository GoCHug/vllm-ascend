#!/usr/bin/env python3
"""方案 D（用户提议）：每次 at::empty 现申请 + aclrtMemcpyAsync 进 stream。
host 源用 aclrtMallocHost 固定内存（异步拷贝要求），常驻不释放。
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

NEW = """    // 方案 D：每次调用现申请（短命，符合 allocator 的 stream-ordered 复用契约），
    // 并用 aclrtMemcpyAsync 把 tiling 写入【当前 stream】——写入因此与 kernel 读同一流有序。
    auto tiling_tensor = at::empty({static_cast<int64_t>(tilingSize)},
                                   at::TensorOptions().dtype(at::kByte).device(tensor_a.options().device()));
    if (batchIdx < 0 || batchIdx >= MAX_CAPTURE_NUM) {
        TORCH_CHECK(false, "batchIdx is out of range: ", batchIdx);
    }
    // host 源必须常驻，且【按槽位分片】：同一个 m 的 tiling 内容相同，异步拷贝期间被同槽位覆盖是良性的；
    // 若共用一个缓冲，下一次调用会覆盖尚在拷贝中的源数据 → 设备读到错的 tiling（实测会 AI Core Error）。
    static void *host_tiling_base = nullptr;
    if (host_tiling_base == nullptr) {
        aclError hret = aclrtMallocHost(&host_tiling_base, static_cast<size_t>(tilingSize) * MAX_CAPTURE_NUM);
        TORCH_CHECK(hret == ACL_ERROR_NONE, "aclrtMallocHost failed: ", static_cast<int>(hret));
    }
    void *host_tiling_src =
        static_cast<uint8_t *>(host_tiling_base) + static_cast<size_t>(tilingSize) * batchIdx;
    std::memcpy(host_tiling_src, &matmulTilingData, tilingSize);
    aclrtStream tiling_stream = c10_npu::getCurrentNPUStream().stream(false);
    aclError cret = aclrtMemcpyAsync(tiling_tensor.data_ptr(), tilingSize, host_tiling_src, tilingSize,
                                     ACL_MEMCPY_HOST_TO_DEVICE, tiling_stream);
    TORCH_CHECK(cret == ACL_ERROR_NONE, "aclrtMemcpyAsync(tiling) failed: ", static_cast<int>(cret));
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
        s = s.replace("return std::make_tuple(tiling_tensor, blockDim);", "return std::make_tuple(tiling_tensor, blockDim);", 1)
    else:
        if NEW in s:
            print("already applied")
            return
        assert OLD in s, "anchor not found"
        s = s.replace(OLD, NEW, 1)
        pass  # 仍返回真张量
    open(PATH, "w", newline="").write(s.replace("\n", "\r\n") if crlf else s)
    print("reverted" if rev else "applied 方案D (per-call at::empty + aclrtMemcpyAsync)")


if __name__ == "__main__":
    main()
