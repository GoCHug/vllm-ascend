#!/usr/bin/env python3
"""方案 C：保留常驻池内 tiling buffer，但把"写 tiling"改成【队列内异步写】。

- tiling 头：把 host 侧 tiling 字节暴露出来（thread_local），并在 BMT_ASYNC_TILING=1 时跳过原来的同步 memcpy；
- 适配器：把 host tiling 字节捕获进 handler，在 handler 内用 aclrtMemcpyAsync(..., stream) 写设备
  → 该拷贝作为 stream 任务排在所有已提交工作之后（含 cat 的 kernel），再 launch kernel。
"""
import sys

TILING = "/vllm-workspace/vllm-ascend/csrc/batch_matmul_transpose/op_host/batch_matmul_transpose.h"
ADPT = "/vllm-workspace/vllm-ascend/csrc/batch_matmul_transpose/batch_matmul_transpose_torch_adpt.h"

T_ANCHOR = "namespace bmm_trans {"
T_DECL = """namespace vllm_ascend {
inline std::vector<unsigned char> &bmt_host_tiling()
{
    static thread_local std::vector<unsigned char> v;
    return v;
}
}  // namespace vllm_ascend

namespace bmm_trans {"""

T_MEMCPY_OLD = """        aclrtMemcpy(global_tiling_data.data_ptr<uint8_t>() + (tilingSize * batchIdx), tilingSize, &matmulTilingData,
                    tilingSize, ACL_MEMCPY_HOST_TO_DEVICE);"""
T_MEMCPY_NEW = """        if (!async_tiling) {
            aclrtMemcpy(global_tiling_data.data_ptr<uint8_t>() + (tilingSize * batchIdx), tilingSize,
                        &matmulTilingData, tilingSize, ACL_MEMCPY_HOST_TO_DEVICE);
        }"""

T_PRE_OLD = """    if (batchIdx >= 0 && batchIdx < MAX_CAPTURE_NUM) {"""
T_PRE_NEW = """    vllm_ascend::bmt_host_tiling().assign(reinterpret_cast<unsigned char *>(&matmulTilingData),
                                         reinterpret_cast<unsigned char *>(&matmulTilingData) + tilingSize);
    const bool async_tiling = (std::getenv("BMT_ASYNC_TILING") != nullptr);
    if (batchIdx >= 0 && batchIdx < MAX_CAPTURE_NUM) {"""

ADPT_OLD = """    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    auto acl_call = [=]() -> int {
        batch_matmul_transpose_impl(stream, gm_a, gm_b, gm_c, gm_tiling_data,
                            block_dim);
        return 0;
    };"""
ADPT_NEW = """    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    // 方案 C：把 tiling 字节捕获进任务，在【队列消费线程】里以流内异步拷贝写入设备，
    // 这样这次写与其它已提交工作（例如 torch.cat 的 kernel）在同一 stream 上按序执行。
    std::vector<unsigned char> host_tiling = vllm_ascend::bmt_host_tiling();
    auto acl_call = [=]() -> int {
        if (!host_tiling.empty()) {
            aclError cr = aclrtMemcpyAsync(gm_tiling_data, host_tiling.size(), host_tiling.data(),
                                           host_tiling.size(), ACL_MEMCPY_HOST_TO_DEVICE, stream);
            if (cr != ACL_ERROR_NONE) {
                return static_cast<int>(cr);
            }
        }
        batch_matmul_transpose_impl(stream, gm_a, gm_b, gm_c, gm_tiling_data,
                            block_dim);
        return 0;
    };"""


def main():
    rev = "--revert" in sys.argv
    # --- tiling ---
    raw = open(TILING, "rb").read()
    crlf = b"\r\n" in raw
    s = raw.decode("utf-8").replace("\r\n", "\n")
    if rev:
        s = s.replace(T_MEMCPY_NEW, T_MEMCPY_OLD, 1)
        s = s.replace(T_PRE_NEW, T_PRE_OLD, 1)
        s = s.replace(T_DECL, T_ANCHOR, 1)
    else:
        if "bmt_host_tiling" not in s:
            assert T_ANCHOR in s and T_MEMCPY_OLD in s and T_PRE_OLD in s, "tiling anchors"
            s = s.replace(T_ANCHOR, T_DECL, 1)
            s = s.replace(T_PRE_OLD, T_PRE_NEW, 1)
            s = s.replace(T_MEMCPY_OLD, T_MEMCPY_NEW, 1)
            if "#include <vector>" not in s:
                s = s.replace("#include <iostream>", "#include <iostream>\n#include <vector>\n#include <cstdlib>", 1)
    open(TILING, "w", newline="").write(s.replace("\n", "\r\n") if crlf else s)

    # --- adapter ---
    a = open(ADPT).read()
    if rev:
        a = a.replace(ADPT_NEW, ADPT_OLD, 1)
    else:
        if "bmt_host_tiling" not in a:
            assert ADPT_OLD in a, "adapter anchor"
            a = a.replace(ADPT_OLD, ADPT_NEW, 1)
            if "#include <vector>" not in a:
                a = a.replace('#include "op_host/batch_matmul_transpose.h"',
                              '#include <vector>\n#include "op_host/batch_matmul_transpose.h"', 1)
    open(ADPT, "w").write(a)
    print("reverted" if rev else "patched async tiling (方案 C)")


if __name__ == "__main__":
    main()
