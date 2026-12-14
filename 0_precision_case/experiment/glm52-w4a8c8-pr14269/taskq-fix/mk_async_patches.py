#!/usr/bin/env python3
"""在容器内生成"方案 C（tiling 写走队列）"的两个补丁：
  - fix_tiling_async.patch : tiling.h.orig  -> C 版（暴露 host tiling 字节 + 可跳过同步写）
  - fix_adapter_async.patch: adapter_v2_final.h -> C 版（handler 内 aclrtMemcpyAsync）
生成后把源码恢复原状（不重编）。"""
import shutil

W = "/a3_inference/itask/workdir/gch02599191/glm52ds"
S = "/vllm-workspace/vllm-ascend/csrc/batch_matmul_transpose"
H = f"{S}/op_host/batch_matmul_transpose.h"
A = f"{S}/batch_matmul_transpose_torch_adpt.h"

TILING_DECL = """namespace vllm_ascend {
inline std::vector<unsigned char> &bmt_host_tiling()
{
    static thread_local std::vector<unsigned char> v;
    return v;
}
}  // namespace vllm_ascend

namespace bmm_trans {"""
PRE_OLD = "    if (batchIdx >= 0 && batchIdx < MAX_CAPTURE_NUM) {"
PRE_NEW = """    vllm_ascend::bmt_host_tiling().assign(reinterpret_cast<unsigned char *>(&matmulTilingData),
                                         reinterpret_cast<unsigned char *>(&matmulTilingData) + tilingSize);
    const bool async_tiling = (std::getenv("BMT_ASYNC_TILING") != nullptr);
    if (batchIdx >= 0 && batchIdx < MAX_CAPTURE_NUM) {"""
CP_OLD = """        aclrtMemcpy(global_tiling_data.data_ptr<uint8_t>() + (tilingSize * batchIdx), tilingSize, &matmulTilingData,
                    tilingSize, ACL_MEMCPY_HOST_TO_DEVICE);"""
CP_NEW = """        if (!async_tiling) {
            aclrtMemcpy(global_tiling_data.data_ptr<uint8_t>() + (tilingSize * batchIdx), tilingSize,
                        &matmulTilingData, tilingSize, ACL_MEMCPY_HOST_TO_DEVICE);
        }"""

AD_OLD = """    auto acl_call = [=]() -> int {
        batch_matmul_transpose_impl(stream, gm_a, gm_b, gm_c, gm_tiling_data,
                            block_dim);
        return 0;
    };"""
AD_NEW = """    // 方案 C：把 tiling 字节捕获进任务，在【队列消费线程】里以流内异步拷贝写入设备，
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
    shutil.copy(H, "/tmp/keep_tiling.h")
    shutil.copy(A, "/tmp/keep_adapter.h")
    try:
        # ---- tiling: orig -> C ----
        raw = open(f"{W}/tiling.h.orig", "rb").read()
        crlf = b"\r\n" in raw
        s = raw.decode("utf-8").replace("\r\n", "\n")
        assert "namespace bmm_trans {" in s and PRE_OLD in s and CP_OLD in s
        s = s.replace("namespace bmm_trans {", TILING_DECL, 1)
        s = s.replace(PRE_OLD, PRE_NEW, 1)
        s = s.replace(CP_OLD, CP_NEW, 1)
        if "#include <vector>" not in s:
            s = s.replace("#include <iostream>", "#include <iostream>\n#include <vector>\n#include <cstdlib>", 1)
        open(H, "w", newline="").write(s.replace("\n", "\r\n") if crlf else s)

        # ---- adapter: V2 -> C ----
        a = open(f"{W}/variants/adapter_v2_final.h").read()
        assert AD_OLD in a, "adapter anchor"
        a = a.replace(AD_OLD, AD_NEW, 1)
        if "#include <vector>" not in a:
            a = a.replace('#include "op_host/batch_matmul_transpose.h"',
                          '#include <vector>\n#include "op_host/batch_matmul_transpose.h"', 1)
        open(A, "w").write(a)

        # ---- diff ----
        import subprocess
        for src, dst, out in ((f"{W}/tiling.h.orig", H, "fix_tiling_async.patch"),
                              (f"{W}/variants/adapter_v2_final.h", A, "fix_adapter_async.patch")):
            r = subprocess.run(["diff", "-u", "--strip-trailing-cr", src, dst], capture_output=True, text=True)
            open(f"{W}/{out}", "w").write(r.stdout)
            print(out, len(r.stdout.splitlines()), "lines")
    finally:
        shutil.copy("/tmp/keep_tiling.h", H)
        shutil.copy("/tmp/keep_adapter.h", A)
        print("restored")


if __name__ == "__main__":
    main()
