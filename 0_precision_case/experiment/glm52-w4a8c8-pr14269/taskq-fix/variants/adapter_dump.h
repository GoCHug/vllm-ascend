/*
 * 取证用适配器：对 72KB tiling buffer 做 t0/t1 双快照，用于证明"被覆盖"。
 *   t0 = host 写完本次 tiling 后立刻 D2H 回读（此时整块已填 0xAB 图案 + 本 slot 的 tiling）
 *   t1 = kernel 真正下发时刻（handler 内）D2H 回读
 * 两次快照各存一个 bin 文件，离线做逐字节 diff。
 * 只在前 2 次调用做，避免日志膨胀。
 */
#ifndef BATCH_MATMUL_TRANSPOSE_TORCH_ADPT_H
#define BATCH_MATMUL_TRANSPOSE_TORCH_ADPT_H
#include <atomic>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>
#include "op_host/batch_matmul_transpose.h"

namespace vllm_ascend {

static constexpr size_t kTilingBufBytes = 73728;
static std::atomic<int> g_dump_calls{0};

static void dump_bin(const char *tag, int idx, const void *data, size_t bytes)
{
    char fn[256];
    snprintf(fn, sizeof(fn), "/a3_inference/itask/workdir/gch02599191/glm52ds/bmt_dump_%s_%d_%d.bin", tag,
             static_cast<int>(getpid()), idx);
    FILE *fp = fopen(fn, "wb");
    if (fp != nullptr) {
        fwrite(data, 1, bytes, fp);
        fclose(fp);
    }
}

void batch_matmul_transpose(const at::Tensor &tensor_a, const at::Tensor &tensor_b, at::Tensor &tensor_c,
                                    c10::optional<c10::string_view> format_mode,
                                    c10::optional<c10::string_view> quant_mode)
{
    auto [tiling_tensor, block_dim] = bmm_trans::batch_matmul_transpose_tiling(
        tensor_a, tensor_b, tensor_c, format_mode, quant_mode);

    void *gm_a = tensor_a.data_ptr();
    void *gm_b = tensor_b.data_ptr();
    void *gm_c = tensor_c.data_ptr();
    void *gm_tiling_data = tiling_tensor.data_ptr();
    const int idx = g_dump_calls.fetch_add(1);
    const bool do_probe = (idx < 2);

    const uintptr_t slot_addr = reinterpret_cast<uintptr_t>(gm_tiling_data);
    const uintptr_t buf_base = slot_addr - 72u * static_cast<uintptr_t>(tensor_a.size(0) - 1);

    if (do_probe) {
        unsigned char slot[72];
        aclrtMemcpy(slot, sizeof(slot), reinterpret_cast<void *>(slot_addr), sizeof(slot), ACL_MEMCPY_DEVICE_TO_HOST);
        std::vector<unsigned char> pattern(kTilingBufBytes, 0xAB);
        aclrtMemcpy(reinterpret_cast<void *>(buf_base), kTilingBufBytes, pattern.data(), kTilingBufBytes,
                    ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(reinterpret_cast<void *>(slot_addr), sizeof(slot), slot, sizeof(slot), ACL_MEMCPY_HOST_TO_DEVICE);
        // t0 快照
        std::vector<unsigned char> t0(kTilingBufBytes, 0);
        if (aclrtMemcpy(t0.data(), kTilingBufBytes, reinterpret_cast<void *>(buf_base), kTilingBufBytes,
                        ACL_MEMCPY_DEVICE_TO_HOST) == ACL_ERROR_NONE) {
            dump_bin("t0", idx, t0.data(), kTilingBufBytes);
        }
    }

    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    auto acl_call = [=]() -> int {
        if (do_probe) {
            std::vector<unsigned char> t1(kTilingBufBytes, 0);
            if (aclrtMemcpy(t1.data(), kTilingBufBytes, reinterpret_cast<void *>(buf_base), kTilingBufBytes,
                            ACL_MEMCPY_DEVICE_TO_HOST) == ACL_ERROR_NONE) {
                dump_bin("t1", idx, t1.data(), kTilingBufBytes);
            }
        }
        batch_matmul_transpose_impl(stream, gm_a, gm_b, gm_c, gm_tiling_data, block_dim);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("batch_matmul_transpose", acl_call, false);
    return;
}

}
#endif
