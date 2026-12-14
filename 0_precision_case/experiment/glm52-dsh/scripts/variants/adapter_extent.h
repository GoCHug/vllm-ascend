/*
 * 诊断：测"外来写"的覆盖范围。
 * 前 3 次调用：把整块 72KB tiling buffer 填成 0xAB 图案（再写回本次 slot 的 tiling）；
 * 在 kernel 下发时刻回读整块，统计 != 0xAB 的字节数（其中含我们 slot 的 72 字节）。
 *   - deviated ≈ 72B   -> 有人精确写我们的 slot（定向写）
 *   - deviated ≈ 72KB  -> 整块被别的 buffer 占用（地址被重复分配 / 批量写）
 */
#ifndef BATCH_MATMUL_TRANSPOSE_TORCH_ADPT_H
#define BATCH_MATMUL_TRANSPOSE_TORCH_ADPT_H
#include <atomic>
#include <cstdio>
#include <cstring>
#include <vector>
#include "op_host/batch_matmul_transpose.h"

namespace vllm_ascend {

static constexpr size_t kTilingBufBytes = 73728;  // 1024 slots * 72B
static std::atomic<int> g_ext_calls{0};

void batch_matmul_transpose(const at::Tensor &tensor_a, const at::Tensor &tensor_b, at::Tensor &tensor_c,
                                    c10::optional<c10::string_view> format_mode,
                                    c10::optional<c10::string_view> quant_mode)
{
    auto [tiling_tensor, block_dim] = bmm_trans::batch_matmul_transpose_tiling(
        tensor_a, tensor_b, tensor_c, format_mode, quant_mode);

    void *gm_a = tensor_a.data_ptr();
    void *gm_b = tensor_b.data_ptr();
    void *gm_c = tensor_c.data_ptr();
    void *gm_tiling_data = tensor_c.defined() ? tiling_tensor.data_ptr() : tiling_tensor.data_ptr();
    const int idx = g_ext_calls.fetch_add(1);
    const bool do_probe = (idx < 3);

    const uintptr_t slot_addr = reinterpret_cast<uintptr_t>(gm_tiling_data);
    const uintptr_t buf_base = slot_addr - 72u * static_cast<uintptr_t>(tensor_a.size(0) - 1);

    if (do_probe) {
        unsigned char slot[72];
        aclrtMemcpy(slot, sizeof(slot), reinterpret_cast<void *>(slot_addr), sizeof(slot), ACL_MEMCPY_DEVICE_TO_HOST);
        std::vector<unsigned char> pattern(kTilingBufBytes, 0xAB);
        aclrtMemcpy(reinterpret_cast<void *>(buf_base), kTilingBufBytes, pattern.data(), kTilingBufBytes,
                    ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(reinterpret_cast<void *>(slot_addr), sizeof(slot), slot, sizeof(slot), ACL_MEMCPY_HOST_TO_DEVICE);
    }

    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    auto acl_call = [=]() -> int {
        if (do_probe) {
            static std::vector<unsigned char> back;
            back.assign(kTilingBufBytes, 0);
            aclError r = aclrtMemcpy(back.data(), kTilingBufBytes, reinterpret_cast<void *>(buf_base), kTilingBufBytes,
                                     ACL_MEMCPY_DEVICE_TO_HOST);
            size_t deviated = 0;
            for (size_t i = 0; i < back.size(); ++i) {
                if (back[i] != 0xAB) {
                    deviated++;
                }
            }
            fprintf(stderr, "[BMT_EXT] call#%d ret=%d deviated=%zu/%zu (own slot 72B 含在内)\n", idx,
                    static_cast<int>(r), deviated, kTilingBufBytes);
        }
        batch_matmul_transpose_impl(stream, gm_a, gm_b, gm_c, gm_tiling_data, block_dim);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("batch_matmul_transpose", acl_call, false);
    return;
}

}
#endif
