/*
 * 诊断用适配器：统计"kernel 下发时刻 tiling 是否有效"，覆盖整个首次请求 + 后续请求。
 * 目的：回答"为什么只有第一次 curl 乱码、第二次起正常"。
 *
 * 做法：在 handler（kernel 真正下发时刻）回读 tiling，用语义校验判断是否还是本算子的 tiling：
 *   w[1](m)==token 数、w[2](k)==512、w[4..6](m0/k0/n0)>0、w[7](mLoop)>0
 * 无效则记 CORRUPT（带全局调用序号），有效则每 200 次采样打一行。
 */
#ifndef BATCH_MATMUL_TRANSPOSE_TORCH_ADPT_H
#define BATCH_MATMUL_TRANSPOSE_TORCH_ADPT_H
#include <atomic>
#include <cstdio>
#include <cstring>
#include <vector>
#include "op_host/batch_matmul_transpose.h"

namespace vllm_ascend {

static std::atomic<int> g_bmt_calls{0};
static std::atomic<int> g_bmt_corrupt{0};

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
    const uint32_t expect_m = static_cast<uint32_t>(tensor_a.size(0));
    const int idx = g_bmt_calls.fetch_add(1);

    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    auto acl_call = [=]() -> int {
        unsigned char buf[72];
        if (aclrtMemcpy(buf, sizeof(buf), gm_tiling_data, sizeof(buf), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_ERROR_NONE) {
            const uint32_t *w = reinterpret_cast<const uint32_t *>(buf);
            const bool ok = (w[1] == expect_m) && (w[2] == 512) && (w[4] > 0) && (w[5] > 0) && (w[6] > 0) &&
                            (w[7] > 0) && (w[7] < 1024);
            if (!ok) {
                int c = g_bmt_corrupt.fetch_add(1) + 1;
                if (c <= 40) {
                    fprintf(stderr, "[BMT_CORRUPT] call#%d cnt=%d expect_m=%u got: %u,%u,%u,%u,%u,%u,%u,%u\n",
                            idx, c, expect_m, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
                }
            } else if (idx < 3 || idx % 200 == 0) {
                fprintf(stderr, "[BMT_OK] call#%d corrupt_total=%d\n", idx, g_bmt_corrupt.load());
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