/*
 * 两点校验：在"调用时（写完 tiling 后，主线程）"和"下发时（handler，消费线程）"
 * 各回读一次 slot 的 72 字节，判断：
 *   A) 调用时就已经不对  -> 我们自己的写没落下去 / 落错地方
 *   B) 调用时对、下发时不对 -> 中间被某个设备写覆盖（真·writer 存在）
 */
#ifndef BATCH_MATMUL_TRANSPOSE_TORCH_ADPT_H
#define BATCH_MATMUL_TRANSPOSE_TORCH_ADPT_H
#include <atomic>
#include <cstdio>
#include <cstring>
#include <vector>
#include "op_host/batch_matmul_transpose.h"

namespace vllm_ascend {

static std::atomic<int> g_2p_calls{0};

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
    const int idx = g_2p_calls.fetch_add(1);
    const bool probe = (idx < 8);
    const uint32_t expect_m = static_cast<uint32_t>(tensor_a.size(0));

    auto dump = [](const char *tag, int i, void *addr, uint32_t em) {
        uint32_t w[8] = {0};
        aclrtMemcpy(w, sizeof(w), addr, sizeof(w), ACL_MEMCPY_DEVICE_TO_HOST);
        const bool ok = (w[1] == em) && (w[2] == 512);
        fprintf(stderr, "[BMT_2P] call#%d %s ok=%d w=%u,%u,%u,%u,%u,%u,%u,%u\n", i, tag, static_cast<int>(ok),
                w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
    };

    if (probe) {
        dump("AT_CALL", idx, gm_tiling_data, expect_m);  // 我们刚写完，主线程立即回读
    }

    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    auto acl_call = [=]() -> int {
        if (probe) {
            dump("AT_LAUNCH", idx, gm_tiling_data, expect_m);  // 消费线程下发前
        }
        batch_matmul_transpose_impl(stream, gm_a, gm_b, gm_c, gm_tiling_data, block_dim);
        return 0;
    };
    at_npu::native::OpCommand cmd;
    cmd.Name("batch_matmul_transpose");
    cmd.SetCustomHandler(acl_call);
    cmd.Run();
    return;
}

}
#endif
