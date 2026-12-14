/*
 * E9: 保留 OpCommand 入队，但在 handler 内、kernel 下发前加"流级设备屏障"。
 * 目的：确认"读早于写"（生产者 SFA 的 kernel 还没落地就去读 x）；
 *       若 E9 修复，说明裸 kernel 需要显式设备级依赖，aclnn 的 executor 才能自动建立。
 */
#ifndef BATCH_MATMUL_TRANSPOSE_TORCH_ADPT_H
#define BATCH_MATMUL_TRANSPOSE_TORCH_ADPT_H
#include "op_host/batch_matmul_transpose.h"

namespace vllm_ascend {

void batch_matmul_transpose(const at::Tensor &tensor_a, const at::Tensor &tensor_b, at::Tensor &tensor_c,
                                    c10::optional<c10::string_view> format_mode,
                                    c10::optional<c10::string_view> quant_mode)
{
    auto [tiling_tensor, block_dim] = bmm_trans::batch_matmul_transpose_tiling(
        tensor_a,
        tensor_b,
        tensor_c,
        format_mode,
        quant_mode
    );

    void *gm_a = tensor_a.data_ptr();
    void *gm_b = tensor_b.data_ptr();
    void *gm_c = tensor_c.data_ptr();
    void *gm_tiling_data = tiling_tensor.data_ptr();

    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("batch_matmul_transpose");

    cmd.SetCustomHandler([stream, gm_a, gm_b, gm_c, gm_tiling_data,
                          block_dim]() -> int {
        // E9: 等本流上已提交的所有工作（含生产者 aclnn kernel）执行完，再下发本 kernel
        aclError syncRet = aclrtSynchronizeStream(stream);
        if (syncRet != ACL_ERROR_NONE) {
            return static_cast<int>(syncRet);
        }
        batch_matmul_transpose_impl(stream, gm_a, gm_b, gm_c, gm_tiling_data,
                            block_dim);
        return 0;
    });
    cmd.Run();
    return;
}

}
#endif