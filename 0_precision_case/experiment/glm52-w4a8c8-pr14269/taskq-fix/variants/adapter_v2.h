/*
 * 官方文档《底层接入：RunOpApiV2》写法（Ascend C kernel launch 场景）。
 * 文档要点：
 *   1) 取流必须 `.stream(false)`（`.stream()`/`.stream(true)` 会清空队列，破坏异步流水线）
 *   2) lambda 一律值捕获 [=]，张量只传裸指针（data_ptr），不要捕获 at::Tensor
 *   3) 用 OpCommand::RunOpApiV2(op_name, acl_call) 提交到 TaskQueue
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

    // 1) 取流：不清空 TaskQueue
    aclrtStream acl_stream = c10_npu::getCurrentNPUStream().stream(false);

    // 2) lambda 值捕获，体内发起 kernel
    auto acl_call = [=]() -> int {
        batch_matmul_transpose_impl(acl_stream, gm_a, gm_b, gm_c, gm_tiling_data, block_dim);
        return 0;
    };

    // 3) 提交到 TaskQueue（EXECUTE_OPAPI 任务类型）
    at_npu::native::OpCommand::RunOpApiV2("batch_matmul_transpose", acl_call, false);
    return;
}

}
#endif