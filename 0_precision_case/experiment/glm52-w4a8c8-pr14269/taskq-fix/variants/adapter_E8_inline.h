/*
 * E8: 直调算子改成"排空队列 + 主线程同步提交"（不再经 OpCommand 队列）
 * 目的：验证问题是否来自"自定义 handler 在 task queue 消费线程上执行"这一执行上下文。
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

    // E8: .stream() 无参版本内部会调用 MakeSureQueueEmpty()，
    // 即先等 task queue 里所有已入队的 aclnn 任务"执行（下发）完"，
    // 再在调用线程上直接下发 kernel，避免 handler 被队列线程延后执行。
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    batch_matmul_transpose_impl(stream, gm_a, gm_b, gm_c, gm_tiling_data, block_dim);
    return;
}

}
#endif