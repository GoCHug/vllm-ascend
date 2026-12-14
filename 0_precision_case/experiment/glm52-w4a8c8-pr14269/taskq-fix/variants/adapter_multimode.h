/*
 * 多模式适配器（实验用）：通过环境变量 BMT_MODE 选择 batch_matmul_transpose 的下发方式，
 * 一次编译即可对比多种"kernel 直调 vs aclnn 托管"的下发路径，避免每换一个假设就重编一次。
 *
 * BMT_MODE:
 *   0 = 原始实现（OpCommand + SetCustomHandler，queue 消费线程下发 kernel）  —— 基线，预期乱码
 *   1 = 排空 task queue 后，在调用线程直接下发 kernel（不经 OpCommand）
 *   2 = OpCommand + handler 内先 aclrtSynchronizeStream 再下发（流级设备屏障）
 *   3 = OpCommand::RunOpApi（走 EXECUTE_OPAPI 任务类型，与 aclnn 的 acl_call 同型任务）
 *   4 = 与 1 相同但不排空队列（.stream(false)），用于区分"排空"是否起作用
 *   5 = OpCommand + handler 内下发后 aclrtSynchronizeStream（对照，验证屏障位置）
 * 未设置时按 0 处理。
 */
#ifndef BATCH_MATMUL_TRANSPOSE_TORCH_ADPT_H
#define BATCH_MATMUL_TRANSPOSE_TORCH_ADPT_H
#include <cstdlib>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <vector>
#include "op_host/batch_matmul_transpose.h"

namespace vllm_ascend {

static inline int bmt_mode()
{
    const char *env = std::getenv("BMT_MODE");
    if (env == nullptr) {
        return 0;
    }
    return std::atoi(env);
}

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

    const int mode = bmt_mode();




    if (mode == 21 || mode == 22) {
        // 21: handler 内做"设备级"同步（覆盖所有流），再下发 kernel
        // 22: 设备级同步 + 回读 tiling 校验（判断 kernel 执行时刻 tiling 是否被覆盖）
        static std::atomic<int> c21{0};
        int idx = c21.fetch_add(1);
        aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
        size_t tsz = static_cast<size_t>(tiling_tensor.numel());
        std::vector<unsigned char> host_tiling(tsz, 0);
        if (mode == 22) {
            aclrtMemcpy(host_tiling.data(), tsz, gm_tiling_data, tsz, ACL_MEMCPY_DEVICE_TO_HOST);
        }
        at_npu::native::OpCommand cmd;
        cmd.Name("batch_matmul_transpose");
        cmd.SetCustomHandler([stream, gm_a, gm_b, gm_c, gm_tiling_data, block_dim, mode, idx, tsz, host_tiling]() -> int {
            aclError sr = aclrtSynchronizeDevice();
            if (mode == 22 && idx < 10) {
                std::vector<unsigned char> back(tsz, 0);
                aclError rr = aclrtMemcpy(back.data(), tsz, gm_tiling_data, tsz, ACL_MEMCPY_DEVICE_TO_HOST);
                int cmp = std::memcmp(back.data(), host_tiling.data(), tsz);
                fprintf(stderr, "[BMT_DBG22] call#%d sync_ret=%d rd_ret=%d tiling_cmp=%d tsz=%zu block_dim=%u\n",
                        idx, static_cast<int>(sr), static_cast<int>(rr), cmp, tsz, block_dim);
            } else if (sr != ACL_ERROR_NONE) {
                fprintf(stderr, "[BMT_DBG21] call#%d sync_ret=%d\n", idx, static_cast<int>(sr));
            }
            batch_matmul_transpose_impl(stream, gm_a, gm_b, gm_c, gm_tiling_data, block_dim);
            return 0;
        });
        cmd.Run();
        return;
    }
    // ---- 模式 11/12/13：把捕获的裸指针换成"持有 at::Tensor 引用" ----
    // 原理：TASK_QUEUE_ENABLE!=0 时 handler 是在队列消费线程里"稍后"执行的；
    //       如果只捕获 void*，Python 侧对象可能在 handler 执行前就被释放、内存被复用
    //       （use-after-free）。aclnn 路径因为 executor/描述符与提交时机绑定，问题不显现。
    if (mode == 11 || mode == 12) {
        at::Tensor ta = tensor_a;
        at::Tensor tb = tensor_b;
        at::Tensor tc = tensor_c;
        at::Tensor tt = tiling_tensor;   // 指向静态全局 tiling buffer，仅作保险
        aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
        at_npu::native::OpCommand cmd;
        cmd.Name("batch_matmul_transpose");
        if (mode == 11) {
            cmd.SetCustomHandler([stream, ta, tb, tc, tt, block_dim]() -> int {
                batch_matmul_transpose_impl(stream, ta.data_ptr(), tb.data_ptr(), tc.data_ptr(),
                                            tt.data_ptr(), block_dim);
                return 0;
            });
        } else {
            cmd.SetCustomHandler([stream, ta, tb, tc, gm_tiling_data, block_dim]() -> int {
                batch_matmul_transpose_impl(stream, ta.data_ptr(), tb.data_ptr(), tc.data_ptr(),
                                            gm_tiling_data, block_dim);
                return 0;
            });
        }
        cmd.Run();
        return;
    }
    if (mode == 13) {
        // 诊断：在 handler 里把输入 x 的前若干字节拷回 host，判断执行时刻 x 是否已经是垃圾
        static std::atomic<int> dbg13{0};
        at::Tensor ta = tensor_a;
        at::Tensor tb = tensor_b;
        at::Tensor tc = tensor_c;
        int idx = dbg13.fetch_add(1);
        aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
        at_npu::native::OpCommand cmd;
        cmd.Name("batch_matmul_transpose");
        cmd.SetCustomHandler([stream, ta, tb, tc, gm_tiling_data, block_dim, idx]() -> int {
            if (idx < 6) {
                const size_t bytes = 128;
                static unsigned char buf[128];
                aclError r = aclrtMemcpy(buf, bytes, ta.data_ptr(), bytes, ACL_MEMCPY_DEVICE_TO_HOST);
                int nan_cnt = 0, zero_cnt = 0;
                const unsigned short *h = reinterpret_cast<const unsigned short *>(buf);
                for (int i = 0; i < 64; ++i) {
                    if ((h[i] & 0x7F80) == 0x7F80 && (h[i] & 0x007F) != 0) { nan_cnt++; }
                    if (h[i] == 0) { zero_cnt++; }
                }
                fprintf(stderr, "[BMT_DBG13] call#%d m=%lld ret=%d nan=%d zero=%d w0=%04x w1=%04x\n",
                        idx, static_cast<long long>(ta.size(0)), static_cast<int>(r), nan_cnt, zero_cnt,
                        h[0], h[1]);
            }
            batch_matmul_transpose_impl(stream, ta.data_ptr(), tb.data_ptr(), tc.data_ptr(),
                                        gm_tiling_data, block_dim);
            return 0;
        });
        cmd.Run();
        return;
    }
    // ---- 诊断模式 ----
    if (mode == 9) {
        static std::atomic<int> dbg_cnt{0};
        int idx = dbg_cnt.fetch_add(1);
        aclrtStream cur = c10_npu::getCurrentNPUStream().stream(false);
        aclrtStream def = c10_npu::getDefaultNPUStream().stream(false);
        if (idx < 3) {
            fprintf(stderr, "[BMT_DBG] call#%d main_thread cur=%p default=%p same=%d\n", idx,
                    reinterpret_cast<void *>(cur), reinterpret_cast<void *>(def), cur == def);
        }
        at_npu::native::OpCommand cmd;
        cmd.Name("batch_matmul_transpose");
        cmd.SetCustomHandler([cur, def, gm_a, gm_b, gm_c, gm_tiling_data, block_dim, idx]() -> int {
            if (idx < 3) {
                aclrtStream cons = c10_npu::getCurrentNPUStream().stream(false);
                fprintf(stderr, "[BMT_DBG] call#%d handler_thread cur=%p (main_cur=%p, default=%p)\n", idx,
                        reinterpret_cast<void *>(cons), reinterpret_cast<void *>(cur),
                        reinterpret_cast<void *>(def));
            }
            batch_matmul_transpose_impl(cur, gm_a, gm_b, gm_c, gm_tiling_data, block_dim);
            return 0;
        });
        cmd.Run();
        return;
    }
    if (mode == 6) {
        // 显式用"默认流"下发（诊断：流身份是否致因）
        aclrtStream def = c10_npu::getDefaultNPUStream().stream(false);
        at_npu::native::OpCommand cmd;
        cmd.Name("batch_matmul_transpose");
        cmd.SetCustomHandler([def, gm_a, gm_b, gm_c, gm_tiling_data, block_dim]() -> int {
            batch_matmul_transpose_impl(def, gm_a, gm_b, gm_c, gm_tiling_data, block_dim);
            return 0;
        });
        cmd.Run();
        return;
    }
    if (mode == 1) {
        // 排空队列（MakeSureQueueEmpty）后在调用线程直接下发
        aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
        batch_matmul_transpose_impl(stream, gm_a, gm_b, gm_c, gm_tiling_data, block_dim);
        return;
    }
    if (mode == 4) {
        // 不排空队列，调用线程直接下发
        aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
        batch_matmul_transpose_impl(stream, gm_a, gm_b, gm_c, gm_tiling_data, block_dim);
        return;
    }

    aclrtStream stream = (mode == 2 || mode == 5)
        ? c10_npu::getCurrentNPUStream().stream(false)
        : c10_npu::getCurrentNPUStream().stream();

    if (mode == 3) {
        at_npu::native::OpCommand::RunOpApi(
            "batch_matmul_transpose",
            [stream, gm_a, gm_b, gm_c, gm_tiling_data, block_dim]() -> int {
                batch_matmul_transpose_impl(stream, gm_a, gm_b, gm_c, gm_tiling_data, block_dim);
                return 0;
            },
            false);
        return;
    }

    at_npu::native::OpCommand cmd;
    cmd.Name("batch_matmul_transpose");
    cmd.SetCustomHandler([stream, gm_a, gm_b, gm_c, gm_tiling_data, block_dim, mode]() -> int {
        if (mode == 2) {
            aclError syncRet = aclrtSynchronizeStream(stream);
            if (syncRet != ACL_ERROR_NONE) {
                return static_cast<int>(syncRet);
            }
        }
        batch_matmul_transpose_impl(stream, gm_a, gm_b, gm_c, gm_tiling_data, block_dim);
        if (mode == 5) {
            aclError syncRet = aclrtSynchronizeStream(stream);
            if (syncRet != ACL_ERROR_NONE) {
                return static_cast<int>(syncRet);
            }
        }
        return 0;
    });
    cmd.Run();
    return;
}

}
#endif