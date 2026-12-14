#!/usr/bin/env python3
"""E14: handler 内 launch 之后 aclrtSynchronizeDevice（覆盖所有 stream）。
判别：若修复 ⇒ 下游消费者读 res 早于本 kernel 完成（错序在"我们的任务 vs 后续 aclnn 任务"之间）。
若仍乱码 ⇒ 输入侧问题（但 E10B 已排除设备级上游未完成）。
"""
import sys

p = sys.argv[1]
s = open(p).read()
if "E14" in s:
    print("already patched"); sys.exit(0)

if "#include <cstdio>" not in s:
    s = s.replace('#include "op_host/batch_matmul_transpose.h"',
                  '#include <cstdio>\n#include "op_host/batch_matmul_transpose.h"', 1)

OLD = '''    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("batch_matmul_transpose");

    cmd.SetCustomHandler([stream, gm_a, gm_b, gm_c, gm_tiling_data,
                          block_dim]() -> int {
        batch_matmul_transpose_impl(stream, gm_a, gm_b, gm_c, gm_tiling_data,
                            block_dim);
        return 0;
    });
    cmd.Run();
'''
NEW = '''    // E12: 官方底层接入 + launch 之后同步（判别下游读早）
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    auto acl_call = [=]() -> int {
        batch_matmul_transpose_impl(stream, gm_a, gm_b, gm_c, gm_tiling_data, block_dim);
        aclError sr = aclrtSynchronizeDevice();
        std::fprintf(stderr, "[E14] post-launch device sync ret=%d\\n", static_cast<int>(sr));
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("batch_matmul_transpose", acl_call);
'''
assert s.count(OLD) == 1, f"pattern count={s.count(OLD)}"
open(p, "w").write(s.replace(OLD, NEW))
print("patched E14")
