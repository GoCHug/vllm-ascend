#!/usr/bin/env python3
"""E10B: handler 内设备级同步（aclrtSynchronizeDevice，无 stream 参数）+ 打印返回值。
用途：正向对照——确认 handler 里的同步调用确实生效，并区分"跨流依赖"与"同步没生效"。
"""
import sys

p = sys.argv[1]
s = open(p).read()
if "E10B" in s:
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
NEW = '''    // E10B: 官方底层接入 + handler 内设备级同步（正向对照）
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    auto acl_call = [=]() -> int {
        aclError sr = aclrtSynchronizeDevice();
        std::fprintf(stderr, "[E10B] aclrtSynchronizeDevice ret=%d\\n", static_cast<int>(sr));
        batch_matmul_transpose_impl(stream, gm_a, gm_b, gm_c, gm_tiling_data, block_dim);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("batch_matmul_transpose", acl_call);
'''
assert s.count(OLD) == 1, f"orig pattern count={s.count(OLD)}"
open(p, "w").write(s.replace(OLD, NEW))
print("patched E10B")
