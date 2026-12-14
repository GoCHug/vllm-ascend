#!/usr/bin/env python3
"""E8: 把裸 kernel 直调改成官方 TaskQueue 底层接入（OpCommand::RunOpApiV2）。

用法: python3 patch_e8.py <path/to/batch_matmul_transpose_torch_adpt.h>
"""
import re
import sys

NEW = '''    // 官方 TaskQueue 底层接入（docs .../taskqueue_op_developer/lower_layer_access.md）：
    // Ascend C kernel launch 应走 OpCommand::RunOpApiV2 入队（EXECUTE_OPAPI 任务），
    // 而不是 aclop 路径的 Run()+SetCustomHandler（COMPILE_AND_EXECUTE 任务）。
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);  // 不清空队列
    auto acl_call = [=]() -> int {
        batch_matmul_transpose_impl(stream, gm_a, gm_b, gm_c, gm_tiling_data, block_dim);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("batch_matmul_transpose", acl_call);
'''

pat = re.compile(
    r"[ \t]*aclrtStream stream = c10_npu::getCurrentNPUStream\(\)\.stream\(\);.*?cmd\.Run\(\);\n",
    re.S,
)

path = sys.argv[1]
src = open(path).read()
if "RunOpApiV2" in src:
    print("already patched")
    sys.exit(0)
new_src, n = pat.subn(NEW, src, count=1)
if n != 1:
    sys.exit(f"pattern not found (n={n})")
open(path, "w").write(new_src)
print("patched E8 RunOpApiV2")
