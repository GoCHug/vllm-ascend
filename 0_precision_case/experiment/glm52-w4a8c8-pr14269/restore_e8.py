#!/usr/bin/env python3
"""撤销 E8 补丁：把 RunOpApiV2 块还原成原来的 OpCommand+SetCustomHandler 写法。"""
import re, sys
ORIG = '''    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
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
pat = re.compile(r"[ \t]*// 官方 TaskQueue 底层接入.*?RunOpApiV2\([^\n]*\);\n", re.S)
p = sys.argv[1]
s = open(p).read()
if "RunOpApiV2" not in s:
    print("already original"); sys.exit(0)
s2, n = pat.subn(ORIG, s, count=1)
if n != 1:
    sys.exit(f"pattern not found n={n}")
open(p, "w").write(s2)
print("restored original adapter")
