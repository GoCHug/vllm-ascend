#!/usr/bin/env python3
"""E9: 在 handler 内 launch 前显式 aclrtSynchronizeStream —— 判别"顺序违规"还是"载荷缺依赖"。"""
import sys
p = sys.argv[1]
s = open(p).read()
if "E9_SYNC" in s:
    print("already patched"); sys.exit(0)
old = "        batch_matmul_transpose_impl(stream, gm_a, gm_b, gm_c, gm_tiling_data, block_dim);"
new = ("        aclrtSynchronizeStream(stream);  // E9_SYNC: 强制此前提交在设备侧完成\n"
       "        batch_matmul_transpose_impl(stream, gm_a, gm_b, gm_c, gm_tiling_data, block_dim);")
assert s.count(old) == 1, s.count(old)
open(p, "w").write(s.replace(old, new))
print("patched E9")
