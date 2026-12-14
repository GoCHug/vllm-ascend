#!/usr/bin/env python3
"""E15: 喂给自定义算子前先 x.clone()（切断与生产者 buffer 的共享，并延长生命周期）。"""
import sys
p = sys.argv[1]
s = open(p).read()
if "E15_CLONE" in s:
    print("already patched"); sys.exit(0)
old = "            res = torch.empty((num_input_tokens, self.local_num_heads, self.v_head_dim), dtype=x.dtype, device=x.device)"
new = ("            x = x.clone()  # E15_CLONE: 独立拷贝，切断与生产者 buffer 的共享\n" + old)
assert s.count(old) == 1, s.count(old)
open(p, "w").write(s.replace(old, new, 1))
print("patched E15 clone")
