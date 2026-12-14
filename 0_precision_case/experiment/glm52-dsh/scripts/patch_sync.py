#!/usr/bin/env python3
"""第2步：在自定义算子调用前插入 torch.npu.synchronize()（python 侧规避）。
用法: python3 patch_sync.py [--revert]
"""
import sys

F = "/vllm-workspace/vllm-ascend/vllm_ascend/attention/sfa_v1.py"
MARK = "torch.npu.synchronize()  # [DSH-SYNC]"
OLD = """            res = torch.empty((num_input_tokens, self.local_num_heads, self.v_head_dim), dtype=x.dtype, device=x.device)
            torch.ops._C_ascend.batch_matmul_transpose(x, self.W_UV, res)
"""
NEW = """            res = torch.empty((num_input_tokens, self.local_num_heads, self.v_head_dim), dtype=x.dtype, device=x.device)
            torch.npu.synchronize()  # [DSH-SYNC] 等设备把此前入队的 kernel（含 torch.cat 的写）执行完
            torch.ops._C_ascend.batch_matmul_transpose(x, self.W_UV, res)
"""


def main():
    rev = "--revert" in sys.argv
    s = open(F).read()
    if rev:
        if MARK not in s:
            print("nothing to revert")
            return
        open(F, "w").write(s.replace(NEW, OLD, 1))
        print("reverted")
        return
    if MARK in s:
        print("already patched")
        return
    assert OLD in s, "anchor not found"
    open(F, "w").write(s.replace(OLD, NEW, 1))
    print("patched: sync before batch_matmul_transpose")


if __name__ == "__main__":
    main()
