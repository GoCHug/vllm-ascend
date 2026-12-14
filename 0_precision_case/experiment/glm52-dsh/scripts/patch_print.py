#!/usr/bin/env python3
"""实验：在 batch_matmul_transpose 调用前加一句 print，看是否能规避（纯 host 侧延时）。
用法: python3 patch_print.py [--revert]
"""
import sys

F = "/vllm-workspace/vllm-ascend/vllm_ascend/attention/sfa_v1.py"
MARK = "[DSH-PRINT]"
OLD = """            res = torch.empty((num_input_tokens, self.local_num_heads, self.v_head_dim), dtype=x.dtype, device=x.device)
            torch.ops._C_ascend.batch_matmul_transpose(x, self.W_UV, res)
"""
NEW = """            res = torch.empty((num_input_tokens, self.local_num_heads, self.v_head_dim), dtype=x.dtype, device=x.device)
            if os.environ.get("DSH_PRINT") is not None:  # [DSH-PRINT]
                print(f"[DSH-PRINT] before bmm_trans m={num_input_tokens}", flush=True)  # [DSH-PRINT]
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
    if "\nimport os" not in s:
        s = s.replace("import torch\n", "import os\nimport torch\n", 1)
    open(F, "w").write(s.replace(OLD, NEW, 1))
    print("patched: print before batch_matmul_transpose")


if __name__ == "__main__":
    main()
