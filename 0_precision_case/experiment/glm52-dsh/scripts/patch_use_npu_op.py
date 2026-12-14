#!/usr/bin/env python3
"""第3步：让 _v_up_proj 走 torch_npu.npu_transpose_batchmatmul 分支（不调用自定义算子）。
用法: python3 patch_use_npu_op.py [--revert]
"""
import sys

F = "/vllm-workspace/vllm-ascend/vllm_ascend/attention/sfa_v1.py"
MARK = 'os.environ.get("DSH_FORCE_NPU_OP") is None  # [DSH-NPUOP]'
OLD = """            and hasattr(torch.ops._C_ascend, "batch_matmul_transpose")
            and num_input_tokens <= BMM_TRANS_MAX_SUPPORTED_TOKENS
        ):
"""
NEW = """            and hasattr(torch.ops._C_ascend, "batch_matmul_transpose")
            and num_input_tokens <= BMM_TRANS_MAX_SUPPORTED_TOKENS
            and os.environ.get("DSH_FORCE_NPU_OP") is None  # [DSH-NPUOP] 设 1 则退回 npu_transpose_batchmatmul
        ):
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
    print("patched: DSH_FORCE_NPU_OP switch")


if __name__ == "__main__":
    main()
