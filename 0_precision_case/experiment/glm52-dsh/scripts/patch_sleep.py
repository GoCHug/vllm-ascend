#!/usr/bin/env python3
"""边界实验：在算子调用前 sleep N 毫秒（DSH_SLEEP_MS），验证"host 慢到设备追上来"是否能规避。"""
import sys

F = "/vllm-workspace/vllm-ascend/vllm_ascend/attention/sfa_v1.py"
MARK = "[DSH-SLEEP]"
OLD = """            res = torch.empty((num_input_tokens, self.local_num_heads, self.v_head_dim), dtype=x.dtype, device=x.device)
            torch.ops._C_ascend.batch_matmul_transpose(x, self.W_UV, res)
"""
NEW = """            res = torch.empty((num_input_tokens, self.local_num_heads, self.v_head_dim), dtype=x.dtype, device=x.device)
            if os.environ.get("DSH_SLEEP_MS") is not None:  # [DSH-SLEEP]
                time.sleep(int(os.environ["DSH_SLEEP_MS"]) / 1000.0)  # [DSH-SLEEP]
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
        s = s.replace("import torch\n", "import os\nimport time\nimport torch\n", 1)
    elif "\nimport time" not in s:
        s = s.replace("\nimport os\n", "\nimport os\nimport time\n", 1)
    open(F, "w").write(s.replace(OLD, NEW, 1))
    print("patched: sleep before batch_matmul_transpose")


if __name__ == "__main__":
    main()
