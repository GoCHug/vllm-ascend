#!/usr/bin/env python3
"""第4步工具A：在 worker 进程里开启 torch_npu.npu.memory._record_memory_history，
第 N 次 _v_up_proj 时 dump 快照（含每次分配/释放的 Python 栈）。
用法: python3 patch_memhist.py [--revert]
"""
import sys

F = "/vllm-workspace/vllm-ascend/vllm_ascend/attention/sfa_v1.py"
MARK = "# [DSH-MEMHIST]"
OLD = """        attn_output = self._v_up_proj(attn_output)
"""
NEW = """        _dsh_memhist()  # [DSH-MEMHIST]
        attn_output = self._v_up_proj(attn_output)
"""

HELPER = '''

# [DSH-MEMHIST] 记录显存分配/释放历史（含 Python 栈），第 6 次调用时落盘
import os as _dsh_os

_DSH_N = [0]


def _dsh_memhist():
    if _dsh_os.environ.get("DSH_MEMHIST") is None:
        return
    import torch as _t

    _DSH_N[0] += 1
    if _DSH_N[0] == 1:
        try:
            _t.npu.memory._record_memory_history(enabled="all", context="all", stacks="all")
        except Exception as e:
            print(f"[DSH-MEMHIST] record failed: {e}", flush=True)
    elif _DSH_N[0] == 6:
        path = _dsh_os.environ.get("DSH_MEMHIST_OUT", "/a3_inference/itask/workdir/glm52dsh/artifacts/memhist.pickle")
        try:
            _t.npu.memory._dump_snapshot(path)
            print(f"[DSH-MEMHIST] snapshot -> {path}", flush=True)
        except Exception as e:
            print(f"[DSH-MEMHIST] dump failed: {e}", flush=True)
'''


def main():
    rev = "--revert" in sys.argv
    s = open(F).read()
    if rev:
        if MARK not in s:
            print("nothing to revert")
            return
        s = s[: s.index("\n\n# [DSH-MEMHIST]")].rstrip() + "\n"
        s = s.replace(NEW, OLD, 1)
        open(F, "w").write(s)
        print("reverted")
        return
    if MARK in s:
        print("already patched")
        return
    assert OLD in s, "anchor not found"
    open(F, "w").write(s.replace(OLD, NEW, 1) + HELPER)
    print("patched: memory history recorder")


if __name__ == "__main__":
    main()
