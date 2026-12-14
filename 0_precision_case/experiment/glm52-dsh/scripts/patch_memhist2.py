#!/usr/bin/env python3
"""第4步工具A（改进版）：在 forward 入口就开启显存历史记录（这样能抓到 torch.cat 的分配/释放），
第 N 次 forward 时 dump 快照。
"""
import sys

F = "/vllm-workspace/vllm-ascend/vllm_ascend/attention/sfa_v1.py"
MARK = "# [DSH-MEMHIST2]"
OLD = """        assert output is not None, "Output tensor must be provided."
"""
NEW = """        assert output is not None, "Output tensor must be provided."
        _dsh_memhist2()  # [DSH-MEMHIST2]
"""

HELPER = '''

# [DSH-MEMHIST2] 从 forward 入口开始记录显存分配/释放（含 Python 栈）
import os as _d2_os

_D2_N = [0]


def _dsh_memhist2():
    if _d2_os.environ.get("DSH_MEMHIST") is None:
        return
    import torch as _t

    _D2_N[0] += 1
    if _D2_N[0] == 1:
        try:
            _t.npu.memory._record_memory_history(enabled="all", context="all", stacks="all")
            print("[DSH-MEMHIST2] recording started", flush=True)
        except Exception as e:
            print(f"[DSH-MEMHIST2] record failed: {e}", flush=True)
    elif _D2_N[0] == int(_d2_os.environ.get("DSH_MEMHIST_AT", "20")):
        path = _d2_os.environ.get("DSH_MEMHIST_OUT", "/a3_inference/itask/workdir/glm52dsh/artifacts/memhist2.pickle")
        try:
            _t.npu.memory._dump_snapshot(path)
            print(f"[DSH-MEMHIST2] snapshot -> {path}", flush=True)
        except Exception as e:
            print(f"[DSH-MEMHIST2] dump failed: {e}", flush=True)
'''


def main():
    rev = "--revert" in sys.argv
    s = open(F).read()
    if rev:
        if MARK not in s:
            print("nothing to revert")
            return
        s = s[: s.index("\n\n# [DSH-MEMHIST2]")].rstrip() + "\n"
        s = s.replace(NEW, OLD, 1)
        open(F, "w").write(s)
        print("reverted")
        return
    if MARK in s:
        print("already patched")
        return
    assert OLD in s, "anchor not found"
    open(F, "w").write(s.replace(OLD, NEW, 1) + HELPER)
    print("patched: memhist2 at forward entry")


if __name__ == "__main__":
    main()
