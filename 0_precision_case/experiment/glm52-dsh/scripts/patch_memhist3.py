#!/usr/bin/env python3
"""工具A 最终版：只在【非 profile run】的 forward 上开启记录，
请求内第 N 个 forward dump —— 保证"query 的 alloc/free + tiling 的 alloc"都在同一个快照里。
"""
import sys

F = "/vllm-workspace/vllm-ascend/vllm_ascend/attention/sfa_v1.py"
MARK = "# [DSH-MEMHIST3]"
OLD = """        assert output is not None, "Output tensor must be provided."
"""
NEW = """        assert output is not None, "Output tensor must be provided."
        _dsh_memhist3()  # [DSH-MEMHIST3]
"""

HELPER = '''

# [DSH-MEMHIST3] 只在首请求（非 profile run）里记录，窗口小、trace 完整
import os as _d3_os

_D3_N = [0]


def _dsh_memhist3():
    if _d3_os.environ.get("DSH_MEMHIST3") is None:
        return
    import torch as _t

    try:
        from vllm_ascend.attention.utils import _EXTRA_CTX  # noqa: F401
    except Exception:
        try:
            from vllm_ascend.attention.sfa_v1 import _EXTRA_CTX  # noqa: F401
        except Exception:
            _EXTRA_CTX = None
    if _EXTRA_CTX is not None and getattr(_EXTRA_CTX, "in_profile_run", False):
        return  # profile run 阶段不记录（那是热身，不关心）
    _D3_N[0] += 1
    if _D3_N[0] == 1:
        try:
            _t.npu.memory._record_memory_history(enabled="all", context="all", stacks="all")
            print("[DSH-MEMHIST3] recording started (first request)", flush=True)
        except Exception as e:
            print(f"[DSH-MEMHIST3] record failed: {e}", flush=True)
    elif _D3_N[0] == int(_d3_os.environ.get("DSH_MEMHIST3_AT", "6")):
        path = _d3_os.environ.get("DSH_MEMHIST3_OUT", "/a3_inference/itask/workdir/glm52dsh/artifacts/memhist3.pickle")
        try:
            _t.npu.memory._dump_snapshot(path)
            print(f"[DSH-MEMHIST3] snapshot -> {path}", flush=True)
        except Exception as e:
            print(f"[DSH-MEMHIST3] dump failed: {e}", flush=True)
'''


def main():
    rev = "--revert" in sys.argv
    s = open(F).read()
    if rev:
        if MARK not in s:
            print("nothing to revert")
            return
        s = s[: s.index("\n\n# [DSH-MEMHIST3]")].rstrip() + "\n"
        s = s.replace(NEW, OLD, 1)
        open(F, "w").write(s)
        print("reverted")
        return
    if MARK in s:
        print("already patched")
        return
    assert OLD in s, "anchor not found"
    open(F, "w").write(s.replace(OLD, NEW, 1) + HELPER)
    print("patched: memhist3 (request-only window)")


if __name__ == "__main__":
    main()
