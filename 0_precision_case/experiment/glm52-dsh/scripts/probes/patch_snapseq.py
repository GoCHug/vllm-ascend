#!/usr/bin/env python3
"""逐调用快照：看分配器账本里"我们的 tiling 块"是否/何时变成空闲。
在 _v_up_proj 入口（前 8 次调用）取 memory_snapshot，定位含 base 的 segment 与 block，记录状态。
"""
import sys

SFA = "/vllm-workspace/vllm-ascend/vllm_ascend/attention/sfa_v1.py"
MARK = "# ---- SNAPSEQ PROBE (auto inserted) ----"
CALL_OLD = """    def _v_up_proj(self, x):
"""
CALL_NEW = """    def _v_up_proj(self, x):
        _sq_probe()
"""

HELPER = '''

# ---- SNAPSEQ PROBE (auto inserted) ----
import os as _sq_os

_SQ_LOG = "/a3_inference/itask/workdir/gch02599191/glm52ds/snapseq.log"
_SQ_BASE = int(_sq_os.environ.get("SQ_BASE", "0x12c1cf4bc200"), 16)
_SQ_SIZE = 73728
_SQ_N = [0]


def _sq_probe():
    if _sq_os.environ.get("SQ_ON") is None or _SQ_N[0] >= 10:
        return
    _SQ_N[0] += 1
    try:
        snap = torch.npu.memory_snapshot()
        lo, hi = _SQ_BASE, _SQ_BASE + _SQ_SIZE
        found = []
        for seg in snap:
            saddr = seg.get("address", 0)
            stot = seg.get("total_size", 0)
            if saddr + stot <= lo or saddr >= hi:
                continue
            blocks = []
            for b in seg.get("blocks", []):
                ba, bs = b.get("address", 0), b.get("size", 0)
                if ba + bs > lo and ba < hi:
                    blocks.append((hex(ba), bs, b.get("requested_size"), b.get("state")))
            found.append((hex(saddr), stot, seg.get("allocated_size"), blocks))
        with open(_SQ_LOG, "a") as f:
            f.write(f"call#{_SQ_N[0]} pid={_sq_os.getpid()} base={hex(_SQ_BASE)} "
                    f"allocated={torch.npu.memory_allocated()} reserved={torch.npu.memory_reserved()} "
                    f"segs={found}\\n")
    except Exception as e:
        try:
            with open(_SQ_LOG, "a") as f:
                f.write(f"call#{_SQ_N[0]} ERR {type(e).__name__}: {e}\\n")
        except Exception:
            pass
'''


def main():
    rev = "--revert" in sys.argv
    s = open(SFA).read()
    if rev:
        if MARK in s:
            s = s[: s.index(MARK)].rstrip() + "\n"
            s = s.replace(CALL_NEW, CALL_OLD, 1)
            open(SFA, "w").write(s)
            print("reverted")
        return
    if MARK in s:
        print("already patched")
        return
    assert CALL_OLD in s
    s = s.replace(CALL_OLD, CALL_NEW, 1) + HELPER
    open(SFA, "w").write(s)
    print("patched snapseq")


if __name__ == "__main__":
    main()
