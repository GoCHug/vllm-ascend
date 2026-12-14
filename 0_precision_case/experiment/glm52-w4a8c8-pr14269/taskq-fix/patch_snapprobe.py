#!/usr/bin/env python3
"""第三轮探针：用 torch.npu.memory_snapshot() 查"tiling buffer 那段地址到底归谁"。
- 从 tiling_addr_<pid>.txt 读 C++ 记录的 base（允许重试，直到文件出现）
- 扫描 snapshot，找出与 [base, base+73728) 相交的 segment/block，打印 block 状态
"""
import sys

SFA = "/vllm-workspace/vllm-ascend/vllm_ascend/attention/sfa_v1.py"
MARK = "# ---- SNAP PROBE (auto inserted) ----"

CALL_OLD = """        attn_output = self._v_up_proj(attn_output)
"""
CALL_NEW = """        _snap_probe()
        attn_output = self._v_up_proj(attn_output)
"""

HELPER = '''

# ---- SNAP PROBE (auto inserted) ----
import os as _sp_os

_SP_LOG = "/a3_inference/itask/workdir/gch02599191/glm52ds/snapprobe.log"
_SP_TRIES = [0]
_SP_DONE = [False]
_SP_BYTES = 73728


def _sp_base():
    try:
        with open(f"/a3_inference/itask/workdir/gch02599191/glm52ds/tiling_addr_{_sp_os.getpid()}.txt") as f:
            return int(f.readline().split()[1])
    except Exception:
        return None


def _snap_probe():
    if _SP_DONE[0] or _SP_TRIES[0] > 6:
        return
    base = _sp_base()
    _SP_TRIES[0] += 1
    if base is None:
        return
    _SP_DONE[0] = True
    try:
        snap = torch.npu.memory_snapshot()
        hits = []
        for seg in snap:
            saddr = seg.get("address", 0)
            stot = seg.get("total_size", 0)
            if saddr + stot <= base or saddr >= base + _SP_BYTES:
                continue
            seg_hit = {
                "seg": (saddr, stot, seg.get("allocated_size"), seg.get("segment_type")),
                "blocks": [],
            }
            for b in seg.get("blocks", []):
                baddr = b.get("address", 0)
                bsize = b.get("size", 0)
                if baddr + bsize > base and baddr < base + _SP_BYTES:
                    seg_hit["blocks"].append(
                        (baddr, bsize, b.get("requested_size"), b.get("state"), b.get("stream"))
                    )
            hits.append(seg_hit)
        with open(_SP_LOG, "a") as f:
            f.write(f"=== pid={_sp_os.getpid()} base={base} bytes={_SP_BYTES} "
                    f"allocated={torch.npu.memory_allocated()} reserved={torch.npu.memory_reserved()} ===\\n")
            if not hits:
                f.write("  NO_SEGMENT_CONTAINS_BASE\\n")
            for h in hits:
                f.write(f"  segment={h['seg']}\\n")
                for b in h["blocks"]:
                    f.write(f"    block addr={b[0]} size={b[1]} requested={b[2]} state={b[3]} stream={b[4]}\\n")
    except Exception as e:
        try:
            with open(_SP_LOG, "a") as f:
                f.write(f"  ERR {type(e).__name__}: {e}\\n")
        except Exception:
            pass
'''


def main():
    rev = "--revert" in sys.argv
    src = open(SFA).read()
    if rev:
        if MARK in src:
            src = src[: src.index(MARK)].rstrip() + "\n"
            src = src.replace(CALL_NEW, CALL_OLD, 1)
            open(SFA, "w").write(src)
            print("reverted")
        return
    if MARK in src:
        print("already patched")
        return
    assert CALL_OLD in src
    src = src.replace(CALL_OLD, CALL_NEW, 1) + HELPER
    open(SFA, "w").write(src)
    print("patched snapprobe")


if __name__ == "__main__":
    main()
