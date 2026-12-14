#!/usr/bin/env python3
"""把 torch.cat 产出的 query 前 72B 打出来（hex word），用于和 tiling block 被覆盖后的内容逐字节比对。
如果两者完全一致 => 直接证明"块里出现的就是 cat 的输出"。
"""
import sys

D = "/vllm-workspace/vllm-ascend/vllm_ascend/device/device_op.py"
MARK = "# ---- QDUMP PROBE (auto inserted) ----"
OLD = "        query = torch.cat([ql_nope, q_pe], dim=-1).contiguous()\n"
NEW = OLD + """        _qd_probe(query)
"""

HELPER = '''

# ---- QDUMP PROBE (auto inserted) ----
import os as _qd_os

_QD_LOG = "/a3_inference/itask/workdir/gch02599191/glm52ds/qdump.log"
_QD_N = [0]


def _qd_probe(q):
    if _qd_os.environ.get("QD_ON") is None or _QD_N[0] >= 3:
        return
    _QD_N[0] += 1
    try:
        raw = q.view(torch.uint8).flatten()[:72].cpu().numpy().tobytes()
        words = [int.from_bytes(raw[i * 4:i * 4 + 4], "little") for i in range(18)]
        with open(_QD_LOG, "a") as f:
            f.write(f"call#{_QD_N[0]} pid={_qd_os.getpid()} query_ptr=0x{q.data_ptr():x} "
                    f"words={','.join(map(str, words))}\\n")
    except Exception as e:
        try:
            with open(_QD_LOG, "a") as f:
                f.write(f"call#{_QD_N[0]} ERR {type(e).__name__}: {e}\\n")
        except Exception:
            pass
'''


def main():
    rev = "--revert" in sys.argv
    s = open(D).read()
    if rev:
        if MARK in s:
            s = s[: s.index(MARK)].rstrip() + "\n"
            s = s.replace(NEW, OLD, 1)
            open(D, "w").write(s)
            print("reverted")
        return
    if MARK in s:
        print("already patched")
        return
    assert OLD in s
    open(D, "w").write(s.replace(OLD, NEW, 1) + HELPER)
    print("patched qdump")


if __name__ == "__main__":
    main()
