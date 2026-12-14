#!/usr/bin/env python3
"""异步 D2D 快照版：cat 之后把 query 前 72B 拷到常驻 buffer（不 sync host），
请求结束后统一 dump。避免"探针同步把竞态消掉"。
"""
import sys

D = "/vllm-workspace/vllm-ascend/vllm_ascend/device/device_op.py"
MARK = "# ---- QDUMP2 PROBE (auto inserted) ----"
OLD = "        query = torch.cat([ql_nope, q_pe], dim=-1).contiguous()\n"
NEW = OLD + """        _qd2_snap(query)
"""

HELPER = '''

# ---- QDUMP2 PROBE (auto inserted) ----
import os as _qd2_os

_QD2_LOG = "/a3_inference/itask/workdir/gch02599191/glm52ds/qdump2.log"
_QD2_N = [0]
_QD2_BUF = {}


def _qd2_snap(q):
    if _qd2_os.environ.get("QD2_ON") is None:
        return
    import torch as _t

    if _QD2_N[0] >= 3:
        return
    i = _QD2_N[0]
    _QD2_N[0] += 1
    try:
        buf = _QD2_BUF.get(i)
        if buf is None:
            buf = _t.empty(72, dtype=_t.uint8, device=q.device)
            _QD2_BUF[i] = buf
        buf.copy_(q.view(_t.uint8).flatten()[:72])   # D2D 异步，不 sync host
        _QD2_BUF[("ptr", i)] = q.data_ptr()
    except Exception:
        pass


def _qd2_dump():
    if _qd2_os.environ.get("QD2_ON") is None:
        return
    try:
        import torch as _t

        with open(_QD2_LOG, "a") as f:
            for i in sorted(k for k in _QD2_BUF if isinstance(k, int)):
                raw = _QD2_BUF[i].cpu().numpy().tobytes()
                words = [int.from_bytes(raw[j * 4:j * 4 + 4], "little") for j in range(18)]
                f.write(f"snap#{i} pid={_qd2_os.getpid()} query_ptr=0x{_QD2_BUF[('ptr', i)]:x} "
                        f"words={','.join(map(str, words))}\\n")
    except Exception:
        pass


import atexit as _qd2_atexit

_qd2_atexit.register(_qd2_dump)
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
    print("patched qdump2")


if __name__ == "__main__":
    main()
