#!/usr/bin/env python3
"""第三点探针：在 _v_up_proj 返回后（Python 侧）立刻回读 tiling block。
配合 C++ 侧 AT_CALL / AT_LAUNCH 两点，可判定写方是"我们 op 之前入队的 kernel"还是"之后入队的"。
"""
import sys

SFA = "/vllm-workspace/vllm-ascend/vllm_ascend/attention/sfa_v1.py"
MARK = "# ---- 3POINT PROBE (auto inserted) ----"
CALL_OLD = """        attn_output = self._v_up_proj(attn_output)
"""
CALL_NEW = """        attn_output = self._v_up_proj(attn_output)
        _tp_probe()
"""

HELPER = '''

# ---- 3POINT PROBE (auto inserted) ----
import os as _tp_os

_TP_LOG = "/a3_inference/itask/workdir/gch02599191/glm52ds/three_point.log"
_TP_BASE = int(_tp_os.environ.get("TP_BASE", "0x12c1cf4bc200"), 16)
_TP_N = [0]


def _tp_probe():
    if _tp_os.environ.get("TP_ON") is None or _TP_N[0] >= 8:
        return
    _TP_N[0] += 1
    try:
        import torch as _t
        slot = _TP_BASE + 72  # m=2 → slot 1
        buf = _t.empty(72, dtype=_t.uint8, device="cpu")
        _t.npu.synchronize()  # 等此前入队的设备工作全部完成
        src = _t.frombuffer((_t.ByteTensor(0)).numpy().tobytes(), dtype=_t.uint8) if False else None
        # 用 acl 直接 D2H 读（避免额外 tensor 分配干扰）
        from acl.rt import memcpy as _aclcpy
        raw = bytearray(72)
        _aclcpy(0, 72, slot, raw)  # 0 = ACL_MEMCPY_DEVICE_TO_HOST
        w = [int.from_bytes(raw[i * 4:i * 4 + 4], "little") for i in range(8)]
        ok = (w[1] == 2) and (w[2] == 512)
        with open(_TP_LOG, "a") as f:
            f.write(f"call#{_TP_N[0]} pid={_tp_os.getpid()} AFTER_VUP ok={int(ok)} w={','.join(map(str, w))}\\n")
    except Exception as e:
        try:
            with open(_TP_LOG, "a") as f:
                f.write(f"call#{_TP_N[0]} ERR {type(e).__name__}: {e}\\n")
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
    print("patched 3point")


if __name__ == "__main__":
    main()
