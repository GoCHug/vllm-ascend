#!/usr/bin/env python3
"""用 TorchDispatchMode 拦截所有算子，检查哪个算子用的张量地址落在 tiling block 内。
命中即"使用者/写方"。
"""
import sys

SFA = "/vllm-workspace/vllm-ascend/vllm_ascend/attention/sfa_v1.py"
MARK = "# ---- ADDR WATCH (auto inserted) ----"

CALL_OLD = """        attn_output = self._v_up_proj(attn_output)
"""
CALL_NEW = """        _aw_maybe_start()
        attn_output = self._v_up_proj(attn_output)
"""

HELPER = '''

# ---- ADDR WATCH (auto inserted) ----
import os as _aw_os
import traceback as _aw_tb

_AW_LOG = "/a3_inference/itask/workdir/gch02599191/glm52ds/addrwatch.log"
_AW_TGT = int(_aw_os.environ.get("AW_TGT", "0x12c1cf4bc200"), 16)
_AW_SIZE = 73728
_AW_LO, _AW_HI = _AW_TGT, _AW_TGT + _AW_SIZE
_AW_CAP = int(_aw_os.environ.get("AW_CAP", "20000"))
_AW = {"mode": None, "n": 0, "hits": 0, "done": False}


def _aw_tensors(obj, depth=0):
    import torch as _t
    if depth > 3:
        return
    if isinstance(obj, _t.Tensor):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for o in obj:
            yield from _aw_tensors(o, depth + 1)
    elif isinstance(obj, dict):
        for o in obj.values():
            yield from _aw_tensors(o, depth + 1)


def _aw_log(msg):
    try:
        with open(_AW_LOG, "a") as f:
            f.write(msg + "\\n")
    except Exception:
        pass


try:
    from torch.utils._python_dispatch import TorchDispatchMode as _AW_TDM

    class _AWMode(_AW_TDM):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            _AW["n"] += 1
            try:
                for t in list(_aw_tensors(out)) + list(_aw_tensors(args)):
                    p = t.data_ptr()
                    n = t.numel() * t.element_size()
                    if p + n > _AW_LO and p < _AW_HI:
                        _AW["hits"] += 1
                        if _AW["hits"] <= 20:
                            st = "".join(_aw_tb.format_stack()[-6:-1]).replace("\\n", " | ")
                            _aw_log(f"HIT func={func} ptr={hex(p)} bytes={n} shape={tuple(t.shape)} "
                                    f"dtype={t.dtype} | {st}")
            except Exception as e:
                _aw_log(f"ERR {type(e).__name__}: {e}")
            if _AW["n"] >= _AW_CAP and not _AW["done"]:
                _AW["done"] = True
                _aw_log(f"CAP reached n={_AW['n']} hits={_AW['hits']}")
            return out
except Exception as _e:  # noqa
    _AWMode = None


def _aw_maybe_start():
    if _AWMode is None or _AW["mode"] is not None or _AW["done"]:
        return
    try:
        m = _AWMode()
        m.__enter__()
        _AW["mode"] = m
        _aw_log(f"START watch {hex(_AW_LO)}..{hex(_AW_HI)}")
    except Exception as e:
        _aw_log(f"START_ERR {e}")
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
    print("patched addrwatch")


if __name__ == "__main__":
    main()
