#!/usr/bin/env python3
"""第二轮地址探针：把 impl 上所有张量属性 + o_proj 的 aclnn 参数 + kv_cache 的地址都打出来，
与 C++ 侧记录的 tiling buffer 区间做重叠判定，找出"外来内容"的主人。"""
import sys

SFA = "/vllm-workspace/vllm-ascend/vllm_ascend/attention/sfa_v1.py"
MARK = "# ---- PTR PROBE2 (auto inserted) ----"

CALL_OLD = """        attn_output = self._v_up_proj(attn_output)
"""
CALL_NEW = """        if _PP2_ON:
            _pp2_probe(self, kv_cache)
        attn_output = self._v_up_proj(attn_output)
"""

HELPER = '''

# ---- PTR PROBE2 (auto inserted) ----
import os as _pp2_os

_PP2_ON = _pp2_os.environ.get("BMT_PTR_CHK") is not None
_PP2_LOG = "/a3_inference/itask/workdir/gch02599191/glm52ds/ptrprobe2.log"
_PP2_DONE = [False]


def _pp2_addr():
    try:
        with open(f"/a3_inference/itask/workdir/gch02599191/glm52ds/tiling_addr_{_pp2_os.getpid()}.txt") as f:
            return int(f.readline().split()[1])
    except Exception:
        return None


def _pp2_emit(f, tag, t):
    try:
        if isinstance(t, torch.Tensor):
            f.write(f"{tag} ptr={t.data_ptr()} bytes={t.numel() * t.element_size()}\\n")
    except Exception:
        pass


def _pp2_probe(impl, kv_cache):
    if not _PP2_ON or _PP2_DONE[0]:
        return
    _PP2_DONE[0] = True
    try:
        base = _pp2_addr()
        with open(_PP2_LOG, "a") as f:
            f.write(f"=== pid={_pp2_os.getpid()} tiling_base={base} ===\\n")
            for name, val in list(vars(impl).items()):
                _pp2_emit(f, f"impl.{name}", val)
            for k, v in (type(impl).o_proj_full_pools or {}).items():
                _pp2_emit(f, f"pool[{str(k)[:50]}]", v)
            for name, val in (getattr(impl, "o_proj_full_aclnn_input_params", {}) or {}).items():
                _pp2_emit(f, f"full_aclnn.{name}", val)
            for name, val in (getattr(impl, "o_proj_tp_aclnn_input_params", {}) or {}).items():
                _pp2_emit(f, f"tp_aclnn.{name}", val)
            if kv_cache is not None:
                for i, t in enumerate(kv_cache):
                    _pp2_emit(f, f"kv_cache[{i}]", t)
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
    print("patched ptrprobe2")


if __name__ == "__main__":
    main()
