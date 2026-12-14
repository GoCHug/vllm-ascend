#!/usr/bin/env python3
"""地址区间比对探针：
  1) C++ 侧（tiling 头）打一行：静态 tiling buffer 的地址与大小；
  2) Python 侧在 _v_up_proj 打候选常驻 buffer 的地址与大小；
然后离线看谁的 [ptr, ptr+size) 与 tiling buffer 区间重叠 —— 重叠者即"外来内容"的主人。
用法: python3 patch_ptrprobe.py [--revert]
"""
import sys

TILING = "/vllm-workspace/vllm-ascend/csrc/batch_matmul_transpose/op_host/batch_matmul_transpose.h"
SFA = "/vllm-workspace/vllm-ascend/vllm_ascend/attention/sfa_v1.py"
MARK = "# ---- PTR PROBE (auto inserted) ----"

CPP_OLD = """    if (batchIdx >= 0 && batchIdx < MAX_CAPTURE_NUM) {
        aclrtMemcpy(global_tiling_data.data_ptr<uint8_t>() + (tilingSize * batchIdx), tilingSize, &matmulTilingData,
                    tilingSize, ACL_MEMCPY_HOST_TO_DEVICE);"""
CPP_NEW = """    {
        static std::atomic<int> ptr_cnt{0};
        if (std::getenv("BMT_PTR_CHK") != nullptr && ptr_cnt.fetch_add(1) == 0) {
            fprintf(stderr, "[PTRPROBE] tiling_base=%p bytes=%lld pid=%d\\n",
                    reinterpret_cast<void *>(global_tiling_data.data_ptr<uint8_t>()),
                    static_cast<long long>(global_tiling_data.numel()), (int)getpid());
        }
    }
    if (batchIdx >= 0 && batchIdx < MAX_CAPTURE_NUM) {
        aclrtMemcpy(global_tiling_data.data_ptr<uint8_t>() + (tilingSize * batchIdx), tilingSize, &matmulTilingData,
                    tilingSize, ACL_MEMCPY_HOST_TO_DEVICE);"""

PY_HELPER = '''

# ---- PTR PROBE (auto inserted) ----
import os as _pp_os

_PP_ON = _pp_os.environ.get("BMT_PTR_CHK") != None
_PP_LOG = "/a3_inference/itask/workdir/gch02599191/glm52ds/ptrprobe.log"
_PP_CNT = [0]


def _pp_dump(tag, t):
    try:
        if t is None:
            return
        with open(_PP_LOG, "a") as f:
            f.write(f"{tag} ptr={t.data_ptr()} bytes={t.numel() * t.element_size()} "
                    f"shape={tuple(t.shape)} dtype={t.dtype}\\n")
    except Exception:
        pass


def _pp_probe(impl, x, res):
    if not _PP_ON or _PP_CNT[0] >= 3:
        return
    _PP_CNT[0] += 1
    try:
        with open(_PP_LOG, "a") as f:
            f.write(f"=== probe#{_PP_CNT[0]} pid={_pp_os.getpid()} ===\\n")
        _pp_dump("x", x)
        _pp_dump("res", res)
        _pp_dump("W_UV", getattr(impl, "W_UV", None))
        _pp_dump("o_proj.weight", getattr(getattr(impl, "o_proj", None), "weight", None))
        for i, p in enumerate(getattr(impl, "o_proj_full_pools", {}) or {}):
            pass
        pools = type(impl).o_proj_full_pools
        for k, v in pools.items():
            _pp_dump(f"o_proj_full_pool[{str(k)[:60]}]", v)
        for name in ("o_proj_full_pool", "o_proj_full_gather_pool", "o_proj_tp_weight_gather_input"):
            _pp_dump(name, getattr(impl, name, None))
    except Exception:
        pass
'''

PY_CALL_OLD = """            torch.ops._C_ascend.batch_matmul_transpose(x, self.W_UV, res)
"""
PY_CALL_NEW = """            torch.ops._C_ascend.batch_matmul_transpose(x, self.W_UV, res)
            _pp_probe(self, x, res)
"""


def patch_tiling(revert=False):
    raw = open(TILING, "rb").read()
    crlf = b"\r\n" in raw
    src = raw.decode("utf-8").replace("\r\n", "\n")
    if revert:
        if CPP_NEW in src:
            src = src.replace(CPP_NEW, CPP_OLD, 1)
            open(TILING, "w", newline="").write(src.replace("\n", "\r\n") if crlf else src)
            print("tiling reverted")
        return
    if CPP_NEW in src:
        print("tiling already patched")
        return
    assert CPP_OLD in src, "tiling anchor not found"
    src = src.replace(CPP_OLD, CPP_NEW, 1)
    if "#include <unistd.h>" not in src:
        src = src.replace("#include <iostream>", "#include <iostream>\n#include <atomic>\n#include <cstdio>\n#include <cstdlib>\n#include <unistd.h>", 1)
    open(TILING, "w", newline="").write(src.replace("\n", "\r\n") if crlf else src)
    print("tiling patched")


def patch_sfa(revert=False):
    src = open(SFA).read()
    if revert:
        if MARK in src:
            src = src[: src.index(MARK)].rstrip() + "\n"
            src = src.replace(PY_CALL_NEW, PY_CALL_OLD, 1)
            open(SFA, "w").write(src)
            print("sfa reverted")
        return
    if MARK in src:
        print("sfa already patched")
        return
    assert PY_CALL_OLD in src, "sfa call site not found"
    src = src.replace(PY_CALL_OLD, PY_CALL_NEW, 1) + PY_HELPER
    open(SFA, "w").write(src)
    print("sfa patched")


if __name__ == "__main__":
    rev = "--revert" in sys.argv
    patch_tiling(rev)
    patch_sfa(rev)
