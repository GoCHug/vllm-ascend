#!/usr/bin/env python3
"""增强版 C++ 裸指针看护（可判定时序）：
- 每次 aclnn 下发递增 op_seq；每次 tiling 写入递增 tiling_seq；
- 命中时打印 op 名、arg 序号、ptr/bytes、张量 ndim/前 3 维/dtype、以及 op_seq / tiling_seq。
tiling_seq>=1 且命中 => tiling 已存在时仍被撞地址（重复分配）；tiling_seq==0 => 属于"先释放后复用"，良性。
"""
import sys

TILING = "/vllm-workspace/vllm-ascend/csrc/batch_matmul_transpose/op_host/batch_matmul_transpose.h"
OPAPI = "/vllm-workspace/vllm-ascend/csrc/aclnn_torch_adapter/op_api_common.h"

WATCH = r'''namespace vllm_ascend {
inline uintptr_t &bmt_block_base()
{
    static uintptr_t v = 0;
    return v;
}
inline void bmt_block_set_base(uintptr_t base)
{
    bmt_block_base() = base;
}
inline long &bmt_tiling_seq()
{
    static long v = 0;
    return v;
}
inline long &bmt_op_seq()
{
    static long v = 0;
    return v;
}
inline bool bmt_block_range(uintptr_t *lo, uintptr_t *hi)
{
    const uintptr_t b = bmt_block_base();
    if (b == 0) { return false; }
    *lo = b;
    *hi = b + 73728;
    return true;
}
}  // namespace vllm_ascend

namespace bmt_watch {
struct PtrRec {
    uintptr_t lo;
    uintptr_t hi;
    long ndim;
    long d0;
    long d1;
    long dtype;
};
inline void collect(std::vector<PtrRec> &v, const at::Tensor &t)
{
    if (!t.defined()) { return; }
    uintptr_t p = reinterpret_cast<uintptr_t>(t.data_ptr());
    const auto &sz = t.sizes();
    v.push_back({p, p + static_cast<uintptr_t>(t.numel()) * static_cast<uintptr_t>(t.itemsize()),
                 static_cast<long>(sz.size()),
                 sz.size() > 0 ? static_cast<long>(sz[0]) : -1,
                 sz.size() > 1 ? static_cast<long>(sz[1]) : -1,
                 static_cast<long>(t.scalar_type())});
}
template <typename T>
inline void collect(std::vector<PtrRec> &, const T &)
{
}
template <typename... Ts>
inline std::vector<PtrRec> collect_all(const Ts &...args)
{
    std::vector<PtrRec> v;
    (collect(v, args), ...);
    return v;
}
inline void check(const char *op, const std::vector<PtrRec> &v)
{
    const long seq = vllm_ascend::bmt_op_seq()++;
    uintptr_t lo = 0, hi = 0;
    if (!vllm_ascend::bmt_block_range(&lo, &hi)) { return; }
    for (size_t i = 0; i < v.size(); ++i) {
        const auto &r = v[i];
        if (r.hi > lo && r.lo < hi) {
            fprintf(stderr,
                    "[BMT_WATCH] HIT op=%s arg#%zu ptr=0x%llx bytes=%llu ndim=%ld d0=%ld d1=%ld dtype=%ld "
                    "op_seq=%ld tiling_seq=%ld block=[0x%llx,0x%llx)\n",
                    op, i, static_cast<unsigned long long>(r.lo), static_cast<unsigned long long>(r.hi - r.lo),
                    r.ndim, r.d0, r.d1, r.dtype, seq, vllm_ascend::bmt_tiling_seq(),
                    static_cast<unsigned long long>(lo), static_cast<unsigned long long>(hi));
        }
    }
}
}  // namespace bmt_watch

#define EXEC_NPU_CMD(aclnn_api, ...)'''

MACRO_OLD = """    auto acl_call = [converted_params, workspace_addr, workspace_size,        \\
                     acl_stream, executor]() -> int {                         \\"""
MACRO_NEW = """    auto bmt_ptrs = bmt_watch::collect_all(__VA_ARGS__);                      \\
    auto acl_call = [converted_params, workspace_addr, workspace_size,        \\
                     acl_stream, executor, bmt_ptrs]() -> int {               \\
      bmt_watch::check(#aclnn_api, bmt_ptrs);                                 \\"""

T_ANCHOR = "    if (batchIdx >= 0 && batchIdx < MAX_CAPTURE_NUM) {"
T_INSERT = """    vllm_ascend::bmt_tiling_seq()++;
    vllm_ascend::bmt_block_set_base(reinterpret_cast<uintptr_t>(global_tiling_data.data_ptr()));
""" + T_ANCHOR


def main():
    rev = "--revert" in sys.argv
    # tiling
    raw = open(TILING, "rb").read()
    crlf = b"\r\n" in raw
    s = raw.decode("utf-8").replace("\r\n", "\n")
    if rev:
        s = s.replace(T_INSERT, T_ANCHOR, 1)
    else:
        if "bmt_tiling_seq" not in s:
            assert T_ANCHOR in s, "tiling anchor"
            s = s.replace(T_ANCHOR, T_INSERT, 1)
    open(TILING, "w", newline="").write(s.replace("\n", "\r\n") if crlf else s)

    # op_api_common
    o = open(OPAPI).read()
    m = "#define EXEC_NPU_CMD(aclnn_api, ...)"
    if rev:
        if "namespace bmt_watch {" in o:
            st = o.find("namespace vllm_ascend {\ninline uintptr_t &bmt_block_base()")
            en = o.find(m, st)
            o = o[:st] + m + o[en + len(m):]
            o = o.replace(MACRO_NEW, MACRO_OLD, 1)
    else:
        if "bmt_watch" not in o:
            assert m in o, "macro anchor"
            o = o.replace(m, WATCH, 1)
            assert MACRO_OLD in o, "lambda anchor"
            o = o.replace(MACRO_OLD, MACRO_NEW, 1)
    open(OPAPI, "w").write(o)
    print("reverted" if rev else "patched watch2")


if __name__ == "__main__":
    main()
