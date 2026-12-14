#!/usr/bin/env python3
"""C++ 侧裸指针看护：
1) 在 tiling 头里记录 tiling block 的 [base, base+73728) 并暴露 bmt_block_range()；
2) 在 EXEC_NPU_CMD 宏里，把本次调用所有 at::Tensor 参数的 [ptr,ptr+bytes) 捕获下来，
   在 acl_call（TaskQueue 下发线程执行时刻）检查是否落进 tiling block —— 命中即打印。
用法: python3 patch_cpp_watch.py [--revert]
"""
import sys

TILING = "/vllm-workspace/vllm-ascend/csrc/batch_matmul_transpose/op_host/batch_matmul_transpose.h"
OPAPI = "/vllm-workspace/vllm-ascend/csrc/aclnn_torch_adapter/op_api_common.h"

# ---------- tiling: 记录 block 范围 ----------
T_OLD = """    if (batchIdx >= 0 && batchIdx < MAX_CAPTURE_NUM) {"""
T_NEW = """    vllm_ascend::g_bmt_block_base = reinterpret_cast<uintptr_t>(global_tiling_data.data_ptr());
    if (batchIdx >= 0 && batchIdx < MAX_CAPTURE_NUM) {"""
T_DECL = """namespace vllm_ascend {
inline uintptr_t g_bmt_block_base = 0;
inline bool bmt_block_range(uintptr_t *lo, uintptr_t *hi)
{
    if (g_bmt_block_base == 0) {
        return false;
    }
    *lo = g_bmt_block_base;
    *hi = g_bmt_block_base + 73728;  // 1024 slots * 72B
    return true;
}
}  // namespace vllm_ascend

namespace bmm_trans {"""

# ---------- op_api_common: 声明 + 看护 ----------
O_DECL_ANCHOR = "#define EXEC_NPU_CMD(aclnn_api, ...)"
O_DECL = """namespace vllm_ascend {
bool bmt_block_range(uintptr_t *lo, uintptr_t *hi);
}
namespace bmt_watch {
struct PtrRec {
    uintptr_t lo;
    uintptr_t hi;
};
inline void collect(std::vector<PtrRec> &v, const at::Tensor &t)
{
    if (t.defined()) {
        uintptr_t p = reinterpret_cast<uintptr_t>(t.data_ptr());
        v.push_back({p, p + static_cast<uintptr_t>(t.numel()) * static_cast<uintptr_t>(t.itemsize())});
    }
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
    uintptr_t lo = 0;
    uintptr_t hi = 0;
    if (!vllm_ascend::bmt_block_range(&lo, &hi)) {
        return;
    }
    for (const auto &r : v) {
        if (r.hi > lo && r.lo < hi) {
            fprintf(stderr, "[BMT_WATCH] HIT op=%s ptr=0x%llx bytes=%llu block=[0x%llx,0x%llx)\\n", op,
                    static_cast<unsigned long long>(r.lo), static_cast<unsigned long long>(r.hi - r.lo),
                    static_cast<unsigned long long>(lo), static_cast<unsigned long long>(hi));
        }
    }
}
}  // namespace bmt_watch

#define EXEC_NPU_CMD(aclnn_api, ...)"""

MACRO_OLD = """    auto acl_call = [converted_params, workspace_addr, workspace_size,        \\
                     acl_stream, executor]() -> int {                         \\"""
MACRO_NEW = """    auto bmt_ptrs = bmt_watch::collect_all(__VA_ARGS__);                      \\
    auto acl_call = [converted_params, workspace_addr, workspace_size,        \\
                     acl_stream, executor, bmt_ptrs]() -> int {               \\
      bmt_watch::check(#aclnn_api, bmt_ptrs);                                 \\"""


def main():
    rev = "--revert" in sys.argv
    # --- tiling ---
    raw = open(TILING, "rb").read()
    crlf = b"\r\n" in raw
    s = raw.decode("utf-8").replace("\r\n", "\n")
    if rev:
        s = s.replace(T_NEW, T_OLD, 1)
        s = s.replace(T_DECL, "namespace bmm_trans {", 1)
    else:
        if "g_bmt_block_base" not in s:
            if T_OLD not in s:
                print("ERROR: tiling anchor missing", file=sys.stderr)
                sys.exit(1)
            s = s.replace(T_OLD, T_NEW, 1)
            s = s.replace("namespace bmm_trans {", T_DECL, 1)
    open(TILING, "w", newline="").write(s.replace("\n", "\r\n") if crlf else s)

    # --- op_api_common ---
    o = open(OPAPI).read()
    if rev:
        o = o.replace(O_DECL, O_DECL_ANCHOR, 1)
        o = o.replace(MACRO_NEW, MACRO_OLD, 1)
    else:
        if "bmt_watch" not in o:
            if O_DECL_ANCHOR not in o:
                print("ERROR: opapi anchor missing", file=sys.stderr)
                sys.exit(1)
            o = o.replace(O_DECL_ANCHOR, O_DECL, 1)
            if MACRO_OLD not in o:
                print("ERROR: macro anchor missing", file=sys.stderr)
                sys.exit(1)
            o = o.replace(MACRO_OLD, MACRO_NEW, 1)
    open(OPAPI, "w").write(o)
    print("reverted" if rev else "patched cpp watch")


if __name__ == "__main__":
    main()
