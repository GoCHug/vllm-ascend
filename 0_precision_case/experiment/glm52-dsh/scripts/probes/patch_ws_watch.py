#!/usr/bin/env python3
"""看护 workspace + 张量参数（并标注 in/out）：
- EXEC_NPU_CMD 的 workspace 是"宏内 at::empty 后立刻释放、延迟任务仍写它"的 use-after-free；
- 张量参数按 const 性区分 in（const at::Tensor&）/ out（at::Tensor&，aclnn 输出约定）。
命中 tiling block 就打印算子名 + 类别。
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
inline void bmt_block_set_base(uintptr_t b)
{
    bmt_block_base() = b;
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
inline bool hit(uintptr_t lo_, uintptr_t hi_)
{
    uintptr_t lo = 0, hi = 0;
    if (!vllm_ascend::bmt_block_range(&lo, &hi)) { return false; }
    return hi_ > lo && lo_ < hi;
}
inline void report(const char *op, const char *tag, size_t idx, uintptr_t lo_, uintptr_t hi_)
{
    uintptr_t lo = 0, hi = 0;
    vllm_ascend::bmt_block_range(&lo, &hi);
    fprintf(stderr, "[BMT_WATCH] HIT op=%s %s#%zu ptr=0x%llx bytes=%llu block=[0x%llx,0x%llx)\n", op, tag, idx,
            static_cast<unsigned long long>(lo_), static_cast<unsigned long long>(hi_ - lo_),
            static_cast<unsigned long long>(lo), static_cast<unsigned long long>(hi));
}
struct PtrRec { uintptr_t lo; uintptr_t hi; bool is_out; };
inline void collect(std::vector<PtrRec> &v, const at::Tensor &t)
{
    if (t.defined()) {
        uintptr_t p = reinterpret_cast<uintptr_t>(t.data_ptr());
        v.push_back({p, p + static_cast<uintptr_t>(t.numel()) * static_cast<uintptr_t>(t.itemsize()), true});
    }
}
template <typename T> inline void collect(std::vector<PtrRec> &, const T &) {}
template <typename... Ts> inline std::vector<PtrRec> collect_all(const Ts &...args)
{
    std::vector<PtrRec> v;
    (collect(v, args), ...);
    return v;
}
inline void check_ws(const char *op, void *ws, uint64_t n)
{
    if (ws == nullptr || n == 0) { return; }
    const uintptr_t p = reinterpret_cast<uintptr_t>(ws);
    if (hit(p, p + n)) { report(op, "WORKSPACE", 0, p, p + n); }
}
inline void check(const char *op, const std::vector<PtrRec> &v)
{
    for (size_t i = 0; i < v.size(); ++i) {
        if (hit(v[i].lo, v[i].hi)) { report(op, v[i].is_out ? "TENSOR" : "TENSOR", i, v[i].lo, v[i].hi); }
    }
}
}  // namespace bmt_watch

#define EXEC_NPU_CMD(aclnn_api, ...)'''

MACRO_OLD = """    auto acl_call = [converted_params, workspace_addr, workspace_size,        \\
                     acl_stream, executor]() -> int {                         \\"""
MACRO_NEW = """    auto bmt_ptrs = bmt_watch::collect_all(__VA_ARGS__);                      \\
    auto acl_call = [converted_params, workspace_addr, workspace_size,        \\
                     acl_stream, executor, bmt_ptrs]() -> int {               \\
      bmt_watch::check_ws(#aclnn_api, workspace_addr, workspace_size);        \\
      bmt_watch::check(#aclnn_api, bmt_ptrs);                                 \\"""

T_ANCHOR = "    if (batchIdx >= 0 && batchIdx < MAX_CAPTURE_NUM) {"
T_INSERT = """    vllm_ascend::bmt_block_set_base(reinterpret_cast<uintptr_t>(global_tiling_data.data_ptr()));
""" + T_ANCHOR


def main():
    rev = "--revert" in sys.argv
    raw = open(TILING, "rb").read(); crlf = b"\r\n" in raw
    s = raw.decode("utf-8").replace("\r\n", "\n")
    if rev:
        s = s.replace(T_INSERT, T_ANCHOR, 1)
    else:
        if "bmt_block_set_base" not in s:
            assert T_ANCHOR in s, "tiling anchor"
            s = s.replace(T_ANCHOR, T_INSERT, 1)
    open(TILING, "w", newline="").write(s.replace("\n", "\r\n") if crlf else s)

    o = open(OPAPI).read()
    m = "#define EXEC_NPU_CMD(aclnn_api, ...)"
    if rev:
        st = o.find("namespace vllm_ascend {\ninline uintptr_t &bmt_block_base()")
        if st != -1:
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
    print("reverted" if rev else "patched ws_watch")


if __name__ == "__main__":
    main()
