#!/usr/bin/env python3
"""写入检测器：对"参数地址落在 tiling block 内"的 aclnn 调用，
在 opApiFunc 前后各读 64B 比对 —— 直接判定该算子是否**写**了这块内存。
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
inline void bmt_block_set_base(uintptr_t b) { bmt_block_base() = b; }
inline bool bmt_block_range(uintptr_t *lo, uintptr_t *hi)
{
    const uintptr_t b = bmt_block_base();
    if (b == 0) { return false; }
    *lo = b; *hi = b + 73728; return true;
}
}  // namespace vllm_ascend

namespace bmt_watch {
struct PtrRec { uintptr_t lo; uintptr_t hi; };
inline void collect(std::vector<PtrRec> &v, const at::Tensor &t)
{
    if (t.defined()) {
        uintptr_t p = reinterpret_cast<uintptr_t>(t.data_ptr());
        v.push_back({p, p + static_cast<uintptr_t>(t.numel()) * static_cast<uintptr_t>(t.itemsize())});
    }
}
template <typename T> inline void collect(std::vector<PtrRec> &, const T &) {}
template <typename... Ts> inline std::vector<PtrRec> collect_all(const Ts &...args)
{
    std::vector<PtrRec> v;
    (collect(v, args), ...);
    return v;
}
struct Probe {
    bool armed = false;
    const char *op = nullptr;
    size_t arg = 0;
    uintptr_t addr = 0;
    unsigned char before[64] = {0};
};
inline Probe &probe() { static Probe p; return p; }
inline bool enabled() { return std::getenv("BMT_WRITE_DET") != nullptr; }

inline void write_detect_pre(const char *op, aclrtStream stream, const std::vector<PtrRec> &v)
{
    if (!enabled()) { return; }
    uintptr_t lo = 0, hi = 0;
    if (!vllm_ascend::bmt_block_range(&lo, &hi)) { return; }
    for (size_t i = 0; i < v.size(); ++i) {
        if (v[i].hi > lo && v[i].lo < hi) {
            Probe &p = probe();
            if (p.armed) { return; }
            aclrtSynchronizeStream(stream);
            p.op = op; p.arg = i; p.addr = v[i].lo; p.armed = true;
            aclrtMemcpy(p.before, sizeof(p.before), reinterpret_cast<void *>(p.addr), sizeof(p.before),
                        ACL_MEMCPY_DEVICE_TO_HOST);
            fprintf(stderr, "[BMT_WDET] armed op=%s arg#%zu addr=0x%llx\n", op, i,
                    static_cast<unsigned long long>(p.addr));
            return;
        }
    }
}
inline void write_detect_post(aclrtStream stream)
{
    Probe &p = probe();
    if (!p.armed) { return; }
    aclrtSynchronizeStream(stream);
    unsigned char after[64] = {0};
    aclrtMemcpy(after, sizeof(after), reinterpret_cast<void *>(p.addr), sizeof(after), ACL_MEMCPY_DEVICE_TO_HOST);
    int diff = 0;
    for (size_t i = 0; i < sizeof(after); ++i) { if (after[i] != p.before[i]) { diff++; } }
    fprintf(stderr, "[BMT_WDET] op=%s arg#%zu WROTE=%s diff_bytes=%d/64 before0=%02x%02x%02x%02x after0=%02x%02x%02x%02x\n",
            p.op, p.arg, diff > 0 ? "YES" : "NO", diff,
            p.before[0], p.before[1], p.before[2], p.before[3],
            after[0], after[1], after[2], after[3]);
    p.armed = false;
}
}  // namespace bmt_watch

#define EXEC_NPU_CMD(aclnn_api, ...)'''

MACRO_OLD = """    auto acl_call = [converted_params, workspace_addr, workspace_size,        \\
                     acl_stream, executor]() -> int {                         \\"""
MACRO_NEW = """    auto bmt_ptrs = bmt_watch::collect_all(__VA_ARGS__);                      \\
    auto acl_call = [converted_params, workspace_addr, workspace_size,        \\
                     acl_stream, executor, bmt_ptrs]() -> int {               \\
      bmt_watch::write_detect_pre(#aclnn_api, acl_stream, bmt_ptrs);          \\"""
MACRO_POST_OLD = """          opApiFunc(workspace_addr, workspace_size, executor, acl_stream);    \\"""
MACRO_POST_NEW = """          opApiFunc(workspace_addr, workspace_size, executor, acl_stream);    \\
      bmt_watch::write_detect_post(acl_stream);                               \\"""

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
            assert T_ANCHOR in s
            s = s.replace(T_ANCHOR, T_INSERT, 1)
    open(TILING, "w", newline="").write(s.replace("\n", "\r\n") if crlf else s)

    o = open(OPAPI).read()
    m = "#define EXEC_NPU_CMD(aclnn_api, ...)"
    if rev:
        st = o.find("namespace vllm_ascend {\ninline uintptr_t &bmt_block_base()")
        if st != -1:
            en = o.find(m, st)
            o = o[:st] + m + o[en + len(m):]
            o = o.replace(MACRO_NEW, MACRO_OLD, 1).replace(MACRO_POST_NEW, MACRO_POST_OLD, 1)
    else:
        if "bmt_watch" not in o:
            assert m in o and MACRO_OLD in o and MACRO_POST_OLD in o
            o = o.replace(m, WATCH, 1).replace(MACRO_OLD, MACRO_NEW, 1).replace(MACRO_POST_OLD, MACRO_POST_NEW, 1)
    open(OPAPI, "w").write(o)
    print("reverted" if rev else "patched write detector")


if __name__ == "__main__":
    main()
