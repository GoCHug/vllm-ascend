#!/usr/bin/env python3
"""最终修复补丁：把 batch_matmul_transpose 的 tiling buffer 移出 PyTorch 设备内存池。

问题：`static auto global_tiling_data = at::empty(...)` 从 PyTorch 设备内存池申请的常驻 buffer，
在 worker 初始化（profiling / torch.npu.empty_cache() / CaMem 设备内存池）之后其物理内存被回收复用，
导致 kernel 执行时读到的 tiling 已是别的 tensor 数据（首请求乱码，实测 dev=bf16 数据 vs host=正确 tiling）。

修复：改用 aclrtMalloc 直接申请进程内常驻设备内存，并补上 aclrtMemcpy 返回值检查。

用法（容器内）: python3 fix_tiling_malloc.py [--revert]
"""
import sys

PATH = "/vllm-workspace/vllm-ascend/csrc/batch_matmul_transpose/op_host/batch_matmul_transpose.h"

OLD = """    static auto global_tiling_data = at::empty(
        {tilingSize * MAX_CAPTURE_NUM}, at::TensorOptions().dtype(at::kByte).device(tensor_a.options().device()));
    if (batchIdx >= 0 && batchIdx < MAX_CAPTURE_NUM) {
        aclrtMemcpy(global_tiling_data.data_ptr<uint8_t>() + (tilingSize * batchIdx), tilingSize, &matmulTilingData,
                    tilingSize, ACL_MEMCPY_HOST_TO_DEVICE);
    } else {
        // Handle the case where batchIdx is out of range
        TORCH_CHECK(false, "batchIdx is out of range: ", batchIdx);
    }
    at::Tensor tiling_tensor =
        at::from_blob(global_tiling_data.data_ptr<uint8_t>() + (tilingSize * batchIdx), tilingSize, at::kByte);
"""

NEW = """    // NOTE(perf/bugfix): 设备侧 tiling buffer 必须放在 PyTorch 设备内存池之外。
    // 原实现用 at::empty 从设备内存池申请常驻 buffer，但该内存在 worker 初始化
    // （profiling、torch.npu.empty_cache()、CaMem 设备内存池管理）之后会被回收复用，
    // 于是 kernel 真正执行时读到的 tiling 已经是别的 tensor 的数据（实测 dev 为 bf16 数据、
    // host 为正确 tiling），首请求必然输出乱码，第二次请求起 tiling 每次重写才恢复正常。
    // 这里改用 aclrtMalloc 直接申请进程内常驻的设备内存，生命周期与进程一致。
    static void *global_tiling_gm = nullptr;
    if (global_tiling_gm == nullptr) {
        aclError malloc_ret = aclrtMalloc(&global_tiling_gm, static_cast<size_t>(tilingSize) * MAX_CAPTURE_NUM,
                                          ACL_MEM_MALLOC_HUGE_FIRST);
        TORCH_CHECK(malloc_ret == ACL_ERROR_NONE,
                    "batch_matmul_transpose: aclrtMalloc tiling buffer failed, ret=",
                    static_cast<int>(malloc_ret));
    }
    uint8_t *tiling_base = static_cast<uint8_t *>(global_tiling_gm);
    if (batchIdx >= 0 && batchIdx < MAX_CAPTURE_NUM) {
        aclError copy_ret = aclrtMemcpy(tiling_base + (tilingSize * batchIdx), tilingSize, &matmulTilingData,
                                        tilingSize, ACL_MEMCPY_HOST_TO_DEVICE);
        TORCH_CHECK(copy_ret == ACL_ERROR_NONE,
                    "batch_matmul_transpose: aclrtMemcpy tiling data failed, ret=",
                    static_cast<int>(copy_ret));
    } else {
        // Handle the case where batchIdx is out of range
        TORCH_CHECK(false, "batchIdx is out of range: ", batchIdx);
    }
    at::Tensor tiling_tensor =
        at::from_blob(tiling_base + (tilingSize * batchIdx), tilingSize, at::kByte);
"""


def main():
    revert = "--revert" in sys.argv
    src = open(PATH).read()
    if revert:
        if NEW not in src:
            print("nothing to revert")
            return
        open(PATH, "w").write(src.replace(NEW, OLD, 1))
        print("reverted")
        return
    if NEW in src:
        print("already applied")
        return
    if OLD not in src:
        print("ERROR: anchor not found (file already modified?)", file=sys.stderr)
        sys.exit(1)
    open(PATH, "w").write(src.replace(OLD, NEW, 1))
    print("applied")


if __name__ == "__main__":
    main()