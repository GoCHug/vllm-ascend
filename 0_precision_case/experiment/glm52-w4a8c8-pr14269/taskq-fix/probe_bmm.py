#!/usr/bin/env python3
"""batch_matmul_transpose 裸 kernel 下发时序探针（无需加载大模型，秒级）。

目的：在最小代价下判定两种假设
  A) "args/参数被后续下发覆盖"：连续下发 K 次不同输入，不插入同步，最后统一 sync 校验
  B) "读早于写"：用 aclnn 算子（matmul）产出输入 a，紧接着裸 kernel 读 a，不插入同步
对照组：
  - C1: 裸 kernel 前显式 torch.npu.synchronize()
  - C2: 用 aclnn 版 npu_transpose_batchmatmul 替代裸 kernel
用法: TASK_QUEUE_ENABLE=1 python3 probe_bmm.py
"""
import os
import sys

import torch
import torch_npu

sys.path.insert(0, "/vllm-workspace/vllm-ascend")
from vllm_ascend.utils import enable_custom_op  # noqa: E402

enable_custom_op()

TQ = os.environ.get("TASK_QUEUE_ENABLE", "unset")
B, N, L, V = 2, 128, 512, 128
K = 32
dev = "npu:0"
torch.manual_seed(0)


def golden(a, b):
    return torch.bmm(a.transpose(0, 1).float(), b.float()).transpose(0, 1).to(torch.bfloat16)


def diff(c, g):
    d = (c.float() - g.float()).abs()
    return d.max().item(), torch.isnan(c).any().item()


def report(tag, bad, total, extra=""):
    print(f"[{tag}] task_queue={TQ} bad={bad}/{total} {extra}", flush=True)


# ---------------- S1: 连续下发，最后统一校验（检验 args 覆盖 / 顺序丢失） ----------------
a_list, b_list, c_list = [], [], []
for _ in range(K):
    a = torch.randn(B, N, L, dtype=torch.bfloat16, device=dev)
    b = torch.randn(N, L, V, dtype=torch.bfloat16, device=dev)
    c = torch.empty(B, N, V, dtype=torch.bfloat16, device=dev)
    torch.ops._C_ascend.batch_matmul_transpose(a, b, c)
    a_list.append(a)
    b_list.append(b)
    c_list.append(c)
torch.npu.synchronize()
bad, nan_cnt, worst = 0, 0, 0.0
for i in range(K):
    m, isnan = diff(c_list[i], golden(a_list[i], b_list[i]))
    worst = max(worst, m)
    nan_cnt += int(isnan)
    if m > 0.5:
        bad += 1
report("S1-queue-burst", bad, K, f"nan={nan_cnt} worst={worst:.4f}")

# ---------------- S2: aclnn 生产者 -> 裸 kernel 消费者，无同步 ----------------
bad, nan_cnt, worst = 0, 0, 0.0
for _ in range(K):
    x = torch.randn(B, N, 64, dtype=torch.bfloat16, device=dev)
    y = torch.randn(64, L, dtype=torch.bfloat16, device=dev)
    a = torch.matmul(x, y)  # aclnn 生产者，产出 (B, N, L)
    b = torch.randn(N, L, V, dtype=torch.bfloat16, device=dev)
    c = torch.empty(B, N, V, dtype=torch.bfloat16, device=dev)
    torch.ops._C_ascend.batch_matmul_transpose(a, b, c)
    torch.npu.synchronize()
    m, isnan = diff(c, golden(a, b))
    worst = max(worst, m)
    nan_cnt += int(isnan)
    if m > 0.5:
        bad += 1
report("S2-producer-no-sync", bad, K, f"nan={nan_cnt} worst={worst:.4f}")

# ---------------- C1: 裸 kernel 前显式同步（对照，应全对） ----------------
bad, worst = 0, 0.0
for _ in range(K):
    x = torch.randn(B, N, 64, dtype=torch.bfloat16, device=dev)
    y = torch.randn(64, L, dtype=torch.bfloat16, device=dev)
    a = torch.matmul(x, y)
    b = torch.randn(N, L, V, dtype=torch.bfloat16, device=dev)
    c = torch.empty(B, N, V, dtype=torch.bfloat16, device=dev)
    torch.npu.synchronize()
    torch.ops._C_ascend.batch_matmul_transpose(a, b, c)
    torch.npu.synchronize()
    m, _ = diff(c, golden(a, b))
    worst = max(worst, m)
    if m > 0.5:
        bad += 1
report("C1-sync-before", bad, K, f"worst={worst:.4f}")

# ---------------- C2: aclnn 版算子（对照，应全对） ----------------
if hasattr(torch_npu, "npu_transpose_batchmatmul"):
    bad, worst = 0, 0.0
    for _ in range(K):
        x = torch.randn(B, N, 64, dtype=torch.bfloat16, device=dev)
        y = torch.randn(64, L, dtype=torch.bfloat16, device=dev)
        a = torch.matmul(x, y)
        b = torch.randn(N, L, V, dtype=torch.bfloat16, device=dev)
        c = torch_npu.npu_transpose_batchmatmul(a, b, perm_x1=(1, 0, 2), perm_y=(1, 0, 2))
        torch.npu.synchronize()
        m, _ = diff(c, golden(a, b))
        worst = max(worst, m)
        if m > 0.5:
            bad += 1
    report("C2-aclnn-op", bad, K, f"worst={worst:.4f}")
else:
    print("[C2-aclnn-op] npu_transpose_batchmatmul 不存在", flush=True)