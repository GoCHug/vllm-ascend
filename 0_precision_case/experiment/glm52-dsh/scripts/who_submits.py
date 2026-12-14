"""用 msmemscope dump 的 Thread Id 判断"谁提交"：主线程 vs torch_npu 队列消费线程。
   - 同一算子的 OP_LAUNCH 事件集中在 1 个线程 => 该线程提交
   - 主线程 tid 一般最小（进程启动线程）
"""
import csv
import sys
from collections import defaultdict

path = sys.argv[1]
OPS = ("aten.cat", "aten.copy_", "aten._local_scalar_dense", "batch_matmul_transpose",
       "KvQuantSparseFlashAttention", "mla_forward", "npu_add_rms_norm_bias", "aten.empty")

per = defaultdict(lambda: defaultdict(int))
threads = defaultdict(int)
with open(path, newline="", errors="ignore") as f:
    for r in csv.DictReader(f):
        tid = r.get("Thread Id")
        if tid is None:
            continue
        threads[tid] += 1
        n = r.get("Name") or ""
        for k in OPS:
            if k in n:
                per[k][tid] += 1
                break

print("=== 全部事件按线程分布（前 6）")
for tid, c in sorted(threads.items(), key=lambda x: -x[1])[:6]:
    print(f"  tid={tid:>8}  events={c}")

print("\n=== 关键算子的事件落在哪些线程")
for k in OPS:
    d = per.get(k)
    if not d:
        print(f"  {k:34s} (无事件)")
        continue
    top = sorted(d.items(), key=lambda x: -x[1])[:3]
    print(f"  {k:34s} " + ", ".join(f"tid={t}({c})" for t, c in top))
