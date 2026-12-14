"""对比两份 task_time：关键 kernel 的调用次数与总耗时。"""
import csv
import sys
from collections import defaultdict

KEYS = ("ConcatD", "KvQuantSparseFlashAttention", "batch_matmul_transpose")


def stats(path):
    agg = defaultdict(lambda: [0, 0.0])
    with open(path, newline="", errors="ignore") as f:
        for r in csv.DictReader(f):
            n = r.get("kernel_name") or ""
            k = next((x for x in KEYS if x in n), None)
            if not k:
                continue
            try:
                st, sp = float(r["task_start(us)"]), float(r["task_stop(us)"])
            except Exception:
                continue
            agg[k][0] += 1
            agg[k][1] += sp - st
    return agg


for p in sys.argv[1:]:
    a = stats(p)
    print(p.split("/")[-3][:40])
    for k in KEYS:
        c, t = a.get(k, [0, 0.0])
        print(f"  {k:32s} count={c:<6d} total={t/1000:9.1f}ms  avg={t/c if c else 0:7.1f}us")
