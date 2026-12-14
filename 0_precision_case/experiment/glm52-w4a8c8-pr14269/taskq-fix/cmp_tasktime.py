"""对比两份 profiling 的设备侧 kernel 时间线：kernel 数、设备跨度、忙碌时间、空隙(bubble)。"""
import csv
import sys


def load(path):
    rows = []
    with open(path, newline="", errors="ignore") as f:
        for r in csv.DictReader(f):
            try:
                st = float(r["task_start(us)"])
                sp = float(r["task_stop(us)"])
            except Exception:
                continue
            rows.append((st, sp, r.get("kernel_name") or ""))
    rows.sort()
    return rows


def stats(rows):
    if not rows:
        return None
    span = rows[-1][1] - rows[0][0]
    busy = sum(sp - st for st, sp, _ in rows)
    gaps = 0.0
    for i in range(1, len(rows)):
        g = rows[i][0] - rows[i - 1][1]
        if g > 0:
            gaps += g
    return dict(n=len(rows), span=span, busy=busy, gaps=gaps, util=busy / span if span else 0)


for p in sys.argv[1:]:
    s = stats(load(p))
    if s:
        print(f"{p}\n  kernels={s['n']}  device_span={s['span']/1000:.1f}ms  busy={s['busy']/1000:.1f}ms  "
              f"bubble={s['gaps']/1000:.1f}ms  util={s['util']*100:.1f}%")
