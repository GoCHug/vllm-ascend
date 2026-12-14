"""量 print 的 host 侧延迟：写文件 vs 写管道。"""
import time

N = 2000
# 写文件
with open("/tmp/print_bench.txt", "w") as f:
    t0 = time.perf_counter()
    for i in range(N):
        print(f"[DSH-PRINT] before bmm_trans m=2 #{i}", file=f, flush=True)
    t1 = time.perf_counter()
print(f"print->file : {(t1-t0)/N*1e6:.2f} us/call")
# 写 stdout（重定向到文件）
t0 = time.perf_counter()
for i in range(N):
    print(f"[DSH-PRINT] before bmm_trans m=2 #{i}", flush=True)
t1 = time.perf_counter()
print(f"print->stdout: {(t1-t0)/N*1e6:.2f} us/call")
