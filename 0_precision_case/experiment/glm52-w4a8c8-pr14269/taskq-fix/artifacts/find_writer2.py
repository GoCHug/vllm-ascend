import sys, re, collections
path = sys.argv[1]
res_alloc, ops = [], []
with open(path, newline="", errors="ignore") as f:
    f.readline()
    for line in f:
        parts = line.split(",", 5)
        if len(parts) < 5:
            continue
        ev, etype = parts[1], parts[2]
        if ev == "OP_LAUNCH" and etype == "ATEN_START":
            ops.append((int(parts[4]), parts[3]))
        elif ev == "MALLOC" and "_v_up_proj" in line:
            m = re.search(r"size:(\d+)", line)
            res_alloc.append((int(parts[4]), int(m.group(1)) if m else 0))
res_alloc.sort(); ops.sort()
print("op_launch(ATEN_START):", len(ops), " _v_up_proj mallocs:", len(res_alloc))
bmt = [o for o in ops if "batch_matmul_transpose" in o[1]]
print("batch_matmul_transpose op launches:", len(bmt), " first:", bmt[0] if bmt else None)
t_lo = res_alloc[0][0]; t_hi = bmt[0][0] if bmt else res_alloc[5][0]
print(f"window [{t_lo},{t_hi}] = {(t_hi-t_lo)/1e6:.3f} ms")
win = [o for o in ops if t_lo <= o[0] <= t_hi]
print("ops starting in window:", len(win))
c = collections.Counter(n for _, n in win)
for n, k in c.most_common(30):
    print(f"  {k:4d}  {n}")
