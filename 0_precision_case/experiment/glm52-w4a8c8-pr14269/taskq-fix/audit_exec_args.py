#!/usr/bin/env python3
"""审计所有 EXEC_NPU_CMD 调用点：哪些张量入参是"临时表达式"（可能在该延迟任务执行前被释放）。

判定：参数文本里含 '(' 即视为函数调用/临时量（如 torch::cat(...)、.contiguous()、at::empty(...)），
      纯标识符（如 query、key）视为命名变量（其生命周期由调用方持有）。
"""
import os
import re
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."

CALL = re.compile(r"EXEC_NPU_CMD\s*\(")
# 非张量参数（标量/枚举/字符串）常见前缀，用于降噪
SCALAR_HINT = ("layout_", "_mode", "scale", "size", "dim", "tokens", "block_", "rope_", "tile_",
               "return_", "sparse_", "quant_", "actual_", "softmax_", "pre_", "next_", "attention_")


def split_args(text):
    out, depth, cur = [], 0, []
    for ch in text:
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur).strip())
    return out


def extract(src, start):
    depth, i = 0, start
    while i < len(src):
        if src[i] == "(":
            depth += 1
        elif src[i] == ")":
            depth -= 1
            if depth == 0:
                return src[start + 1:i]
        i += 1
    return ""


rows = []
for dirpath, _, files in os.walk(ROOT):
    if any(s in dirpath for s in ("third_party", "/build/", "/examples", "/test_")):
        continue
    for fn in files:
        if not fn.endswith((".h", ".cpp", ".cc")):
            continue
        p = os.path.join(dirpath, fn)
        try:
            src = open(p, errors="ignore").read()
        except Exception:
            continue
        for m in CALL.finditer(src):
            args_text = extract(src, m.end() - 1)
            args = split_args(args_text)
            if not args:
                continue
            op = args[0]
            line = src[:m.start()].count("\n") + 1
            temps = []
            for a in args[1:]:
                a1 = a.strip()
                if not a1 or "(" not in a1:
                    continue
                if a1.startswith(SCALAR_HINT):
                    continue
                if a1.startswith("static_cast") or a1.startswith("reinterpret_cast"):
                    continue
                temps.append(a1[:60])
            rows.append((p.replace(ROOT, ""), line, op, temps))

print(f"EXEC_NPU_CMD 调用点总数: {len(rows)}")
risky = [r for r in rows if r[3]]
print(f"含'临时表达式'入参的调用点: {len(risky)}\n")
for p, line, op, temps in sorted(risky, key=lambda x: (x[0], x[1])):
    print(f"{p}:{line}  {op}")
    for t in temps:
        print(f"    - 临时入参: {t}")
