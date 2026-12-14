#!/usr/bin/env python3
"""审计 Python 侧对自定义算子的调用：哪些实参是"内联临时表达式"（延迟执行时可能已释放）。"""
import ast
import os
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
# 会新分配显存的临时量（真正有 use-after-free 风险：临时张量在调用返回后即释放）
ALLOC_CALLS = {"cat", "stack", "empty", "zeros", "ones", "full", "tensor", "clone", "contiguous",
               "to", "type", "type_as", "matmul", "mm", "bmm", "repeat", "expand", "reshape"}
# 只做视图/共享 storage 的（底层张量通常仍被调用方持有，风险低）
VIEW_CALLS = {"view", "permute", "transpose", "narrow", "unsqueeze", "squeeze", "flatten",
              "chunk", "split", "as_strided"}


def callee_name(node):
    f = node.func
    if isinstance(f, ast.Attribute):
        parts = []
        while isinstance(f, ast.Attribute):
            parts.append(f.attr)
            f = f.value
        if isinstance(f, ast.Name):
            parts.append(f.id)
        return ".".join(reversed(parts))
    if isinstance(f, ast.Name):
        return f.id
    return ""


def is_temp(expr):
    """内联调用且是张量构造/变换类 => 临时量"""
    if not isinstance(expr, ast.Call):
        return False
    n = callee_name(expr)
    tail = n.split(".")[-1]
    if tail in ALLOC_CALLS:
        return "ALLOC"
    if tail in VIEW_CALLS:
        return "VIEW"
    return None


hits = []
for dirpath, _, files in os.walk(ROOT):
    if "/tests" in dirpath or "/test/" in dirpath:
        continue
    for fn in files:
        if not fn.endswith(".py"):
            continue
        p = os.path.join(dirpath, fn)
        try:
            tree = ast.parse(open(p, errors="ignore").read())
        except Exception:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            n = callee_name(node)
            if not (n.startswith("torch.ops._C_ascend") or n.startswith("torch.ops.vllm")):
                continue
            temps = []
            for a in list(node.args) + [kw.value for kw in node.keywords]:
                kind = is_temp(a)
                if kind:
                    temps.append(f"{kind}:{callee_name(a)}(...)")
            if temps:
                hits.append((p.replace(ROOT, ""), node.lineno, n, temps))

alloc_hits = [h for h in hits if any(t.startswith("ALLOC") for t in h[3])]
print(f"含内联临时实参的调用点: {len(hits)}  （其中含【新分配】临时量 = 高风险: {len(alloc_hits)}）\n")
print("=== 高风险（临时张量会新分配显存，调用返回后即释放）")
for p, line, n, temps in sorted(alloc_hits, key=lambda x: (x[0], x[1])):
    a = [t for t in temps if t.startswith("ALLOC")]
    print(f"{p}:{line}  {n}  -> {', '.join(a)}")
print("\n=== 低风险（仅视图/共享 storage）计数:", len(hits) - len(alloc_hits))
