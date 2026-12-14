#!/bin/bash
# 把 _v_up_proj 的自定义算子分支置为不可达，强制走 aclnn(npu_transpose_batchmatmul)
F=${1:?sfa_v1.py path}
python3 - "$F" <<'PY'
import sys,re
p=sys.argv[1]
s=open(p).read()
if 'and False  # E8_ACLNN' in s:
    print("already patched"); sys.exit(0)
old='and hasattr(torch.ops._C_ascend, "batch_matmul_transpose")'
new='and False  # E8_ACLNN: force aclnn path'
assert s.count(old)==1, f"pattern count={s.count(old)}"
open(p,'w').write(s.replace(old,new))
print("patched aclnn")
PY
