# 1 实验目的

以 vllm-ascend 的自定义算子 `hc_pre` 为例，完整走一遍「单算子跑起来 → 采集 profiling → 读懂 profiling」。

三件事：

1. **把算子单独跑起来**：用 `hc_pre_run.py` 直接调用 `torch.ops._C_ascend.npu_hc_pre_v2`，不跑整个模型，输入按真实 forward 构造，方便反复采集。
2. **把 profiling 采下来**：在 A2 / A3 上采集这个算子的 profiling，看清 Cube（AIC）与 Vector（AIV）两类核各自的指令流。
3. **把 profiling 读明白**：聚焦 Part 1（AIV 转换 + AIC 矩阵乘的接力段），从指令队列的时序里读出「分拍 / 双槽 / 同步」的设计，学会用 profiling 反推 kernel 在干什么。

读完应能对着一张流水图回答：一拍多长、谁在等谁、双槽为什么能提速，以及在 profiling 里哪里能看到这些证据。

## 结论先行

本实验采 core0，即 **M 块 0 × K 段 0** 的那一对核（1 AIC + 2 AIV），负责 `x` 的 256 个 token 与 K 的前 9728 列。

| 问题 | 答案 | 详见 |
| --- | --- | --- |
| 一拍多长 | 1024 列（`cvLoopKSize`）；core0 共 10 拍，`9728 = 9×1024 + 512`，末拍只有半宽 | §6.1 |
| 每核多少行 | 256 行（`singleCoreM`）；2 个 AIV 各 128 行，核内 15 行一批、共 9 批 | §3.3、§6.4 |
| 谁在等谁 | 冷启动 AIC 等第 0 拍写满；稳态下「AIV 写第 i+1 拍」与「AIC 读第 i 拍」重叠，双方只在槽满 / 槽空时短暂等待；最后收尾一拍 | §6.2 |
| 双槽为何提速 | 串行 `N(a+b)`，双槽约 `a+b+(N−1)·max(a,b)`，上限由慢的一侧决定 | §6.2 |
| 数据怎么走 | AIV：GM → UB（cast）→ ws1；AIC：ws1 → L1 → L0A/L0B → Cube → L0C → ws2/ws3 | §6.4、§6.5 |

**边界。** 本实验只展开 Part 1。

# 2 实验环境

| 项 | 值 |
| --- | --- |
| 芯片 | NPU 2201（A2 / A3）：24 AIC + 48 AIV；L1 512 KB、L0A 64 KB、L0B 64 KB、L0C 128 KB、UB 191.75 KB |
| 运行镜像 | `vllm:v0.32.0rc1-a3-openeuler-20261111103136_aarch64`（A3；本实验只用 `npu:0`） |
| msopprof | 待填：`msopprof --version` |
| 设备占用 | 单卡独占，避免其他任务干扰仿真与计时 |
| 采集参数 | `--aic-metrics=TimelineDetail --kernel-name=HcPre --core-id=0` |
| 产物与耗时 | `opprof_core0/OPPROF_<timestamp>/`（核心文件 `simulator/visualize_data.bin`）；目录大小与采集耗时待填 |

**一条重要前提。** 上板（真机）采不到 pipe 级流水，硬件 PMU 只有累计计数器；要看 AIC / AIV 的指令时序，必须走 `TimelineDetail`，底层是 CAModel 周期精确仿真。仿真保证**指令级相对时序**可信，但不模拟真实访存竞争与 DVFS，所以本文只引用相对关系（重叠、等待、拍宽），不把绝对时长当性能数据。

# 3 算子前置知识

## 3.1 硬件与分工

**图示**：NPU 2201（A2 / A3）的 Cube 与 Vector 是两类独立单元。

![NPU 2201（A2 / A3）架构：Cube 与 Vector 各自独立](../images/npu_2201_arch.png)

该算子的 kernel 里，Part 1 由 AIC + AIV 协同完成，Part 2 只跑在 AIV 上。AIC 只有矩阵乘（`Mmad`）、`Fixpipe`、`LoadData` 和 DMA，做不了逐元素与类型转换；AIV 反过来没有矩阵乘单元。两边私有存储（L1 / L0 与 UB）互不可见，交接只能过 GM 上的 workspace。本实验只采集 core0 上的 1 个 AIC 及配对的 2 个 AIV。

## 3.2 Part 1 的两个矩阵乘

把输入看成矩阵：`x (2048, 28672)`——每行一个 token，`28672 = hc_mult(4) × 7168`，即 4 条残差流拼平；`hc_fn (24, 28672)` 是权重（GM 上按 `(24, 28672)` 存，矩阵乘时当作 `N=24` 的右操作数，文中写 `hc_fnᵀ` 只是把 K 摆到行方向的示意）。

Part 1 做两个乘，结果都只是**本核 K 段的部分和**：

| 乘 | 形状 | 输出 | 用途 |
| --- | --- | --- | --- |
| `x · hc_fnᵀ` | `(2048, 28672) × (28672, 24)` | `(2048, 24)` → ws2 `[3][2048][128]`（行距 128，前 24 列有效） | 列 0–3 → `pre`，4–7 → `post`，8–23 → `comb` |
| `x · xᵀ`（只取 16 行块的对角） | `(2048, 28672) × (28672, 2048)` | 每 token 一个 `Σx²` → ws3 `[3][2048][16]` | Part 2 算 `r = 1/√(mean(x²) + eps)` |

`x · xᵀ` 不需要完整的 2048×2048：把 token 按 16 行分组，每组算一个 16×16 Gram，整块写进 ws3 的 16 列，Part 2 再按 `i % 16` 取对角线。这解释了后文两件事：`MmadA2` 为什么是 16 条，以及 ws3 为什么每 token 存 16 个 float 却只用 1 个。

## 3.3 24 个 AIC 怎么切：8 × 3 网格

矩阵乘 `(M, K, N) = (2048, 28672, 24)`，24 个 AIC 铺成 `mDimNum × kDimNum`：

| 量 | 公式 | 本实验取值 |
| --- | --- | --- |
| `mDimNum` | `min(24, ceil(2048 / 256))` | 8 |
| `singleCoreM` | `RoundUp(2048 / 8, 16)` | **256** |
| `kDimNum` | `24 / 8` | 3 |
| `splitKSize` | `RoundUp(28672 / 3, 256)` | 9728（K2 为尾段，截到 9216） |

所以每个 AIC 领 `x (256, 9728)` 与 `hc_fn (24, 9728)`：M 切 8 块、K 切 3 段，8 × 3 = 24。**core0 = M 块 0（token 0–255）× K 段 0（K 0–9727）**；网格按 `core = mIdx × 3 + kIdx` 编号，K2 的尾段核是 core 2、5、…、23（具体以 profiling 显示的核号为准）。

**图示**：两个矩阵乘的切分——上排 `x·xᵀ` 只算对角块，下排 `x·hc_fnᵀ` 按 8 × 3 分块，块内编号是负责计算的 AIC。

![两个矩阵乘的切分：上 x·xᵀ 只算对角块，下 x·hc_fnᵀ 按 8 × 3 分块；块内编号是负责计算的 AIC](../images/hc_pre_tiling_cube.svg)

K 切成 3 段是为了让 24 个 AIC 铺满网格，代价是每个核只出**部分和**，最后要由 Part 2 跨 3 段相加。K0 / K1 / K2 三个名字就是从这来的。

## 3.4 48 个 AIV 怎么配：8 × 2 × 3

一次 launch 是 `MIX_AIC_1_2`：每个 AIC 配 2 个 AIV。AIC 的 256 行再对半分给这两个 AIV（`mVectorLength = (256 + 1) / 2 = 128`），`blockIdx / 2` 定 AIC、奇偶定前 / 后半。8 个 M 块 × 2 个 AIV × 3 个 K 段 = 48，每个 AIV 负责 128 行 × 一个 K 段。

**图示**：`x` 怎么分给 48 个 AIV——2048 行 → 8 个 M 块 × 256 行 → 各对半 128 行 → 再乘 3 个 K 段。

![x 怎么分给 48 个 AIV：2048 行 → 8 个 M 块 × 256 行 → 各对半 128 行 → 再乘 3 个 K 段](../images/hc_pre_tiling_pairing.svg)

交接全部走 GM 上的三块 workspace：

| workspace | 形状 | 大小 | 谁写 → 谁读 |
| --- | --- | --- | --- |
| ws1 | `24 × 2 × 256 × 1024` fp32（每核 2 槽，每槽 `256×1024`） | 每核 2 MB，共 48 MB | AIV 写 → AIC 读 |
| ws2 | `3 × 2048 × 128` fp32 | 3 MB | AIC 写 → Part 2 AIV 读 |
| ws3 | `3 × 2048 × 16` fp32 | 384 KB | AIC 写 → Part 2 AIV 读 |

## 3.5 符号表

后文公式里的 kernel 变量，先在这里对齐含义与 core0 的取值：

| 符号 | 含义 | core0 取值 |
| --- | --- | --- |
| `M` / `K` / `N` | 矩阵乘规模 | 2048 / 28672 / 24 |
| `singleCoreM` | 每个 AIC 的 M 行数 | 256 |
| `cvLoopKSize` | 一拍 K 宽度，AIV↔AIC 同步粒度 | 1024 |
| `cvLoopIdx_` | 拍号 | 0–9 |
| 槽号规则 | ws1 槽号 = 拍号 % 2 | 0 / 1 轮换 |
| `stage1MFactor` | AIV 每批送进 UB 的行数 | 15 |
| `curUbMFactor` / `curUbLoops` | 本批行数 / 批数 | 15（末批 8）/ 9 |
| `mVectorOffset` / `mVectorLength` | 本 AIV 的行起点 / 行数 | 0 或 128 / 128 |
| `mGmOffset` | 本核 M 块在 GM 的行起点 | 0 |
| `kGmBaseOffset` | 本核 K 段在 GM 的列起点 | 0 |
| `realKGmSize` | 本拍有效 K 宽度 | 1024，尾拍 512 |
| `kL1Size` | L1 单块的 K 宽度 | 128 |
| `l0aLoopIdx_` | L0A 片号（每个 128 列块内 0–3） | 0–3 |
| `isLastK` | 本核 K 段最后一拍 | 第 9 拍 |

# 4 实验步骤

四步：① `hc_pre_run.py` 把算子单独跑通；② `run.sh` 采集 core0 的 profiling；③ 用 MindStudio Insight 打开产物；④ 按第 6 章读图。

## 4.1 `hc_pre_run.py`

脚本直接调 `torch.ops._C_ascend.npu_hc_pre_v2`，输入按真实 forward 构造（`model.py:1004 / 763-770 / 784-786`）：

```python
#!/usr/bin/env python3
"""单次运行 torch.ops._C_ascend.npu_hc_pre_v2，输入模拟 DeepSeek-V4-Pro（num_tokens=2048）。

输入构造对齐真实 forward：
    model.py:1004        hidden_states (T, H) -> unsqueeze(1).repeat(1, hc_mult, 1) -> x (T, hc_mult, H)
    model.py:763-770     mix_hc=(2+hc_mult)*hc_mult=24, hc_dim=hc_mult*H, hc_fn (24, hc_dim) fp32,
                         hc_base (24,) fp32, hc_scale (3,) fp32
    model.py:784-786     算子调用

运行前先 source 自定义算子环境：
    source /usr/local/python3.11.15/lib/python3.11/site-packages/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash
    python hc_pre_run.py
"""

import torch
import torch_npu  # noqa: F401

from vllm_ascend.utils import enable_custom_op

enable_custom_op()
torch_npu.npu.config.allow_internal_format = True

# ---- DeepSeek-V4-Pro 配置（0_DeepSeek-V4-Pro-0813-w4a8_config.json）----
NUM_TOKENS = 2048
HIDDEN_SIZE = 7168
HC_MULT = 4
HC_SINKHORN_ITERS = 20
NORM_EPS = 1e-6
HC_EPS = 1e-6
MIX_HC = (2 + HC_MULT) * HC_MULT  # 24
HC_DIM = HC_MULT * HIDDEN_SIZE  # 28672

DEVICE = "npu:0"
torch.npu.set_device(0)
torch.manual_seed(1024)

# ---- 输入构造 ----
x = (torch.rand(NUM_TOKENS, HC_MULT, HIDDEN_SIZE, dtype=torch.float32) * 2).to(torch.bfloat16).npu()
hc_fn = (torch.rand(MIX_HC, HC_DIM, dtype=torch.float32) / HC_DIM).npu()
hc_scale = (torch.rand(3, dtype=torch.float32) * 2).npu()
hc_base = (torch.rand(MIX_HC, dtype=torch.float32) * 2).npu()

print("[inputs]")
print(f"  x        {tuple(x.shape)} {x.dtype}")
print(f"  hc_fn    {tuple(hc_fn.shape)} {hc_fn.dtype}")
print(f"  hc_scale {tuple(hc_scale.shape)} {hc_scale.dtype}")
print(f"  hc_base  {tuple(hc_base.shape)} {hc_base.dtype}")

# ---- 调用算子 ----
y, post, comb = torch.ops._C_ascend.npu_hc_pre_v2(
    x, hc_fn, hc_scale, hc_base, HC_MULT, HC_SINKHORN_ITERS, NORM_EPS, HC_EPS
)
torch.npu.synchronize()

# ---- 结果打印 ----
print("\n[outputs]")
print(f"  y     {tuple(y.shape)} {y.dtype}  abs_mean={y.float().abs().mean():.4f} abs_max={y.float().abs().max():.4f}")
print(f"  post  {tuple(post.shape)} {post.dtype}  min={post.min():.6f} max={post.max():.6f}")
print(f"  comb  {tuple(comb.shape)} {comb.dtype}  row_sum={comb.sum(-1).mean():.6f} col_sum={comb.sum(-2).mean():.6f}")
print(f"\n  y[0, :8]      = {y[0, :8].float().tolist()}")
print(f"  post[0]       = {post[0].tolist()}")
print(f"  comb[0]       = {comb[0].tolist()}")
```

两点注意：

- 脚本注释里的 `set_env.bash` 路径是示例，换镜像会变；以 `run.sh` 里的路径或 `python3 -c "import os, vllm_ascend; print(os.path.dirname(vllm_ascend.__file__))"` 打印结果为准。
- 四个输入都用随机数（固定 `seed=1024`），只保证**形状与流水**可跑通，数值没有语义，不能当精度基线。`hc_fn` 除以 `HC_DIM` 只是把量级压到合理区间。

运行成功应看到：

| 输出 | 形状 | dtype | 自检 |
| --- | --- | --- | --- |
| `y` | `(2048, 7168)` | bf16 | `abs_mean / abs_max` 有限、无 NaN |
| `post` | `(2048, 4)` | fp32 | 落在 `[0, 2]`（`2σ(...)`） |
| `comb` | `(2048, 4, 4)` | fp32 | Sinkhorn 后 `row_sum ≈ col_sum ≈ 1` |

建议把一次真实终端输出（含 `abs_mean`、`row_sum`、`col_sum`）贴到本节，作为后续回归的基线。

## 4.2 `run.sh`

```bash
#!/bin/bash
# npu_hc_pre_v2 单算子流水采集
#
# 上板（真机）采不到 pipe 级流水，硬件 PMU 只有累计计数器。要看 AIC/AIV 时序必须走
# TimelineDetail，底层是 CAModel 周期精确仿真。
#
# 用法：bash run.sh            # 采 core0
#       CORE_ID=5 bash run.sh  # 采 core5
#
set -e
cd "$(dirname "$0")"
CORE_ID=${CORE_ID:-0}

# 自定义算子环境（换镜像要改路径：python3 -c "import os,vllm_ascend;print(os.path.dirname(vllm_ascend.__file__))"）
source /vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash

# 裸跑一次，确认算子功能正常
python3 hc_pre_run.py

# 只采 HcPre；--core-id 只解析 1 个 core（1 AIC + 2 AIV）
msopprof --output="opprof_core${CORE_ID}" \
         --aic-metrics=TimelineDetail \
         --kernel-name=HcPre \
         --core-id="${CORE_ID}" \
         python3 hc_pre_run.py

echo "[done] opprof_core${CORE_ID}/OPPROF_*/simulator/core${CORE_ID}.*"
```

三个参数的含义：

- `--core-id=0`：只解析第 0 个 AIC 及其配对的 2 个 AIV（各 128 行）。取值 0–23，对应 §3.3 的 8 × 3 网格；core0 是 M 块 0 × K 段 0，core2 是 M 块 0 × K 段 2（9 拍，可用于尾拍对照）。
- `--kernel-name=HcPre`：按 kernel 名过滤，名字要与 prof 列表里的一致（不同版本可能带后缀）。
- `--aic-metrics=TimelineDetail`：必须显式指定，否则采不到 pipe 级时序。

`set -e` + 先裸跑一次，是为了在采集前先排除「算子本身跑不通」；采集产物只覆盖 `HcPre`，不会混进别的算子。

## 4.3 复现清单与排错

```bash
bash run.sh                 # core0（M 块 0 × K 段 0），10 拍
CORE_ID=2 bash run.sh       # core2（M 块 0 × K 段 2），9 拍，用于尾拍对照
```

# 5 实验产物

**图示**：采集产物目录 `opprof_core0/OPPROF_<timestamp>/`，核心文件是 `simulator/visualize_data.bin`。

![采集产物目录：opprof_core0/OPPROF_<timestamp>/](images/image.png)

把 `opprof_core0/OPPROF_20261127073915_DSIDZKVWWXDASNZV/simulator/visualize_data.bin` 在 MindStudio Insight 中打开，得到 core0 的时序视图：1 条 AIC 轨道 + 2 条 AIV 轨道。

打开后先确认三件事，再进入分析：

1. **核号与网格对得上**：AIC 轨道标号是 0，对应 M 块 0 × K 段 0；AIV 是 0/1 两条，各 128 行。
2. **kernel 名与采集参数对得上**：视图里只有 `HcPre`，没有别的算子混入。
3. **时间范围完整**：一次采集覆盖完整一次算子调用，core0 上能看到 10 个拍边界（§6.1）。

# 6 产物分析：读懂 Part 1

一对核把整段计算拆成一拍一拍地跑：AIV 交一拍，AIC 接一拍。要让这条接力既正确又快，得解决三件事——**分拍**定节奏、**双槽**提吞吐、**同步**保正确。

## 6.1 分拍：一拍 1024 列

一拍 = 1024 列（`cvLoopKSize`），既是 K 的切分单位，也是 AIV 与 AIC 的同步单位：每拍发一次 flag。`x (256, 9728)` 的 K 在列方向，横向数 10 拍；`hc_fn` 在 GM 上是 `(24, 28672)`，按 K 每拍取 `(24, 1024)`。

`9728` 不是 1024 的整数倍（`9728 = 9 × 1024 + 512`），所以 K0 / K1 的末拍只有 512 列；K2 的 9216 正好 9 拍，没有尾拍。**单个核只跑自己那一段**，core0 属于 K 段 0，所以它的时间轴上只有 10 拍；「K0 10 拍 + K1 10 拍 + K2 9 拍 = 29 拍」是三种核合起来的数，不是在一个核上看到的。

**图示**：按拍切分——`x` 横向 10 拍，`hc_fn` 纵向 10 段。

![按拍切分：x 横向 10 拍，hc_fn 纵向 10 段](../images/hc_pre_beat_split.svg)

同一个 K 还按三级粒度往下切，读图时别混：

| 层级 | 粒度 | core0 数量 | 用途 |
| --- | --- | --- | --- |
| 段（splitK） | 9728 / 9728 / 9216 | 1 段（9728） | 跨核切 K，各出部分和，Part 2 再相加 |
| 拍（`cvLoopKSize`） | 1024 | 10 拍（末拍 512） | AIV ↔ AIC 的同步粒度 |
| 块（`kL1Size`） | 128 | 每拍 8 块（末拍 4 块） | L1·A1 的搬运块 |
| 片（`K_L0_SIZE`） | 32 | 每块 4 片，一拍 32 片（末拍 16 片） | L0A / L0B 的装载与 Mmad |

**图示**：core0 的 10 拍——前 9 拍满宽，第 10 拍只有 512 列。

![core0 的 10 拍：前 9 拍满宽，第 10 拍只有 512 列](../images/image-2.png)

## 6.2 双槽：把串行变流水

拍切好后，每一拍的交接只有一处，就是 ws1：AIV 写完，AIC 才能读；AIC 读完，AIV 才能覆写。一拍里数据各自从哪来、到哪去：

| 数据 | 内存 | 形态 | 谁写 → 谁读 |
| --- | --- | --- | --- |
| x | GM（HBM） | bf16，`(256, 1024)` / 拍 | AIV 读 |
| ws1 | GM workspace | fp32，`(256, 1024)` / 拍，双槽 | AIV 写 → AIC 读 |
| hc_fn | GM（HBM） | fp32，`(24, 1024)` / 拍 | AIC 读 |

严格轮流是串行的：AIC 读第 `i` 拍时，AIV 只能等。ws1 配上两个槽后，「AIV 写第 `i+1` 拍」与「AIC 读第 `i` 拍」重叠，一轮拆成两条轨道。设两边拍长为 `a`、`b`：

- 串行：`N × (a + b)`
- 双槽：约 `a + b + (N − 1) × max(a, b)`，上限由较慢的一侧决定

代入 core0 的 10 拍做个算例（`a`、`b` 的数值是假设，实际请从 timeline 量）：

```text
a = 1.0（AIV 一拍：MTE2 首指令 → MTE3 末指令）
b = 1.4（AIC 一拍：读 ws1 → 算完 Set(9)）
串行：10 × 2.4 = 24.0
双槽：1.0 + 1.4 + 9 × 1.4 = 15.0   → 约 1.6×
```

**图示**：双槽流水——AIC 读第 i 拍时，AIV 已在写第 i+1 拍。

![双槽流水：AIC 读第 i 拍时，AIV 已在写第 i+1 拍](../images/hc_pre_ws1_pipeline.svg)

`a`、`b` 在图上怎么量：`a` 取 AIV 一侧一拍内 MTE2 首条指令到 MTE3 末条指令的宽度；`b` 取 AIC 一侧一拍内从 `Wait(8)` 返回到 `Set(9)` 的宽度（`Set(9)` 挂在 `PIPE_FIX`，即消费链末端）。两者取相邻若干拍的中位数，再和上面的公式对一遍。

## 6.3 同步：双槽带来的新问题

读写一重叠，AIV 就可能正要写某个槽，而 AIC 还在读它。于是需要一对约定：AIV 写好的槽，AIC 何时能读；AIC 读完的槽，AIV 何时能再写。落到代码里是一对方向相反的计数器：

```cpp
static constexpr uint64_t SYNC_AIV_TO_AIC_FLAG = 8;   // AIV 发 → AIC 收：这一拍写好了
static constexpr uint64_t SYNC_AIC_TO_AIV_FLAG = 9;   // AIC 发 → AIV 收：这个槽用完了
```

两个计数器只管方向、不管槽；读写哪个槽由拍号决定——两边都用同一个 `cvLoopIdx % 2` 算槽号，AIV 按 0→1→0→1 写，AIC 按同一顺序读，因此计数对上时槽自然对上。各自挂在哪条流水、在哪一步等：

| flag | 谁 Set（挂哪条流水） | 谁 Wait（在哪一步） | 语义 | 计数器别名 |
| --- | --- | --- | --- | --- |
| 8 `AIV→AIC` | AIV，`PIPE_MTE3`（写 ws1 的 DMA 在这条流水上） | AIC，进 `ComputeDecode` 前 | 这一拍的 fp32 已落 ws1，可以读 | full：可读拍数 |
| 9 `AIC→AIV` | AIC，`PIPE_FIX`（消费链 `MTE2→MTE1→Cube→FIX` 的末端） | AIV，覆盖写某个槽前 | 该槽已读完，可以再写 | empty：可写槽数 |

## 6.4 AIV：cast 完写进 ws1

一拍要转的是整块 `x (256, 1024)`：两个 AIV 各领 128 行，核内再按 `stage1MFactor = 15` 行一批送进 UB，cast 完随即写回 ws1 槽中属于自己的行段。

**为什么是 15 行。** 一行 1024 列的 bf16 + fp32 各一份，且各配双缓冲：`(2 B + 4 B) × 2 × 1024 = 12 KB`。UB 标称 192 KB，tiling 实际拿到 191.75 KB，`191.75 ÷ 12 = 15.98`，向下取 15，实际用 180 KB；128 行分 `ceil(128 / 15) = 9` 批（8×15 + 8）。

```text
┌──────────────────────────┬───────────────────────────┐
│ xQue（bf16 输入）        │ mmInQue（fp32 输出）      │
│ 2 槽 × (15, 1024) bf16   │ 2 槽 × (15, 1024) fp32    │
│ 每槽 30 KB，小计 60 KB   │ 每槽 60 KB，小计 120 KB   │
└──────────────────────────┴───────────────────────────┘
```

按批循环，一次循环体向三个单元各下发一条指令：

**① CopyIn：按 GM 行距 `k` 只取自己那段 K。** 这里的 `k` 是 GM 的行距（相邻两行跨过的元素数，即完整的 `hcMult·d`），不是本拍的 K 长度。源地址 = 第 i 批首行 × `k` + 本核 K 起点，即 `(mVectorOffset + i*stage1MFactor)*k + kGmBaseOffset`；一次搬 `curUbMFactor × realKGmSize` 个元素，行间空洞 `k − realKGmSize`。

**② CastTwoDim：bf16 → fp32。** `realKGmSize` 对齐时一条 `Cast` 覆盖整个 tile，否则退化成逐行；走 `CAST_NONE`，只补位宽、不改数值。

**③ CopyOut：写进 ws1 的槽，行距固定 1024。** 偏移分两段：`cvLoopIdx_ % 2 × xCastFp32BufSize_` 选槽，`(i*stage1MFactor + mVectorOffset − mGmOffset) × cvLoopKSize` 选行。`cvLoopKSize − realKGmSize` 的空洞跳过右侧空列，槽里因此始终是 1024 宽的行。

**三条流水让三件事重叠执行。** 指令由标量单元发出：`CopyIn` 进 MTE2 队列、`CastTwoDim` 进 V 队列、`CopyOut` 进 MTE3 队列，三个单元各按队列顺序执行、互不阻塞。但「搬完才能转、转完才能写」仍要保证，靠流水之间的一对同步指令：`EnQue` 向**生产者队列**插 `SetFlag`，`DeQue` 向**消费者队列**插 `WaitFlag`。语义如下：

| 指令 | 插到哪 | 执行条件 | 对标志位 |
| --- | --- | --- | --- |
| `SetFlag` | 生产者队列 | 本队列里它前面的读写全部完成 | 置 **1** |
| `WaitFlag` | 消费者队列 | 执行到它时若为 0，本队列后续指令一直阻塞 | 读到 1 后清 **0**，继续执行 |

**图示**：三条指令队列的执行序列——`S` / `W` 是 `EnQue` / `DeQue` 插入的同步指令。

![三条指令队列的执行序列与流水错位：S/W 是 EnQue/DeQue 插入的同步指令](../images/hc_pre_aiv_mte_pipeline.svg)

图中三行对应三个队列，行内从左到右按执行顺序。彩色块是干活的指令，菱形 `S` / `W` 是 `EnQue/DeQue` 插入的 `SetFlag` / `WaitFlag`，虚线把同一组 S、W 配成一对；椭圆是两块 UB 队列的槽，细线表示数据从哪个槽进、写到哪个槽。V 比 MTE2 晚一格、MTE3 又比 V 晚一格——这就是「错开一拍」。至此一拍的数据已落到 ws1，下一节由 AIC 从同一个槽里取走。

**图示**：实际采集的 AIV 三条队列——MTE2 / V / MTE3 错位执行。

![AIV 三条队列的实际流水：MTE2 / V / MTE3 错位执行](../images/image-7.png)

## 6.5 AIC：从 ws1 读到 L0C

**数据怎么进 L1。** 2 个 AIV cast 完后，一拍的 fp32 `x (256, 1024)` 落在 ws1，`hc_fn (24, 9728)` 一直在 GM。AIC 的 MTE2 各取所需搬进 L1：`A1` 从 ws1 按 128 列切 8 块、逐块搬（每块 `256×128`，Nd2Nz；末拍只有 4 块）；`B1` 从 GM 一次取 `(24, 1024)` 的整拍，按 16 行补到 32 行。L1 共 512 KB，A1 / B1 各 256 KB、各 2 槽、每槽 128 KB：

```text
L1（512 KB）
┌──────────────────────────┬──────────────────────────┐
│ A1  256 KB               │ B1  256 KB               │
│ ┌──────────┬──────────┐  │ ┌──────────┬──────────┐  │
│ │ 槽0 128K │ 槽1 128K  │  │ │ 槽0 128K │ 槽1 128K │  │
│ │ 256×128  │ 256×128  │  │ │ 32×1024  │ 32×1024  │  │
│ └──────────┴──────────┘  │ └──────────┴──────────┘  │
└──────────────────────────┴──────────────────────────┘
  A1：对齐前就是 256×128（两个维度都是 16 的倍数，不用补）
  B1：真实数据只有 24 行，NZ 分形是 16×16，N 方向必须是 16 的倍数，存成 32 行
```

**图示**：一拍 fp32 `x` 从 ws1 搬进 L1·A1，`hc_fn` 从 GM 搬进 L1·B1。

![一拍 fp32 x 从 ws1 搬进 L1·A1，hc_fn 从 GM 搬进 L1·B1](../images/mte2_L1.png)

**数据怎么进 L0A / L0B。** 每个 128 列的 L1 块再按 K 切 4 片（每片 32 列），一拍 8 块 × 4 片 = 32 片；每片走三步：

1. **`LoadAToL0A` → L0A 槽 `l0aLoopIdx_ % 2`。** 从 L1·A1 取这一片的 `256×32`，用 3D `LoadData` 直接搬进 L0A；两条 `Mmad` 共用这份 A。
2. **`LoadAToL0B` → L0B 槽 0。** 同一片再从 L1·A1 取一次，按 `m,k` 的 zz 布局（16 个 2D `LoadData`）搬进 L0B，作 `MmadA2` 的 B——Gram 的右操作数就是 x 自己，两路本来同源。
3. **`LoadBToL0B` → L0B 槽 1。** `MmadA2` 算完后，从 L1·B1 取同一段 32 列的 `24×32`（按 16 行补成 `32×32`），用 1 个 2D `LoadData` 搬进 L0B，作 `MmadAB` 的 B。

注意 L0B 的两个槽装的是**两种来源**（x 片 / hc_fn 片），不是同一份数据的双缓冲；A 侧真正的双缓冲在 L0A 的两个槽。

**图示**：A1 的 8 块 × 128 列，每块再切 4 片 32 列搬进 L0A / L0B。

![A1 的 8 块 × 128 列，每块再切 4 片 32 列搬进 L0A/L0B](../images/mte1_L0A.png)

**图示**：一片搬入的指令构成——`LoadAToL0A` 1 条 3D、`LoadAToL0B` 16 条 2D、`LoadBToL0B` 1 条 2D。

![一片搬入的指令构成：LoadAToL0A 1 条 3D、LoadAToL0B 16 条 2D、LoadBToL0B 1 条 2D](../images/image-3.png)

布局如下：

```text
L0A（64 KB，2 槽：装不同片）
┌────────────────────────┬────────────────────────┐
│ 槽0  32 KB             │ 槽1  32 KB             │
│ 256 × 32 fp32          │ 256 × 32 fp32          │
└────────────────────────┴────────────────────────┘

L0B（64 KB，2 槽：装同一片的两个来源）
┌────────────────────────┬────────────────────────┐
│ 槽0  32 KB             │ 槽1  32 KB             │
│ 256 × 32（A2 的 B）    │ 32 × 32（AB 的 B）     │
└────────────────────────┴────────────────────────┘
```

**核内四段握手。** AIC 内部的生产 / 消费都在同一条核里，用 `SetFlag` / `WaitFlag` 按块、片两级推进，共四段：

1. **MTE2 → MTE1**：A1 写完一块 / B1 写完一拍，MTE1 才能读（`MM1_MTE2_MTE1_EVENT` / `B_MTE2_MTE1_EVENT`）。
2. **MTE1 → Cube**：一片装进 L0A / L0B，`MmadA2` / `MmadAB` 才能开始（`MTE1_M_EVENT`）。
3. **Cube → MTE1**：两条 `Mmad` 都算完，才允许覆写 L0A / L0B 的槽（`M_MTE1_EVENT_L0A` / `M_MTE1_EVENT_L0B`）。
4. **MTE1 → MTE2**：L1 的块 / 拍读完，MTE2 才能覆写（`X_MTE1_MTE2_EVENT` / `B_MTE1_MTE2_EVENT`）。

L0C 是单块累加器，不参与握手，靠 Cube 队列顺序保证。

各缓冲的占用（对齐前 → NZ 存储）：

| 缓冲 | 分配 | 对齐前 → 存储 | 实用 |
| --- | --- | --- | --- |
| L1·A1 | 2 × 128 KB = 256 KB | `256×128` → `256×128` | 128 KB / 槽 |
| L1·B1 | 2 × 128 KB = 256 KB | `24×1024` → `32×1024` | 96 → 128 KB（补零） |
| L0A | 2 × 32 KB = 64 KB | `256×32` → `256×32` | 32 KB / 槽 |
| L0B·槽 0 | 32 KB | `256×32` → `256×32` | 32 KB |
| L0B·槽 1 | 32 KB | `24×32` → `32×32` | 3 → 4 KB（16 对齐） |
| L0C | 申请 64 KB | A2 `256×16` / AB `256×24`→`256×32` | 16 + 32 = 48 KB |

**两次 `Mmad` 的分工。** 表内「条数」按**一片 32 列 K** 计；一拍 32 片（末拍 16 片），整段一直累加：

| Mmad | L0A 存放 | L0B 存放 | 一条指令取用 | m×n×k | 输出（每条） | 条数/片 |
| --- | --- | --- | --- | --- | --- | --- |
| `MmadA2` | `256×32` | `256×32` | A `16×32` + B `16×32` | `16×16×32` | `16×16` | 16 |
| `MmadAB` | `256×32` | `32×32`（24 行有效） | A `256×32` + B `24×32` | `256×24×32` | `256×24`（存 `256×32`） | 1 |

**为什么 A2 是 16 条、AB 只要 1 条。** A2 需要的是「每 16 个 token 一块的 16×16 Gram」，所以把 256 行切成 16 个 16 行块，第 i 条 `Mmad` 取 A、B 的第 i 个 16 行切片，各出一块 `16×16`——16 块叠起来就是 `256×16` 的 L0C·A2；只有每块的对角线是 `Σx²`，Part 2 按 `i % 16` 去取。若整块 256×256 一次算，L0C 放不下，且 15/16 的非对角块是白算。AB 的 N 只有 24，整块 `256×24` 一条 `Mmad` 就能出全量，不必再切。

**跨拍累加，末拍才 Fixp。** 两份结果都留在 L0C 里跨片、跨拍累加（core0 共 304 片 / 10 拍），只有本核 K 段的最后一拍（`isLastK`）才 `Fixp` 写出，避免每拍都写一遍 GM。写回格式不同：

| 落点 | 写出格式 | 原因 |
| --- | --- | --- |
| ws3（A2） | 保持 **NZ** | 下游只取 16×16 块的对角线，按相位 stride 取最省；`n=16` 正好一个分形 |
| ws2（AB） | **NZ → ND**，行距 128 | 下游按行读 24 个连续值；`n=24` 在 NZ 下要切成 16+8 两块，转 ND 才连续 |

所以一个关键读数：**一拍内看不到 AIC 写 ws2/ws3**，部分和只进 L0C；在时间轴上看到 `Fixp`，说明这一拍已经是本核 K 段的最后一拍。

**图示**：两次 `Mmad` 的分工——`MmadA2` 走 16 条 16×16，`MmadAB` 走 1 条 256×24。

![两次 Mmad：A2 是 16 条 16×16，AB 是 1 条 256×24](../images/image-8.png)


