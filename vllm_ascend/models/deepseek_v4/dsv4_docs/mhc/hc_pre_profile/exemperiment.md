
# 目的

以 vllm-ascend 的自定义算子 `hc_pre` 为例，完整走一遍「单算子跑起来 → 采集 profiling → 读懂 profiling」。

做三件事：

1. **把算子单独跑起来**：用 `hc_pre_run.py` 直接调用 `torch.ops._C_ascend.npu_hc_pre_v2`，不跑整个模型，输入按真实 forward 构造，方便反复采集。
2. **把 profiling 采下来**：在 A2 / A3 上采集这个算子的 profiling，看清 Cube（AIC）和 Vector（AIV）两类核各自的指令流。
3. **把 profiling 读明白**：聚焦算子的 Part 1（AIV 转换 + AIC 矩阵乘的接力段），从指令队列的时序里读出「分拍 / 双槽 / 同步」的设计，学会用 profiling 反推 kernel 在干什么。

读完应能对着一张流水图回答：一拍多长、谁在等谁、双槽为什么能提速，以及在 profiling 里哪里能看到这些证据。


# 步骤：

vllm-ascend自定义算子调用脚本，取名hc_pre_run.py：
``` hc_pre_run.py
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

算子运行及采集profiling脚本，取名run.sh：
``` run.sh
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

运行，直接 bash run.sh即可

# 实验结果

## 产物：

![alt text](images/image.png)

把opprof_core0/OPPROF_20261127073915_DSIDZKVWWXDASNZV/simulator/visualize_data.bin 在mindstudio insight 中打开看流水


## profiling 分析：


落到硬件上，NPU 2201（A2 / A3）的 Cube 与 Vector 是两类独立单元：

![NPU 2201（A2 / A3）架构：Cube 与 Vector 各自独立](../images/npu_2201_arch.png)

该算子的 kernel 里，Part 1 由 AIC + AIV 协同完成，Part 2 只跑在 AIV 上；两类核的活不同。

本实验采集core 0 上的AIC及对应2个AIV进行分析。

bash run.sh即可。


### Part 1整体:

一对核把整段计算拆成一拍一拍地跑：AIV 交一拍，AIC 接一拍。要让这条接力既正确又快，得解决三件事——**分拍**定节奏、**双槽**提吞吐、**同步**保正确。

**分拍：一拍 1024 列。** 一拍 = 1024 列（`cvLoopKSize`），既是 K 的切分单位，也是 AIV 与 AIC 的同步单位：每拍发一次 flag。x `(256, 9728)` 的 K 在列方向，横向数 10 拍；hc\_fnᵀ `(9728, 24)` 的 K 在行方向，纵向数 10 段，第 i 段与第 i 拍是同一批 K，按拍号配对。9728 不是 1024 的整数倍（`9728 = 9 × 1024 + 512`），所以 K0 / K1 的末拍只有 512 列；K2 的 9216 正好 9 拍，没有尾拍。

![按拍切分：x 横向 10 拍，hc\_fnᵀ 纵向 10 段](../images/hc_pre_beat_split.svg)

core0上10拍流水：
![alt text](../images/image-2.png)

**按拍交接：在 ws1 上。** 拍切好后，每一拍的交接只有一处，就是 ws1：AIV 写完，AIC 才能读；AIC 读完，AIV 才能覆写。一拍里数据各自从哪来、到哪去：

| 数据     | 内存           | 形态                         | 谁写 → 谁读       |
| ------ | ------------ | -------------------------- | ------------- |
| x      | GM（HBM）      | bf16，`(256, 1024)` / 拍     | AIV 读         |
| ws1    | GM workspace | fp32，`(256, 1024)` / 拍，双缓冲 | AIV 写 → AIC 读 |
| hc\_fn | GM（HBM）      | fp32，`(24, 1024)` / 拍      | AIC 读         |

**双槽：把串行变流水。** 严格轮流是串行的：AIC 读第 `i` 拍时，AIV 只能等。ws1 配上两个槽后，「AIV 写第 `i+1` 拍」与「AIC 读第 `i` 拍」重叠，一轮拆成两条轨道。设两边拍长为 `a`、`b`：串行需 `N × (a + b)`，双槽约 `a + b + (N − 1) × max(a, b)`，上限由较慢的一侧决定。

![双槽流水：AIC 读第 i 拍时，AIV 已在写第 i+1 拍](../images/hc_pre_ws1_pipeline.svg)


#### AIV上：

按批循环，一次循环体向三个单元各下发一条指令：

**① CopyIn：按 GM 行距 `k` 只取自己那段 K。** 这里的 `k` 是 GM 的行距（相邻两行跨过的元素数，即完整的 `hcMult·d`），不是本拍的 K 长度。源地址 = 第 i 批首行 × `k` + 本核 K 起点，即 `(mVectorOffset + i*stage1MFactor)*k + kGmBaseOffset`；一次搬 `curUbMFactor × realKGmSize` 个元素，行间空洞 `k − realKGmSize`。

**② CastTwoDim：bf16 → fp32。** `realKGmSize` 对齐时一条 `Cast` 覆盖整个 tile，否则退化成逐行；走 `CAST_NONE`，只补位宽、不改数值。

**③ CopyOut：写进 ws1 的槽，行距固定 1024。** 偏移分两段：`cvLoopIdx_ % 2 × xCastFp32BufSize_` 选槽，`(i*stage1MFactor + mVectorOffset − mGmOffset) × cvLoopKSize` 选行。`cvLoopKSize − realKGmSize` 的空洞跳过右侧空列，槽里因此始终是 1024 宽的行。

**三条流水让三件事重叠执行。** 指令由标量单元发出：`CopyIn` 进 MTE2 队列、`CastTwoDim` 进 V 队列、`CopyOut` 进 MTE3 队列，三个单元各按队列顺序执行、互不阻塞。但「搬完才能转、转完才能写」仍要保证，靠流水之间的一对同步指令：`EnQue` 向**生产者队列**插 `SetFlag`，`DeQue` 向**消费者队列**插 `WaitFlag`。语义如下：

| 指令         | 插到哪   | 执行条件                  | 对标志位               |
| ---------- | ----- | --------------------- | ------------------ |
| `SetFlag`  | 生产者队列 | 本队列里它前面的读写全部完成        | 置 **1**            |
| `WaitFlag` | 消费者队列 | 执行到它时若为 0，本队列后续指令一直阻塞 | 读到 1 后清 **0**，继续执行 |

![三条指令队列的执行序列与流水错位：S/W 是 EnQue/DeQue 插入的同步指令](../images/hc_pre_aiv_mte_pipeline.svg)

图中三行对应三个队列，行内从左到右按执行顺序。彩色块是干活的指令，菱形 `S` / `W` 是 `EnQue/DeQue` 插入的 `SetFlag` / `WaitFlag`，虚线把同一组 S、W 配成一对；椭圆是两块 UB 队列的槽，细线表示数据从哪个槽进、写到哪个槽。V 比 MTE2 晚一格、MTE3 又比 V 晚一格——这就是“错开一拍”。至此一拍的数据已落到 ws1，下一节由 AIC 从同一个槽里取走。

实际采集流水如图：

![alt text](../images/image-7.png)

####  AIC上：

**数据怎么进 L1。** 2 个 AIV cast 完后，一拍的 fp32 `x (256, 1024)` 落在 ws1，`hc_fn (24, 9728)` 一直在 GM。AIC 的 MTE2 各取所需搬进 L1：`A1` 从 ws1 按 128 列切 8 块、逐块搬（每块 `256×128`）；`B1` 从 GM 一次取 `(24, 1024)` 的整拍。L1 共 512 KB，A1 / B1 各 256 KB、各 2 槽、每槽 128 KB：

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
  B1：真实数据只有 24 行，NZ 分形是 `16 × 16`，N 方向必须是 16 的倍数，存成 32 行
```

![alt text](../images/mte2_L1.png)


**数据怎么进 L0A / L0B。** L1上的A1分成4片，同一片搬入L0A和L0B槽0，B1取对应的32列搬入L0B槽1，L0B双槽非overlap用：

1. **`LoadAToL0A` → L0A 槽 `l0aLoopIdx_ % 2`。** 从 L1·A1 取这一片的 `256×32`，用 3D `LoadData` 直接搬进 L0A；两条 `Mmad` 共用这份 A。
2. **`LoadAToL0B` → L0B 槽 0。** 同一片再从 L1·A1 取一次，按 `m,k` 的 zz 布局（2D `LoadData`）搬进 L0B，作 `MmadA2` 的 B——Gram 的右操作数就是 x 自己，两路本来同源。
3. **`LoadBToL0B` → L0B 槽 1。** `MmadA2` 算完后，从 L1·B1 取同一段 32 列的 `24×32`（按 16 行补成 `32×32`）搬进 L0B，作 `MmadAB` 的 B。

L1上的A1分成4片搬入：
![alt text](../images/mte1_L0A.png)

一片搬入中，LoadAToL0A是一个3D，LoadAToL0B是16个2D，LoadBToL0B是1个2D。
![alt text](../images/image-3.png)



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

两次 `Mmad` 的分工是固定的：`MmadA2` 取 `L0A` + `L0B` 槽 0，`MmadAB` 取 `L0A` + `L0B` 槽 1；同样是 256 × 32，两条 Mmad 的切法不同：

| Mmad     | L0A 存放   | L0B 存放          | 一条指令取用                 | m×n×k                 | 输出（每条）               | 条数 |
| -------- | -------- | --------------- | ---------------------- | --------------------- | -------------------- | -- |
| `MmadA2` | `256×32` | `256×32`        | A `16×32` + B `16×32`  | $16\times16\times32$  | `16×16`              | 16 |
| `MmadAB` | `256×32` | `32×32`（24 行有效） | A `256×32` + B `24×32` | $256\times24\times32$ | `256×24`（存 `256×32`） | 1  |

MmadA2是16个MMAD，MmadAB是一个MMAD：

![alt text](../images/image-8.png)

