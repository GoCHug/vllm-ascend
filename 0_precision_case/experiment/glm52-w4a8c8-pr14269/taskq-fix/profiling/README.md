# Profiling 包使用说明（原始异常 vs 方案A修复）

## 一、包内容

| 目录/文件 | 说明 |
|---|---|
| `prof_buggy/` | **原始异常场景**（`static at::empty` + host 同步 memcpy）。采集时 `req1` 输出 `'!!!!!!!!!!'`（复现成功） |
| `prof_fixedA/` | **方案 A 修复后**（`aclrtMalloc` 常驻 + host 同步 memcpy）。采集时 `req1` 输出正常 |
| `prof_*_rank1.tar.gz(.part*)` | 上面两个目录的压缩包（分卷，`cat part0* > x.tar.gz` 可还原） |
| `addr_history_tiling.csv` | **地址级证据**（msmemscope 的 alloc/free/access 记录，按 tiling 地址区间筛出来的 491 行） |

两份都是 **rank1**（`dp0_pp0_tp1_..._ascend_pt`），采集方式：

```bash
vllm serve ... --profiler-config '{"profiler":"torch","torch_profiler_dir":"<dir>",
                                   "torch_profiler_with_stack":false,
                                   "torch_profiler_with_memory":true}'
curl -X POST /start_profile  → 发一次请求 → curl -X POST /stop_profile
msprof --export=on --output=<dir>/PROF_000001_...     # 生成 mindstudio_profiler_output/*.csv
```

## 二、导入 MindStudio Insight

1. 打开 MindStudio Insight → **导入数据 / Import**；
2. 选择目录 `prof_buggy/dp0_pp0_tp1_*_ascend_pt`（或 `prof_fixedA/...`）；
   - 它内部含 `PROF_000001_*/`（CANN 原始数据，Insight 自己解析）；
   - 以及 `PROF_*/mindstudio_profiler_output/*.csv`（`op_summary` / `op_statistic` / `task_time` / `api_statistic` / `npu_mem` / `hbm` / `llc_read_write`）；
3. 导入后主要看三个视图：**Timeline（时间线）**、**Operator（算子表）**、**Memory（内存）**。

> 注意：包内还有一份 `*.pt.trace.json.gz`（torch 侧 chrome trace），实测只有 55 条元数据事件（几乎为空），**不用看它**。

## 三、怎么在 Insight 里看（按顺序）

### 步骤 1：确认"首请求"那一段

- 时间线上找 **`ConcatD_*`**（`torch.cat` 的 kernel）、**`KvQuantSparseFlashAttention_*`**（SFA）、**`batch_matmul_transpose_0`**（我们的算子）；
- 它们在**首请求 layer0** 会紧挨着出现，顺序应为：
  ```
  ConcatD  →  KvQuantSparseFlashAttention  →  batch_matmul_transpose_0
  ```
- 用 `task_time_*.csv` 可以精确取时间戳（本会话实测：cat 137.673ms → SFA 137.772ms → bmm 137.845ms）。

### 步骤 2：看三个 kernel 的"间隔"

- `cat` 与 `bmm` 之间只有 **~170 µs**（layer0），说明它们在**同一条 stream 上背靠背执行**；
- 这就是"覆盖窗口"存在的结构证据：`cat` 的写发生在 `bmm` 的读之前不远。

### 步骤 3：对比两份数据

| 观察点 | buggy | fixedA | 说明 |
|---|---|---|---|
| kernel 序列 | cat → SFA → bmm | 同左 | **完全一致** |
| 各 kernel 耗时 | 基本一致 | 基本一致 | **无性能差异**（与 §40 的实测一致：A 与原始持平） |
| 首请求输出 | `!!!!!!!!!!` | 正常 | **差异只在数据，不在时序** |

> **这个"时序一致、结果不同"的对比本身就是结论**：问题不是"顺序错了/性能退化"，而是**同一地址上的数据被覆盖**。

### 步骤 4：Memory 视图（能看到什么、不能看到什么）

- `npu_mem_*.csv` / `npu_module_mem_*.csv` 给的是**总量曲线**（MB 级），可以看"首请求时显存是否异常波动"，**看不到单次分配的地址**；
- **想看"query 释放后 tiling 落到同一地址"，这份 profiling 里没有** —— CANN 的 msprof 数据不含 per-allocation 地址表。

## 四、想看"地址复用"应该用什么（已附数据）

用 `torch.npu.memory_snapshot()` 或 `msmemscope --events=alloc,free`（**有 addr 字段**）。本会话的实测结果：

**① snapshot（PyTorch 权威视图）** —— 同一个基址 `0x12c1cf4bc200`：

```
call#1  block@0x12c1cf4bc200  size=147968  requested=147456  state='inactive'          ← cat 的 query 已释放
call#2  block@0x12c1cf4bc200  size=74240   requested=73728   state='active_allocated'  ← 我们的 tiling 占了它
```

**② msmemscope alloc 记录（`addr_history_tiling.csv`）**：

```
271608.331 ms  MALLOC 0x12c1cf4bc200  147968     ← query（147456+pad）
271609.839 ms  FREE   0x12c1cf4bc200  147968     ← query 释放
（随后我们的 73728 字节 tiling 切走了这块的一部分）
```

**③ 逐字节比对（最硬的证据，不在 profiling 里）**：kernel 下发时刻，tiling 槽位（base+72）的 72 字节与 `torch.cat` 输出 `query[72:144]` **逐字节相同**：

```
快照:        3127523979, 3129424535, 3120642564, 971585541, ...
AT_LAUNCH:   3127523979, 3129424535, 3120642564, 971585541, ...
```

## 五、结论（一句话）

> **profiling 能证明"执行顺序"（cat → SFA → bmm，且三者背靠背），能证明"buggy 与 fixedA 的时序/性能一致"；
> 但它看不到"谁写了哪个地址" —— 地址复用要靠 `memory_snapshot` / `msmemscope alloc` 记录，覆盖动作要靠逐字节比对。**

## 六、附：脚本

```bash
# 从 task_time.csv 抽三个 kernel 的时间线
python3 trace_win.py <task_time_*.csv 或 memscope dump> <lo_ms> <hi_ms>

# 从 msmemscope dump 抽 tiling 地址的分配历史
python3 extract_addr_history.py <memscope_dump*.csv> 0x12c1cf4bc200 > addr_history.csv
```

---

# 追加：TASK_QUEUE=0 的 profiling（`prof_tq0/`）与 TQ=1 的对比

## 一、三份数据一览

| 目录 | 构建 | TASK_QUEUE | 首请求结果 |
|---|---|---|---|
| `prof_buggy/` | 未修复 | **1** | ❌ `'!!!!!!!!!!'` |
| `prof_tq0/` | 未修复 | **0** | ✅ 正常（首请求耗时 **6.19 s**） |
| `prof_fixedA/` | 方案 A | 1 | ✅ 正常 |

## 二、实测对比（同一 rank、同一窗口）

**关键 kernel：完全一样**（说明 TASK_QUEUE 不改计算）

| kernel | TQ=1 次数/总耗时/均值 | TQ=0 次数/总耗时/均值 |
|---|---|---|
| `ConcatD` | 1770 / 4.3 ms / 2.4 µs | 1770 / 4.2 ms / 2.4 µs |
| `KvQuantSparseFlashAttention` | 780 / 12.9 ms / 16.6 µs | 780 / 12.8 ms / 16.5 µs |
| `batch_matmul_transpose` | 780 / 18.0 ms / 23.1 µs | 780 / 17.9 ms / 23.0 µs |

**整体（设备侧）**

| 指标 | TQ=1 | TQ=0 |
|---|---|---|
| kernel 总数 | 246,682 | 247,131 |
| 设备跨度 device_span | 9,505 ms | **11,238 ms（+18%）** |
| kernel 间空隙 bubble | 5,871 ms | 6,377 ms（+9%） |

> `busy`/`util` 指标会跨 stream 累加（util>100%），可比性差，建议只看 **span** 和 **bubble**。

## 三、在 Insight 里怎么看这两份的区别

### 看法 1：Host 泳道 vs Device 泳道的"错位量"（最直观）

- **TQ=1**：Timeline 上 **Host 泳道明显跑在 Device 泳道前面**（队列里积压着后续层的工作）→ 这就是"host 领先设备"，
  也就是覆盖窗口存在的条件；
- **TQ=0**：两条泳道**基本逐条对齐**（一条 host API 对应一条 device kernel，时间上紧贴）→ host 与设备同步，
  窗口消失，所以 bug 不出现。

> 操作：在 Timeline 选中一个 `ConcatD_*` kernel，看它对应的 host API 事件比自己早多少；
> TQ=1 会早得多（毫秒级甚至更多），TQ=0 只早一点点（微秒级）。

### 看法 2：kernel 之间的空隙（bubble）

- TQ=1 的设备侧更"密"（队列把设备喂饱），TQ=0 出现更多空隙（设备等 host 提交）；
- 这就是 TASK_QUEUE 的性能价值：**TQ=0 设备跨度 +18%**。

### 看法 3：结果差异只能从请求日志看

- profiling 里两份的 kernel 序列/耗时**几乎一致**（见上表），
- 差异在**数据**（TQ=1 首请求输出乱码、TQ=0 正常），profiling 不显示输出文本。

## 四、结论

> **TASK_QUEUE 不改变"算什么"，只改变"host 与设备的相对位置"。**
> TQ=1 → host 领先、设备被喂饱（更快，但出现覆盖窗口）；
> TQ=0 → host 与设备同步（慢 ~18%，覆盖窗口消失，bug 不出现）。
> 所以它是 workaround，不是修复。
