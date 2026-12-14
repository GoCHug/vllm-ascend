# GLM-5.2 W4A8C8 首请求乱码：端到端复现 · 定位 · 修复（新容器 ga323ds 重做）

> 容器：`ga323ds`（8×hpu910a3），镜像 `vllm:v0.23.0-a3-openeuler-20260818163431_aarch64`，
> 模型 `modelhub_63200010_glm-5.2-w4a8c8:135400046_20260720103657`
> 源码：`/vllm-workspace/vllm-ascend`（v0.23.0, `5cb98caaa`）
> 归档：`vllm-ascend/0_precision_case/experiment/glm52-dsh/`
> 所有实验脚本在 `scripts/`，原始日志在 `logs/`，工具产物在 `artifacts/`、`profiling/`

## 结果总览（先看这张表）

| # | 条目 | 结论 | 证据 |
|---|---|---|---|
| 1 | 容器源码复现 | **复现，概率 3/4（75%）** | `logs/s1_baseline*.out` |
| 2 | Python 侧加 `torch.npu.synchronize()` | **有效 3/3**（workaround，性能代价大） | `logs/s2_sync_r*.out` |
| 3 | 换 `torch_npu.npu_transpose_batchmatmul` | **有效 3/3**（放弃该自定义算子的性能收益） | `logs/s3_npuop_r*.out` |
| 4 | 三套工具定位"tiling 被覆写" | memhist：tiling 块 `active_allocated@0x12c1cf4bc200`；msmemscope：同址先 `MALLOC 147968` 后 `FREE`；profiling：`cat→SFA→bmm` | `artifacts/memhist.pickle`、`artifacts/addr_history_ms4.csv`、`profiling/prof_prof4/` |
| 5 | TASK_QUEUE 影响 | **TQ=0 → 2/2 正常**；TQ=1 → 3/4 复现；只首请求坏 = 地址复用只发生一次 | `logs/s5_tq0_r*.out`、§5 |
| 6 | 两种修复 | 路线一 `aclrtMalloc` **3/3**；路线二 `at::empty`+`copy_` **3/3** | `logs/s6a_*`、`logs/s6b_*` |
| 7 | 概念梳理 | TASK_QUEUE 是 **torch_npu 的下发队列**，不是 PTA 的队列；"进 stream" ≠ "进队列" | §7 |

**最终推荐**：`aclrtMalloc` 路线（地址独占，无额外队列任务、无性能回归），
详见 `../glm52-w4a8c8-pr14269/taskq-fix/`（性能实测与逐字节比对证据在那边）。

---

## 0. 环境搭建（一次性的，记录在此以便复现）

| 项 | 内容 |
|---|---|
| 容器 | `itask create --name ga323ds --image ... --model ... --8card -t a3` |
| 工作目录 | `/a3_inference/itask/workdir/glm52dsh` |
| 模型路径 | `/home/admin/model-csi/models/modelhub_63200010_glm-5-2-w4a8c8-135400046_20260720103657/model` |
| 构建目录 | `/vllm-workspace/vllm-ascend/build_fix`（cmake 配置见 `scripts/setup_build.sh`） |

**cmake 配置的关键参数**（踩坑记录）：

```bash
cmake -S . -B build_fix \
  -DCMAKE_BUILD_TYPE=Release \
  -DASCEND_HOME_PATH=/usr/local/Ascend/cann-9.1.0 \   # 不是 ascend-toolkit/latest
  -DSOC_VERSION=ascend910_9391 \                       # 不是 ascend910_93（会报不支持）
  -DPYTHON_EXECUTABLE=$(command -v python3) \
  -DPYTHON_INCLUDE_PATH=$(python3 -c 'import sysconfig;print(sysconfig.get_paths()["include"])') \
  -Dpybind11_DIR=$(python3 -m pybind11 --cmakedir) \
  -DTORCH_NPU_PATH=$(python3 -c 'import torch_npu,os;print(os.path.dirname(torch_npu.__file__))')
```

- 少了 `SOC_VERSION` → `SOC_VERSION value not set`；
- 少了 `TORCH_NPU_PATH` → 编译期找不到 `torch_npu/csrc/core/npu/NPUStream.h`；
- 首次必须全量构建一次（`--target vllm_ascend_C`），否则增量链接会缺其它 `.o`；
- 链接需要 `build_fix/lib/libvllm_ascend_kernels.so`（`setup_build.sh` 会自动从 `vllm_ascend/lib64/` 拷）。

---

## 1. 容器源码复现问题

**配置**：`TASK_QUEUE_ENABLE=1` + `VLLM_ASCEND_ENABLE_FLASHCOMM1=1` + `--additional-config '{"enable_dsa_cp":true,"enable_sparse_sfa_c8":true}'`

命令：`bash scripts/run_cold_round.sh s1_baseline`（严格冷启动：全杀进程 → 清 kernel_meta → 起服务 → 等 READY → req1 + req2）

### 1.1 结果：**复现了，但是概率性的**

| 轮次 | req1 | 判定 |
|---|---|---|
| s1_baseline | `1.  **识别核心实体与问题：` | OK（**漏复现**） |
| s1_baseline_r2 | `!!!!!!!!!!` | **BAD（复现）** |
| s1_baseline_r3 | `!!!!!!!!!!` | **BAD（复现）** |
| s1_baseline_r4 | `!!!!!!!!!!` | **BAD（复现）** |

**复现率 3/4 = 75%**（同一节点、同一构建、纯冷启动）。

### 1.2 这个"概率性"本身是重要信息

- 说明它是**竞态**（时序相关），不是稳定必现的逻辑错误；
- 由此推论：**单轮 OK 不能证明修复有效**。后续每个规避/修复都必须跑 **≥3 轮**，
  按 75% 复现率算，3 轮全过时"假通过"概率 ≈ 0.25³ ≈ **1.6%**；
- 也解释了为什么有些人在别的机器上"一次就复现"、有些人"偶尔才遇到"。

### 1.3 日志

`logs/s1_baseline.out`、`logs/s1_baseline_r2.out`、`logs/s1_baseline_r3.out`、`logs/s1_baseline_r4.out`

---

## 2. Python 侧加 `torch.npu.synchronize()` 规避

### 2.1 加在哪

`vllm_ascend/attention/sfa_v1.py` 的 `_v_up_proj()` 里，**自定义算子调用之前**（约 1357 行）：

```python
res = torch.empty((num_input_tokens, self.local_num_heads, self.v_head_dim), dtype=x.dtype, device=x.device)
torch.npu.synchronize()  # [DSH-SYNC] 等设备把此前入队的 kernel（含 torch.cat 的写）执行完
torch.ops._C_ascend.batch_matmul_transpose(x, self.W_UV, res)
```

脚本：`scripts/patch_sync.py`（`--revert` 可撤销）。

### 2.2 为什么这样能规避

`torch.npu.synchronize()` 会**排空整条 stream**（含队列里所有待提交任务）：
- `torch.cat` 的写 kernel 在我们写 tiling 之前就**已经执行完**；
- 于是"我们的 tiling 写 → cat 的写覆盖"这个顺序不再可能发生 → 覆盖窗口消失。

> 代价：每层都同步一次，**host 与设备完全串行**，性能大幅下降（等于放弃 TASK_QUEUE 的收益）。

### 2.3 实测：3/3 通过

| 轮次 | req1 | 判定 |
|---|---|---|
| s2_sync_r1 | 正常 | OK |
| s2_sync_r2 | 正常 | OK |
| s2_sync_r3 | 正常 | OK |

（基线复现率 75%，3 轮全过 → 假通过概率 ≈1.6%）

### 2.4 结论

**能规避，但只是"把竞态窗口关掉"**：属于 workaround（性能代价大），不是修复根因。

---

## 3. 用 `torch_npu.npu_transpose_batchmatmul` 替换规避

### 3.1 代码里本来就有这条分支

`vllm_ascend/attention/sfa_v1.py` 的 `_v_up_proj()`：

```python
if (... and hasattr(torch.ops._C_ascend, "batch_matmul_transpose")
        and num_input_tokens <= BMM_TRANS_MAX_SUPPORTED_TOKENS):
    res = torch.empty(...)
    torch.ops._C_ascend.batch_matmul_transpose(x, self.W_UV, res)   # 自定义算子（裸 kernel 直调）
elif hasattr(torch_npu, "npu_transpose_batchmatmul"):
    x = torch_npu.npu_transpose_batchmatmul(x, self.W_UV, perm_x1=(1, 0, 2), perm_y=(1, 0, 2))  # torch_npu 算子
```

脚本 `scripts/patch_use_npu_op.py` 加了开关：`DSH_FORCE_NPU_OP=1` 时跳过第一个分支，强制走 `npu_transpose_batchmatmul`。

### 3.2 为什么这样能规避

- 自定义算子（裸 kernel 直调）**必须自己管 tiling GM**：`static at::empty` + host 同步 `aclrtMemcpy`；
- `torch_npu.npu_transpose_batchmatmul` 是**算子框架托管的算子**，tiling 由框架在 launch 时下发（流内有序），
  **不存在"我们自己的常驻 tiling buffer"** → 也就没有"被别的 kernel 覆盖"这回事。

### 3.3 实测：3/3 通过

| 轮次 | req1 | 判定 |
|---|---|---|
| s3_npuop_r1 | 正常 | OK |
| s3_npuop_r2 | 正常 | OK |
| s3_npuop_r3 | 正常 | OK |

### 3.4 代价

这个自定义算子本来是为**性能**引入的（上游 commit `9fcaf6664 fix: use batch_matmul_transpose operator in MLA _v_up_proj for better performance (#5142)`），
换回 `npu_transpose_batchmatmul` 等于放弃那部分收益（本次未测两者性能差，仅记录出处）。

---

## 4. 定位：如何证明 device 上 tiling 被覆写（三套工具）

> 结论先说：**三套工具里，前两套能给出"地址复用"，第三套能给出"执行顺序"；
> 但"内容被覆盖"这一步需要第四种手段（自建指针看护 + 逐字节比对）才能钉死。**

### 4.1 工具 A：`torch_npu.npu.memory._record_memory_history`（显存快照）——完整使用记录

#### 4.1.1 代码加在哪、为什么加在那里

**位置**：`vllm_ascend/attention/sfa_v1.py` 的 `forward()` 入口，`assert output is not None` 之后：

```python
assert output is not None, "Output tensor must be provided."
_dsh_memhist3()   # [DSH-MEMHIST3]
```

```python
def _dsh_memhist3():
    if os.environ.get("DSH_MEMHIST3") is None:
        return
    if getattr(_EXTRA_CTX, "in_profile_run", False):
        return                                   # ← 关键：profile run 阶段不记录
    _D3_N[0] += 1
    if _D3_N[0] == 1:                            # 首请求第一个 forward：开始记录
        torch.npu.memory._record_memory_history(enabled="all", context="all", stacks="all")
    elif _D3_N[0] == 6:                          # 首请求第 6 个 forward：落盘
        torch.npu.memory._dump_snapshot("/path/memhist3.pickle")
```

**为什么必须加在 `forward` 入口（而不是 `_v_up_proj`）**：

- 我们要观察的 `query = torch.cat([ql_nope, q_pe])` 发生在 `forward → _execute_sparse_flash_attention_process → device_op.py:733`，
  **早于** `_v_up_proj`；如果记录从 `_v_up_proj` 才开始，**query 的 alloc/free 根本不在 trace 里**（第一次尝试就吃了这个亏）；
- 而 `forward` 是请求路径上**最早、且能区分 profile run** 的插入点。

**为什么必须门控 `in_profile_run`**：

- profile run 有 78 层热身，把它一起记录会让窗口放大十倍：我们实测"从 forward 入口记录 + 第 90 个 forward 才 dump"产出的 **6.7 MB pickle 直接损坏**
  （`pickle.UnpicklingError: Memo value not found`）；
- 门控后窗口只覆盖"首请求的前 6 层"，产物 **774 KB**，一次成功。

#### 4.1.2 采哪几个 forward？只采第一个够不够？

**不够，而且是两个层面都不够**：

| 做法 | 结果 |
|---|---|
| 只在**第 1 个 forward** dump | ❌ 看不到 tiling：tiling 是在第 1 个 `_v_up_proj` 里才分配的，dump 早于它 |
| 只从第 1 个 `_v_up_proj` 开始记录 | ❌ 看不到 query 的 alloc/free（记录开始得太晚） |
| 从 profile run 就开始记录 | ⚠️ 窗口太大 → pickle 损坏 |
| **首个非 profile forward 开始记录 → 请求内第 6 个 forward dump** | ✅ **一次成功**（本次采用） |

推荐参数：`DSH_MEMHIST3_AT=6`（请求内第 6 层），产物约 0.8 MB。

#### 4.1.3 命令

```bash
# 1) 打补丁（脚本 scripts/patch_memhist3.py，可 --revert）
cd /vllm-workspace/vllm-ascend && git checkout -- vllm_ascend/attention/sfa_v1.py
python3 $W/patch_memhist3.py
# 2) 冷启动一轮（未修复构建，TASK_QUEUE=1）
DSH_MEMHIST3=1 DSH_MEMHIST3_AT=6 bash $W/run_cold_round.sh s4_memhist4 DSH_MEMHIST3=1 DSH_MEMHIST3_AT=6
# 3) 产物
$W/artifacts/memhist3.pickle      # 774 KB
```

#### 4.1.4 产物怎么看（真实结果）

用 `scripts/parse_memhist.py`（或 `pytorch.org/memory_viz`）解析，本次结果：

```
requested_size=73728 的块: [('0x12c1cf4bc200', 74240, 'active_allocated')]

=== 地址 0x12c1cf4bc200 上的历史事件
  alloc           size=  16928   sfa_v1.py:1062  rope_single
  free_requested  size=  16928
  free_completed  size=  16928
  alloc           size= 147456   device_op.py:733  execute_kv_quant_sparse_flash_attention   ← torch.cat 的 query
  free_requested  size= 147456
  free_completed  size= 147456
  alloc           size=  73728   vllm_ascend_C.cpython-312-aarch64-linux-gnu.so:0            ← 我们的 tiling
```

**一张图看懂**：

```
0x12c1cf4bc200
  ├─ alloc 16928  (rope_single)
  ├─ free  16928
  ├─ alloc 147456 (device_op.py:733 = query = torch.cat([ql_nope, q_pe]))   ← 主角①
  ├─ free  147456                                                            ← 被释放
  └─ alloc 73728  (vllm_ascend_C = torch.ops._C_ascend.batch_matmul_transpose 的 tiling) ← 主角②
                 ⇒ 同一个地址！
```

⇒ **这就是"地址复用"最直接的证据**：`query` 释放后，我们的 tiling 拿到了**同一个地址**。

> 说明：`stacks="all"` 的栈顶是 `torch_npu::unwind::unwind()`（无符号），
> 但往下翻能找到业务帧 —— 上面表格里的 `device_op.py:733` / `vllm_ascend_C...so` 就是从栈里挖出来的。

#### 4.1.5 pickle 能不能在 MindStudio Insight 里可视化？

**不能。** 两类数据是不同格式：

| 数据 | 格式 | 用什么看 |
|---|---|---|
| torch memory snapshot（本文具） | `.pickle` | **`pytorch.org/memory_viz`**（网页，直接把 pickle 拖进去）；或 `scripts/parse_memhist.py` |
| CANN profiling（工具 C） | `PROF_*` 目录 / `mindstudio_profiler_output/*.csv` | **MindStudio Insight** |

#### 4.1.6 真实定位过程（含弯路）

1. 先按"直觉"把记录开在 `_v_up_proj`（自定义算子调用前），第 6 次调用 dump → **只看到 tiling（73728，active_allocated），没有 query**；
2. 意识到"记录开始得太晚"，改到 `forward` 入口 → 但 dump 设在第 20 个 forward，落在 **profile run** 里 → **没有 tiling**（那时还没分配）；
3. 把 dump 推迟到第 90 个 forward → 产物 6.7 MB，**pickle 损坏**（`Memo value not found`）；
4. 加 `in_profile_run` 门控 + dump 设在第 6 个 forward → **774 KB，一次拿到完整序列**（上表）。

### 4.2 工具 B：`msmemscope`（地址级 alloc/free + kernel 时间线）——完整使用记录

#### 4.2.1 命令

```bash
export PATH=/usr/local/Ascend/cann-9.1.0/bin:$PATH
msmemscope --level=0 --events=alloc,free,launch,access --device=npu:0 \
           --output=$W/ms_ms4 --data-format=csv \
           bash $W/run_serve.sh $W/serve_ms4.log        # 服务在 msmemscope 下启动
# READY 后发一次请求 → kill → 产物
$W/ms_ms4/msmemscope_*/device_0/dump/memscope_dump_*.csv     # 5,222,776 行
```

> 参数说明：`--level=0`（算子级，**必须**，否则 access 事件不产出）、
> `--events=alloc,free,launch,access`（**access 必须和其它事件一起列**，单独列 `access` 也不产出）。

#### 4.2.2 采集了什么（字段说明）

| 列 | 含义 |
|---|---|
| `Event` | `MALLOC` / `FREE` / `ACCESS` / `OP_LAUNCH` |
| `Event Type` | ACCESS 行是 `READ` / `WRITE`；MALLOC/FREE 行是 `PTA`（来源） |
| `Name` | 算子名（`torch._ops.aten.cat.default`、`torch._ops._C_ascend.xxx`…） |
| `Timestamp(ns)` | 时间戳 |
| `Ptr` | 地址（MALLOC/FREE/ACCESS 行有值） |
| `Attr` | `{allocation_id, addr, size, type, dtype, shape}` |

本次统计：`MALLOC 156 / FREE 156 / ACCESS 178 / OP_LAUNCH 496 万+`。

#### 4.2.3 怎么看（三步）

```bash
# ① 事件类型分布（先确认采集正常）
awk -F, 'NR>1{print $2}' dump.csv | sort | uniq -c

# ② 按地址过滤（找"我们关心那块"的分配/释放）
awk -F, '$5=="0x12c1cf4bc200" && ($2=="MALLOC" || $2=="FREE")' dump.csv

# ③ 用脚本抽完整历史（含覆盖区间）
python3 scripts/extract_addr_history.py dump.csv 0x12c1cf4bc200 > addr_history.csv
```

#### 4.2.4 真实结果

```
276427.269 ms  MALLOC 0x12c1cf4bc200  17408
276427.278 ms  FREE   0x12c1cf4bc200  17408
276447.575 ms  MALLOC 0x12c1cf4bc200  147968     ← torch.cat 的 query（147456+pad）
276449.073 ms  FREE   0x12c1cf4bc200  147968     ← 释放
```

⇒ 与工具 A 的结论**互相印证**：同一地址先属于 query、释放后属于我们的 tiling。

#### 4.2.5 这个工具的局限（真实踩到）

1. **`--events=access` 单独用不产出 ACCESS 事件**（我第一次就只写了 `--events=access`，dump 里只有 MALLOC/FREE/SYSTEM）；
2. 即便正确开启，**`access` 不覆盖自定义 AscendC kernel**：本次我们的算子和 SFA 的 ACCESS 事件数都是 **0**，
   所以它给不了"谁读写了这块"；
3. **我们 tiling 的 MALLOC 记录没被采到**（PTA 事件对 C++ 内部 `at::empty` 覆盖不全）→ 需要工具 A 交叉验证。

#### 4.2.6 工具 A + B 的分工

| 问题 | 工具 |
|---|---|
| 这块地址以前是谁的、什么时候释放的 | **B（msmemscope 的 alloc/free）** |
| 这块现在是谁的、由哪段代码申请 | **A（memory snapshot 的 blocks + frames）** |

### 4.3 工具 C：torch profiler + `msprof --export`（设备 kernel 时间线）

**用法**（脚本 `scripts/run_prof.sh`）：

```bash
vllm serve ... --profiler-config '{"profiler":"torch","torch_profiler_dir":"<dir>",
                                   "torch_profiler_with_stack":false,"torch_profiler_with_memory":true}'
curl -X POST /start_profile → 发请求 → curl -X POST /stop_profile
msprof --export=on --output=<dir>/PROF_000001_...     # 生成 mindstudio_profiler_output/*.csv
```

**本次实测**（`prof_prof4/.../task_time_*.csv`）：

| kernel | 次数 | 总耗时 | 均值 |
|---|---|---|---|
| `ConcatD`（cat） | 1770 | 4.2 ms | 2.4 µs |
| `KvQuantSparseFlashAttention`（SFA） | 780 | 12.3 ms | 15.8 µs |
| `batch_matmul_transpose`（我们） | 780 | 15.3 ms | 19.6 µs |

首请求窗口内的先后（自动抓连续片段）：

```
0.000 ms  cat   dur=3.2us
0.078 ms  SFA   dur=22.0us
0.187 ms  bmm   dur=5.2us
```

⇒ **执行顺序 = cat → SFA → bmm**，三者背靠背（间隔 ~80–110 µs）。

**注意**：这份数据**没有地址**（`Ptr` 列只在 MALLOC/FREE 行有值），所以看不到"谁写了哪块"。

### 4.4 自建探针 ①：逐调用显存快照 + `torch.cat` 地址探针（Python 层）

**回答**：我们的 tiling 块和谁共用地址？

**用法**：

- `scripts/patch_snapseq.py`：在每次 `_v_up_proj` 里取 `torch.npu.memory_snapshot()`，
  打印包含目标地址的 segment / block（`address`、`size`、`requested_size`、`state`）；
- cat 地址探针（内联，约 10 行）：在 `device_op.py:733` 之后打印前 14 次 `query.data_ptr()`。

**实测**：

```
call#1  block@0x12c1cf4bc200  size=147968 requested=147456 state='inactive'          ← cat 的 query 已释放
call#2  block@0x12c1cf4bc200  size=74240  requested=73728  state='active_allocated'  ← 我们的 tiling 占了它

cat 地址： call#1=0x12c1cf4bc200   call#2=0x12c1cf497e00   call#3=0x12c1cf4ee600   call#4=0x12c1cf4ce400 …
```

⇒ **地址复用确认**（强证据）。

### 4.5 自建探针 ②：C++ 宏级指针看护（`EXEC_NPU_CMD` 级）

**回答**：哪个算子的**哪个参数**落在我们的 tiling 区间？

**为什么必须到 C++ 宏这一层**：Python 层探针（`TorchDispatchMode` 检查张量地址重叠）跑过 2 万次 dispatch，**0 命中** ——
因为自定义算子/框架内部的 `at::empty` 不走 dispatch（工具盲区）。只有在 `EXEC_NPU_CMD` 里拿**裸指针**才看得见。

**用法**（`scripts/patch_cpp_watch2.py`）：

```cpp
// 宏里：把本次调用的所有张量实参地址收集进 vector，并捕获进延迟执行的 lambda
auto bmt_ptrs = bmt_watch::collect_all(__VA_ARGS__);
auto acl_call = [..., bmt_ptrs]() {
    bmt_watch::check(#aclnn_api, bmt_ptrs);   // ← 在【任务真正执行时】与 tiling 区间求交
    ...
};
```

**实测**（8 rank 各 1 次）：

```
[BMT_WATCH] HIT op=aclnnKvQuantSparseFlashAttention arg#0 ptr=0x12c1cf4bc200 bytes=147456
           op_seq=762 tiling_seq=4 block=[0x12c1cf4bc200,0x12c1cf4ce200)
```

⇒ ① SFA 的 `query` 与我们 tiling **同址**；② `tiling_seq=4` ⇒ 命中时我们已写完 4 层（强证据）。

### 4.6 自建探针 ③：两点校验（`AT_CALL` / `AT_LAUNCH`）

**回答**：我们的写有没有落地？之后有没有被改？

**用法**（`variants/adapter_2point.h`）：tiling 写完**立即** D2H 回读（`AT_CALL`）；
在 handler 里（kernel 下发前）再回读（`AT_LAUNCH`）；两次都校验 `w[1]==m && w[2]==512`。

**实测**：

| 配置 | `AT_CALL ok=1` | `AT_LAUNCH ok=0` |
|---|---|---|
| 无延时 | 64/64 | **8**（每 rank 1 次） |
| `sleep(10ms)` | 64/64 | **8** |
| `sleep(50ms)` | 64/64 | **8** |
| `sleep(500ms)` | 64/64 | **0** |

⇒ **"写对了"+"下发前已被改"** 直接可见（强证据）；同时界定了窗口量级（见 §4.12）。

### 4.7 自建探针 ④：写检测器（整块 72 KB 前后 diff）

**回答**：SFA 到底写不写这块？（排除法）

**用法**（`scripts/patch_ws_watch.py` 的 `write_detect_pre/post`）：
对"实参落在 tiling 区间"的调用，在 `opApiFunc` **前后各读整块 73728 B** 并统计差异字节。

**实测**：

```
[BMT_WDET] op=aclnnKvQuantSparseFlashAttention arg#0 WROTE=NO diff=0/73728   （8/8 全 NO）
```

⇒ **SFA 只读不写**（强证据，排除了"in-place 量化写 query"的假设）。

### 4.8 自建探针 ⑤：逐字节内容比对（决定性）

**回答**：覆盖后的内容，到底是谁的？

**用法**（`scripts/patch_qdump2.py`）：
在 `device_op.py:733` 之后，把 `query` 中**与 tiling 槽位重叠的那 72 字节**（`query[72:144]`，m=2 → slot1）
用**异步 D2D** 拷到常驻 buffer（**不能 sync**，否则会把竞态消掉）；请求结束后统一 dump，与槽位内容逐字节比较。

**实测**：

```
快照 query[72:144]:  3127523979, 3129424535, 3120642564, 971585541, 963852921, 960838144, …
AT_LAUNCH 槽位内容:  3127523979, 3129424535, 3120642564, 971585541, 963852921, 960838144, …
                     ⇒ 逐字节完全相同
```

**踩坑**：第一次读的是 `query[0:72]`（槽位在 `+72`），偏移不对导致"看起来不匹配" —— **内容比对必须先对齐 slot 偏移**。

⇒ **覆盖内容就是 `torch.cat` 的输出**（最强证据）。

### 4.9 审计模式：每次调用回读 tiling 语义

**回答**：到底哪几次调用的 tiling 是坏的？

**用法**（`variants/adapter_tiling_audit.h`）：在 handler 里读 72 B，校验语义字段
（`w[0]==batchSize(64)`、`w[1]==m`、`w[2]==512(k)` …），不一致就打印实际值。

**实测**：

```
call#0  CORRUPT  dev=970373624,961984863,…   host=64,2,512,256,16,256,256,1
call#1  CORRUPT  …
call#2  CORRUPT  …
call#3  CORRUPT  …
call#4  OK       dev=64,2,512,256,16,256,256,1
```

⇒ **只有前 4 次调用坏**（强证据）。

### 4.10 extent 测试：填 pattern 看覆盖粒度

**回答**：是整块被写，还是只写了几个字节？

**用法**（`variants/adapter_extent.h`）：调用前把整块填 `0xAB`，再写 tiling，handler 里回读统计偏差字节数。

**实测**：`deviated ≈ 73546 / 73728` ⇒ **整块被写**（不是局部）（中等强度：说明粒度，不指明来源）。

### 4.11 因果干预（三种，最强证据）

| 干预 | 做法 | 结果 |
|---|---|---|
| **`QW_FIX`** | 让 `torch.cat` 写到**常驻 buffer**（`out=`），query 不再被释放/复用 | **bug 消失** ⇒ 载体就是 query 这块 |
| **`TASK_QUEUE_ENABLE=0`** | 关队列（提交即执行） | **2/2 正常** |
| **`torch.npu.synchronize()`** | 在算子前同步（排空队列） | **3/3 正常** |

⇒ 因果闭环：**去掉"地址复用"或去掉"无序写"，问题就消失**。

### 4.12 延时实验：界定时序窗口量级

**用法**（`scripts/patch_print.py` / `patch_sleep.py`）：在 tiling 写之前插入不同量级延时。

| 延时 | 结果 |
|---|---|
| `print`（实测 **2.5 µs**） | ❌ 2/2 仍复现 |
| `sleep(10ms)` / `sleep(50ms)` | ❌ 各 2/2、1/1 仍复现 |
| `sleep(500ms)` | ✅ `AT_LAUNCH 64/64 ok=1`（但请求超时） |

⇒ **窗口是数百毫秒级**（首请求开头的设备积压），"让 host 慢一点"不可行。

### 4.13 mssanitizer：memcheck 可用、racecheck 不可用

| 工具 | 用法 | 结果 |
|---|---|---|
| `memcheck` | `mssanitizer -t memcheck <app>` | 3008 kernel / 0 错误 ⇒ **排除我们 kernel 越界** |
| `racecheck` | `mssanitizer -t racecheck --kernel-name=batch_matmul_transpose <app>` | **6203 次** `racecheck is not supported ... without '--cce-enable-sanitizer'` ⇒ 一个 kernel 都没检查 |

原因：racecheck 依赖**编译期插桩**，而参与链路的 `ConcatD`（cat）、SFA 都是 **CANN 内置 kernel，无法重编**。

### 4.14 方法总表（谁回答什么问题）

| 问题 | 方法 | 脚本/文件 | 强度 |
|---|---|---|---|
| 这块显存是谁的、现在什么状态 | **工具 A** `_record_memory_history` | `patch_memhist3.py` + `parse_memhist.py` | 强 |
| 这块地址以前是谁的 | **工具 B** msmemscope alloc/free | `run_msmemscope.sh` + `extract_addr_history.py` | 强 |
| 三个 kernel 谁先谁后 | **工具 C** profiler + msprof | `run_prof.sh` | 中 |
| 地址复用（逐调用） | 快照 + cat 地址探针 | `patch_snapseq.py` + 内联探针 | 强 |
| 哪个算子的哪个参数同址 | **C++ 宏级看护** | `patch_cpp_watch2.py` | 强 |
| 写对了没有、之后被改没有 | **两点校验** | `variants/adapter_2point.h` | 强 |
| SFA 写不写 | **写检测器** | `patch_ws_watch.py` | 强 |
| 覆盖内容是谁的 | **逐字节比对** | `patch_qdump2.py` | **最强** |
| 哪几次调用坏 | **审计模式** | `variants/adapter_tiling_audit.h` | 强 |
| 覆盖粒度 | **extent 测试** | `variants/adapter_extent.h` | 中 |
| 因果闭环 | **干预**（QW_FIX / TQ=0 / sync） | `fix_*` / `patch_sync.py` | **最强** |
| 时序窗口量级 | **延时实验** | `patch_print.py` / `patch_sleep.py` | 强 |
| 排除自身越界 | `mssanitizer memcheck` | — | 中 |

> 说明：**工具 A/B/C 各有格式或覆盖限制**（A 的快照不能进 Insight、B 的 access 不覆盖自定义 kernel、C 无地址），
> 所以真正定案靠的是 **4.4–4.12 的自建探针**。
> 这些探针脚本已收进本归档：`scripts/probes/`（`patch_snapseq.py`、`patch_cpp_watch2.py`、`patch_ws_watch.py`、
> `patch_qdump2.py`、`patch_ptrprobe.py`）与 `scripts/variants/`（`adapter_2point.h`、`adapter_tiling_audit.h`、
> `adapter_extent.h`、`adapter_multimode.h`）；它们只依赖 `WORKDIR`，换容器可直接用。

## 5. 为什么被覆写：TASK_QUEUE_ENABLE 的作用、=0 为何正常、=1 为何只首请求

### 5.1 TASK_QUEUE_ENABLE 到底做了什么

它是 **torch_npu 的 host 侧软件队列**（单消费线程）：

```
调用线程：torch.ops.xxx(...) → 把"下发动作"塞进队列 → 立刻返回（不等设备）
消费线程：逐条取出 → 真正 aclnn 调用 / kernel<<<>>> / memcpy
```

⇒ **host 领先设备**。本次实测 host 领先约 4 层（用 `tiling_seq` 打点：SFA 的延迟任务执行时，host 已经写完 4 层 tiling）。

### 5.2 为什么 =0 时没问题

`TASK_QUEUE_ENABLE=0`：host **同步下发**（提交即等设备执行完）。

- 我们写 tiling 时，**之前提交的所有 kernel（含 `torch.cat` 的写）都已经执行完**；
- 于是"我们的写 → 别人的写覆盖"这个顺序不可能出现 → 覆盖窗口消失。

（代价：host 与设备串行，性能下降；本次未复测性能，旧环境实测设备跨度 +18%）

### 5.3 为什么 =1 时**只有首请求**乱码

关键是"我们的 tiling buffer 在第一次请求时**恰好复用了别人刚释放的块**"：

| 阶段 | 发生了什么 |
|---|---|
| 首请求 layer0 | `torch.cat` 申请 147456B 的 query buffer（地址 A）→ 入队写 A → **Python 返回后释放** → 我们的 `static at::empty(73728)` **切分块 A** → tiling 落在 A |
| 覆盖 | `cat` 的 kernel 早在 host 侧提交、设备却还没执行；等它执行时，A 里已经是我们的 tiling → **被覆盖** |
| 后续层 | 我们的 tiling 每次调用都重写；而"写 A 的那次 cat"只有一次 → 之后不再被覆盖 |
| 第二次请求 | tiling buffer 已是稳定分配（别人释放不到），每次重写 → 正常 |

⇒ **"只首请求坏"= "地址复用只发生一次" + "tiling 每次重写"**，两者叠加的结果。

### 5.4 实测

| 配置 | 结果 |
|---|---|
| TQ=1（未修复） | 3/4 复现（见 §1） |
| TQ=0（未修复） | 见 §5.5 |
| TQ=1（修复后） | 见 §6 |

### 5.5 TQ=0 实测：**2/2 正常**

| 轮次 | req1 | 判定 |
|---|---|---|
| s5_tq0_r1 | 正常 | OK |
| s5_tq0_r2 | 正常 | OK |

⇒ 关掉 TASK_QUEUE 后，同样的代码、同样的冷启动，**不再复现**（与 §5.2 的解释一致）。

### 5.6 一句话总结第 5 节

> **TASK_QUEUE=1 让 host 领先设备 → 出现"我们写 tiling"与"别人写同一地址"的乱序窗口；
> 首请求恰好命中一次地址复用（query 块），所以只有首请求坏。**
> TQ=0 关掉领先（窗口消失）、修复则让地址独占或写有序（窗口无效化）。

---

## 6. 修复：自定义算子改动如何生效 + 两条路线 + `torch.empty` & `aclrtMemcpy` 的关系

### 6.1 先搞清楚：改完自定义算子，怎么让它生效

vllm-ascend 的自定义算子分两层：

| 层 | 内容 | 在哪 | 改完要做什么 |
|---|---|---|---|
| **kernel 本体** | `csrc/batch_matmul_transpose/op_kernel/*.cpp`（AscendC） | 镜像里**预编译**成 `libvllm_ascend_kernels.so`（`vllm_ascend/lib64/`） | 需要重编 AscendC 库（慢，几分钟到十几分钟） |
| **host 侧**（适配器 / tiling / 下发） | `op_host/*.h`、`*_torch_adpt.h` | 编进 `vllm_ascend_C.cpython-312-aarch64-linux-gnu.so` | **只重编扩展（~1 分钟）** |

本次所有修复都只动 **host 侧**，所以走快路径（脚本 `scripts/build_deploy.sh`）：

```bash
rm -f build_fix/CMakeFiles/vllm_ascend_C.dir/csrc/torch_binding.cpp.o   # 关键：头文件改了必须强制重编
cmake --build build_fix -j 16 --target csrc/torch_binding.o
cd build_fix && bash CMakeFiles/vllm_ascend_C.dir/link.txt               # 重链接 .so
cp -f vllm_ascend_C...so ../vllm_ascend/                                  # 部署到包目录
```

**四个坑**（都踩过）：

1. **头文件改动不会触发重编** → 必须显式 `rm -f` 那个 `.o`（脚本已内置），否则改的代码进不了 `.so`；
2. **首次链接会缺 `.o`** → 新容器里要先 `--target vllm_ascend_C` 全量编一次（`setup_build.sh` 已内置）；
3. **链接需要 `libvllm_ascend_kernels.so`** → 拷到 `build_fix/lib/`（脚本自动）；
4. **不要在服务运行中覆盖 `.so`** → 会让该服务进程直接崩（`TBE ... main process disappeared`），必须先停服务。

### 6.2 路线一：绕开 PTA 池（`aclrtMalloc`）

代码见 `artifacts/fix_tiling_malloc.patch`（43 行，只改 tiling 那一段）：

```cpp
static void *global_tiling_gm = nullptr;
if (global_tiling_gm == nullptr) {
    aclError ret = aclrtMalloc(&global_tiling_gm, (size_t)tilingSize * MAX_CAPTURE_NUM, ACL_MEM_MALLOC_HUGE_FIRST);
    TORCH_CHECK(ret == ACL_ERROR_NONE, "aclrtMalloc failed: ", (int)ret);
}
uint8_t *tiling_base = (uint8_t *)global_tiling_gm;
aclError cret = aclrtMemcpy(tiling_base + tilingSize * batchIdx, tilingSize, &matmulTilingData, tilingSize,
                            ACL_MEMCPY_HOST_TO_DEVICE);
TORCH_CHECK(cret == ACL_ERROR_NONE, "aclrtMemcpy failed: ", (int)cret);
```

**为什么有效**：地址在 PTA 池外 → **任何别的张量都不可能拿到这段地址** → 别人写不到我们的 tiling（即使写是无序的）。

**实测**：见 §6.4。

### 6.3 路线二：纳入 PTA 池管理（`static at::empty` + 入队 `copy_`）

代码见 `artifacts/fix_tiling_streamordered.patch`：

```cpp
static auto global_tiling_data = at::empty({tilingSize * MAX_CAPTURE_NUM}, ...device(...));  // 仍在池内
static std::vector<uint8_t> host_tiling_slots;          // host 源必须常驻（异步拷贝完成前不能回收）
std::memcpy(host_tiling_slots.data() + off, &matmulTilingData, tilingSize);
auto dev_slot = global_tiling_data.narrow(0, off, tilingSize);
dev_slot.copy_(at::from_blob(host_tiling_slots.data() + off, {tilingSize}, at::kByte));  // 入队异步 H2D
```

**为什么有效**：`copy_` 走 torch_npu 队列（`ASYNC_MEMCPY` 任务），与我们的 kernel **同队列 FIFO**：
设备顺序变成 `cat 写 → 我们的 tiling 写 → 我们的 kernel 读` → 我们最后写，读到的就是正确的。

**实测**：见 §6.4。

### 6.4 两条路线对比

| 维度 | 路线一：绕开池（`aclrtMalloc`） | 路线二：纳入池（`at::empty` + `copy_`） |
|---|---|---|
| 安全性来源 | **地址独占**（谁都拿不到） | **写有序**（同队列 FIFO） |
| 稳定性 | 见 §6.4 实测 | 见 §6.4 实测 |
| 性能 | 无额外开销（写仍是 host 同步 memcpy） | 每个 op 调用多一个入队拷贝任务（旧环境实测 ~+5~7%） |
| 显存账本 | PTA 看不到（72KB，可忽略） | 正常计入 `memory_allocated/reserved` |
| 改动量 | 只改分配方式 | 改分配 + 写路径（还要处理 host 源常驻） |
| 适用 | **推荐**：小、一次性、进程常驻的表 | 必须留在池内（账本/统计要求）时 |

### 6.5 `torch.empty` 和 `aclrtMemcpy` 能不能一起用？

**能一起用，但不能"池内常驻 + 用 `aclrtMemcpy` 写"这个组合。**

不是"PTA 监控不到 `aclrtMemcpy`"的问题 —— **PTA 本来就不需要监控拷贝内容**。真正的问题是两件事叠加：

1. **池内 buffer 的地址可能被复用**：PTA 按 stream-ordered 假设管理块，`expandable_segments`、`empty_cache`、
   块切分/合并都可能让同一地址先后属于不同张量；
2. **`aclrtMemcpy` 不参与流/队列排序**：它"返回即落地"，但设备上其它 kernel 可能在它之后才执行。

⇒ 一旦"这块地址被复用" + "我们的写无序"，就必然出现"我们写 → 别人写覆盖 → 我们 kernel 读错"。

**四种组合**：

| | 写有序（`copy_`，进队列） | 写无序（`aclrtMemcpy`/`Async`） |
|---|---|---|
| **池内（可能复用）** | ✅ 安全（路线二） | ❌ **本 bug** |
| **池外独占（`aclrtMalloc`）** | ✅ 安全（但多余） | ✅ 安全（路线一） |

### 6.6 实测结果

| 方案 | 轮次 | 结果 |
|---|---|---|
| 路线一 `aclrtMalloc` | s6a_malloc_r1..r3 | **3/3 OK** ✅ |
| 路线二 `at::empty`+`copy_` | s6b_copy_r1..r3 | 见 §6.6.2 |

#### 6.6.1 路线一实测：**3/3 通过**

| 轮次 | req1 | 判定 |
|---|---|---|
| s6a_malloc_r1 | 正常 | OK |
| s6a_malloc_r2 | 正常 | OK |
| s6a_malloc_r3 | 正常 | OK |

（基线复现率 75%，3 轮全过 → 假通过概率 ≈1.6%）

#### 6.6.2 路线二实测：**3/3 通过**

| 轮次 | req1 | 判定 |
|---|---|---|
| s6b_copy_r1 | 正常 | OK |
| s6b_copy_r2 | 正常 | OK |
| s6b_copy_r3 | 正常 | OK |

⇒ **两条路线都有效**；按性能与改动量，**推荐路线一（`aclrtMalloc`）**。

### 6.7 一句话总结第 6 节

> 改自定义算子的 **host 侧**只需重编扩展（1 分钟），但必须 `rm .o` 强制重编；
> 修复要么让**地址独占**（`aclrtMalloc`，推荐），要么让**写有序**（`copy_` 入队）；
> `torch.empty` + `aclrtMemcpy` 不是绝对不能一起用，而是**"池内常驻 + 无序写"这个组合不能有**。

---

## 7. 概念梳理：TASK_QUEUE / PTA / device 显存 / aclnn / kernel 直调

### 7.1 三层结构（先看这张图）

```
① 应用层（Python / C++ 适配器）
     │  torch.ops._C_ascend.xxx(...)   /   torch.cat(...)
     ▼
② torch_npu 下发层
     ├── TASK_QUEUE（host 侧软件队列，单消费线程）   ← TASK_QUEUE_ENABLE=1 打开的就是它
     │      └─ 消费线程逐条取出，真正去调 aclnn / 启动 kernel / 做 memcpy
     └── 直提路径（部分 aten 算子，如 torch.cat）      ← 不进队列，主线程直接提交
     ▼
③ ACL stream（device 侧硬件工作队列，设备 FIFO 消费）
     ▼
④ 设备执行（AI Core / DMA）

显存侧（与上面正交）：
     PTA（torch_npu 的 NPU 缓存分配器）
       ├─ torch.empty / at::empty → 从池里分配（块可被复用、可被切分）
       └─ memory_allocated / memory_snapshot / _record_memory_history 都是它的能力
     CANN runtime 裸分配
       └─ aclrtMalloc → 池外，PTA 完全不知情
```

### 7.2 进不进 TASK_QUEUE 的规则（唯一通道 + 权威清单）

#### 规则一句话

> **只有"经过 `OpCommand` / `EXEC_NPU_CMD` 提交的动作"才入队；
> 任何直接调用 CANN runtime（`aclrt*`）的动作都不入队。**

`OpCommand`（`Run()` / `RunOpApi()` / `SetCustomHandler()`）和 `EXEC_NPU_CMD` 宏
是 torch_npu **唯一**的入队通道（`EXEC_NPU_CMD` 内部也是 `OpCommand`）。

#### 队列里能放什么（`QueueParamType`，权威枚举）

```cpp
// torch_npu/include/torch_npu/csrc/core/npu/interface/AsyncTaskQueueInterface.h
enum QueueParamType {
    COMPILE_AND_EXECUTE = 1,   // aclnn 调用 / 自定义 handler（我们的 kernel 直调走这个）
    ASYNC_MEMCPY        = 2,   // copy_ 等异步拷贝（配 CopyParas）
    RECORD_EVENT        = 3,   // event.record()
    WAIT_EVENT          = 4,   // stream.wait_event()
    LAZY_DESTROY_EVENT  = 5,
    RESET_EVENT         = 6,
    EXECUTE_OPAPI       = 7,   // op_api 路线
    EXECUTE_OPAPI_V2    = 8,
    WRITE_VALUE         = 9,   // 写值类（fill/标记）
    WAIT_VALUE          = 10,
};
```

#### 具体分类（含置信度）

| 动作 | 入队？ | 依据 | 置信度 |
|---|---|---|---|
| `torch.ops._C_ascend.*`（`EXEC_NPU_CMD` 包装的 aclnn，如 `npu_kv_quant_sparse_flash_attention`、`npu_add_rms_norm_bias`） | ✅ | `COMPILE_AND_EXECUTE` / `EXECUTE_OPAPI*` | **确认**（源码枚举 + 我们的看护实验） |
| 我们的 `batch_matmul_transpose`（`OpCommand::SetCustomHandler` 直调 kernel） | ✅ | `OpCommand::Run()` → `COMPILE_AND_EXECUTE` | **确认**（源码 + `tiling_seq` 打点证明延迟执行） |
| `tensor.copy_()`（H2D / D2D） | ✅ 通常入队（**存在同步直发旁路**） | `LaunchAsyncCopyTask` → `ASYNC_MEMCPY` + `CopyParas`；另有 `LaunchAsyncCopyTaskWithModeSwitch` 按模式切换 | **确认**（源码枚举），旁路未逐项验证 |
| `event.record()` / `stream.wait_event()` | ✅ | `RECORD_EVENT` / `WAIT_EVENT` | **确认**（源码枚举） |
| `fill_` / `zero_` 等写值类 | ✅（推测） | 枚举里有 `WRITE_VALUE` / `WAIT_VALUE` | **未验证** |
| `torch.cat` | ✅（推断） | 其 kernel 名形如 `ConcatD_<hash>_high_performance_*`，是 op-project 生成名，对应 `OpCommand.Name("ConcatD")` | **高置信推断**（wheel 里没有 .cpp 源码可查） |
| `torch_npu.npu_*`（多数） | ✅（推断） | 内部走 `OpCommand` / `EXEC_NPU_CMD` | 高置信推断 |
| **`aclrtMemcpy` / `aclrtMemcpyAsync` / `aclrtMemset`** | ❌ | CANN runtime API，不认识 torch_npu 的软件队列 | **确认**（本次方案 D 实测崩溃） |
| `.item()` / `_local_scalar_dense` | ❌ **且会排空队列** | 需要 D2H 回读 + 同步；`NPUStream::stream()`（无参）会 `MakeSureQueueEmpty` | 高置信（与 AGENTS.md 的 `.item()` 警告一致） |
| `torch.npu.synchronize()` | ❌（排空队列） | `aclrtSynchronizeStream` | **确认**（方案"加 synchronize"实测有效即因其排空） |

> **纠正一处早先说法**：我前面写过"`torch.cat` 不进队列、主线程直接提交" —— **这个说法不严谨**。
> 从 kernel 名（`ConcatD_*`）看，它更可能是经 `OpCommand` 入队的（高置信推断，未拿到 .cpp 源码）。
> **但本次结论不受影响**：无论 cat 是否入队，**我们的 `aclrtMemcpy` 都不入队**，
> 所以它与队列里的任务**没有顺序约束** —— 覆盖窗口照样存在。
> 而且"cat 入队"更自洽：设备上 `cat → SFA → bmm` 的执行顺序**正是队列 FIFO 的顺序**。

### 7.3 怎么判断"某个算子进不进队列"（可复用的三步法）

1. **看源码/宏**：是否用 `OpCommand`（`Name()/Run()/SetCustomHandler()`）或 `EXEC_NPU_CMD`；
2. **看 kernel 名**：`*_<hash>_high_performance_*`、`ConcatD_*` 这类 op-project 生成名，通常来自 `OpCommand.Name(...)`；
3. **看行为**：入队动作 host **不会阻塞**（塞进队列就返回）；同步动作（`aclrtMemcpy`、`.item()`、`synchronize`）会**等设备**。

### 7.4 与本次 bug 的关系（把 §7 和 §5 连起来）

```
队列（FIFO）：[cat] → [SFA] → [bmm] → ...           ← 都是 COMPILE_AND_EXECUTE 任务
host 侧：     aclrtMemcpy(写 tiling)                 ← 不入队，可落在任意两任务之间
```

- **TQ=1**：host 领先设备 → 我们的 `aclrtMemcpy` 可能落在 `cat` 的 kernel **执行之前** → 被 cat 覆盖；
- **TQ=0**：提交即执行 → `cat` 的 kernel 在我们写之前就完成了 → 不会被覆盖；
- **修复**：要么让写也进队列（`copy_` → `ASYNC_MEMCPY`，与 kernel 同序），要么让地址独占（`aclrtMalloc`，别人根本写不到）。

### 7.5 搬运算不算"算子"？—— **任务 ≠ 算子**

**不是。** 但这是两个不同维度的概念，容易混：

| 维度 | 含义 | 例子 |
|---|---|---|
| **算子（kernel）** | 在 **AI Core** 上执行的计算 | `ConcatD`、`KvQuantSparseFlashAttention`、`batch_matmul_transpose` |
| **搬运（memcpy/memset）** | 由 **DMA 引擎**搬数据，不占 AI Core | `aclrtMemcpy`、`copy_`、`fill_` |
| **同步/事件** | 控制流 | `aclrtSynchronizeStream`、`event.record()`、`stream.wait_event()` |
| **任务（task）** | **队列里的一条工作项**（可以是上面任意一种） | `COMPILE_AND_EXECUTE`(计算)、`ASYNC_MEMCPY`(搬运)、`RECORD_EVENT`(事件)、`WRITE_VALUE`(写值) |

⇒ **搬运不是算子，但它可以是一条队列任务**（`ASYNC_MEMCPY`）。队列是"工作队列"，不是"算子队列"。

### 7.6 "torch 算子都进队列、acl 类操作不进"——大方向对，但要修正两处

**修正 1：判据不是"品牌（torch vs acl）"，而是"提交通道"。**

```
走 OpCommand / EXEC_NPU_CMD / LaunchAsyncCopyTask(入队分支)  → 进队列
直接调用 aclrt*（aclrtMemcpy/Memset/SynchronizeStream/...）  → 不进队列
```

**修正 2：torch 层也有"不进队列"的**，至少四类：

| 类型 | 例子 | 为什么 |
|---|---|---|
| 需要回读主机值的算子 | `.item()` / `_local_scalar_dense` | 要 D2H + 同步；还会**排空队列**（`NPUStream::stream()`） |
| 显式同步 | `torch.npu.synchronize()` | `aclrtSynchronizeStream` |
| 分配器操作 | `torch.npu.empty_cache()` | 纯 host 侧管理 |
| **拷贝的"同步直发"分支** | `CalcuOpUtil::LaunchAsyncCopyTaskWithModeSwitch(...)` | 名字里的 **ModeSwitch** 说明它有两种模式：入队（`LaunchAsyncCopyTask` → `ASYNC_MEMCPY`）**或**同步直发 |

> 证据：`AsyncTaskQueueInterface.h` 同时提供
> `LaunchAsyncCopyTask(...)`（入队）与 `CalcuOpUtil::LaunchAsyncCopyTaskWithModeSwitch(...)`（按模式切换），
> `CopyParas{dst,dstLen,src,srcLen,kind}` 是入队拷贝的参数结构。

**所以更准确的说法是**：

> **torch 层的"计算类算子"绝大多数经 `OpCommand`/`EXEC_NPU_CMD` 入队；
> 但 torch 层里凡是"需要等设备/回读主机/直接调 acl"的动作都不入队（甚至排空队列）；
> acl 层的 API 则一律不入队。**

### 7.7 逐条回答你的疑问

| 你的说法 | 对不对 | 准确说法 |
|---|---|---|
| "TASK_QUEUE 是 PTA 的一个 host 队列" | ❌ | TASK_QUEUE 是 **torch_npu 的下发队列**（管"什么时候提交算子"）；PTA 是**显存分配器**（管"显存怎么分配/复用"）。两者**正交**，唯一交集是"张量的显存在 PTA 里"。 |
| "算子的变量都在 device 显存上" | ⚠️ 部分对 | **输入/输出张量**在 device 显存；但**标量参数、tiling 结构体**在 host 内存。kernel 要读 tiling，就必须先把 tiling **复制到 device 上的一块 GM**（我们的算子自己管这块；aclnn 由 runtime 托管）。 |
| "=1 时它管理的是算子异步下发吗" | ✅ | 是。host 把"下发动作"塞进队列就返回，由消费线程慢慢往 stream 提交 → **host 领先设备**（本次实测约 4 层）。 |
| "算子跟 PTA 有关系吗" | ⚠️ 间接 | 只有"张量从哪分配"这一层关系。队列不分配显存；PTA 也不关心谁先执行。 |
| "为什么 aclnn 算子也纳入 TASK_QUEUE" | ✅ 是 torch_npu 的选择 | `EXEC_NPU_CMD` / `OpCommand` 里 torch_npu **主动**把 aclnn 调用包成队列任务（`COMPILE_AND_EXECUTE` / `EXECUTE_OPAPI*`），目的是把 host 侧的 tiling/描述符构建开销藏到消费线程。**不是 CANN 的要求**。 |

## 8. 为什么最小化复现必须同时开三个特性

### 8.1 三个特性各自打开了哪条代码路径

| 特性 | 打开了什么 | 代码位置 |
|---|---|---|
| **`enable_sparse_sfa_c8`** | **C8 SFA 路径**：`_execute_sparse_flash_attention_process()` 里 `query = torch.cat([ql_nope, q_pe], dim=-1)`（**147456 B 的临时 buffer**）；`_v_up_proj()` 走 `torch.ops._C_ascend.batch_matmul_transpose`（**自带常驻 tiling buffer 的裸 kernel 算子**） | `sfa_v1.py:665/675/894/1288`、`_v_up_proj()` 分支（约 1340–1360 行） |
| **`enable_dsa_cp`** | **DSA context parallel**：把序列按卡切分（本次 14 token → **每卡 2 个**，即 m=2）；KV 走 HCCL all-gather（`kv_ag_handles`、`fused_kv_parts`）；并让 prefill 每层都走 `_v_up_proj` | `sfa_v1.py:327/395/702`、`1785` 起的 CP 分支 |
| **`VLLM_ASCEND_ENABLE_FLASHCOMM1`** | **SP（sequence parallel）+ FLASHCOMM1**：`maybe_all_gather_and_maybe_unpad`、`full_gather_o_proj`、`o_proj_full_pool` 等通信与权重全量池路径 | `sfa_v1.py:1679/1706/1734`、`ops/linear_op.py`、`ops/fused_moe/prepare_finalize.py` |

### 8.2 为什么"缺一不可"（分工不同）

| 特性 | 它决定了什么 | 去掉会怎样 |
|---|---|---|
| `enable_sparse_sfa_c8` | **有没有这两个"主角"**：① `torch.cat` 产生的 147456 B query 临时 buffer（会被释放、被复用）；② `batch_matmul_transpose` 这个"自带常驻 tiling buffer"的算子 | 没有 C8 路径 → 两个主角都不存在 → **不可能复现**（这是"路径必需"） |
| `enable_dsa_cp` | **地址复用的"形态"**：每卡 token 数 m=2 → query 只有 147456 B、tiling 槽位 = m−1 = 1；同时引入 KV all-gather，改变首请求的内存布局 | 没有 CP 切分 → m 变大、布局与时序都变，**覆盖窗口不打开**（"布局/时序必需"） |
| `VLLM_ASCEND_ENABLE_FLASHCOMM1` | **时序条件**：SP 的 all-gather/unpad + `full_gather_o_proj` 改变了激活的分配模式与耗时，是"host 恰好领先设备若干层"的成因之一；且 dsa_cp 的 CP 建立在 SP 之上 | 没有 SP → 时序改变（且 dsa_cp 失去前置条件）→ **窗口不打开** |

**一句话**：

> **c8 决定"有没有主角"，dsa_cp + FLASHCOMM1 决定"它们会不会在首请求以 m=2 的形态撞在同一地址上、并且时序窗口恰好打开"。**

### 8.3 消融实验（分别关掉一个）：结果与原因

脚本 `scripts/run_ablate.sh`，未修复构建，每配置 1 轮冷启动：

| 配置 | 结果 | 原因（已查证） |
|---|---|---|
| 三特性全开（基线） | ❌ **`'!!!!!!!!!!'`（复现）** | — |
| 关 `enable_sparse_sfa_c8` | ⛔ **服务起不来** | `ValueError: 1.45 GiB KV cache is needed, which is larger than the available KV cache memory (1.28 GiB)` —— 关掉 C8 后 KV cache 变成非量化布局，**装不下** |
| 关 `enable_dsa_cp` | ✅ **正常（不复现）** | 能跑起来，但竞态窗口不出现（m 变大、内存布局与时序都变了） |
| 关 `FLASHCOMM1`（=0） | ⛔ **服务起不来** | `ValueError: DSA CP requires SP to be enabled`（`vllm_ascend/utils.py:1532` 直接 raise）—— **SP 是 dsa_cp 的硬前置** |

### 8.4 结论：三者的"必需性"性质不同

| 特性 | 必需性的性质 | 具体原因 |
|---|---|---|
| `enable_sparse_sfa_c8` | **模型可运行的前提** + **路径必需** | ① 关掉后 KV cache 容量不够（1.45GiB > 1.28GiB），服务直接起不来；② 它是 `torch.cat` 的 147456B query 与 `batch_matmul_transpose` 算子所在的 C8 路径 |
| `VLLM_ASCEND_ENABLE_FLASHCOMM1` | **硬前置依赖** | `enable_dsa_cp` 在 `utils.py:1532` 直接检查 SP，不满足就 raise → 没有 SP 就不能开 dsa_cp |
| `enable_dsa_cp` | **触发竞态的关键**（唯一"可关且能跑"的） | 关掉后能正常服务、**且不再复现**；它决定了 m=2（tiling 槽位/query 大小）与首请求的内存布局、host/device 时序 |

**一句话**：

> **c8 是"模型能跑 + 主角存在"的前提；FLASHCOMM1 是 dsa_cp 的硬前置（代码强制）；
> 真正"让竞态发生"的是 dsa_cp —— 只有它能被单独关掉、且关掉后不再复现。**

> 注意：基线复现率约 75%（§1），单轮"OK"只是**弱证据**；本消融用于印证机制解释，
> 严格结论仍建议多轮（上一份归档做过 expA/expB 的组合验证）。

## 附：本次归档的最终状态

| 项 | 状态 |
|---|---|
| 容器 `ga323ds` | 运行中，8 卡正常，无残留服务进程 |
| 源码改动 | 仅 `csrc/batch_matmul_transpose/op_host/batch_matmul_transpose.h`（路线二，+16/−4 行） |
| 部署 `.so` | md5 `3945a6d3…`（路线二构建，3/3 冷启动通过） |
| 工作目录 | `/a3_inference/itask/workdir/glm52dsh`（6.7 GB，含 profiling / msmemscope 原始产物） |
| 本地归档 | `vllm-ascend/0_precision_case/experiment/glm52-dsh/`（README + scripts + logs + artifacts + profiling） |

**如何切到路线一（推荐）**：

```bash
cd /vllm-workspace/vllm-ascend
git checkout -- csrc/batch_matmul_transpose/op_host/batch_matmul_transpose.h
python3 /a3_inference/itask/workdir/glm52dsh/fix_tiling_malloc.py
bash /a3_inference/itask/workdir/glm52dsh/build_deploy.sh
bash /a3_inference/itask/workdir/glm52dsh/run_cold_round.sh check_A     # 冷启动验证
```

---

---

## 9. 在算子前加 `print`（或 sleep）能规避吗？—— 实测：小延时无效

### 9.1 先量一下 print 的代价

```bash
python3 scripts/bench_print.py
# print->stdout: 2.51 us/call   （写文件同量级）
```

### 9.2 实验：在 `batch_matmul_transpose` 前插入延时

脚本 `scripts/patch_print.py`（`print`）、`scripts/patch_sleep.py`（`time.sleep`），
插在 `_v_up_proj()` 里 `res = torch.empty(...)` 与 `torch.ops._C_ascend.batch_matmul_transpose(...)` 之间。

| 延时方式 | 延时量 | 轮次 | 结果 |
|---|---|---|---|
| **`print(...)`** | **2.5 µs** | 2 | ❌ **BAD ×2（仍复现）** |
| `time.sleep(10ms)` | 10 ms | 2 | ❌ **BAD ×2** |
| `time.sleep(50ms)` | 50 ms | 1 | ❌ **BAD** |
| `time.sleep(500ms)` | 500 ms | 1 | ✅ **数据上不再被覆盖**（`AT_LAUNCH 64/64 ok=1`），但请求**超时**（78 层 × 0.5 s ≈ 39 s 预填 + 351 s 解码 > curl 300 s） |

### 9.3 两点校验的数据（关键）

用 `variants/adapter_2point.h`（写完立即回读 `AT_CALL` / 下发前回读 `AT_LAUNCH`）：

| 配置 | `AT_CALL ok=1` | `AT_LAUNCH ok=0`（被覆盖） | 结论 |
|---|---|---|---|
| 无延时 | 64/64 | **8**（每 rank 1 次） | 我们写对了，之后被覆盖 |
| `sleep(10ms)` | 64/64 | **8** | 10 ms 不够 |
| `sleep(50ms)` | 64/64 | **8** | 50 ms 也不够 |
| `sleep(500ms)` | 64/64 | **0** | 500 ms 才够（但不可用） |

⇒ **"我们的写"永远是对的（64/64）**；被覆盖是**之后**发生的，而且需要 **≥ 数百毫秒** 的 host 停顿才能避开。

### 9.4 为什么小延时无效（并修正之前"host 领先 4 层"的说法）

之前我按"host 领先 4 层 ≈ 20 ms"估计，认为几十毫秒就够。**实测否定了这个估计**：

- 首请求开头，**设备侧的积压远大于 50 ms**（首层要建 KV cache、HCCL 建链等）；
- host 侧只写了 **4 层** 的 tiling 就**卡住**（队列/分配器的背压），所以"host 领先 4 层"是**被阻塞后的领先量**，不是"设备只落后 20 ms"；
- 因此：**print（2.5 µs）、sleep(10/50 ms) 都无效；只有 500 ms 级才够，而那样请求会超时**。

> **结论：靠"让 host 慢一点"来规避不现实。** 正确做法仍然是 §6 的两条：**地址独占**（`aclrtMalloc`）或**写有序**（`copy_` 入队）；
> 而 `torch.npu.synchronize()`（§2）之所以有效，不是因为它"慢"，而是因为它**真的等设备把队列排空**。

---

## 10. 根因表述 + 定位手段全景（含证据强度分级）

### 10.1 根因（精确表述）

> **`batch_matmul_transpose` 的 tiling 写是 host 同步 `aclrtMemcpy`（不进 torch_npu 队列），
> 而它用的那块 device 内存（72 KB 常驻 buffer）恰好复用了同一层 `torch.cat` 刚释放的 query 块；
> 于是"cat 的 kernel 写这块内存"与"我们写 tiling"之间没有任何顺序约束 ——
> 在首请求开头的窗口里，cat 的写落在我们的写之后，把 tiling 覆盖掉。**

三个必要条件（缺一不可）：

| # | 条件 | 本次证据 |
|---|---|---|
| 1 | 地址复用：我们的 tiling 块 == 某一层 cat 的 query 块 | §4.1.4（memhist：同址 147456→73728）、§4.2.4（msmemscope：MALLOC/FREE 147968） |
| 2 | 我们的写**不进队列**（无序） | §7.2（`aclrtMemcpy` 不走 `OpCommand`/`EXEC_NPU_CMD`） |
| 3 | cat 的写**落在我们写之后** | §10.2 的 ③④⑤（写入窗口 + 逐字节 + 因果干预） |

> **注意（本次新数据带来的修正）**：条件 3 的"窗口"比早先估计的**大得多**。
> 早先我按"host 领先 4 层 ≈ 20 ms"估算，但 §9 的延时实验表明：
> `sleep(10/50 ms)` 都不能阻止覆盖，只有 `sleep(500 ms)` 才行
> ⇒ 首请求开头的**设备侧积压是数百毫秒级**；host 只写了 4 层就被背压卡住，所以"只坏 4 层"。

### 10.2 最终定案的 5 条证据（完整工具清单见 §4.14）

| # | 证据 | 来自哪个手段（§4） |
|---|---|---|
| 1 | **地址复用**：tiling 块 == 某一层 cat 的 query 块 | 4.1 工具 A / 4.2 工具 B / 4.4 快照+cat 地址探针 |
| 2 | **我们的写是好的**：写完回读 64/64 正确 | 4.6 两点校验 |
| 3 | **之后被覆盖**：下发前回读 8× 不一致 | 4.6 两点校验 |
| 4 | **覆盖内容 == cat 的输出**（逐字节相同） | 4.8 逐字节比对 |
| 5 | **因果闭环**：去掉地址复用（QW_FIX）或去掉无序写（TQ=0 / synchronize）→ bug 消失 | 4.11 因果干预 |

辅助/排除类：4.7 写检测器（SFA 只读）、4.9 审计模式（只坏前 4 层）、4.10 extent（整块被写）、
4.12 延时实验（窗口数百毫秒）、4.13 memcheck（我们 kernel 无越界）、4.3 工具 C（执行顺序 cat→SFA→bmm）。

### 10.3 "能明确看到前 4 层的 tiling 在写完后被 cat 覆写吗？"

**分三层回答，避免过度声称**：

| 命题 | 是否有直接证据 | 证据 |
|---|---|---|
| **写完时是对的** | ✅ 直接看到 | ④ `AT_CALL 64/64 ok=1` |
| **下发前已经被改** | ✅ 直接看到 | ④ `AT_LAUNCH 8× ok=0` |
| **改后的内容 == cat 的输出** | ✅ 直接看到（逐字节） | ⑤ `query[72:144]` 与槽位**逐字节相同** |
| **"前 4 层"被改** | ✅ 直接看到（语义审计） | ⑦ call#0~#3 CORRUPT、#4 起 OK |
| **"cat 的 kernel 在设备时刻 T 写了这块"** | ❌ **没有直接时间戳证据** | 设备侧没有 access 级 trace（`msmemscope --events=access` 不覆盖自定义 kernel；profiling 无地址） |

⇒ 所以准确说法是：

> **"tiling 在写完后被覆盖"是直接看到的；"覆盖内容是 cat 的输出"是逐字节比对证明的；
> 但"cat 的 kernel 在哪个设备时刻写的"没有直接 trace —— 那一步靠"内容 + 排除法 + 因果干预"闭环。**

### 10.4 还缺什么（下一步可补）

1. **设备侧三点校验**：在 kernel 真正执行时（handler 里）和**执行后**各读一次，把覆盖时刻夹在设备时间轴上；
2. **给 cat 的输出打可识别标记**（例如 `query.add_(k)` 的变体实验），若槽位内容随之变化 ⇒ 内容来源再确认一次；
3. **`mssanitizer -t racecheck`** 在本环境不可用（§44 旧归档：kernel 未用 `--cce-enable-sanitizer` 编译，6203 次 not supported）。

---

## 附 2：仓库体积与入库说明（2026-12-14 整理）

| 项 | 处理 |
|---|---|
| profiling 原始数据（`profiling/prof_prof4/`、`*.tar.gz*`，约 1 GB） | **已删除，不入库**；采集命令见 `profiling/README.md` |
| `artifacts/memhist3.pickle`（6.4 MB，torch_npu 写出的**损坏**快照） | 已删除 |
| `artifacts/memhist2.pickle`（1.4 MB，被 `memhist3_req.pickle` 取代） | 已删除 |
| `artifacts/memhist.pickle`（732 KB，tiling 块 active_allocated 证据） | 保留 |
| `artifacts/memhist3_req.pickle`（756 KB，**同一地址 147456→73728 的完整序列**） | 保留 |
| `artifacts/addr_history_ms4.csv`（28 KB，msmemscope 地址历史） | 保留 |

整理后本目录约 **1.9 MB**（原 990 MB）。

> `.gitignore` 已忽略 `profiling/prof_*/`、`profiling/*.tar.gz*`，避免以后误提交。
