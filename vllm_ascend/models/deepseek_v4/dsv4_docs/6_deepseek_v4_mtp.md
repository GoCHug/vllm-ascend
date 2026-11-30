# DeepSeek V4 MTP 机制详解：异步调度协同、混布/PD 双场景端到端流程与源码精读

> **代码版本冻结声明**：本文基于 **vllm-ascend `dsv4-v0.32.0`**（HEAD `87ca1de150`）与 **vLLM 上游 `dsv4-v0.32.0`**（HEAD `408e7aa6d0`）两份源码逐行核对整理。所有 `文件:行号` 均为上述工作树实测值；凡属"代码中确实没有"的能力，文中直接写 **"无专门实现"** 并给出实际路径，不做推测性描述。
>
> **文件指代约定**（下文出现 `xxx.py:Lnnn` 时按此表解析）：
>
> | 简写 | 绝对位置 |
> |------|----------|
> | `mtp.py` | [vllm_ascend/models/deepseek_v4/mtp.py](../../../../../vllm-ascend/vllm_ascend/models/deepseek_v4/mtp.py)（566 行） |
> | `model.py` | [vllm_ascend/models/deepseek_v4/model.py](../../../../../vllm-ascend/vllm_ascend/models/deepseek_v4/model.py)（1425 行） |
> | `layer.py` | [vllm_ascend/models/layer/attention/layer.py](../../../../../vllm-ascend/vllm_ascend/models/layer/attention/layer.py)（DSA 注意力层与 `get_kv_cache_spec`） |
> | `v2/model_runner.py` | [vllm_ascend/worker/v2/model_runner.py](../../../../../vllm-ascend/vllm_ascend/worker/v2/model_runner.py)（1616 行） |
> | `td_speculator.py` | [vllm_ascend/worker/v2/spec_decode/target_dependent_ar/speculator.py](../../../../../vllm-ascend/vllm_ascend/worker/v2/spec_decode/target_dependent_ar/speculator.py)（969 行） |
> | `v1/model_runner.py` | [vllm_ascend/worker/v1/model_runner.py](../../../../../vllm-ascend/vllm_ascend/worker/v1/model_runner.py)（7103 行） |
> | `proposer.py` | [vllm_ascend/worker/v1/spec_decode/llm_base_proposer.py](../../../../../vllm-ascend/vllm_ascend/worker/v1/spec_decode/llm_base_proposer.py) |
> | `core.py` | [vllm/v1/engine/core.py](../../../../../vllm/vllm/v1/engine/core.py) |
> | `scheduler.py` | [vllm/v1/core/sched/scheduler.py](../../../../../vllm/vllm/v1/core/sched/scheduler.py) |
> | `async_scheduler.py` | [vllm/v1/core/sched/async_scheduler.py](../../../../../vllm/vllm/v1/core/sched/async_scheduler.py) |
> | `gpu/mr.py` | [vllm/v1/worker/gpu/model_runner.py](../../../../../vllm/vllm/v1/worker/gpu/model_runner.py)（MRv2 主干） |
> | `upstream_td.py` | [vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py](../../../../../vllm/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py) |
> | `mtp_connector.py` | [vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py](../../../../../vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py) |

> **统一模型配置**（W4A8 版，实测 `dsv4_docs/0_DeepSeek-V4-Pro-0813-w4a8_config.json`）：
>
> | 参数 | 值 | 与 MTP 的关系 |
> |------|-----|----------------|
> | `num_hidden_layers` | 61 | `mtp_start_layer_idx`，MTP 在 `compress_ratios` 中的下标从 61 起 |
> | `num_nextn_predict_layers` | 1 | `num_mtp_layers`：**只有 1 个 MTP 层**（`mtp.0`） |
> | `hidden_size` / `hc_mult` | 7168 / 4 | `hc_dim = 4 × 7168 = 28672`，主模型交给 MTP 的隐态宽度 |
> | `vocab_size` | 129280 | 草稿 LM head 的词表 |
> | `compress_ratios[61]` | **0** | draft 层无 Compressor / 无 Indexer，只有 128 窗 SWA |
> | `sliding_window` | 128 | draft 注意力的窗口（`ori_win_left = 127`） |
> | `index_topk` | 1024 | `is_v32=True`，MTP 会自建 `topk_indices_buffer`（但 ratio=0 时并不使用） |
> | `head_dim` / `qk_rope_head_dim` | 512 / 64 | draft 层 MLA 缓存行宽 |
> | `n_routed_experts` / `num_experts_per_tok` / `n_shared_experts` | 384 / 6 / 1 | draft 的 FFN 仍是完整 MoE（非稠密 MLP） |
> | `num_hash_layers` | 3 | 主模型前 3 层是 hash-MoE；draft 层被 `is_draft_layer=True` 强制关闭 hash |

---

## 阅读导引

本文按"**机制概览 → 调度协同 → 端到端流程 → 源码实现**"四层递进，可按需跳读：

| 想解决的问题 | 直接看 |
|--------------|--------|
| MTP 到底在干什么？为什么能加速？ | 第 1 章 |
| 异步调度和 MTP 为什么必须一起讲？草稿 token 在异步下怎么流转？ | 第 2 章 |
| 单机混布时，一次请求从 prefill 到 decode 完整怎么跑？ | 第 3 章 |
| P/D 分离时，MTP 层的 KV 怎么过去？D 端第一步的草稿从哪来？ | 第 4 章 |
| 每个类/函数在哪、为什么这么写？ | 第 5 章 |
| 参数怎么配、常见故障怎么定位？ | 第 6 章 |

**核心结论**

1. **MTP 的语义**：第 t 步利用目标模型隐态起草第 t+1 步的 K 个候选 token；第 t+1 步由目标模型一次并行验证，接受最长匹配前缀，并在其末尾由目标分布补采 1 个 token（bonus）。单步产出为 `接受数 + 1`，取值区间 `[1, 1+K]`，输出分布与纯自回归一致。
2. **异步调度的作用**：`batch_queue` 中可同时存在多个批次的 Future，CPU 完成一批调度后立即调度下一批，使前向/采样的设备时间与调度开销重叠。代价是调度器必须在草稿 token 尚未产出时完成下一步调度，由此引入 `[-1]*K` 占位与 `num_output_placeholders` 的在途记账。
3. **两者的接口**：草稿 token 的**数量 K** 参与 CPU 侧调度（批形状、KV 预占、token budget），草稿的**数值**仅存在于 worker 侧 GPU 缓冲，由 `propose()` 写入、下一步 `combine_sampled_and_draft_tokens` 读出。

---

## 1. MTP 机制概览

### 1.1 示例：基线 vs MTP

设 prompt 为 `[1 2 3 4]`，草稿数 `K = 2`。约定：

- "输入"只列本步真正送进模型的 token；decode 阶段历史 token 的 KV 已在缓存中，不再重复输入；
- **带撇号的 token 由草稿模型产出**（即使被接受落地也保留撇号），**不带撇号的是 prompt token 或目标模型采出的 token**——序列与 KV 两列都按这个规则标；
- MTP 阶段每步固定三行：**目标前向**（61 层 + 采样/校验）、**MTP层第 1 次**（draft prefill，处理整段 query）、**MTP层第 2 次**（递推，只处理 1 个位置）；
- "序列"是当前已落地的完整上下文（只在该步改变时给出，未变写 `—`）；"KV（槽位←token）"是该行结束时缓存里"槽位 → 存放的 token"；
- 同一槽位会被后一次前向**覆盖**：每轮 draft prefill 都用本步 target 的隐态重算已提交位置（值可能与上一圈用 draft 隐态写的版本不同），所以 KV 列是"最后一次写入后的状态"；
- shape 记号：`T` 为本步 token 数、`B` 为批内请求数（本例 B=1）、`4H = 4×7168 = 28672`（mHC 的 4 条残差流）、`positions` 与 `ids` 同形。

**基线：prefill 采 1 个 token，decode 每步也只采 1 个**

```text
 步骤         │ 输入（shape）                        │ 动作与产出                                                │ 序列                    │ KV（槽位←token）
──────────────┼──────────────────────────────────────┼───────────────────────────────────────────────────────────┼─────────────────────────┼──────────────────────────────────────
 prefill      │ ids (4,) [1 2 3 4]                   │ 61 层 → 采样 5                                            │ 1 2 3 4 5               │ target 1-4 ← 1 2 3 4
 decode       │ ids (1,) [5]                         │ 61 层 → 采样 6                                            │ 1 2 3 4 5 6             │ target 1-5 ← 1 2 3 4 5
 decode       │ ids (1,) [6]                         │ 61 层 → 采样 7                                            │ 1 2 3 4 5 6 7           │ target 1-6 ← 1 2 3 4 5 6
```

**MTP-prefill：目标前向采样首 token，草稿前向分两次**

```text
 步骤         │ 输入（shape）                        │ 动作与产出                                                │ 序列                    │ KV（槽位←token）
──────────────┼──────────────────────────────────────┼───────────────────────────────────────────────────────────┼─────────────────────────┼──────────────────────────────────────
 目标前向     │ ids (4,) [1 2 3 4]                   │ 61 层 → 采样 5                                            │ 1 2 3 4 5               │ target 1-4 ← 1 2 3 4
 MTP层第 1 次 │ ids (4,) [2 3 4 5] + hidden (4,4H)   │ mtp.0 → 末位采样 6'                                       │ —                       │ mtp 1-4 ← 2 3 4 5
 MTP层第 2 次 │ ids (1,) [6'] + hidden (1,4H)        │ mtp.0 → 采样 7'                                           │ —                       │ mtp 1-5 ← 2 3 4 5 6'

  结果：D(0) = [6', 7']（暂不落地）
```

**MTP-decode 第 1 轮：两个草稿都通过**

```text
 步骤         │ 输入（shape）                        │ 动作与产出                                                │ 序列                    │ KV（槽位←token）
──────────────┼──────────────────────────────────────┼───────────────────────────────────────────────────────────┼─────────────────────────┼──────────────────────────────────────
 目标前向     │ ids (3,) [5, 6', 7']                 │ 61 层 → 拒绝采样：6'✓ 7'✓ → m=2，交付 [6', 7', 8]         │ 1 2 3 4 5 6' 7' 8       │ target 1-7 ← 1 2 3 4 5 6' 7'
 MTP层第 1 次 │ ids (3,) [6', 7', 8] + hidden (3,4H) │ mtp.0 → 末位采样 9'                                       │ —                       │ mtp 1-7 ← 2 3 4 5 6' 7' 8
 MTP层第 2 次 │ ids (1,) [9'] + hidden (1,4H)        │ mtp.0 → 采样 10'                                          │ —                       │ mtp 1-8 ← 2 3 4 5 6' 7' 8 9'

  结果：D(1) = [9', 10']（留给第 2 轮）
```

**MTP-decode 第 2 轮：`9'` 通过、`10'` 被拒**

```text
 步骤         │ 输入（shape）                        │ 动作与产出                                                │ 序列                    │ KV（槽位←token）
──────────────┼──────────────────────────────────────┼───────────────────────────────────────────────────────────┼─────────────────────────┼──────────────────────────────────────
 目标前向     │ ids (3,) [8, 9', 10']                │ 61 层 → 拒绝采样：9'✓ 10'✗ → m=1，交付 [9', 10]，回退 10' │ 1 2 3 4 5 6' 7' 8 9' 10 │ target 1-9 ← 1 2 3 4 5 6' 7' 8 9'
 MTP层第 1 次 │ ids (2,) [9', 10] + hidden (2,4H)    │ mtp.0 → 末位采样 11'                                      │ —                       │ mtp 1-9 ← 2 3 4 5 6' 7' 8 9' 10
 MTP层第 2 次 │ ids (1,) [11'] + hidden (1,4H)       │ mtp.0 → 采样 12'                                          │ —                       │ mtp 1-10 ← 2 3 4 5 6' 7' 8 9' 10 11'

  结果：D(2) = [11', 12']（留给第 3 轮）
```

**拒绝采样（rejection sampling）**

拒绝采样的判据分两种模式，**由每个请求的 `SamplingParams.temperature` 决定**，同一套内核里因此存在两条分支（上文演示用的是贪心，`temperature=0`）：

| 温度条件 | 模式 | 接受判据 | 相等 / 不等的含义 |
|----------|------|----------|-------------------|
| `temperature < 1e-5`（含 `0`） | 贪心 | `draft == target_argmax` | 相等必收、不等必拒；拒绝时该位置交付 argmax |
| 其余温度 | 采样 | `u < min(1, p(x)/q(x))`，`u ~ U(0,1)` | 相等也要过概率关（`p<q` 时仍可能被拒）；不等但 `p≥q` 时必收 |

- 贪心分支下 vLLM 会把该请求的 `top_p/top_k/min_p` 一并归一掉（`top_k=1`、`top_p=1`、`min_p=0`），判据退化成"是否与 argmax 相等"，全程不抽随机数；
- 采样分支按分布比判断：`p` 为目标分布、`q` 为草稿分布，`p(x) ≥ q(x)` 时比值截到 1，等价"必收"；
- 温度是逐请求的：同批里贪心与采样请求可以共存，内核按请求的 `is_greedy` 掩码分别处理，`all_greedy` / `all_random` 只是批级快路径。MTP 起草侧由 `draft_sample_method` 决定：`greedy`（默认）取 `argmax`，`probabilistic` 按请求温度走 `gumbel_sample` 并缓存 logits（见例 2）。

**逐位置流程**（两种模式共用同一条骨架）

1. 取目标第 i 行分布 `p_i`（logits 先经温度 / top-k / top-p / 惩罚等约束）、草稿 token `x_i` 及其概率 `q_i(x_i)`；
2. 抽 `u ~ U(0,1)`：若 `u < min(1, p_i(x_i)/q_i(x_i))` 则接受，继续第 i+1 位；
3. 否则拒绝：从残差分布 `normalize(max(p_i − q_i, 0))` 采 1 个 token 作为该位置输出，**其后所有草稿直接丢弃、不再比较**；
4. 全部接受时，用最后一行（bonus 行）按目标分布采 1 个 token 追加。

贪心只是把第 2 步换成"`x_i` 是否等于 `argmax(p_i)`"，第 3 步的重采退化成直接交付该 argmax，其余不变。

交付 = m 个接受 + 1 个（重采或 bonus），长度 `m+1 ∈ [1, 1+K]`。

**例 1：贪心模式（`temperature=0`）——即上文演示的两轮**

贪心下目标前向不会直接给"一个 token"，而是每个位置一行 logits，逐行取 `argmax` 后再与同位置的草稿比较：

```text
 目标前向（一次并行，输入 ids = [5, 6', 7']）
        │
        ▼
  61 层 transformer
        │
        ▼
  logits (3, V)，V = vocab_size = 129280 —— 每行是该位置的完整词表分数
        │
        ├─ 行 0（位 5）   ─ argmax ─► 6'   ══ 草稿 6'   相等 → 接受（m=1）
        ├─ 行 1（位 6'）  ─ argmax ─► 7'   ══ 草稿 7'   相等 → 接受（m=2）
        └─ 行 2（位 7'）  ─ argmax ─► 8    —— bonus 行，无草稿可校
                                                      │
                                         m=2=K 全接受 → 追加 8
```

- 第 1 轮交付 `[6', 7', 8]`：两位草稿都等于对应行的 `argmax`，末尾加 bonus 行的 `argmax`；
- 贪心下"取 `argmax`"就等于"采样"（`top_k=1`），所以该 `argmax` 既是校验判据，也是被接受 / 交付的那个值，不抽随机数。

第 2 轮（部分拒绝），遇到第一个不等即停：

```text
 目标前向（输入 ids = [8, 9', 10']）
        │
        ├─ 行 0（位 8）   ─ argmax ─► 9'    ══ 9'    相等 → 接受（m=1）
        ├─ 行 1（位 9）   ─ argmax ─► 10    ≠  10'   不等 → 停，该位置交付 10
        └─ 行 2（位 10'） —— 即使算出来了也不参与比较
```

交付 `[9', 10]`（`10` 是行 1 的 `argmax`，不是草稿 `10'`），`10'` 作废，target KV 回退 1 位。

**例 2：拒绝采样模式（`temperature=1`，K=2）**

同样 K=2、草稿 `D = [6', 7']`、目标前向输入 `[5, 6', 7']`（与例 1 是两组独立假设）。采样请求不比较"单个 token 是否相等"，而是逐个位置做一次概率比检验，完整流程分两段：

```text
 ① 上一轮 · 起草（MTP 层跑两次）
    draft_logits 形状 [max_num_reqs, K, V]：请求槽位 / 第几个草稿位 / 词表（V=129280）；存 MTP 侧温度前 logits
    mtp.0 第 1 次（draft prefill）→ 末位 gumbel_sample → 草稿 6' → 温度前 logits 写入 draft_logits[:, 0, :]
    mtp.0 第 2 次（递推 1 位）    → 末位 gumbel_sample → 草稿 7' → 温度前 logits 写入 draft_logits[:, 1, :]
    ∴ 草稿 D = [6', 7']

 ② 本轮 · 校验（目标前向一次并行）
    取 q：draft_logits[:, i, :] ─► ÷temperature ─► softmax ─► 查 x 项得 q(x)   ← 读缓存（行 0→6'，行 1→7'）
    取 p：ids [5, 6', 7']      ─► 61 层 ─► logits (3, V) ─► ÷temperature/min_p/top-k/top-p ─► p (3, V)   ← 本轮现场，末行为 bonus
    逐位校验（从左到右，首个拒绝即停）：
    ├─ 行 0（位 5）   p(6')=0.18  q(6')=0.40   min(1,p/q)=0.45   u=0.31   → u<阈值，接受（m=1）
    ├─ 行 1（位 6'）  p(7')=0.10  q(7')=0.30   min(1,p/q)=0.33   u=0.52   → u≥阈值，拒绝
    │                     │
    │                     ▼
    │               概率残差重采 normalize(max(p−q, 0)) → 7
    └─ 行 2（位 7'）  bonus 行                  → m<K，不用
    │
    ▼
  交付 [6', 7]：m 个接受 + 1 个重采 = 长度 2；7' 作废；target KV 回退 1 位
```

- 位 5 通过后不回头：`6'` 已经落地，后面的拒绝不影响它；
- 行 1 被拒，交付该位置的残差样本 `7`（目标模型采出），草稿 `7'` 丢弃；
- 概率残差的具体数值：设该行 `p = {7': 0.10, 7: 0.40, 8: 0.35, 9: 0.15}`、`q = {7': 0.30, 7: 0.10, 8: 0.20, 9: 0.40}`，则 `max(p−q, 0) = {7: 0.30, 8: 0.15}` → 归一化 `{7: 2/3, 8: 1/3}`，本轮抽到 `7`；
- 若某位 `p(x) ≥ q(x)`，阈值 = 1，该位直接接受、不抽随机数。

**`p` 与 `q` 的后处理为什么不一样**

一句话：`p` 是**要交付的分布**，必须与"不开投机时的正常采样"一致；`q` 只负责提出候选、并作为校验时的分母，只需要是"同一温度下的完整分布"。所以凡是会改变交付分布的处理只作用于 `p`，凡是会缩小支撑的处理对 `q` 有害无益。

| 处理 | 目标侧 `p` | 草稿侧 `q` | 为什么 |
|------|-----------|-----------|--------|
| temperature | ✓ 就地除 | ✓ 读缓存时除同一个 `temp` | 两侧必须落在同一个分布上，否则 `p(x)/q(x)` 不构成概率比 |
| repetition / frequency / presence penalty | ✓ | ✗ | 惩罚定义"用户最终看到的分布"；`q` 不参与交付，带不带都不影响无损性 |
| logits processors / thinking budget | ✓ | ✗ | 同上：这是对最终输出的约束；草稿只是猜，猜错由校验兜底 |
| min_p | ✓ | ✗ | 缩小支撑；`q` 若被裁，抽到支撑外 token 时 `q(x)=0`，比值无定义 |
| top_k / top_p | ✓ | ✗ | 同为缩小支撑；`p` 裁掉的 token `p=0` 必被拒，残差重采只在 `p` 的支撑内进行 |
| grammar bitmask | ✓ | ✗ | 语法是硬约束；草稿不知语法，被屏蔽的草稿位由 `invalid_drafts` 直接判拒，不必改 `q` |

不对称不影响无损：`p` 被 top-k/top-p 截断后，支撑外 token `p=0` 必被拒，残差重采只在 `p` 的支撑内发生；`q` 保持全支撑则保证 `p(x)>0` 处 `q(x)>0`，比值始终有定义。反过来，若 `q` 也被裁剪，会把本该必收的 token 变成"必拒或除零"；若 `p` 漏掉任一约束，输出就偏离正常采样，MTP 从无损加速变成改变输出。

**适用范围**：只有「带草稿的 decode 目标前向」走拒绝采样，判据是批内 `num_draft_tokens > 0`。prefill 的目标前向（每请求只取最后一位的 logits）和 K=0 的 decode 都走普通 `Sampler`；MTP 层起草用 `sample_draft`（`greedy` 取 `argmax` / `probabilistic` 走 `gumbel_sample`），只负责猜、不做校验。

### 1.2 DSV4 的 MTP 有四个特殊性

一般模型的 MTP（如 DeepSeek-V3）是"隐态 + 词嵌入 → 一层 Transformer → LM head"。DSV4 在此之上有四处必须注意的差异，后文所有流程都由这四点派生：

| # | 特殊性 | 含义 | 影响 |
|---|--------|------|------|
| ① | **4 条并行残差流（mHC）** | 主模型内部维护 `hc_mult=4` 条残差流，宽度 `4×7168`；`hc_head` 才把它压回单流 | 主模型交给 MTP 的是**未压缩**的 `(T, 4H)`，MTP 全程保持 4 流，只在出 logits 时压回单流 |
| ② | **draft 层是"无压缩 + 128 窗 SWA"** | `compress_ratios[61]=0` → 不建 Compressor / Indexer；注意力退化为滑动窗口 128 的原始 KV 注意力 | draft 层 KV 只有一份 SWA 缓存（每 token 一份，窗口 128），**不是**主模型那种压缩 MLA 缓存 |
| ③ | **只有 1 个 MTP 层，K 圈复用同一层** | `num_nextn_predict_layers=1`；K>1 时同一个 `mtp.0` 前向跑 K 次 | 权重与 KV 都只有 1 层：K 次前向是往**同一层的 KV** 写不同位置（draft prefill 写整段、每圈写 1 位），不是 K 层 KV；每圈都要重跑一次单层前向（v2 下**不会**轮换到 `mtp.1`，见 5.9 节） |
| ④ | **草稿 KV 必须与主模型 KV 一起管理** | MTP 层是普通 attention 层，注册进同一个 `kv_cache_config` | PD 分离时 MTP 层 KV 会随主模型 KV 一起传输（见 4.4 节），**P 端必须也加载 drafter** |

### 1.3 全局角色划分：计算面、控制面与数据面

理解 MTP 时最容易混淆的是调度进程与 worker 进程各自持有哪些状态。先给出全局角色划分：

```mermaid
flowchart LR
  subgraph FE["EngineCore 进程（CPU）"]
    direction TB
    API["API Server<br/>请求进出"] --> EC["EngineCore<br/>run_busy_loop"]
    EC --> SCH["Scheduler / AsyncScheduler<br/>只掌握 K，不掌握草稿数值"]
    SCH --> OUT["EngineCoreOutputs<br/>回前端"]
  end

  subgraph WK["Worker 进程（NPU）"]
    direction TB
    R["NPUModelRunnerV2<br/>execute_model → sample_tokens"]
    T["Target 模型<br/>61 层 + hc_head + norm"]
    SP["AscendMTPSpeculator<br/>propose 草稿管线"]
    M["DeepSeekV4MTP<br/>mtp.0 单层 draft"]
    RS["RejectionSampler<br/>+ NPU rejection kernel"]
    BUF[("req_states.draft_tokens<br/>GPU 侧 max_num_reqs × K")]
  end

  KV[("KV Cache 池<br/>61 层 target 缓存 + 1 层 mtp SWA 缓存")]

  SCH -->|"SchedulerOutput（只含 K 与 token 计数）"| R
  R --> T
  T -->|"副作用：_mtp_hidden_buffer (T, 4H)"| SP
  T --> RS
  SP --> M
  M -->|"草稿 logits → argmax"| BUF
  BUF -->|"下一步 combine_sampled_and_draft_tokens"| R
  RS -->|"num_sampled / num_rejected"| R
  R -->|"ModelRunnerOutput（上游已不含草稿 id）"| OUT
  T --- KV
  M --- KV
```

三个要点：

1. **调度器永远看不到草稿 token 的数值**——它只知道"这个请求这一步要带 K 个草稿"（用于撑形状、算 token budget、预占 KV 块）。
2. **草稿数值活在 worker 的 GPU 缓冲 `req_states.draft_tokens` 里**，由 `propose()` 写、由下一步的 `combine_sampled_and_draft_tokens` 读，全程 D2H 只在特殊场景（结构化输出）发生。
3. **MTP 层与主模型共享同一套 KV 页管理**（同一个 `kv_cache_config`、同一批 block id），这是它在 PD 场景能被一起搬运的根本原因。

### 1.4 稳态 decode 单步的数据流

阶段 B 的每步都在重复同一套动作，且**草稿错开一步消费**（第 t 步生产 D(t)，第 t+1 步消费 D(t)）：

```mermaid
flowchart TD
  A["① 调度<br/>scheduler.schedule()<br/>把上一步写回的 D(t-1) 装进 scheduled_spec_decode_tokens"] --> B["② 目标前向<br/>execute_model(non_block=True)<br/>输入 = [A(t-1)] + D(t-1)，共 1+K 个 token"]
  B --> C["③ 验证采样<br/>sample_tokens()<br/>K+1 行 logits → 接受/拒绝 + bonus"]
  C --> D["④ 草稿前向（嵌在 ③ 的 RPC 里）<br/>speculator.propose()<br/>1 次 draft prefill + K-1 圈 → D(t)"]
  D --> E["⑤ 结算回写<br/>update_from_output：<br/>接受多少推进多少，被拒位回退重算"]
  E --> F["⑥ 草稿落地<br/>D(t) → req_states.draft_tokens<br/>（异步下不回 CPU）"]
  F --> A
```

| 记号 | 含义 |
|------|------|
| `A(t)` | 第 t 步主模型采样出的"锚点" token（本步第一个真实新 token） |
| `D(t)` | 第 t 步为**下一步**产出的 K 个草稿 token，形状 `(B, K)` |
| `K` | `num_speculative_tokens`（每请求草稿数） |
| `B` / `T` | 本步批内请求数 / 本步总 token 数 |
| `H` / `d` | `7168` / `4×7168=28672` |

> **最容易搞混的一点**：第 t 步的 MTP 草稿用的是**第 t 步主模型刚算出的隐态**，但它是给**第 t+1 步**用的。所以"MTP 前向"和"它服务的验证"之间永远隔着一个调度步。

---

## 2. 异步调度 × MTP：核心关联与协同逻辑

> **本章要回答三个问题**：① 异步调度到底异步了什么？② MTP 为什么"必须"在异步框架下被特殊对待？③ 两者的依赖关系和失效边界在哪？

### 2.1 异步调度到底异步了什么：两次 RPC 与一个队列

vLLM 的一步推理在 EngineCore（CPU 进程）看来是**两次 RPC**：

- **RPC#1 `execute_model`**：让 worker 跑目标模型前向，产出 logits/hidden 并暂存；
- **RPC#2 `sample_tokens`**：让 worker 基于暂存的 logits 做采样/验证，**并在同一个 RPC 内顺带跑 MTP 草稿前向**。

**同步路径**（`core.py:657-687`）是一条直线，两步都阻塞：

```python
# core.py:657-687（节选）
scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())     # :667
future = self.model_executor.execute_model(scheduler_output, non_block=True)    # :668
grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
model_output = future.result()                                                  # :674 ★阻塞等前向
if model_output is None:
    model_output = self.model_executor.sample_tokens(grammar_output)            # :676 ★阻塞等采样
engine_core_outputs = self.scheduler.update_from_output(scheduler_output, model_output)  # :681
```

设备在算的时候，CPU 只能干等——这就是"空泡"。

**队列化路径**（`core.py:704-812`）把两次 RPC 都变成 `non_block=True` 的 Future，塞进 `batch_queue` 后**立刻返回**去排下一批：

```python
# core.py:724-759（节选）
exec_future = self.model_executor.execute_model(scheduler_output, non_block=True)   # :727
...
future = self.model_executor.sample_tokens(grammar_output, non_block=True)          # :743 ★采样也不等
...
batch_queue.appendleft((future, scheduler_output, exec_future))                     # :753 三元组入队
if len(batch_queue) < self.batch_queue_size and (model_executed or ...):
    return None, model_executed                                                     # :759 ★队列没满就返回
# 队列满 / 没活可排时，才回头结算最老的批次
future, scheduler_output, exec_model_fut = batch_queue.pop()                        # :768
model_output = future.result()                                                      # :773 此时才阻塞
engine_core_outputs = self.scheduler.update_from_output(scheduler_output, model_output)  # :783
```

`batch_queue` 的元素是 `(采样 Future, 该批 SchedulerOutput, 前向 Future)`——**多步在途**让设备时间与 CPU 调度时间重叠。

### 2.2 队列什么时候存在：`max_concurrent_batches` 决定一切

很多人以为"`batch_queue` 是 PP 专用"，**这是错的**。真正的判据是 `max_concurrent_batches > 1`：

```python
# vllm/config/vllm.py:576-587
@property
def max_concurrent_batches(self) -> int:
    pp_size = self.parallel_config.pipeline_parallel_size
    if self.scheduler_config.async_scheduling:
        if self.use_v2_model_runner:
            return pp_size + 1        # MRv2：异步需要 2 个在途批，与 PP 叠加
        if pp_size <= 1:
            return 2                  # MRv1：只在 pp=1 时支持异步
    return pp_size
```

```python
# core.py:216-226
self.batch_queue_size = vllm_config.max_concurrent_batches
self.batch_queue = None
if self.batch_queue_size > 1:
    self.batch_queue = deque(maxlen=self.batch_queue_size)

# core.py:242-245
self.step_fn = self.step if self.batch_queue is None else self.step_with_batch_queue
self.async_scheduling = vllm_config.scheduler_config.async_scheduling
```

| 场景 | `max_concurrent_batches` | 有 `batch_queue`？ | 走哪个 `step_fn` |
|------|--------------------------|--------------------|------------------|
| MRv2 + 异步 + `pp=1` | `1+1 = 2` | **是** | `step_with_batch_queue` |
| MRv2 + 异步 + `pp=4` | `4+1 = 5` | 是 | `step_with_batch_queue` |
| MRv1 + 异步 + `pp=1` | `2` | 是 | `step_with_batch_queue` |
| MRv1 + `pp>1` | 异步被上游自动关掉（`config/vllm.py:1634-1642`） | 仅因 PP>1 | `step_with_batch_queue`（但 `async_scheduling=False`） |
| 非异步 + `pp=1` | `1` | **否** | `step` |

> **对 DSV4 的意义**：DSV4 默认走 MRv2（[`mrv2_utils.py:99-133`](../../../../../vllm-ascend/vllm_ascend/mrv2_utils.py#L99)），而 `async_scheduling` 默认被上游推断为 `True`（`config/vllm.py:1585-1644` 的 `else: True` 分支，只要没命中不兼容项）。**所以 DSV4 + MTP 默认就跑在"有队列的异步调度"上**，即使用户不显式写 `--async-scheduling`。

### 2.3 核心不变量：K 过 CPU，草稿数值不过 CPU

这是异步 × MTP 的**全部要害**，用一张图说明：

```mermaid
flowchart LR
  subgraph STEP_T["第 t 步（worker 内，同一个 RPC）"]
    direction TB
    T1["目标前向<br/>验证 D(t-1)"] --> T2["采样/拒绝<br/>得到 A(t) 与 num_sampled/num_rejected"]
    T2 --> T3["propose()<br/>MTP 层跑 K 圈"]
    T3 --> T4[("写 req_states.draft_tokens<br/>= D(t)（GPU 缓冲）")]
  end
  subgraph CPU_SIDE["CPU 侧（EngineCore）"]
    direction TB
    C1["schedule(step t+1)<br/>request.spec_token_ids = [-1]*K"]
    C2["num_output_placeholders += 1+K"]
    C3["update_from_output(step t)<br/>按接受数推进 + 回冲占位"]
  end
  T4 -.->|"CPU 只知晓 K"| C1
  C3 --> C1
  T4 -->|"下一步 prepare_inputs 直接读 GPU 缓冲<br/>拼进 input_ids"| T1
```

三个直接推论（后文反复引用）：

| 推论 | 说明 |
|------|------|
| **A. 调度器不能等草稿值** | 它要排第 t+1 步时，第 t 步的 `sample_tokens` Future 可能还没回来，草稿数值根本不存在 |
| **B. 形状必须提前定死** | decode 批形状是 `1+K`（统一形状才能命中 FULL graph），所以即使不知道值，也要先按 `K` 撑出槽位 |
| **C. 账要记在 CPU 上** | "已排但还没落地"的 token 数必须记账，否则 `num_computed_tokens` 会飘、KV 块会算错、停止条件会误判 |

### 2.4 placeholder：`[-1]*K` 与 `num_output_placeholders` 的双账本

`AsyncScheduler` 全文只有 78 行，两个方法，干的就是"预占位 + 回冲"：

```python
# async_scheduler.py:14-23
class AsyncScheduler(Scheduler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # reusable read-only placeholder list for speculative decoding.
        self._spec_token_placeholders: list[int] = [-1] * self.num_spec_tokens
```

```python
# async_scheduler.py:25-57
def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
    super()._update_after_schedule(scheduler_output)                       # :26 基类推进 num_computed_tokens
    spec_decode_tokens = scheduler_output.scheduled_spec_decode_tokens     # :27
    # Use the latest num of scheduled draft tokens in next step as placeholder.
    self._spec_token_placeholders = [-1] * scheduler_output.num_spec_tokens_to_schedule  # :29-31
    for req_id in scheduler_output.num_scheduled_tokens:                  # :32
        request = self.requests[req_id]
        if request.is_prefill_chunk:                                      # :34 中间 prefill chunk 不占位
            continue
        cur_num_spec_tokens = len(spec_decode_tokens.get(req_id, ()))     # :44
        request.num_output_placeholders += (
            self.num_sampled_tokens_per_step + cur_num_spec_tokens
        )                                                                 # :45-47 ★预加 1+K
        # Add placeholders for the new draft/spec tokens.
        # We will update the actual spec token ids in the worker process.
        request.spec_token_ids = self._spec_token_placeholders             # :50 ★挂 -1 占位
```

```python
# async_scheduler.py:59-78
def _update_request_with_output(self, request, new_token_ids, is_stale=False):
    status_before_update = request.status
    new_token_ids, stopped = super()._update_request_with_output(request, new_token_ids)
    # Placeholders were zeroed at preemption; a stale delivery must not
    # decrement them (it would underflow).
    if not is_stale:                                                       # :69
        request.num_output_placeholders -= len(new_token_ids)              # :70 ★回冲
        assert request.num_output_placeholders >= 0                        # :71
    if status_before_update == RequestStatus.RUNNING:
        self.kv_cache_manager.cache_blocks(
            request, request.num_computed_tokens - request.num_output_placeholders)  # :75-77
    return new_token_ids, stopped
```

#### 2.4.1 `num_output_placeholders` 是怎么配平的（三处账）

> **语义**：`num_output_placeholders` 表示"已调度、尚未被采样结果兑现"的输出 token 数。调度时按上限 `1+K` 记入；采样结果返回后按实际交付的 token 数核销；被拒绝的草稿位置既不保留在 `num_computed_tokens` 中，也不保留在 placeholder 中。因此 `num_computed_tokens - num_output_placeholders` 恒为"已确定落地"的 token 下界（safe frontier），KV 块的 `cache_blocks` 与停止条件都基于这个下界判断。

以一个 `K=1`、贪心采样、单请求为例，逐步对账：

| 时点 | 代码位置 | 动作 | 余额 |
|------|----------|------|------|
| 调度后 | `async_scheduler.py:45-47` | `+= num_sampled_tokens_per_step(1) + cur_spec(1)` | **+2** |
| 输出回写前、拒绝结算 | `scheduler.py:2118-2128` | `-= num_rejected` | 视接受情况 |
| 输出回写 | `async_scheduler.py:70` | `-= len(new_token_ids)` | 归 0 |
| 抢占/停止 | `scheduler.py:2470-2478` | 直接清零（并 `drop_stale_output=True`） | 0 |

**两种极端情况**：

- **草稿被接受**：`generated = [draft, bonus]`（2 个），`num_accepted=1`、`num_rejected=0` → 先不减，再 `-2` → **0**。
- **草稿被拒绝**：`generated = [bonus]`（1 个），`num_accepted=0`、`num_rejected=1` → 先 `-1` 再 `-1` → **0**。

```python
# scheduler.py:2113-2128（拒绝结算，注意它在 _update_request_with_output 之前）
num_draft_tokens = len(scheduled_spec_token_ids)
num_sampled = self.num_sampled_tokens_per_step
num_accepted = max(len(generated_token_ids) - num_sampled, 0)
num_rejected = num_draft_tokens - num_accepted
if not output_is_stale:
    if request.num_computed_tokens > 0:
        request.num_computed_tokens -= num_rejected
    if request.num_output_placeholders > 0:
        request.num_output_placeholders -= num_rejected
```

#### 2.4.2 为什么必须有这笔账：它同时保护三件事

| 被保护的对象 | 没有这笔账会怎样 | 相关代码 |
|--------------|------------------|----------|
| **KV 块预分配** | 调度时就要为 `1+K` 个 token 预留块，块是否够用要按"已排未落"算 | `async_scheduler.py:75-77` 的 `cache_blocks` |
| **停止条件** | 可能在"最坏全拒"的情况下也超过 `max_tokens`，多排一个必然被丢弃的批次 | `scheduler.py:664-678` 的防多排逻辑 |
| **批形状稳定** | 不知道在途 K，decode 批形状会在 `1` 与 `1+K` 之间抖动，FULL graph 命中率崩掉 | `scheduler.py:1131-1153` 的 `pad_spec_decode` |

防多排逻辑（`scheduler.py:657-684`）：

```python
if (
    request.num_output_placeholders > 0
    # 这是 (num_computed_tokens + 1) - (num_output_placeholders - 1)：
    # 占位已计入 computed，要减掉 (占位-1) 才是"最坏全拒"下的真实进度
    and request.num_computed_tokens + 2 - request.num_output_placeholders
    >= request.num_prompt_tokens + request.max_tokens
):
    # Async scheduling: Avoid scheduling an extra step when we are sure that
    # the previous step has reached request.max_tokens.
    req_index += 1
    continue
```

> **注意**：`[-1]*K` 的"形状补齐"（`scheduler.py:1371-1375`）和 `AsyncScheduler` 的 placeholder 是**两条互补的路径，不是同步/异步的替代关系**：
> - `pad_spec_decode` 负责**新准入/首个 decode 步**的请求把 `1` 补成 `1+K`（前提 `dynamic_sd_lookup is None`、`num_new_tokens==1`、非 prefill 批，见 `scheduler.py:1131-1153`）；
> - `AsyncScheduler` 负责**已在 decode 的请求**预挂 `-1` 占位并记账。
> `AsyncScheduler` 不重写 `schedule()`，所以它**照样会**走到 `pad_spec_decode`。

### 2.5 草稿的三条"逃生口"：什么时候数值真的需要回 CPU

| 场景 | 谁去取草稿 | 代码 | 说明 |
|------|------------|------|------|
| 同步调度（无队列） | `EngineCore.post_step` | `core.py:689-696` | `take_draft_token_ids()` → `scheduler.update_draft_token_ids()` |
| 异步 + **结构化输出**（grammar） | `step_with_batch_queue` 的 deferred 分支 | `core.py:795-803` | 必须先拿到草稿值做 grammar 校验，非法项补 `-1` 后再算 bitmask |
| 异步 + PP | worker 内部跨 stage 广播 | `gpu/mr.py:2268-2272`（`pp_handler.broadcast_drafts`） | 草稿作为 PP 传输张量走，不经 CPU |

```python
# core.py:689-696 —— 同步路径唯一入口，异步下整块跳过
def post_step(self, model_executed: bool) -> None:
    # When using async scheduling we can't get draft token ids in advance,
    # so we update draft token ids in the worker process and don't
    # need to update draft token ids here.
    if self.check_for_draft_tokens and not self.async_scheduling and model_executed:
        draft_token_ids = self.model_executor.take_draft_token_ids()
        if draft_token_ids is not None:
            self.scheduler.update_draft_token_ids(draft_token_ids)
```

```python
# core.py:792-812 —— 异步 + 结构化输出：延迟采样前先取草稿并过滤
if deferred_scheduler_output:
    if self.check_for_draft_tokens:
        draft_token_ids = self.model_executor.take_draft_token_ids()
        if draft_token_ids is not None:
            # 非法 spec token 补 -1，随后被 grammar bitmask 计算跳过
            self.scheduler.update_draft_token_ids_in_output(
                draft_token_ids, deferred_scheduler_output
            )
    grammar_output = self.scheduler.get_grammar_bitmask(deferred_scheduler_output)
    future = self.model_executor.sample_tokens(grammar_output, non_block=True)
    batch_queue.appendleft((future, deferred_scheduler_output, exec_future))
```

而 worker 侧的 `DraftTokensHandler` 平时**根本不做 D2H**：

```python
# vllm/v1/worker/gpu/spec_decode/utils.py:59-89
def set_draft_tokens(self, input_batch, draft_tokens):
    self.req_ids = input_batch.req_ids
    self.num_draft_tokens = draft_tokens.shape[1]
    if not input_batch.has_structured_output_reqs:
        # No draft token validation needs to be performed by the scheduler.
        self.draft_tokens_np = None
        return
    ...

def get_draft_tokens(self) -> DraftTokenIds | None:
    if self.draft_tokens_np is not None:
        self.copy_event.synchronize()
        draft_token_ids = self.draft_tokens_np.tolist()
    else:
        # 上游注释写"only when async scheduling is disabled"，实际判据是
        # has_structured_output_reqs，该注释已过时
        draft_token_ids = [[-1] * self.num_draft_tokens for _ in self.req_ids]
    return DraftTokenIds(self.req_ids, draft_token_ids)
```

> **上游 `ModelRunnerOutput` 已不含 `spec_token_ids`**（`vllm/v1/outputs.py:264-311` 无该字段，草稿改用独立 DTO `DraftTokenIds`，`outputs.py:367-371`）。但 **vllm-ascend 会在 MRv1 + PP + MTP 场景把它 patch 回来**（`patch_pp_mtp.py:64-85` 注入 `spec_token_ids=None` 并挂钩 `__init__`），供 `patch_pp_mtp.py:209-229` 回写。写文档/读代码时必须区分"上游纯净态"与"Ascend 运行时态"。

### 2.6 同步 vs 异步：全链路对照

| 维度 | 同步（`step`） | 异步（`step_with_batch_queue` + `AsyncScheduler`） |
|------|----------------|---------------------------------------------------|
| 调度器类 | `Scheduler` | `AsyncScheduler`（`async_scheduler.py:14`） |
| 前向 RPC | `execute_model(non_block=True)` 后**立刻** `future.result()` | `execute_model(non_block=True)` 入队，不等 |
| 采样 RPC | `sample_tokens(...)` **阻塞**（仅当前向返回 `None` 时调用，即 MRv2） | `sample_tokens(..., non_block=True)`，不等 |
| 在途批次 | 1 | `batch_queue` 中最多 `pp_size+1` 个 |
| 草稿回写 | `post_step → take_draft_token_ids → update_draft_token_ids` | **跳过**；草稿留 worker，结构化输出场景走 `update_draft_token_ids_in_output` |
| 草稿占位 | 仅 `pad_spec_decode` 给新请求补 `[-1]*K` | 额外由 `AsyncScheduler` 给所有 decode 请求挂 `-1` 并记账 |
| 延迟账本 | 无 | `num_output_placeholders` 预加/回冲/拒滚/抢占清零 |
| 形状一致性 | 靠 `pad_spec_decode` | `pad_spec_decode` + placeholder 双保险 |
| 输出时序 | 一步一结 | 多步在途，输出延迟 `batch_queue_size` 步 |

### 2.7 异步 × MTP 时序图（关键：错一步）

```mermaid
sequenceDiagram
  autonumber
  participant CPU as EngineCore CPU
  participant SCH as AsyncScheduler
  participant W as Worker NPU
  participant TGT as Target 模型
  participant MTP as MTP 草稿
  participant BUF as draft_tokens GPU

  Note over CPU,BUF: 第 t 步：调度 + 入队
  CPU->>SCH: schedule()
  SCH->>SCH: spec_token_ids = [-1]*K；placeholders += 1+K
  SCH-->>CPU: SchedulerOutput(num_scheduled_tokens = 1+K)
  CPU->>W: execute_model(non_block=True)
  CPU->>W: sample_tokens(non_block=True)
  CPU->>CPU: appendleft 到 batch_queue，队列未满 → 立即返回

  Note over W,BUF: worker 内部串行执行两次 RPC
  W->>TGT: 前向 1+K 个位置（K 个草稿值来自 BUF）
  TGT-->>W: logits(K+1 行) + _mtp_hidden_buffer
  W->>W: rejection sampling → A(t)、num_sampled、num_rejected
  W->>MTP: propose()：draft prefill / K 圈递推
  MTP-->>W: D(t) = (B, K)
  W->>BUF: req_states.draft_tokens[idx_mapping] = D(t)
  W-->>CPU: ModelRunnerOutput（不含草稿值）

  Note over CPU,BUF: 队列满或无可排 → 结算最老批次
  CPU->>SCH: update_from_output(step t)
  SCH->>SCH: num_computed_tokens -= num_rejected<br/>placeholders -= num_rejected<br/>placeholders -= len(new_token_ids)

  Note over CPU,BUF: 第 t+1 步：调度 (t+1) 时草稿值仍然"在途"
  CPU->>SCH: schedule()
  SCH->>SCH: 再次 [-1]*K；placeholders += 1+K
  CPU->>W: execute_model(t+1)
  W->>BUF: combine_sampled_and_draft_tokens 读 D(t) 拼进 input_ids
```

> **这张图的核心**：CPU 侧第 t+1 步的 `schedule()` 发生在 worker 第 t 步 `propose()` **之后**还是**之前**是不确定的（取决于队列深度），但**无论先后，第 t+1 步前向都能读到 D(t)**——因为它读的是 GPU 缓冲，而 `propose()` 与 `execute_model(t+1)` 在同一个 worker 进程内天然有序。真正被"延迟"的只是调度器对**草稿数值**的知情权，而不是数据流。

### 2.8 六个易错点（来自源码，不是推测）

| # | 易错说法 | 事实 | 证据 |
|---|----------|------|------|
| 1 | "`batch_queue` 是 PP 专用" | MRv2 + 异步 + `pp=1` 也会建（`pp_size+1=2`） | `config/vllm.py:576-587`、`core.py:224` |
| 2 | "异步下 `post_step` 什么都不做" | 它只是不取草稿；`_process_engine_step` 仍会调它 | `core.py:1611`、`core.py:689-696` |
| 3 | "`step` = 同步、`step_with_batch_queue` = 异步" | 非异步的 PP 也会走队列路径 | `core.py:242-245` |
| 4 | "`[-1]*K` 是异步专属" | 它是 `pad_spec_decode`（同步/异步共用），且要求 `dynamic_sd_lookup is None` | `scheduler.py:1131-1153`、`:1371-1375` |
| 5 | "`is_stale` 不重要" | 抢占会把 placeholder 清零，旧输出再扣会 underflow；`AsyncScheduler` 刻意不把 `is_stale` 转发给基类 | `async_scheduler.py:63-71`、`scheduler.py:2470-2478` |
| 6 | "`num_output_placeholders` 只记 spec token" | 它记的是 `num_sampled_tokens_per_step + spec`，**包含 bonus token**；diffusion 时前者为 0 才退化成纯 spec | `async_scheduler.py:45-47`、`scheduler.py:152-159` |

**Ascend 侧另有两个实现差异**：

1. **`--async-scheduling` 不是"开关"，而是"确认"**。Ascend 的 `platform.py` 里**没有任何一处给 `async_scheduling` 赋值**（全仓 `grep async_scheduling=` 只命中 `patch_pp_mtp.py:180/190` 的临时改写）。默认值来自上游 `config/vllm.py:1585-1644` 的自动推断；Ascend 的 executor 继承 `MultiprocExecutor`（`supports_async_scheduling() → True`，`multiproc_executor.py:565`），所以不构成阻塞项。
2. **MRv1 + PP + MTP 的补丁只服务同步路径**。`patch_pp_mtp.py:94-114` 的 `_patched_post_step` 门控里明确要求 `not async_scheduling`；`:162-203` 的"临时把 `async_scheduling` 置 False"只是为了骗过上游 `scheduler.py:1713-1728`（PP + 非 async 才会回传 `new_token_ids`），调用一结束立刻还原。**不要把它误读成"异步 + MTP 的修复"**。

### 2.9 依赖关系一览：谁约束谁

把散落在各章的耦合关系集中成一张表，便于判断"改一个参数会牵动哪里"：

| 依赖方向 | 依赖内容 | 不满足的后果 | 代码锚点 |
|----------|----------|--------------|----------|
| **异步 → 推测解码配置** | `method` 必须在 EAGLE/MTP/DraftModel/NGramGPU/DSpark/DFlash 白名单内 | 显式开异步时**硬报错**；自动推断时静默关闭异步 | `config/vllm.py:1553-1584` |
| **异步 → `disable_padded_drafter_batch`** | 必须为 `false` | 自动推断把 `async_scheduling` 置 `False` | `config/vllm.py:1606-1614` |
| **异步 → executor** | `supports_async_scheduling()` 为真 | 自动关闭异步 | `multiproc_executor.py:565` |
| **异步 + PP → model runner 版本** | MRv1 不支持"PP + 异步" | 自动关闭异步（并打 warning） | `config/vllm.py:1634-1642` |
| **MTP → KV 分组** | draft 层必须有非空 KV spec 并被编入某个 group（DSV4 走 `patch_kv_cache_utils` 专用打包） | 规划期就取不到 spec，或草稿前向的 `kv_cache_group_id` 越界 | `layer.py:208-210`、`patch_kv_cache_utils.py:272-305`；V1 另有"所有 draft 层同组"的显式断言 `llm_base_proposer.py:1693-1707` |
| **MTP → PP** | drafter 只在**最后一个 PP stage** 创建 | 前置 stage 无 speculator，`propose` 不被调用 | `v2/model_runner.py:237-241` |
| **MTP → PD 的 P 侧** | P 必须加载 drafter（K≥1） | D 端 MTP 层 KV 缺失，输出异常且无补充计算路径 | `dspark_context.py:49-57`（注释）、`mooncake_connector.py:561-565` |
| **MTP → 结构化输出** | 异步下需先把草稿值取回做 grammar 校验 | 非法草稿会被 grammar 判为 `-1` 跳过（有回退处理，但多一次 D2H） | `core.py:795-803` |
| **MTP → PCP** | target 开 PCP 时，draft 以 **PCP=1 全复制** 方式执行 | 不复制则会与 PCP 局部切分冲突 | `pcp_utils.py:123-175`、`td_speculator.py:338-374` |
| **MTP → 词表/隐态宽度** | drafter 的 hidden 宽度须按 `hc_mult` 加宽 | 缓冲形状不匹配，运行期报错 | `spec_decode/speculator.py:121-134` |

> 读法举例：想同时开 **PP + 异步 + MTP**，必须落在 **MRv2** 上（`config/vllm.py:1634-1642`），且 drafter 只会在最后一个 stage 生效；如果误回退到 MRv1，异步会被自动关掉，`patch_pp_mtp.py` 的同步路径补丁才会接管。

---

## 3. 场景一：混布（Unified）端到端流程

> **定义**：同一个引擎实例（同一组 NPU）既处理 prefill 又处理 decode。P 和 D 共享同一份权重、同一套 KV 池、同一个调度器。

### 3.1 部署拓扑

```mermaid
flowchart LR
  U["用户请求"] --> API["API Server"]
  API --> EC["EngineCore + Scheduler<br/>（Prefill 与 Decode 混在同一调度队列）"]
  EC --> W1["Worker rank0<br/>Target 61 层 + MTP mtp.0"]
  EC --> W2["Worker rank1 ... rankN<br/>TP/EP 并行"]
  W1 --- KVP[("统一 KV 池<br/>每 rank 各自持有本 rank 分片")]
  W2 --- KVP
```

混布下"Prefill 批"与"Decode 批"只是**同一个调度器在不同时刻编出来的批**，MTP 的调用路径完全相同——区别只在 `propose()` 内部走 prefill 分支还是 decode 分支。

### 3.2 一次请求的生命周期：阶段 A → B1 → B2

```mermaid
flowchart TD
  subgraph P1["阶段 A：prefill（可能 chunked）"]
    A1["schedule：无草稿<br/>num_scheduled_tokens = 本块长度"] --> A2["execute_model：目标前向<br/>算 prompt 的 KV 与 hidden"]
    A2 --> A3["sample_tokens：普通 Sampler<br/>只在每请求末位采 1 个 token"]
    A3 --> A4["propose → _prefill（draft prefill）<br/>① 用 target 的 slot_mapping 把 MTP 层 KV 写满 prompt<br/>② 每请求末位 argmax 出 D[:,0]<br/>③ K>1 时继续跑 decode 圈补 D[:,1..K-1]"]
    A4 --> A5{"is_prefill_chunk？"}
    A5 -->|"还有下一块"| A6["草稿丢弃<br/>（MTP KV 照写）"]
    A5 -->|"最后一块"| A7["草稿写回<br/>request.spec_token_ids = D(0)"]
  end
  subgraph P2["阶段 B1：首个 decode 步"]
    B1["schedule：装车 D(0)，num_scheduled_tokens = 1+K"] --> B2["execute_model：验证 K 个草稿 + 1 个锚点"]
    B2 --> B3["rejection sampling：接受前缀 + bonus"]
    B3 --> B4["propose → decode 圈<br/>产出 D(1)"]
  end
  subgraph P3["阶段 B2：稳态 decode"]
    C1["每步：消费 D(t-1) → 验证 → 生产 D(t)"] --> C1
  end
  A7 --> B1
  B4 --> C1
```

### 3.3 三个阶段的台账（阶段 A / B1 / B2）

| 阶段 | 调度产出 | 目标前向 | 验证采样 | 草稿前向 | 结算与草稿归属 |
|------|----------|----------|----------|----------|----------------|
| **A. prefill（非末块）** | `scheduled_spec_decode_tokens = {}`；`num_scheduled_tokens[rid] = 块长` | 入 `(T,)` token；出 `hidden (T,H)` + 副作用 `_mtp_hidden_buffer (T,4H)` | 普通 `Sampler`，`B` 行 logits → `B` 个 token（未完成块的额外位丢弃） | `_prefill` 写 MTP 层 KV；末位 argmax 出 `D[:,0]` | `is_prefill_chunk=True` → **草稿丢弃**（`scheduler.py:2560-2564`）；MTP KV 保留 |
| **A'. prefill（末块）** | 同上 | 同上 | 同上，产出**首个输出 token** | 同上（K>1 继续补圈） | `is_prefill_chunk` 翻 False → **草稿写回** `request.spec_token_ids = D(0)`（`scheduler.py:2567-2569`） |
| **B1. 首个 decode** | 装车 `D(0)`；`num_scheduled_tokens = 1+K`（新请求若走 `pad_spec_decode` 则是 `[-1]*K`） | 入 `[A(0)] + D(0)`，共 `1+K` | 拒绝采样：`K+1` 行 logits → 接受前缀 + bonus → `1~(1+K)` 个 token | decode 圈 → `D(1)` | 正常结算；草稿写回（同步）或留 worker（异步） |
| **B2. 稳态 decode** | 装车 `D(t-1)` | 入 `[A(t-1)] + D(t-1)` | 同上 | 产出 `D(t)` | 同上 |

**KV 与隐态的交接（混布下最容易被忽略的两条）**：

1. **MTP 层的 prompt KV 并不缺**——它正是在阶段 A 的 `_prefill` 里写的。draft prefill 复用 target 的 `attn_metadata` 与 `slot_mappings`（`upstream_td.py:282-293` 注释明说 "identical batch shape and KV cache layout"），所以 MTP 层 KV 与 target 层 KV 在**同一批 slot** 上被同时写入。
2. **MTP 消费的是"压缩前"的 4 流残差**：主模型 forward 末尾先 `_mtp_hidden_buffer[:T].copy_(hidden_states.flatten(1))`（`model.py:1039-1041`），**再**做 `hc_head` + `norm` 得到采样用的 `(T,H)`。两条路径彻底解耦。

### 3.4 状态机：`spec_token_ids` 与 `num_computed_tokens`

```mermaid
stateDiagram-v2
  [*] --> WAITING: 请求入队
  WAITING --> PREFILL: schedule 编入 prefill 批
  PREFILL --> PREFILL: chunk 未完（草稿丢弃）
  PREFILL --> DECODE_FIRST: 末块完成，spec_token_ids = D(0)
  DECODE_FIRST --> DECODE_STEADY: 首次验证完成
  DECODE_STEADY --> DECODE_STEADY: 每步 D(t-1) → 验证 → D(t)
  DECODE_STEADY --> [*]: 命中停止条件
  note right of PREFILL
    is_prefill_chunk=True
    request.spec_token_ids 被清空
  end note
  note right of DECODE_FIRST
    num_scheduled_tokens = 1+K
    num_computed_tokens 按接受数推进
  end note
```

对应的三个"账"：

| 字段 | 谁改 | 何时改 | 作用 |
|------|------|--------|------|
| `request.spec_token_ids` | `schedule` 装车后清空（`scheduler.py:876`）、`update_draft_token_ids` 写回（`:2567-2569`）、`AsyncScheduler` 挂 `-1`（`:50`） | 每步 | 下一步要验证的草稿 |
| `request.num_computed_tokens` | `_update_after_schedule` 乐观推进、`update_from_output` 按 `num_rejected` 回退（`:2126-2128`） | 每步 | KV 里"已算到哪" |
| `request.num_output_placeholders` | 仅异步：预加/回冲/拒滚/抢占清零 | 每步 | 在途占位余额 |

### 3.5 一次 decode step 的完整调用栈（MRv2，混布）

```text
EngineCore.run_busy_loop                                   core.py:1546
└─ _process_engine_step                                    core.py:1603
   ├─ step_fn() = step_with_batch_queue（有队列时）          core.py:242-245
   │  ├─ Scheduler.schedule()                              scheduler.py:591
   │  │   ├─ 装车 request.spec_token_ids → scheduled_spec_decode_tokens  :860-876
   │  │   └─ 新 decode 请求 pad [-1]*K                     :1371-1375
   │  ├─ model_executor.execute_model(..., non_block=True) core.py:727
   │  └─ model_executor.sample_tokens(..., non_block=True) core.py:743
   │
   ├─ [Worker] NPUModelRunnerV2.execute_model              v2/model_runner.py:706
   │  └─ super().execute_model()                           gpu/mr.py:1719
   │     ├─ 组 batch / attn metadata / 一遍前向
   │     └─ 暂存 ExecuteModelState，返回 None               gpu/mr.py:2063-2084
   │
   ├─ [Worker] NPUModelRunnerV2.sample_tokens              v2/model_runner.py:408
   │  ├─ _restore_replicated_draft_target_states()（PCP 复制草稿时）  :365-405
   │  └─ super().sample_tokens()                           gpu/mr.py:2088
   │     ├─ sample() → RejectionSampler                    v2/model_runner.py:1193-1250
   │     ├─ get_drafter_hidden_states(model, hidden)       gpu/spec_decode/utils.py:16-32
   │     │   └─ model.get_mtp_target_hidden_states()       model.py:1180-1184
   │     └─ speculator.propose(...)                        gpu/mr.py:2239
   │         └─ AscendMTPSpeculator → AscendTargetDependentARSpeculator.propose
   │             └─ td_speculator.py:338 → upstream_td.py:165
   │                 ├─ prepare_prefill_inputs（target token 右移）  upstream_td.py:226-236
   │                 ├─ _prefill（写 MTP KV + 出 D[:,0]）           upstream_td.py:432-478
   │                 ├─ prepare_decode_inputs                     upstream_td.py:307-316
   │                 └─ _multi_step_decode（K-1 圈）               upstream_td.py:480-530
   │
   └─ [EngineCore] 队列满 → 结算
      ├─ scheduler.update_from_output()                    core.py:783 → scheduler.py:2026
      │   ├─ 接受/拒绝结算 + num_computed_tokens 回退         :2113-2128
      │   └─ _update_request_with_output（异步回冲占位）      async_scheduler.py:59-78
      └─ post_step()（异步下跳过草稿回写）                    core.py:689-696
```

### 3.6 真实启动配置（混布 MTP）

来自 DSV4-Pro 官方教程（A2 机型，`DeepSeek-V4-Pro-w4a8-mtp`，DP4/TP8）：

```bash
vllm serve /root/.cache/modelscope/hub/models/vllm-ascend/DeepSeek-V4-Pro-w4a8-mtp \
  --data-parallel-size 4 --data-parallel-size-local 1 \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --max-model-len 135000 --max-num-batched-tokens 4096 --max-num-seqs 16 \
  --block-size 128 --no-enable-prefix-caching \
  --quantization ascend \
  --speculative-config '{"num_speculative_tokens": 1, "method": "mtp", "enforce_eager": true}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
```

| 参数 | 为什么这么配 |
|------|--------------|
| `num_speculative_tokens=1` | MTP 只有 1 层权重，K 越大同一层重复前向越多、边际接受率越低（上游 `config/speculative.py:1381-1385` 有明确告警）。K=1 时"1 草稿 + 1 验证"最稳 |
| `enforce_eager=true` | 该示例显式让 draft 路径走 eager，规避图捕获与草稿前向的耦合；`init_speculator` 收到后会复制一份 config 把 `compilation_config.mode` 设为 `NONE`（`spec_decode/__init__.py:39-42`），只影响 speculator 侧 |
| `cudagraph_mode=FULL_DECODE_ONLY` | decode 阶段整图重放；注意 K>1 时 capture size 必须是 `(K+1)` 的整数倍 |
| 不写 `--async-scheduling` | 默认已是异步（见 2.2 节）；写了等价于显式确认 |

### 3.7 混合批：同一批里既有 prefill 又有 decode

这是"混布"最本质的形态：开启 chunked prefill 后，调度器会在 token budget 内把**未完成的 prefill 块**与**decode 请求**编进同一批（`--max-num-batched-tokens` 越大越常见）。此时 target 的批形状是**混合的**（各请求 `query_len` 不等），MTP 的处理方式值得一提：

```mermaid
flowchart LR
  subgraph BATCH["一个混合批"]
    R1["请求 A（prefill 第 2 块）<br/>query_len = 1024，无草稿"]
    R2["请求 B（decode）<br/>query_len = 1+K，带草稿"]
  end
  R1 --> T["target 一次前向<br/>logits_indices 逐请求取位"]
  R2 --> T
  T --> P["propose：不区分批型，统一走 _prefill"]
  P --> P1["按 query_start_loc 逐请求右移<br/>prepare_prefill_inputs"]
  P1 --> P2["每请求末位采样 → D[:,0]<br/>（prefill 请求的 D 之后会被丢弃）"]
  P2 --> P3["K≥2：_multi_step_decode 按<br/>每请求 1 token 的统一形状递推"]
```

| 阶段 | 对 prefill 请求 | 对 decode 请求 |
|------|------------------|----------------|
| 调度 | 块长入 `num_scheduled_tokens`；**不补** `[-1]*K`（`pad_spec_decode` 要求 `not prefill_scheduled`，`scheduler.py:1131-1153`） | `num_scheduled_tokens = 1+K`，装车上一步草稿 |
| target 前向 | 只在本块 token 上算 KV/hidden | 在 `[A(t-1)] + D(t-1)` 上验证 |
| `propose` | 走 `_prefill`：写本块 MTP KV、末位采 `D[:,0]` | 同样走 `_prefill`（因为批是混合的），再进 K-1 圈 |
| 结算 | `is_prefill_chunk=True` → 草稿丢弃（MTP KV 保留） | 正常接受/拒绝结算 |

**为什么 MTP 侧不需要为混合批写特例**：`prepare_prefill_inputs` 本身就是**逐请求**按 `query_start_loc` 处理（`upstream_td.py:756-792`），右移与末位采样都只在自己的 query 段内进行；而 `_multi_step_decode` 用 `num_query_per_req=1` 的统一形状递推（`upstream_td.py:508-514`），所以混合批里 decode 请求的草稿链不会被 prefill 请求的 query 长度干扰。

> 成本也需要说明：混合批里 prefill 请求同样会跑完 K 圈 draft 递推，**这部分计算不产生有效 token**（其草稿最终被丢弃）。这是"用统一形状换图命中率"的必然折衷，也是为什么生产配置里 decode 侧通常会把 `--max-num-batched-tokens` 压到接近 `max-num-seqs × (1+K)`（见 4.7 的 D 侧 `60`）。

---

## 4. 场景二：PD 分离（Prefill / Decode 独立部署）端到端流程

> **定义**：P 节点只跑 prefill，D 节点只跑 decode，两者通过 KV 连接器（Mooncake 系列）搬运 KV。请求由代理（proxy）编排：先发 P，P 算完 KV 后由 D 拉取，再在 D 上流式解码。

### 4.1 部署拓扑

```mermaid
flowchart LR
  U["用户请求"] --> PX["PD Proxy<br/>① 发 P（max_tokens=1）<br/>② 拿到 kv_transfer_params<br/>③ 转发 D 并流式返回"]
  PX -->|"Prefill 请求"| P["P 池（kv_producer）<br/>Target 61 层 + MTP mtp.0<br/>只跑 prefill，K=1"]
  PX -->|"Decode 请求"| D["D 池（kv_consumer）<br/>Target 61 层 + MTP mtp.0<br/>只跑 decode，K≥1"]
  P -->|"KV：target 各层 + MTP 层 SWA<br/>（按 group / block 搬）"| D
  P --- KP[("P 侧 KV 池")]
  D --- KD[("D 侧 KV 池")]
```

混布与 PD 的**本质差别**不在 MTP 模型，而在**谁拥有哪个阶段的 KV**：

| 维度 | 混布 | PD 分离 |
|------|------|---------|
| prefill 与 decode | 同一实例、同一调度器 | 两个实例、两套调度器 |
| KV 生命周期 | 本地产生、本地消费 | P 产生 → 网络搬运 → D 消费 |
| MTP 层 KV | draft prefill 写、后续 decode 追加 | **P 写 prompt 段 → 搬运 → D 追加** |
| 首个 decode 步的草稿 | 末块 prefill 的 `propose` 产出，直接写回 | **P 的草稿被丢弃；D 自己从 0 开始产** |
| K 的取值约束 | 任意 | `mtp`：P=1、D≥1；`dspark`：P/D 必须相同 |

### 4.2 核心结论：P 节点**必须**也加载 drafter

这是 PD + MTP 最容易被误解的一点。直觉上"P 只做 prefill，不需要草稿"，但代码与文档都明确要求 P 侧开 MTP：

```text
docs/source/user_guide/feature_guide/speculative_decoding.md:33-36
  > For PD Separation deployment, num_speculative_tokens should be subject to:
  > 1. Hybrid Mamba models: equal on P and D.
  > 2. Other models: P nodes should be 1, D nodes >= 1.
```

```python
# vllm_ascend/distributed/kv_transfer/kv_p2p/sfa_pd_rd2h/dspark_context.py:49-57
def get_pd_dspark_aux_layer_ids(vllm_config: VllmConfig) -> tuple[int, ...]:
    """Resolve P-side DSpark context boundaries before model loading.

    The P worker must load the DSpark drafter so it can write draft KV locally
    before transferring those pages to D. ...
    """
```

**原因链**（三步，缺一不可）：

1. MTP 层有自己的 KV（`mtp.0.self_attn.swa_cache`），prompt 段的这份 KV **只能由 draft prefill 产生**；
2. 连接器把 MTP 层 KV 与 target 层 KV 一起搬（4.4 节），但**不会**在 D 端重算；
3. 所以如果 P 不开 drafter，D 端拿到的是"target KV 齐全、MTP KV 缺失"的不完整缓存——而代码里**没有**"D 端补算 draft prefill"的补充路径（连接器目录内无任何 `draft_prefill` / `recompute_draft` 回填逻辑）。

> P 侧 `K=1` 的含义：**只跑一圈 draft prefill 把 KV 写出来，不追求草稿产出**（草稿随后被丢弃，见 4.3）。`K=1` 是最小开销，不是"P 也需要草稿"。

### 4.3 P 端流程：写 KV 是目的，草稿是副产品

```mermaid
sequenceDiagram
  autonumber
  participant PX as Proxy
  participant P as P 节点 EngineCore
  participant PW as P Worker
  participant MTP as MTP 草稿
  participant D as D 节点

  PX->>P: 请求（max_tokens=1, do_remote_decode=True）
  P->>P: schedule：prefill 批，无 spec token
  P->>PW: execute_model + sample_tokens
  PW->>PW: 目标前向：算 prompt KV + hidden
  PW->>MTP: propose → _prefill（K=1 只跑这一步）
  MTP->>MTP: 用 target 的 slot_mapping 写满 MTP 层 prompt KV
  MTP-->>PW: D[:,0]（1 个草稿，随后被丢弃）
  PW-->>P: ModelRunnerOutput
  P->>P: update_from_output：请求已 finished（max_tokens=1）
  Note over P: request 被销毁 → update_draft_token_ids 里<br/>request is None or is_finished() → 草稿直接丢弃
  P->>P: scheduler 生成 kv_transfer_params<br/>（remote_block_ids / remote_host / last_token_id ...）
  P-->>PX: 返回 kv_transfer_params
  PX->>D: 转发请求 + kv_transfer_params
  D->>P: 按 block_ids 拉取 KV（含 MTP 层）
```

关键代码：

```python
# scheduler.py:2550-2569 —— 已结束的请求直接跳过，草稿自然丢弃
def update_draft_token_ids(self, draft_token_ids: DraftTokenIds) -> None:
    for req_id, spec_token_ids in zip(draft_token_ids.req_ids, draft_token_ids.draft_token_ids):
        request = self.requests.get(req_id)
        if request is None or request.is_finished():
            # The request may have been finished. Skip.
            continue
        if request.is_prefill_chunk:
            # Ignore draft tokens for prefill chunks.
            if request.spec_token_ids:
                request.spec_token_ids = []
            continue
        request.spec_token_ids = self.structured_output_manager.validate_tokens(request, spec_token_ids)
```

```python
# examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py:855-871
payload["kv_transfer_params"] = {"do_remote_decode": True, "do_remote_prefill": False, ...}
payload["stream"] = False
payload["max_tokens"] = 1
payload["min_tokens"] = 1
```

> **所以 P 端的 `propose()` 是"为了写 KV 而跑的草稿前向"**：`_prefill` 的 `_run_model` 会真正执行 MTP 层 forward（写 KV 是 forward 的副作用），采样出的 `D[:,0]` 只是顺带产物，随后随请求销毁。

### 4.4 KV 传输：MTP 层 KV 的传输路径

这是 PD 分离里最容易讲错的部分。先给结论表：

| 问题 | 结论 | 证据 |
|------|------|------|
| MTP 层 KV 传不传？ | **传** | `mtp_connector.py:1305-1320`、`:2402-2426` |
| 传几份？ | `method="mtp"` 时按 **1 个** draft 层算（"all MTP layer use the same kv cache layer"） | `mtp_connector.py:561-565` |
| 有没有"只传 target 层"的开关？ | **没有**；过滤粒度是 **group**（`enable_kv_transfer`）和 **block**（`_get_transfer_block_ids`），layer 只重编号 | 全仓 `enable_kv_transfer` 在 Ascend 侧 0 处赋值 |
| draft token 多申请的尾部 block 传不传？ | **不传**，显式丢弃（"dropping MTP extra blocks"） | `mtp_connector.py:1840-1847` |
| P/D 的 K 不一样会不会对不上？ | 不会：连接器为 MTP 预留了一整块 metadata plane | `mtp_connector.py:544-547` |

#### 4.4.1 MTP 层 KV 属于哪个 group

DSV4 的 KV 分组是 Ascend 专用打包逻辑（`patch_kv_cache_utils.py:272-305`）：

```python
# vllm_ascend/patch/platform/patch_kv_cache_utils.py:272-303
def group_and_unify_kv_cache_specs(kv_cache_spec):
    """Group the KV cache specs and unify each group into one UniformTypeKVCacheSpecs.
    Currently, this is only used for DeepseekV4."""
    if not any(isinstance(spec, SlidingWindowMLASpec) for spec in kv_cache_spec.values()):
        return None
    logical_block_specs = defaultdict(dict)      # MLA（c4 / c128）按 block_size 分桶
    grouped_swa_mla_specs = defaultdict(dict)    # SWA 类按 block_size 分桶
    for name, spec in kv_cache_spec.items():
        if isinstance(spec, SlidingWindowMLASpec):
            grouped_swa_mla_specs[spec.block_size][name] = spec
        elif isinstance(spec, MLAAttentionSpec):
            logical_block_specs[spec.block_size][name] = spec
    ...
    return [*mla_uniform_specs, *swa_uniform_specs]
```

MTP 层的唯一 KV 是 `mtp.0.self_attn.swa_cache`（`AscendSlidingWindowMLASpec`，`model.py:121-157`），因此它与主模型 61 层的 SWA 缓存**同桶**，再按 `num_layer_tuples` 轮转切成若干子 group。物理布局上 MTP 层被单独摘出来放在 tuple 末尾：

```python
# patch_kv_cache_utils.py:538-559
for name in group.layer_names:
    if "mtp" not in name:
        b[specs[name].page_size_bytes].append(name)
    else:
        mtp_layer_names.append(name)
        mtp_page_size = specs[name].page_size_bytes
...
num_layer_tuples = max(len(layers) for b in bucketed for layers in b.values()) + len(mtp_layer_names)
```

```python
# patch_kv_cache_utils.py:611-624
# MTP layers receive trailing tuple slots.
normal_tuple_slots = num_tuple_slots - len(mtp_layer_names)
for index, layer_name in enumerate(mtp_layer_names):
    slot = normal_tuple_slots + index
    tensors.append(KVCacheTensor(
        size=backing_size, layers=[layer_name],
        offset=slot * tuple_stride + page_offsets[mtp_page_size],
        layer_stride=0, block_stride=mtp_page_size))
```

> 注意 `layer_stride=0`：普通层是 `layer_stride=tuple_stride`，MTP 层为 0，意味着它**不参与 tuple 内的层间 stride 共享**，而是独占一段 `num_blocks × mtp_page_size` 的连续缓存，排在所有 tuple slot 之后。这与"MTP 只有 1 层、且是 SWA 滚动窗口"的语义吻合。

#### 4.4.2 连接器侧：重编号 + 只传一次 + 丢弃多余块

```python
# mtp_connector.py:2402-2426 —— 给 MTP/eagle 层分配 >= total_layers 的传输层号
index_cache_plane_base = self.total_layers * 2
next_mtp_layer_idx = self.total_layers
for kv_cache_group_id, group_spec in enumerate(self.kv_cache_config.kv_cache_groups):
    for layer_name in group_spec.layer_names:
        if "mtp" in layer_name or "eagle" in layer_name:
            layer_idx = next_mtp_layer_idx
            next_mtp_layer_idx += 1
```

```python
# mtp_connector.py:561-565
self.num_draft_layers = 0
if self.vllm_config.speculative_config is not None:
    if self.vllm_config.speculative_config.method == "mtp":
        # all MTP layer use the same kv cache layer, so only need to transfer once
        self.num_draft_layers = 1
```

```python
# mtp_connector.py:1840-1847
def _get_transfer_block_ids(self, block_ids: BlockIds, prompt_len: int) -> BlockIds:
    """Return blocks that contain prompt KV, dropping MTP extra blocks."""
```

```python
# mtp_connector.py:544-547
# Reserve one full metadata plane for MTP/Eagle layers so that the SFA
# plane is stable even when producer and consumer use different draft
# configurations.
self.index_cache_plane_base = metadata_target_layers * 2
```

#### 4.4.3 传输示意

```mermaid
flowchart TB
  subgraph P["P 端 KV 池"]
    direction LR
    G1["group0：c4 MLA（30 层）"]
    G2["group1：c128 MLA（31 层）"]
    G3["group2..：SWA 子组（61 主层 + mtp 归入同组）"]
    MTPK[("mtp.0.self_attn.swa_cache<br/>prompt 段，窗口 128")]
  end
  subgraph NET["Mooncake 传输"]
    direction TB
    B1["按 transfer_group_ids 取 group"]
    B2["MTP 层重编号为 total_layers"]
    B3["_get_transfer_block_ids 丢弃 draft 额外 block"]
  end
  subgraph D["D 端 KV 池"]
    G1D["group0 写入"]
    G2D["group1 写入"]
    G3D["SWA 子组写入（含 mtp）"]
  end
  G1 --> B1
  G2 --> B1
  G3 --> B2
  MTPK --> B2
  B1 --> G1D
  B1 --> G2D
  B2 --> B3
  B3 --> G3D
```

### 4.5 D 端流程：从"半截 KV"到稳态

D 端收到的 KV 覆盖 prompt 的 `[0, N)`，但**不能直接采样第 N 个 token**——它需要最后一个 prompt token 的 logits 才能采出第一个输出 token。因此调度器会把进度回退一格：

```python
# vllm/v1/core/sched/scheduler.py:3159-3172（_update_waiting_for_remote_kv 内）
if num_replay_tokens > 0:
    request.num_computed_tokens -= num_replay_tokens
elif request.num_computed_tokens == request.num_tokens:
    # 需要重算最后一个 prompt token 才能采样下一个
    request.num_computed_tokens = request.num_tokens - 1
```

于是 D 的首个 decode 步是"**1 个真实 token + K 个占位草稿**"：

```mermaid
sequenceDiagram
  autonumber
  participant D as D EngineCore
  participant W as D Worker
  participant KV as 本地 KV 池
  participant MTP as MTP 草稿

  D->>KV: 等待 P 的 KV 拉取完成
  D->>D: num_computed_tokens = N-1
  D->>D: schedule：num_scheduled_tokens = 1<br/>pad_spec_decode → scheduled_spec_decode_tokens = [-1]*K
  D->>W: execute_model + sample_tokens
  W->>KV: 读 prompt KV，补算第 N-1 个 token 的 target KV 与 MTP KV
  W->>W: 采样得到 A(0)
  W->>W: 拒绝采样：K 个占位草稿全部被拒 → 本步只产出 1 个 token
  W->>MTP: propose → 产出 D(1)（真实的 K 个草稿）
  MTP-->>W: D(1)
  W->>W: 写入 req_states.draft_tokens
  Note over D: 下一步开始，D 进入与混布完全相同的稳态
```

> **worker 侧一个细节**：调度器发下来的 `-1` 只是**形状占位**，v2 的 `combine_sampled_and_draft_tokens` 读的是 `req_states.draft_tokens`（`gpu/input_batch.py:452-463`），而新请求的该槽位在 `RequestState.add_request` 里被清零（`vllm/v1/worker/gpu/states.py:117`）。也就是说首步实际送进 target 的是 K 个 **0 号 token** 的"假草稿"；无论 0 还是 -1，它们都会在拒绝采样里被判为拒绝（贪心路径下只有与 target argmax 相同才会被接受），**本步恒定只产出 1 个真实 token**。这正是"PD 下 D 的首步没有免费加速"的原因。

### 4.6 混布 vs PD：12 项对照

| # | 维度 | 混布 | PD 分离 |
|---|------|------|---------|
| 1 | 实例数 | 1 | ≥2（P 池 + D 池） |
| 2 | 调度器 | 1 个，prefill/decode 混排 | 2 个，各管一段 |
| 3 | P 侧是否加载 drafter | 是（同一实例） | **是**（为写 MTP KV） |
| 4 | P 侧 K | 任意（通常 1） | **必须 1**（`mtp`） |
| 5 | D 侧 K | 同左 | ≥1，可与 P 不同 |
| 6 | 首个 decode 步草稿 | 末块 prefill 产出、直接写回 | **P 的产出被丢弃；D 自己产** |
| 7 | 首个 decode 步有效 token | `1~(1+K)` | 恒 **1** |
| 8 | MTP 层 prompt KV | draft prefill 本地写 | P 写 → 网络搬 → D 用 |
| 9 | KV 连接器 | 无 | `MooncakeConnectorV2` / `MooncakeHybridConnector` / `MooncakeLayerwiseConnector` / `MooncakeD2RHConnectorV1` 等 |
| 10 | 异步调度 | 默认开（MRv2） | D 侧默认开；P 侧通常 `--enforce-eager`，异步收益小 |
| 11 | 图捕获 | P/D 同一实例，`FULL_DECODE_ONLY` | P 常 `enforce_eager`，D 用 `FULL_DECODE_ONLY` |
| 12 | 计费口径 | 无 | P 请求 `max_tokens=1`，TTFT/TPOT 由 proxy 汇总 |

### 4.7 真实启动配置（DSV4 + MTP 的 PD）

以下取自 e2e 配置 `tests/e2e/cases/models/configs/DeepSeek/DeepSeek-V4-Pro-w4a8-PD-no-prefix.yaml`（P=2 节点，D=2 节点，DP2/TP16）：

```bash
# ---------- P 节点（node 0/1）：kv_producer ----------
--data-parallel-size 2 --data-parallel-rank ${DP_RANK} \
--data-parallel-address ${DP_ADDRESS} --data-parallel-rpc-port ${DP_RPC_PORT} \
--tensor-parallel-size 16 --enable-expert-parallel \
--max-model-len 1048576 --max-num-batched-tokens 2048 --max-num-seqs 16 \
--block-size 128 --attention_config.indexer_kv_dtype int8 \
--enforce-eager \
--speculative-config '{"num_speculative_tokens": 1,"method": "mtp","enforce_eager": true}' \
--kv-transfer-config '{
   "kv_connector": "MooncakeHybridConnector",
   "kv_role": "kv_producer",
   "kv_port": "30100",
   "engine_id": "1",
   "kv_connector_extra_config": {
     "prefill": {"dp_size": 2, "tp_size": 16},
     "decode":  {"dp_size": 2, "tp_size": 16}
   }}'

# ---------- D 节点（node 2/3）：kv_consumer ----------
--data-parallel-size 2 --data-parallel-rank ${DP_RANK} \
--data-parallel-address ${DP_ADDRESS} --data-parallel-rpc-port ${DP_RPC_PORT} \
--tensor-parallel-size 16 --enable-expert-parallel \
--max-model-len 1048576 --max-num-batched-tokens 60 --max-num-seqs 60 \
--async-scheduling --block-size 128 --attention_config.indexer_kv_dtype int8 \
--no-enable-prefix-caching \
--speculative-config '{"num_speculative_tokens": 1,"method": "mtp","enforce_eager": true}' \
--compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
--kv-transfer-config '{
   "kv_connector": "MooncakeHybridConnector",
   "kv_role": "kv_consumer",
   "kv_port": "30800",
   "engine_id": "8",
   "kv_connector_extra_config": {
     "prefill": {"dp_size": 2, "tp_size": 16},
     "decode":  {"dp_size": 2, "tp_size": 16}
   }}'
```

参数解读（与 MTP 直接相关的部分）：

| 参数 | P 侧 | D 侧 | 原因 |
|------|------|------|------|
| `num_speculative_tokens` | 1 | 1（可调大） | P 只需写 MTP KV；D 的 K 才决定加速比。文档明确"其它模型 P=1、D≥1" |
| `enforce_eager` / `speculative-config.enforce_eager` | 都开 | `speculative-config` 里开、但整体用 FULL graph | P 侧只跑一次 prefill，图捕获收益低于启动成本；D 侧 decode 步数多，必须整图 |
| `max-num-batched-tokens` | 2048 | **60** | D 侧 `max_num_seqs=60`、K=1 → 每步 `60×(1+1)=120` 需求，但 decode 批按统一形状走，60 是保守值 |
| `attention_config.indexer_kv_dtype` | int8 | int8 | 两侧必须一致，否则 KV 页格式对不上 |
| `kv_connector_extra_config` | `prefill/decode` 拓扑 | 同左 | 两侧必须声明对称拓扑，供连接器算 block 映射 |

### 4.8 PD 下的四类常见故障

| 现象 | 根因 | 处置 |
|------|------|------|
| D 端首个 decode 步报 `MTP KV 越界` / 读到脏数据 | P 侧没开 drafter（K=0 或 `method` 不一致），MTP 层 prompt KV 没写 | P/D 必须用同一 `method`；P 侧 K≥1 |
| P/D 的 K 不同导致形状异常 | 用了 `dspark`（要求两侧同值），误配成 P=1/D=3 | `dspark` 两侧同值；`mtp` 才允许 P=1/D≥1 |
| D 端 TTFT 比预期高很多 | 首步 1 个 token + K 个占位草稿全部被拒，本步无加速；属于预期行为 | 不要用首步数据评估 MTP 收益 |
| `kv_port` 冲突 | P/D 与多实例共用端口 | 按教程的端口段分配（`pd_disaggregation_mooncake_multi_node.md` 有端口表） |

---

## 5. 逐模块源码精读

> 本章按"调度 → Runner → 草稿管线 → 模型 → 验证 → KV → 权重 → 回退路径"的顺序展开，每个小节只回答一个问题：**这段代码在 MTP 链路里承担什么职责、为什么必须这么写**。

### 5.1 调度层：`Scheduler.schedule` 的三个 spec 分支

**入口**：`scheduler.py:591`（`schedule()`），与 MTP 相关的只有三处：

#### 5.1.1 装车：把上一步的草稿塞进本步

```python
# scheduler.py:860-876
if request.spec_token_ids:
    num_scheduled_spec_tokens = (
        num_new_tokens
        + request.num_computed_tokens
        - request.num_tokens
        - request.num_output_placeholders      # 扣掉在途占位，避免重复计
    )
    if num_scheduled_spec_tokens > 0:
        spec_token_ids = request.spec_token_ids
        if len(spec_token_ids) > num_scheduled_spec_tokens:
            spec_token_ids = spec_token_ids[:num_scheduled_spec_tokens]
        scheduled_spec_decode_tokens[request.request_id] = spec_token_ids
    # New spec tokens will be set in `update_draft_token_ids` before the next step.
    request.spec_token_ids = []
```

**要点**：`spec_token_ids` 是"上一步写回的草稿"，装车后**立刻清空**——本步消费完就不再持有。异步下这个列表就是 `AsyncScheduler` 挂的 `[-1]*K` 共享对象，所以 `:870-872` 必须切片拷贝（否则多个请求共享同一个 list）。

#### 5.1.2 补齐：新 decode 请求撑到 `1+K`

```python
# scheduler.py:1131-1153
if (
    (self.num_spec_tokens > 0 and self.dynamic_sd_lookup is None)
    and self.num_sampled_tokens_per_step > 0
    and num_new_tokens == 1                 # 只补"首步 decode"
    and not prefill_scheduled                # prefill 批不补
    and (scheduled_running_reqs or num_computed_tokens > 0)
):
    padded_num_tokens = 1 + self.num_spec_tokens
    if num_computed_tokens + padded_num_tokens + self.num_sampled_tokens_per_step <= self.max_model_len:
        if padded_num_tokens > request_token_budget:
            break                            # 预算不够就宁可不排，也不排非统一形状
        num_new_tokens = padded_num_tokens
        pad_spec_decode = True
```

```python
# scheduler.py:1371-1375
if pad_spec_decode:
    assert num_new_tokens == 1 + self.num_spec_tokens
    scheduled_spec_decode_tokens[request_id] = [-1] * self.num_spec_tokens
```

**要点**：这条只作用于"**本步新准入/首个 decode 步**"的请求，目的是让批形状统一为 `1+K` 以命中 FULL graph。它**不是异步专属**，同步路径同样走。

#### 5.1.3 结算：接受/拒绝的账本

```python
# scheduler.py:2113-2128（已引用，见 2.4.1）
```

`update_from_output` 之后还会调 `update_draft_token_ids`（同步）或 `update_draft_token_ids_in_output`（异步+结构化输出）：

```python
# scheduler.py:2586-2606（in_output 版：就地改 SchedulerOutput，非法项补 -1）
placeholder_spec_tokens = sched_spec_tokens.get(req_id)
orig_num_spec_tokens = len(placeholder_spec_tokens)
del spec_token_ids[orig_num_spec_tokens:]          # 裁到本步实际调度数
spec_token_ids = self.structured_output_manager.validate_tokens(request, spec_token_ids)
num_invalid_tokens = orig_num_spec_tokens - len(spec_token_ids)
if num_invalid_tokens:
    spec_token_ids.extend([-1] * num_invalid_tokens)
    sched_spec_tokens[req_id] = spec_token_ids
```

### 5.2 Runner 层（MRv2）：两段式 RPC 与草稿落地

#### 5.2.1 `execute_model` 为什么返回 `None`

```python
# gpu/mr.py:2063-2084（节选）
self.execute_model_state = ExecuteModelState(
    input_batch=input_batch, attn_metadata=attn_metadata,
    slot_mappings_by_layer=slot_mappings_by_layer,
    hidden_states=hidden_states, aux_hidden_states=aux_hidden_states,
    dp_sync_state=dp_sync_state, finished_req_ids=finished_req_ids,
    ec_connector_output=ec_connector_output, cudagraph_stats=cudagraph_stats,
    num_spec_tokens_to_schedule=scheduler_output.num_spec_tokens_to_schedule,
)
if not self.is_last_pp_rank:
    return self.pp_handler.relay_aux_hidden_states(...)
return None
```

返回 `None` 是"前向已就绪、可以采样"的信号，也正是 `core.py:674-676` 的 `if model_output is None: sample_tokens(...)` 的由来。

#### 5.2.2 `sample_tokens`：采样 → 算草稿 → 落 GPU 缓冲

```python
# gpu/mr.py:2225-2257（节选）
if self.speculator is not None:
    if isinstance(self.speculator, DraftModelSpeculator):
        self.speculator.observe_verification(input_batch.idx_mapping, num_sampled, num_rejected)
    spec_hidden_states = get_drafter_hidden_states(self.model, draft_hidden_states)
    with use_workspace_lane(self._draft_workspace_lane):
        draft_tokens = self.speculator.propose(
            input_batch, attn_metadata, slot_mappings_by_layer,
            spec_hidden_states, aux_hidden_states,
            num_sampled, num_rejected,
            self.req_states.last_sampled_tokens,
            self.req_states.next_prefill_tokens,
            self.sampler.sampling_states.temperature.gpu,
            self.sampler.sampling_states.seeds.gpu,
            num_speculative_tokens=num_spec_tokens,
            dp_sync_state=dp_sync_state, mm_inputs=mm_inputs,
        )
    if num_spec_tokens < self.num_speculative_steps:
        draft_tokens[:, num_spec_tokens:] = -1      # 动态 K 时多出的列置 -1
    self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
```

**三个细节**：

1. `use_workspace_lane(self._draft_workspace_lane)`：草稿前向走**独立 workspace lane**，与 target 的 workspace 隔离，避免显存峰值叠加。
2. `draft_tokens[:, num_spec_tokens:] = -1`：动态推测解码（dynamic SD）下本步 K 可能小于上限，多出的列填 `-1`，下一步拒绝采样会跳过。
3. `req_states.draft_tokens[idx_mapping] = draft_tokens`：**按请求槽位散射写入**，这是草稿唯一的"落地"动作。

#### 5.2.3 下一步怎么消费：`combine_sampled_and_draft_tokens`

```python
# gpu/input_batch.py:452-463（Triton kernel 片段）
if num_draft_tokens > 0:
    mask = block < num_draft_tokens
    draft_tokens = tl.load(draft_tokens_ptr + req_state_idx * draft_tokens_stride + block, mask=mask, other=0)
    tl.store(input_ids_ptr + query_end - num_draft_tokens + block, draft_tokens, mask=mask)
```

即：把 `D(t)` 写到 `query_end - num_draft_tokens` 起的槽位，前面那个槽位放上一步采出的 `A(t)`。于是 target 的输入天然是 `[A(t)] + D(t)`。

#### 5.2.4 Ascend 侧的两个覆写

```python
# v2/model_runner.py:407-445（sample_tokens 的 Ascend 包装）
@runtime_guard_sample_tokens
def sample_tokens(self, grammar_output):
    ...
    if pcp_manager is not None and isinstance(pcp_manager, AscendPCPManager):
        pcp_manager._sampling_hidden_restored = False
    self._restore_replicated_draft_target_states()      # PCP 复制草稿的隐态还原
    output = super().sample_tokens(grammar_output)
    self._finalize_dump_data()
    return output
```

```python
# v2/model_runner.py:237-241（speculator 只在最后一个 PP stage 创建）
self.speculator: Any = None
if self.speculative_config is not None and self.is_last_pp_rank:
    self.speculator = init_speculator(self.vllm_config, self.device, self.req_states)
    self.speculator.update_stream = self.update_stream
```

### 5.3 草稿管线：`AscendMTPSpeculator` 的完整继承与调用

#### 5.3.1 继承关系（MRO）

```text
AscendMTPSpeculator                       v2/spec_decode/mtp/speculator.py:20
└─ AscendTargetDependentARSpeculator      td_speculator.py:75
   ├─ LmheadTPDraftSamplingMixin          lmhead_tp_utils.py:12   （LM head TP 的草稿采样）
   └─ MTPSpeculator                       vllm/v1/worker/gpu/spec_decode/mtp/speculator.py:12
      └─ TargetDependentARSpeculator      upstream_td.py:26
         └─ DraftModelSpeculator          spec_decode/speculator.py:105
            └─ BaseSpeculator             spec_decode/speculator.py:60
```

**`AscendMTPSpeculator` 本身是空壳**（`pass`），MTP 专属逻辑全在基类的四个钩子里（`vllm/.../mtp/speculator.py:38-59`）：`on_prefill_begin/end`、`on_multi_step_decode_begin/end`，用于 `index_share_for_mtp_iteration` 场景下切换 top-k 复用。**真正的 `propose()` 实现在 `upstream_td.py:165`**——去 `mtp/speculator.py` 里找 propose 是找不到的。

#### 5.3.2 选择逻辑

```python
# vllm_ascend/worker/v2/spec_decode/__init__.py:39-42, 86-91
if speculative_config.enforce_eager:
    vllm_config = copy.copy(vllm_config)
    vllm_config.compilation_config = copy.copy(vllm_config.compilation_config)
    vllm_config.compilation_config.mode = CompilationMode.NONE
...
if speculative_config.method == "mtp" and not speculative_config.use_step3p5_mtp():
    from vllm_ascend.worker.v2.spec_decode.mtp.speculator import AscendMTPSpeculator
    return AscendMTPSpeculator(vllm_config, device)
```

> `enforce_eager` 在这里的语义是"**把整条 draft 路径降级为 eager**"，不只是跳过图捕获。

#### 5.3.3 Ascend 构造期的 7 项特化

```python
# td_speculator.py:90-135（节选）
def __init__(self, vllm_config, device):
    vllm_config, self.replicated_pcp = prepare_replicated_pcp_config(vllm_config)  # ① PCP 改写
    super().__init__(vllm_config, device)
    self._lmhead_tp_validate_draft_sampling()                                     # ② LM head TP 校验
    self.attn_architecture = None
    self.attn_backend = None
    self.draft_vllm_config = self._create_draft_vllm_config()                     # ③ draft 专用 config
    self._init_dcp()                                                              # ④ DCP 管理器
    del self.input_buffers
    self.input_buffers = AscendInputBuffers(...)                                  # ⑤ 换 Ascend 缓冲
    if cudagraph_mode.decode_mode() == CUDAGraphMode.FULL:
        self.input_buffers.draft_seq_lens_cpus = [...]                            # ⑥ 逐圈 CPU seq_lens
    self.input_batch = None
    self.pcp_manager = None
    self._sparse_kv_offload_metadata = SparseKVOffloadMetadata(...)               # ⑦ 稀疏 KV offload
```

#### 5.3.4 `propose()` 的 12 个阶段

Ascend 的 `propose` 只做"上下文注入 + 转调"（`td_speculator.py:338-393`），真正的阶段划分在上游：

```python
# td_speculator.py:363-374（Ascend 侧只做三件事）
self.input_batch = input_batch
self._eplb_dummy_run = dummy_run
sync_state = None if self.replicated_pcp else dp_sync_state
with (
    disable_target_pcp_for_replicated_draft(self),   # PCP 草稿不进 target 切分
    build_attn_metadata_wrapper(),                    # 换成 Ascend metadata builder
    torch_gather_wrapper(),                          # 规避 CANN gather 污染 positions
):
    return super().propose(...)
```

| # | 阶段 | 函数 / 行号 |
|---|------|-------------|
| 1 | 选 draft 输入 hidden（aux 拼接 or last） | `upstream_td.py:210-216` |
| 2 | 拷贝采样参数与 `idx_mapping` | `_copy_request_inputs` :217-223 / :518-545 |
| 3 | 构造 draft 输入（**target token 右移一位**） | `prepare_prefill_inputs` :226-236 / :756-792 |
| 4 | PCP 复制草稿的批改写（Ascend 为空实现） | :238-245 |
| 5 | hidden 拷进持久缓冲 | :246 |
| 6 | draft prefill 图档 + DP 同步 | :250-272 |
| 7 | **draft prefill：写 MTP KV + 出 `D[:,0]`** | `_prefill` :285-293 或 `run_fullgraph` :277-280 |
| 8 | 单步投机早退（K≤1） | :296-299 |
| 9 | decode 输入准备（token→input_ids、seq_lens 去拒绝、position+1） | `prepare_decode_inputs` :307-316 |
| 10 | decode 图档 + DP 同步 | :318-345 |
| 11 | **逐圈生成剩余 K-1 个草稿** | `_multi_step_decode` :354-361 |
| 12 | 返回 `draft_tokens[:num_reqs]` | :364 |

#### 5.3.5 `_prefill`：一次前向同时完成"填 KV"和"出第一个草稿"

```python
# upstream_td.py:432-478（节选）
last_token_indices = self.last_token_indices[:num_reqs]
positions = self.input_buffers.positions[last_token_indices]
# 位置 P 的隐态 + P+1 的 token，用于起草 P+2 的 token；采样以 P+1 为 key
sample_src_positions = positions + 1
idx_mapping = self.idx_mapping[:num_reqs]

last_hidden_states, hidden_states = self._run_model(
    num_tokens, attn_metadata, slot_mappings,
    num_tokens_across_dp=num_tokens_across_dp,
    cudagraph_runtime_mode=cudagraph_runtime_mode, mm_inputs=mm_inputs)
...
sample_hidden_states = last_hidden_states[last_token_indices]
self.draft_tokens[:num_reqs, 0] = self.sample_draft(
    sample_hidden_states, sample_src_positions, idx_mapping,
    self.temperature, self.seeds, self.current_draft_step, self.draft_logits)
if last_hidden_states is hidden_states:
    self.hidden_states[:num_reqs] = sample_hidden_states
else:
    self.hidden_states[:num_reqs] = hidden_states[last_token_indices]
self.input_buffers.positions[:num_reqs] = positions
self.sample_src_positions[:num_reqs] = sample_src_positions
```

**为什么它"顺便"把 KV 写满了**：`_run_model` 把 target 的 `slot_mappings` 原样传下去（`upstream_td.py:282-293` 的注释：批形状与 KV 布局完全一致），draft 层的 attention 就会按这批 slot 写入自己的 KV。**这是 MTP 写 prompt 段 KV 的唯一入口**（chunked prefill 下每个块各写自己那一段，拼起来就是完整 prompt KV）。

**Ascend 覆写**只做两件事（`td_speculator.py:567-614`）：PCP 场景重建 draft metadata；把 `attn_metadata` **过滤成只含 draft 层**（target 的 metadata 里可能有 GDN 等 draft 没有的层）。

#### 5.3.6 逐圈 decode：`for step in range(1, K)`

```python
# upstream_td.py:495-530（节选）
for step in range(1, num_speculative_steps):
    if not skip_attn and (self.advance_draft_positions or step == 1):
        slot_mappings = self.block_tables.compute_slot_mappings(
            idx_mapping, query_start_loc, positions, batch_desc.num_tokens)
        slot_mappings_by_layer = build_slot_mappings_by_layer(slot_mappings, self.kv_cache_config)
        attn_metadata = self._build_uniform_attn_metadata(
            num_reqs=num_reqs, batch_desc=batch_desc, num_query_per_req=1,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound, step=step)
    self.current_draft_step.fill_(step)
    if batch_desc.cg_mode == CUDAGraphMode.FULL:
        self.decode_cudagraph_manager.run_fullgraph(batch_desc)
    else:
        self._generate_draft(...)
```

每圈的 `_generate_draft`（`upstream_td.py:622-670`）做三件事：forward → `sample_draft` → `update_draft_inputs`（把新草稿写进 `draft_tokens[req, step]`，并推进 `input_ids` / `hidden_states` / `position` / `seq_len`）。

Ascend 的覆写（`td_speculator.py:510-534`）在 `super()._generate_draft` 之后**再补一次** `_update_decode_attn_metadata(attn_metadata, 1, num_reqs)`，为下一圈的 FIA 算子刷新 `seq_lens_list` / `actual_seq_lengths_q`。

#### 5.3.7 采样策略：默认 argmax，但不是只有 argmax

```python
# vllm/v1/worker/gpu/spec_decode/speculator.py:439-475
def sample_draft(self, hidden_states, sample_src_positions, idx_mapping,
                 temperature, seeds, draft_step, draft_logits, spec_step_idx=0):
    if draft_logits is None and self.use_local_argmax_reduction:
        return self.get_draft_top_tokens(hidden_states, spec_step_idx)   # ① 本地 top-k 归约
    logits = self.compute_draft_logits(hidden_states, spec_step_idx)
    if draft_logits is not None:                                        # ② Gumbel（probabilistic）
        sampled = sampler(logits, idx_mapping, temperature, seeds, sample_src_positions, ...)
    else:
        sampled = logits.argmax(dim=-1)                                 # ③ 默认贪心
    self._maybe_predict_acceptance(logits, idx_mapping, draft_step)
    return sampled
```

DSV4 默认走 ③：`draft_logits=None`、`use_local_argmax_reduction=False`。

#### 5.3.8 ACL graph：两个图管理器，一图装下 K-1 圈

| 图 | `decode_query_len` | 捕获的 forward | 说明 |
|----|--------------------|----------------|------|
| draft prefill 图 | `K+1` | `self._prefill`（PCP 时 `super()._prefill`） | 每次 prefill 批重放 |
| draft decode 图 | `1` | **`self._multi_step_decode`** | **一张图包含全部 K-1 圈**，FULL 模式下只 `run_fullgraph` 一次 |

```python
# td_speculator.py:536-565（FULL 模式一次重放，PIECEWISE/NONE 才逐圈）
if batch_desc.cg_mode == CUDAGraphMode.FULL:
    assert self.decode_cudagraph_manager is not None
    self.decode_cudagraph_manager.run_fullgraph(batch_desc)
    return
super()._multi_step_decode(...)
```

重放前要先刷新图内注意力参数（Ascend 特有）：

```python
# v2/spec_decode/target_dependent_ar/aclgraph.py:140-216（节选）
def run_fullgraph(self, desc):
    draft_attn_metadatas = self.speculator.build_draft_attn_metadatas(
        desc.num_reqs, desc.num_tokens, self.is_draft_model_prefill)
    if use_updatable_graph(attn_backend):
        return self._updatable_graph_replay(desc, draft_attn_metadatas)
    return self._graph_replay(desc, attn_backend, num_tokens, draft_vllm_config, draft_attn_metadatas)
```

### 5.4 模型层：`DeepSeekV4MTP` 结构与数据流

#### 5.4.1 模块层级

```text
DeepSeekV4MTP (mtp.py:240, @support_torch_compile, SupportsPP, DeepseekV2MixtureOfExperts)
└─ model: DeepSeekMultiTokenPredictor (mtp.py:179)
   ├─ embed_tokens: VocabParallelEmbedding(129280, 7168)        mtp.py:196-199
   ├─ logits_processor: LogitsProcessor                         mtp.py:200
   └─ layers: ModuleDict{"0": DeepSeekMultiTokenPredictorLayer} mtp.py:187-195
       ├─ e_proj / h_proj: ReplicatedLinear(7168→7168)           mtp.py:70-75
       ├─ enorm / hnorm: RMSNorm(7168)                           mtp.py:77-78
       ├─ shared_head: SharedHead                                mtp.py:94
       │   ├─ norm: RMSNorm(7168)
       │   └─ head: ParallelLMHead(129280, 7168)
       ├─ mtp_block: DeepseekV4DecoderLayer(is_draft_layer=True)  mtp.py:95-101
       ├─ hc_head_fn / base / scale: fp32 参数                     mtp.py:106-108
       ├─ hc_norm: RMSNorm(4*7168, has_weight=False, fp32)        mtp.py:111
       └─ topk_indices_buffer: (max_num_batched_tokens, 1024) int32  mtp.py:82-92
```

#### 5.4.2 单层 forward 数据流

```mermaid
flowchart TB
  E["inputs_embeds (T, 7168)"] --> M1["position==0 置零<br/>mtp.py:123"]
  M1 --> N1["enorm (RMSNorm)"]
  N1 --> P1["e_proj (7168→7168)"]
  P1 --> U["unsqueeze(-2) → (T,1,7168)"]

  H["previous_hidden_states (T, 4*7168)"] --> V["view(-1, 4, 7168)"]
  V --> N2["hnorm (对最后一维归一化)"]
  N2 --> P2["h_proj（逐流 7168→7168）"]
  P2 --> B["(T, 4, 7168)"]

  U -->|"广播相加"| ADD["hidden_states (T, 4, 7168)"]
  B --> ADD
  ADD --> BLK["mtp_block<br/>hc_pre → SWA 注意力 → hc_post<br/>→ hc_pre → MoE → hc_post"]
  BLK --> OUT["(T, 4, 7168)<br/>不压单流"]
  OUT -->|"v2 runner"| FLAT["flatten(1) → (T, 4*7168)"]
  OUT -->|"v1 runner"| RAW["保持 (T,4,7168)"]
```

```python
# mtp.py:121-167（节选）
inputs_embeds = torch.where(positions.unsqueeze(-1) == 0, 0, inputs_embeds)   # :123
inputs_embeds = self.enorm(inputs_embeds)
previous_hidden_states = previous_hidden_states.view(-1, self.hc_mult, self.config.hidden_size)
previous_hidden_states = self.hnorm(previous_hidden_states)
full_num_tokens = positions.shape[0]
use_sp = self.mtp_block.use_sequence_parallel_moe
if use_sp:
    ...
    inputs_embeds = sp_shard(inputs_embeds)
    previous_hidden_states = sp_shard(previous_hidden_states)

hidden_states = self.e_proj(inputs_embeds).unsqueeze(-2) + self.h_proj(previous_hidden_states)

hidden_states, residual = self.mtp_block(
    positions=positions, hidden_states=hidden_states, residual=None, input_ids=None)

if use_sp:
    hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
    hidden_states = hidden_states[:full_num_tokens]

if self.use_v2_model_runner:
    return hidden_states.flatten(1)                                            # :165-166
return hidden_states
```

**四个要点**：

1. **position 0 置零**（`mtp.py:123`）：序列首 token 没有"前一个 token 需要预测"，其嵌入对 MTP 无意义。
2. **先归一化再投影**：`enorm`/`hnorm` 在 `e_proj`/`h_proj` **之前**，与 DeepSeek-V3 的 `enorm → eh_proj` 顺序一致。
3. **`e_proj` 输出广播到 4 条流**：`unsqueeze(-2)` 让同一个"下一 token 提示"注入每一条残差流。
4. **`mtp_block` 的 `residual=None`、`input_ids=None`**：draft 层是"新序列"，不接主模型的残差；`input_ids=None` 合法因为 hash 路由已关（`gate.tid2eid is None`）。

#### 5.4.3 `compute_logits`：延迟压缩 + LM head

```python
# mtp.py:224-236
def compute_logits(self, hidden_states, spec_step_idx: int = 0):
    current_step_idx = spec_step_idx % self.num_mtp_layers
    mtp_layer = self.layers[str(current_step_idx)]
    hidden_states = hidden_states.view(-1, mtp_layer.hc_mult, mtp_layer.config.hidden_size)
    hidden_states = mtp_layer.hc_head(
        hidden_states, mtp_layer.hc_head_fn, mtp_layer.hc_head_scale, mtp_layer.hc_head_base)
    logits = self.logits_processor(mtp_layer.shared_head.head, mtp_layer.shared_head(hidden_states))
    return logits
```

即：**view 回 4 流 → `hc_head` 压单流 → `shared_head.norm` → 分片 LM head**。`Layer.forward` 里不压缩（`mtp.py:162-163` 的调用被注释掉），原因写在 5.4.4 节。

#### 5.4.4 `hc_head`：主模型与 MTP 逐行同构

```python
# model.py:949-956 与 mtp.py:169-176 逐行一致
def hc_head(self, x, hc_fn, hc_scale, hc_base):
    shape, dtype = x.size(), x.dtype
    x = x.flatten(1).float()                                   # ① 拼平 + 升 fp32
    x_norm = self.hc_norm(x)                                   # ② 无权重 RMSNorm（全宽 4*7168）
    mixes = torch.nn.functional.linear(x_norm, hc_fn)          # ③ 每目标流一个门控 logit
    pre = torch.sigmoid(mixes * hc_scale + hc_base) + self.hc_eps   # ④ 非负门控
    y = torch.sum(pre.unsqueeze(-1) * x.view(shape), dim=1)    # ⑤ 加权用的是【原始 x】
    return y.to(dtype)                                         # ⑥ (T, 7168)
```

| 步骤 | 细节 |
|------|------|
| 全宽归一化 | 门控 logit 由 `x_norm`（全宽 RMSNorm 后）算出，统一收敛为 `hc_norm` 模块（无权重、fp32） |
| 门控 | `sigmoid(温度缩放后的 mixes + base) + hc_eps`，4 个非负权重 |
| 加权 | 权重乘在**未归一化的原始 `x`** 上（`x.view(shape)`），沿 `dim=1`（4 条流）求和压成单流 |

**为什么 `Layer.forward` 不压**：① 下一步 MTP（若有多层）需要完整多流输入；② 只有出 logits 时才需要单流；③ 避免"压缩 → 投影 → 再展开"的往返开销。

#### 5.4.5 draft block：哪些地方真的变了

| 组件 | 与主模型层的关系 | 关键代码 |
|------|------------------|----------|
| 注意力 | **同一个 `DeepseekV4Attention` 类**，但 `compress_ratio=0` → 不建 Compressor/Indexer，只用 128 窗 SWA | `model.py:565-572`、`:593-632` |
| MoE | **完整 `DeepseekV4MoE`（384 专家/Top-6/共享专家）**，但 `is_draft_layer=True` → `self.hash=False` | `model.py:341-352`、`:362-376` |
| HC 混合 | `hc_pre/hc_post` 与主模型完全同构（`hc_attn_*`、`hc_ffn_*` 参数照建） | `model.py:760-770`、`:795-829` |
| `topk_indices_buffer` | MTP 自建一份；但 ratio=0 时没有 Indexer 消费它，**实际是死分配** | `mtp.py:82-92`、`vllm_ascend/models/deepseek_v4/indexer.py:333` |

```python
# model.py:341-352（is_draft_layer 的唯一作用）
if is_draft_layer:
    self.hash = False
else:
    mlp_layer_types = getattr(config, "mlp_layer_types", None)
    ...
```

**精确表述**：draft 层不是"全序列 dense 注意力"，而是"**无压缩、无 Indexer 的 128 窗滑窗注意力（SWA-only）**"。`compress_ratio <= 1` 时 `get_kv_cache_spec()` 直接返回 `None`（`vllm_ascend/models/layer/attention/layer.py:208-210`），KV 全部落在独立的 SWA 缓存里。

#### 5.4.6 与主模型的隐态契约

```python
# model.py:930-944（分配，编译前绑定）
spec_config = vllm_config.speculative_config
self._mtp_hidden_buffer: torch.Tensor | None = None
if (get_pp_group().is_last_rank
        and spec_config is not None
        and (spec_config.use_eagle() or spec_config.uses_draft_model())):
    # Bind the buffer before compilation: lazy allocation in forward
    # can leave FULL graph replay writing a different tensor ...
    self._mtp_hidden_buffer = torch.empty(
        (vllm_config.scheduler_config.max_num_batched_tokens, hc_dim),
        dtype=vllm_config.model_config.dtype, device=self.device)
```

```python
# model.py:1038-1048（写入 + 压缩）
# Stash pre-hc_head residual for the MTP draft (captured copy_).
if self._mtp_hidden_buffer is not None:
    num_tokens = hidden_states.shape[0]
    self._mtp_hidden_buffer[:num_tokens].copy_(hidden_states.flatten(1))

hidden_states = self.hc_head(hidden_states, self.hc_head_fn, self.hc_head_scale, self.hc_head_base)
hidden_states = self.norm(hidden_states)
```

```python
# model.py:1180-1184（对外暴露）
def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
    """Pre-hc_head residual stream buffer (max_num_batched_tokens,
    hc_mult * hidden_size) for the MTP draft model. Populated by
    forward(); valid after each target step."""
    return getattr(self.model, "_mtp_hidden_buffer", None)
```

上游据此判断是否加宽 drafter 的隐态缓冲：

```python
# vllm/v1/worker/gpu/spec_decode/speculator.py:121-134
self.hidden_size = self.draft_model_config.get_hidden_size()
# Widen for HC-multiplexed residuals: a target that implements
# get_mtp_target_hidden_states() (e.g. DeepSeek V4) hands the drafter
# its pre-hc_head (T, hc_mult * hidden_size) residual ...
if _target_feeds_hc_residual(vllm_config):
    hc_mult = getattr(self.draft_model_config.hf_config, "hc_mult", 1)
    self.hidden_size = self.hidden_size * hc_mult
```

**这条契约是 DSV4 MTP 与其它模型 MTP 最大的实现差异**：主模型必须"多留一手"未压缩的 4 流残差，否则 MTP 拿到的单流隐态无法还原 mHC 结构。

#### 5.4.7 `topk_indices_buffer`：自建，但在 ratio=0 时并不共享也不使用

```python
# mtp.py:82-92
self.is_v32 = hasattr(config, "index_topk")
if self.is_v32:
    topk_tokens = config.index_topk
    topk_indices_buffer = torch.empty(
        vllm_config.scheduler_config.max_num_batched_tokens,
        topk_tokens, dtype=torch.int32, device=self.device)
else:
    topk_indices_buffer = None
```

主模型侧有一段"把 buffer 共享给 drafter"的代码（`proposer.py:708-723`），但它的入口条件是 `hasattr(self.model.model, "topk_indices_buffer")`，而 `DeepSeekMultiTokenPredictor` **没有**该属性（`mtp.py:179-200` 只设 `layers/embed_tokens/logits_processor`）——**对 DSV4 是 no-op**。行为上"自建、不共享"成立，但原因是共享逻辑失效，而非刻意设计。

### 5.5 验证与采样：RejectionSampler + NPU kernel

#### 5.5.1 v2 的入口

```python
# v2/model_runner.py:1235-1250
if input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
    sampler_output = self.sampler(logits, input_batch)
else:
    sampler_output = self.rejection_sampler(
        logits, input_batch,
        self.speculator.draft_logits,      # probabilistic 草稿分布（默认 None）
        invalid_drafts)
return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected
```

**v2 没有 `AscendRejectionSampler` 类**：用的是上游 `RejectionSampler` + Ascend 的 Triton kernel patch（`patch_triton.py:125-142` 把 `rejection_sampler.rejection_sample` 换成 NPU 实现）。`AscendRejectionSampler`（`vllm_ascend/sample/rejection_sampler.py:40`）只服务 **v1** runner。

#### 5.5.2 NPU kernel 的三条路径

```python
# vllm_ascend/worker/v2/spec_decode/rejection_sampler_utils.py:279-328（节选）
if use_fp64:
    raise NotImplementedError("FP64 rejection sampling is not supported on NPU.")
if fly_window_size > 0:
    raise NotImplementedError("FLy rejection sampling is not supported on NPU.")
if (contexts is not None or watermarking is not None or ...):
    raise NotImplementedError("Watermarking is not supported in the NPU rejection sampler.")
```

| 路径 | 判据 | 逻辑 |
|------|------|------|
| 贪心 | `temp == 0` | 草稿 == target argmax 即接受（`rejection_sampler_utils.py:115-149`） |
| 概率比 | `temp > 0` | `log p(x) > log u + log q(x)`（`:244-252`） |
| 块验证 | `use_block_verification` | 一次算一个 block 的统计量（`:368-394`） |

最后统一 `resample(...)` 补齐被拒绝位置与 bonus token（`:506-523`）。

#### 5.5.3 结果写回：不写 `draft_tokens`

rejection sampler 只产出 `num_sampled` / `num_rejected` / `sampled_token_ids`；真正的"推进"由 `postprocess_sampled` 完成：

```python
# gpu/mr.py:1679-1707（节选）
post_update(idx_mapping, self.req_states.num_computed_tokens.gpu,
            self.req_states.last_sampled_tokens, output_bin_counts,
            sampled_tokens, num_sampled, num_rejected, query_start_loc,
            self.req_states.all_token_ids.gpu, self.req_states.total_len.gpu)
self.model_state.postprocess_state(idx_mapping, num_sampled, self.req_states.num_computed_tokens.gpu)
```

Ascend 追加 CPU 镜像刷新（`v2/model_runner.py:1417-1446`）；随后这一步的 `propose()` 会用 `num_rejected` 修正 query 长度与 seq_lens，并**整块覆盖** `req_states.draft_tokens`。

### 5.6 KV cache：MTP 层的缓存规格与布局

#### 5.6.1 规格：唯一一个 SWA 缓存条目

| 项 | 值 | 来源 |
|----|-----|------|
| 层名 | `mtp.0.self_attn.swa_cache` | `model.py:637-643` |
| spec 类型 | `AscendSlidingWindowMLASpec` | `model.py:141-150` |
| `num_kv_heads` | 1（MLA latent） | `model.py:143` |
| `head_size` | `512`（bf16）/ `608`（fp8，`head_dim + 96`） | `model.py:140` |
| `sliding_window` | 128 | `model.py:146` |
| 是否有压缩主缓存 | **无**（`compress_ratio <= 1` → `get_kv_cache_spec()` 返回 `None`） | `layer.py:208-210` |
| 是否有 Compressor / Indexer | **都无**（ratio=0 不构造） | `model.py:593-632` |

#### 5.6.2 分组与物理布局

```text
DSV4 的 KV 布局（num_blocks 个 block，每个 tuple 由若干 page 拼成）

  tuple slot 0        : c4 MLA page      （30 个 c4 层，同一 UniformType group）
  tuple slot 1        : c128 MLA page    （31 个 c128 层）
  tuple slot 2..n-1   : SWA page         （主模型 61 个 SWA 层，轮转切子组）
  tuple slot n (末尾) : MTP 独占 slot    （layer_stride=0）
                        └─ offset = n*tuple_stride + page_offset[mtp_page_size]
                           block_stride = mtp_page_size
  注：MTP 层在"分组"阶段与主模型 SWA 层同 group，
      在"物理布局"阶段被摘出、独占末尾 slot。
```

| 事实 | 代码 |
|------|------|
| 分组阶段：MTP 层与主模型 SWA 层同 group | `patch_kv_cache_utils.py:283-286` |
| MTP 层被摘出放入 tuple 末尾 slot | `:538-559`、`:611-624` |
| `layer_stride=0`（不参与层间 stride 共享） | `:621` |
| PD 下 MTP 层传输编号从 `total_layers` 起 | `mtp_connector.py:2409-2426` |
| `method="mtp"` 只按 1 个 draft 层传 | `mtp_connector.py:561-565` |

> **不要**把"MTP 层是 dense 层"理解为"没有 KV"：它每 token 都写一份 SWA KV，只是窗口只有 128，且不做压缩。这也是为什么 PD 必须搬它。

### 5.7 权重加载：三段式前缀改写与真实 checkpoint 的命名差异

#### 5.7.1 流程

```python
# mtp.py:323-341（节选）
if self.quant_config is not None and self.quant_config.get_name() == "deepseek_v4_fp8":
    if name == "embed.weight":
        name = "mtp.0.emb.tok_emb.weight"
    if name == "head.weight":
        name = "mtp.0.head.weight"

spec_layer = get_spec_layer_idx_from_weight_name(self.config, name)
if spec_layer is None:
    continue                       # 非 mtp.* 权重直接跳过

assert "mtp.0." in name            # ★硬断言：只认 mtp.0
if ".emb.tok_emb." in name:
    name = name.replace("mtp.0.", "model.")
elif self.no_mtp_block_in_name(name):
    name = name.replace("mtp.0.", "model.layers.0.")
else:
    name = name.replace("mtp.0.", "model.layers.0.mtp_block.")
```

其中 `get_spec_layer_idx_from_weight_name` 对任何 `mtp.` 前缀返回 0（`model.py:222-225`），`no_mtp_block_in_name` 列出"留在预测层、不进 mtp_block"的名字（`mtp.py:553-566`）：

```python
[".hc_head_fn", ".hc_head_base", ".hc_head_scale",
 ".e_proj.", ".h_proj.", ".enorm.", ".hnorm.",
 ".norm.", ".head.", ".emb.tok_emb."]
```

#### 5.7.2 命名映射表

| checkpoint 片段 | 加载后片段 | 行号 |
|----------------|-----------|------|
| `.w1.` / `.w2.` / `.w3.` | `.gate_proj.` / `.down_proj.` / `.up_proj.` | `mtp.py:342-347` |
| `.scale` 结尾 | `.weight_scale` | `:349-350` |
| `.head.` | `.shared_head.head.` | `:352-353` |
| `.norm.` | `.shared_head.norm.` | `:355-356` |
| `.emb.tok_emb.` | `.embed_tokens.` | `:358-359` |
| `.attn.`（且不含 `self_attn`） | `.self_attn.` | `:361-362` |
| `.ffn.` / `.ffn_norm.` / `.attn_norm.` | `.mlp.` / `.post_attention_layernorm.` / `.input_layernorm.` | `:363-368` |
| `.gate.bias` | `.gate.e_score_correction_bias` | `:370-371` |
| 含 `sink` | 按 TP 头段 `narrow` 后走 `weight_loader` | `:373-385` |

#### 5.7.3 三个必须注意的实现约束

| # | 约束 | 说明 |
|---|----|------|
| 1 | **`mtp.1/mtp.2` 会被断言挡住** | `mtp.py:334` 硬断言 `"mtp.0." in name`；`mtp.1/2` 只能由 DSpark 路径（`vllm_ascend/models/deepseek_v4/dspark.py:637-663`）消费 |
| 2 | **本仓库 W4A8 0813 checkpoint 的 `mtp.*` 是 DSpark 三 stage 布局** | 实测无非专家 key 110 条，含 `mtp.0.main_proj/main_norm/embed`、`mtp.2.markov_head/confidence_head/hc_head_*`、`mtp.2.head` 等，**没有** `e_proj/h_proj/enorm/hnorm`。用 `method="mtp"` 跑该 checkpoint 是配置陷阱（上游只对 V4.1 显式报错，对 V4 不报，`config/speculative.py:1362-1376`） |
| 3 | **`_rewrite_spec_layer_name` 是死代码** | 定义在 `mtp.py:523-551`，但 V4 MTP 路径**没有任何调用点**；生效的只有 `:334-340` 的三段式 replace |

#### 5.7.4 量化与共享

| 张量 | 是否量化 | 依据 |
|------|----------|------|
| `ffn.experts.*.w{1,2,3}` | W4A8_DYNAMIC | 0813 包 `quant_model_description.json` |
| `ffn.shared_experts.*` | W8A8_DYNAMIC | 同上 |
| `attn.wkv / wq_a / wq_b` | W8A8_DYNAMIC | 同上 |
| `attn.wo_a / wo_b`、norm、gate、hc_* | FLOAT | 同上 |
| `e_proj / h_proj` | 走 `quant_config`（是 `LinearBase`），但 ModelSlim 逐前缀查表查不到 → `AscendUnquantizedLinearMethod` | `mtp.py:70-75`、`vllm_ascend/quantization/configs/modelslim_config.py:828-837` |
| `shared_head.head` | **永不量化**（`ParallelLMHead` 不是 `LinearBase`） | `vllm/model_executor/layers/vocab_parallel_embedding.py:578`、`vllm_ascend/quantization/configs/fp8_config.py:131-143` |

**embedding 不共享**：DSV4 有 `compress_ratios` → `use_compress=True` → `share_embeddings=False`（`proposer.py:199`、`:547-559`），draft 保留自己的 `model.embed_tokens`。这与"DeepSeek MTP 共享 embedding"的旧注释相反。

### 5.8 v1 回退路径（`VLLM_USE_V2_MODEL_RUNNER=0`）

> MRv2 是默认路径（`mrv2_utils.py:99-133`：环境变量未设且未命中黑名单时返回 `True`）。只有显式设 `0`，或命中黑名单（ngram/suffix/draft_model/dflash2/p-eagle/VL encoder graph）才回退。

v1 的 MTP 路径与 v2 的**本质差异**：草稿前向以**闭包**形式嵌在 `sample_tokens` 内，且草稿要回 CPU（除异步无结构化输出场景）。

```text
[Worker] NPUModelRunner.execute_model                     v1/model_runner.py:2351
  · 组 batch / _update_states / _prepare_inputs            :1005 / :1390
  · _model_forward：一次前向处理本步全部 token               :3509
  · 初始化 _draft_token_ids（zeros_only 同步）              :2878-2883
  · 暂存 ExecuteModelState → return None                    :2776-2796
[Worker] NPUModelRunner.sample_tokens                      :2886
  · 解包并清空 execute_model_state                          :2903-2919
  · _sample：prefill→Sampler / decode→AscendRejectionSampler :3077
  ├─ ④ propose_draft_token_ids 闭包                        :2950 → 调用 :3015
  │    └ propose_draft_token_ids                           :2020
  │         · MTP：改吃 get_mtp_target_hidden_states()      :2174-2182
  │         └ drafter._propose                             :2216
  │              · set_inputs_first_pass 右移一位           proposer.py:1790-1803
  │              · compute_draft_token_ids → argmax         proposer.py:1422-1448
  └─ _copy_draft_token_ids_to_cpu                          :2285 → 调用 :2971
  · _bookkeeping_sync                                       :3114
  · ModelRunnerOutput / AsyncGPUModelRunnerOutput           :3057-3075
[EngineCore] post_step → take_draft_token_ids → update_draft_token_ids
```

关键点：

1. **`_copy_draft_token_ids_to_cpu` 在异步下会提前 return**（`v1/model_runner.py:2296-2303`），但比上游多一个条件 `or get_pp_group().world_size > 1`——**Ascend 在 PP 下强制做草稿 D2H**，因为 PP 需要跨 stage 传草稿。
2. **`take_draft_token_ids` 会按动态 K 裁剪**（`:2327-2348`）：`per_req_k = dynamic_spec.num_verify_tokens`，逐请求切到本步实际验证长度。
3. **MTP 在 v1 里走 `_propose`，不是上游 `propose`**（`v1/model_runner.py:2214-2237`），入口在 `proposer.py:1042`。

### 5.9 多 MTP 层轮询：v2 下的真实行为

`DeepSeekMultiTokenPredictor.forward` 里确实有轮询：

```python
# mtp.py:205-222
current_step_idx = spec_step_idx % self.num_mtp_layers
return self.layers[str(current_step_idx)](...)
```

```python
# mtp.py:224-236
current_step_idx = spec_step_idx % self.num_mtp_layers
mtp_layer = self.layers[str(current_step_idx)]
```

**但 v2 的 AR speculator 从不传 `spec_step_idx`**：`_run_model` 的 `model_inputs` 只有 `input_ids / positions / hidden_states / inputs_embeds`（`upstream_td.py:407-412, 422`），`compute_draft_logits` 也不传（`spec_decode/speculator.py:429-432`）。因此 `spec_step_idx` 恒为默认值 0，**K 圈全部复用 `mtp.0`**。上游对此有明确告警：

```text
vllm/config/speculative.py:1381-1385
  Enabling num_speculative_tokens > 1 will run multiple times of forward on
  same MTP layer, which may result in lower acceptance rate
```

只有 `MultiModuleMTPSpeculator` 会显式传 step index（`multi_module_mtp/speculator.py:257-266`），DSV4 不走它。

---

## 6. 配置、调优与排障

### 6.1 参数速查

| 参数 | 推荐值（DSV4 MTP） | 影响 |
|------|---------------------|------|
| `--speculative-config.method` | `"mtp"` | 选 `AscendMTPSpeculator`；`"deepseek_mtp"` 会被归一化成 `"mtp"`（`config/speculative.py:1141-1145`） |
| `num_speculative_tokens` | 混布 1；PD 的 P=1、D 1~3 | K 越大边际接受率越低（单层权重重复前向） |
| `enforce_eager` | PD 的 P 侧开；D 侧按需 | 开启后 `init_speculator` 把编译模式设为 `NONE` |
| `disable_padded_drafter_batch` | 保持 `false` | 设 `true` 会让上游**自动关闭异步调度**（`config/vllm.py:1585-1604`） |
| `--async-scheduling` | 不写即自动开 | 显式写等价于确认；与 MTP 兼容 |
| `--compilation-config.cudagraph_mode` | `FULL_DECODE_ONLY` | K>1 时 capture size 需为 `(K+1)` 的整数倍 |
| `--max-num-batched-tokens` | 按显存与 `max-num-seqs × (1+K)` 估 | 必须 ≥ 单步最大 token 数，否则批被切碎 |
| `--block-size` | 128（或 32） | 影响 MTP SWA 页大小与 PD 传输粒度 |
| `--attention_config.indexer_kv_dtype` | 与 KV dtype 一致 | PD 两侧必须一致，否则页格式不匹配 |

### 6.2 性能调优的三条经验

1. **先调 K，再调图**。K 从 1 加到 3 通常能提升吞吐，但超过 3 后边际收益快速衰减（同一层重复前向 + 接受率下降）。上游明确提示 `K ≥ 3` 时"accuracy and performance are not effectively guaranteed"（`speculative_decoding.md:218-220`）。
2. **混布优先保 decode 的图**。MTP 的收益几乎全在 decode 阶段；`FULL_DECODE_ONLY` + `(K+1)` 对齐的 capture size 是必选项。
3. **PD 场景 P 侧不要贪图 K**。P 的 K 只影响"多跑几圈 draft 前向"，对 TTFT 是纯开销；保持 1 即可。

### 6.3 排障表

| 现象 | 可能原因 | 定位 |
|------|----------|------|
| 启动即 `AssertionError: mtp.0.` | checkpoint 是 DSpark 三 stage 布局，却用 `method="mtp"` | 换 `method="dspark"`，或换真正的 MTP checkpoint |
| 缺 `e_proj/h_proj` 权重 | 同上（0813 包没有这些张量） | 同上 |
| 接受率长期接近 0 | ① K 过大；② draft 层 KV 没写对；③ `_mtp_hidden_buffer` 未分配（非 last PP rank） | 查 `is_last_pp_rank`、查 `use_eagle()` |
| decode 吞吐反而下降 | `enforce_eager` 误开；或 K 过大导致无效的验证计算 | 关 `enforce_eager`、降 K |
| PD 下 D 端输出乱码 | P 侧没开 drafter → MTP KV 缺失 | P 侧加 `--speculative-config`，K≥1 |
| 异步下报 `num_output_placeholders < 0` | 抢占 + 旧输出重复扣减（理论上被 `is_stale` 挡住） | 查 `scheduler.py:2470-2478` 与 `async_scheduler.py:69` |
| PP 下卡住/结果错位 | MRv1 + PP + MTP 的 `post_step` 取到错误步的草稿 | 确认 `patch_pp_mtp.py:94-114` 已生效（`patch_engine_core.py:67` 注册） |

---

## 7. 总结

**一张图收束全文**：

```mermaid
flowchart LR
  subgraph MECH["机制层"]
    M1["MTP：提案—验证，与消费错开一步"]
    M2["异步调度：多步在途"]
    M3["不变量：K 过 CPU，值不过 CPU"]
  end
  subgraph FLOW["流程层"]
    F1["混布：prefill 填 KV → 末块出草稿 → 稳态错步"]
    F2["PD：P 写 KV 并搬运 → D 回退一格 → 自产草稿"]
  end
  subgraph CODE["代码层"]
    C1["Scheduler / AsyncScheduler"]
    C2["MRv2 sample_tokens + propose"]
    C3["AscendTargetDependentARSpeculator"]
    C4["DeepSeekV4MTP + hc_head"]
    C5["RejectionSampler + NPU kernel"]
  end
  M1 --> F1
  M2 --> M3
  M3 --> F1
  M3 --> F2
  F1 --> C2
  F2 --> C2
  C1 --> C2 --> C3 --> C4 --> C5
```

**五条最值得记住的结论**：

1. **MTP 不改变输出分布**，只改变"一步推进几个 token"；正确性由主模型 logits + 拒绝采样保证。
2. **草稿的数值永远不过 CPU**（除非结构化输出/PP），调度器只掌握 K。这是异步 × MTP 能成立的根本原因，也是所有 placeholder 机制的由来。
3. **MTP 层的 KV 是一等公民**：它有独立的 SWA 缓存、独立的物理 slot、参与 PD 传输；P 端必须开 drafter 才能把 prompt 段 KV 写出来。
4. **混布与 PD 的差别只在"谁拥有哪个阶段的 KV"**：混布下末块 prefill 的草稿直接变成首步输入；PD 下 P 的草稿被丢弃、D 从 1 个 token 起步自己产草稿。
5. **DSV4 MTP 的三处特有契约**：4 流残差（`_mtp_hidden_buffer` + `hc_head`）、dense/SWA-only draft 注意力（`compress_ratios[61]=0`）、单层权重多圈复用（`spec_step_idx` 恒 0）。

---

## 附录 A：符号与术语

| 记号 / 术语 | 含义 |
|-------------|------|
| `K` / `num_speculative_tokens` | 每请求草稿数 |
| `A(t)` | 第 t 步主模型采出的锚点 token |
| `D(t)` | 第 t 步为第 t+1 步产出的 K 个草稿 |
| `B` / `T` / `H` / `d` | 请求数 / 本步 token 数 / 7168 / 28672 |
| `num_sampled_tokens_per_step` | 每步每请求的 bonus token 数（AR 模型为 1） |
| `num_output_placeholders` | 异步下"已调度但尚未落地"的输出 token 数 |
| `pad_spec_decode` | 把首个 decode 步的 `1` 补成 `1+K` 的开关 |
| `scheduled_spec_decode_tokens` | `SchedulerOutput` 里"本步要验证的草稿"，异步下值为 `-1` |
| draft prefill | `propose()` 第一个阶段：用整段 query 跑一次 draft 前向，写 KV + 出第 0 个草稿 |
| MRv2 / MRv1 | v2 model runner / v1 model runner（`VLLM_USE_V2_MODEL_RUNNER` 控制） |

## 附录 B：核心代码索引

| 职责 | 符号 | 位置 |
|------|------|------|
| 异步调度器 | `AsyncScheduler._update_after_schedule` | `async_scheduler.py:25` |
| 异步回冲 | `AsyncScheduler._update_request_with_output` | `async_scheduler.py:59` |
| 队列化主循环 | `EngineCore.step_with_batch_queue` | `core.py:698` |
| 草稿回写（同步） | `EngineCore.post_step` | `core.py:689` |
| 装车草稿 | `Scheduler.schedule` spec 分支 | `scheduler.py:860-876` |
| 补齐形状 | `pad_spec_decode` | `scheduler.py:1131-1153`、`:1371-1375` |
| 拒绝结算 | `Scheduler.update_from_output` | `scheduler.py:2113-2128` |
| 草稿写回请求 | `Scheduler.update_draft_token_ids` | `scheduler.py:2550` |
| 两段式前向 | `GPUModelRunner.execute_model` / `sample_tokens` | `gpu/mr.py:1719` / `:2088` |
| 草稿落地 | `req_states.draft_tokens[idx_mapping] = ...` | `gpu/mr.py:2257` |
| 草稿消费 | `combine_sampled_and_draft_tokens` | `gpu/input_batch.py:452-463` |
| 隐态交接 | `get_drafter_hidden_states` | `vllm/v1/worker/gpu/spec_decode/utils.py:16-32` |
| 草稿管线入口 | `AscendTargetDependentARSpeculator.propose` | `td_speculator.py:338` |
| draft prefill | `TargetDependentARSpeculator._prefill` | `upstream_td.py:432` |
| 逐圈 decode | `TargetDependentARSpeculator._multi_step_decode` | `upstream_td.py:480` |
| ACL graph 重放 | `AutoRegressiveAclGraphManager.run_fullgraph` | `target_dependent_ar/aclgraph.py:140` |
| MTP 入口类 | `DeepSeekV4MTP` | `mtp.py:240` |
| 单层 forward | `DeepSeekMultiTokenPredictorLayer.forward` | `mtp.py:113` |
| 延迟压缩 | `DeepSeekMultiTokenPredictor.compute_logits` | `mtp.py:224` |
| hc_head | `DeepSeekMultiTokenPredictorLayer.hc_head` | `mtp.py:169` |
| 隐态缓冲分配 | `DeepseekV4Model.__init__` | `model.py:925-944` |
| 隐态缓冲写入 | `DeepseekV4Model.forward` | `model.py:1038-1041` |
| 隐态对外接口 | `get_mtp_target_hidden_states` | `model.py:1180` |
| MTP 层 KV spec | `AscendDeepseekV4SWACache.get_kv_cache_spec` | `model.py:137` |
| DSV4 KV 分组 | `group_and_unify_kv_cache_specs` | `patch_kv_cache_utils.py:272` |
| MTP 物理 slot | `_get_kv_cache_config_deepseek_v4_main` | `patch_kv_cache_utils.py:611-624` |
| NPU 拒绝采样 | `rejection_sample` | `rejection_sampler_utils.py:279` |
| PD 传输 MTP 层 | `num_draft_layers` / `_build_kv_group2layeridx` | `mtp_connector.py:561` / `:2402` |
| MRv2 判定 | `use_v2_model_runner` | `mrv2_utils.py:99` |
| PP+MTP 补丁 | `patch_pp_mtp.py` | `:37-61`、`:94-114`、`:162-203` |

## 附录 C：本版相对旧稿的主要修正

| # | 旧稿说法 | 本版修正 |
|---|----------|----------|
| 1 | "`batch_queue` 只在 PP + 异步时建" | MRv2 + 异步 + `pp=1` 也建（`max_concurrent_batches = pp+1`） |
| 2 | "`step` = 同步、`step_with_batch_queue` = 异步" | 由 `batch_queue` 是否存在决定；非异步 PP 也走队列路径 |
| 3 | "`ModelRunnerOutput` 已不含 `spec_token_ids`"（无保留地断言） | 上游属实，但 **Ascend 在 MRv1+PP+MTP 下会 patch 回来**，必须区分运行时态 |
| 4 | "同步靠 `Scheduler` 补 `[-1]*K`，异步靠 placeholder" | 二者是**互补**关系，`AsyncScheduler` 不重写 `schedule()`，同样走 `pad_spec_decode` |
| 5 | 大量 v1 行号（2281/2293/2323/2967/3110…） | 已按当前 HEAD 更新为 2285/2296/2327/2971/3114… |
| 6 | "MTP 层是 dense 层" | 精确说法：**无压缩、无 Indexer 的 128 窗 SWA**（`compress_ratio<=1`） |
| 7 | "MTP 层自建 `topk_indices_buffer`、不与主模型共享" | 行为成立，但根因是**共享逻辑对 DSV4 失效**（predictor 无该属性），且 ratio=0 时该 buffer 并无消费者 |
| 8 | "`_rewrite_spec_layer_name` 服务通用多层命名" | 在 V4 MTP 路径是**死代码**，生效的只有 `mtp.py:334-340` 的三段式 replace |
| 9 | 暗示多层轮询会切换 `mtp.1`/`mtp.2` | v2 从不传 `spec_step_idx`，**K 圈恒用 `mtp.0`**；`mtp.1/2` 还会被 `assert "mtp.0."` 挡住 |
| 10 | 未提及 PD 场景的 MTP 行为 | 新增第 4 章：P 必须开 drafter、MTP KV 随 group 传输、D 回退一格自产草稿 |
| 11 | 未提及异步与 MTP 的失效边界 | 新增 2.8 节：`patch_pp_mtp` 只服务同步路径、`disable_padded_drafter_batch` 会关异步 |
| 12 | 未区分"上游纯净态"与"Ascend 运行时态" | 全文标注，尤其 `ModelRunnerOutput.spec_token_ids` 与 `post_step` |
