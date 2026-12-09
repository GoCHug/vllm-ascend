# 实验目的

针对版本升级引入的精度问题，熟悉精度问题常规排查方法。

本实验背景为 v0.11.0 升级至 v0.13.0 / v0.14.0rc1 后存在精度问题：attn 类型为 SWA（Sliding Window Attention，滑动窗口注意力）的模型会出现乱码响应。为了减少实验卡数、聚焦精度排查本身，故使用小模型 gemma-3-4b-it 进行实验。

> 流程总览：复现异常 → 采集异常 / 标杆两侧精度数据 → msprobe 比对定位 → 修复验证。

# 环境准备

| 项目 | 说明 |
| --- | --- |
| 硬件 | Atlas 800I A2 / A3，单卡即可（TP=1） |
| 问题镜像 | `v0.13.0` / `v0.14.0rc1` 均可，该问题从 0.13 一直延续到 0.14 |
| 标杆镜像 | `v0.11.0` |
| 模型 | `google/gemma-3-4b-it`（https://www.modelscope.cn/models/google/gemma-3-4b-it） |
| 修复 PR | https://github.com/vllm-project/vllm-ascend/pull/6469 |

## 软件依赖

进入容器后安装 msprobe（MindStudio Probe，昇腾精度数据采集/比对工具）：

```bash
pip install mindstudio-probe
# 国内网络较慢时可换公共源：pip install mindstudio-probe -i https://pypi.tuna.tsinghua.edu.cn/simple

# msprobe 会连带升级若干依赖，需回退到镜像适配的版本，否则存在版本问题
pip install numpy==2.3
pip install protobuf==6.33.6
```

## 镜像与容器

社区镜像托管在 [quay.io/ascend/vllm-ascend](https://quay.io/repository/ascend/vllm-ascend)，tag 形如 `v0.14.0rc1-openeuler`，具体以仓库实际发布为准。

# 实验步骤

## 步骤1：复现异常场景与标杆场景

### 1.1 异常场景：v0.14.0rc1

```bash
# server start bug
vllm serve "$MODEL_PATH" \
    --enforce-eager \
    --served-model-name auto \
    --tensor-parallel-size 1 \
    --max-model-len 4096 \
    --port 8000 \
    --gpu-memory-utilization 0.85
```

```bash
# curl 请求
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
  "model": "auto",
  "messages": [
      {
      "role": "user",
      "content": "中国首都是哪里"
      }
  ],
  "max_tokens": 10,
  "temperature": 0
  }'
```

响应存在精度问题（多语言乱码）：

![v0.14.0rc1 响应乱码](images/image.png)

### 1.2 标杆场景：v0.11.0

停掉上一个容器，用同一套启动参数与请求在 v0.11.0 上再跑一次：

```bash
# server start 标杆
vllm serve "$MODEL_PATH" \
    --enforce-eager \
    --served-model-name auto \
    --tensor-parallel-size 1 \
    --max-model-len 4096 \
    --port 8000 \
    --gpu-memory-utilization 0.85
```

curl 请求与 1.1 完全一致。

响应正常，可作为标杆场景：

![v0.11.0 响应正常](images/image-1.png)

## 步骤2：msprobe 数据采集并比对

使用 msprobe 分别 dump 问题场景与标杆场景的精度数据，再做逐层比对。两次采集使用配置仅 `dump_path` 不同，避免产物互相覆盖。

```bash
# 异常场景 dump 配置
cat > /workspace/config_bug.json <<'EOF'
{
  "task": "statistics",
  "dump_path": "/workspace/dump_bug",
  "rank": [],
  "step": ["0-1"],
  "level": "mix"
}
EOF

# 标杆场景 dump 配置
cat > /workspace/config_golden.json <<'EOF'
{
  "task": "statistics",
  "dump_path": "/workspace/dump_golden",
  "rank": [],
  "step": ["0-1"],
  "level": "mix"
}
EOF
```

### 2.1 采集异常场景（v0.14.0rc1）

v0.14.0rc1 已支持通过 `--additional-config` 直接使能 dump：

```bash
# dump v0.14.0rc1 问题场景精度数据
vllm serve "$MODEL_PATH" \
    --enforce-eager \
    --served-model-name auto \
    --tensor-parallel-size 1 \
    --max-model-len 4096 \
    --port 8000 \
    --gpu-memory-utilization 0.85 \
    --additional-config '{
        "dump_config_path": "/workspace/config_bug.json"
    }'
```

```bash
# curl 请求：打开 token id 返回与特殊字符开关，便于观察乱码
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
  "model": "auto",
  "messages": [
      {
      "role": "user",
      "content": "中国首都是哪里"
      }
  ],
  "max_tokens": 10,
  "temperature": 0,
  "return_token_ids": true,
  "skip_special_tokens": false
  }'
```

开启 dump 后 `content` 只返回“中国”，所以额外打开 `"return_token_ids": true` 与 `"skip_special_tokens": false`，从原始 token id 观察乱码现象：

![开启 dump 后返回的 token id](images/image-5.png)

### 2.2 采集标杆场景（v0.11.0）

v0.11.0 尚未适配 `--additional-config`，需手工在模型执行路径上埋入 msprobe 的使能接口。

2）编辑 `/vllm-workspace/vllm-ascend/vllm_ascend/worker/model_runner_v1.py`，在 `NPUModelRunner.profile_run` 中添加工具初始化：

```python
from msprobe.pytorch import PrecisionDebugger
self.debugger = PrecisionDebugger(config_path="/workspace/config_golden.json")
```

![profile_run 中添加 PrecisionDebugger 初始化](images/image-2.png)

3）在 `NPUModelRunner.execute_model` 中添加使能代码：

```python
# 使能开始
self.debugger.start(model=self.model)
```

![execute_model 中添加使能开始](images/image-3.png)

```python
# 使能结束：注意添加位置，需放在所有可能的 return 之前，否则采集到的数据会全落在 step0
self.debugger.stop()
self.debugger.step()
```

![execute_model 中添加使能结束](images/image-4.png)

4）启动服务并按同样方式 curl 请求，dump 标杆数据：

```bash
# dump v0.11.0 标杆场景精度数据
vllm serve "$MODEL_PATH" \
    --enforce-eager \
    --served-model-name auto \
    --tensor-parallel-size 1 \
    --max-model-len 4096 \
    --port 8000 \
    --gpu-memory-utilization 0.85
```

### 2.3 数据比对

首 token 无误，故比对 step1 的数据：

```bash
# msprobe 数据比对：tp=异常数据，gp=标杆数据
msprobe compare \
  -tp /workspace/dump_bug/step1/rank0/dump.json \
  -gp /workspace/dump_golden/step1/rank0/dump.json \
  -o /workspace/output
```

比对产物在 `/workspace/output` 下（宿主机当前目录的 `output/`）。

# 实验结果

采集产物如下：

![dump 产物目录结构](images/image-7.png)

对精度比对结果逐层分析，定位到精度问题所在的代码位置：

![msprobe 比对结果](images/image-6.png)

**结论：`npu_fused_infer_attention_score` 算子输出正常，但 Attention 模块输出异常**，说明问题出在两者之间。分析调用栈发现：对于 SWA 类型的注意力层，`npu_fused_infer_attention_score` 的输出没有赋给入参 `output`，而是新建了一个临时 `output` 变量，最终 `return` 传递下去的 `output` 并未被赋值。

从 `Gemma3DecoderLayer.forward` 到 `npu_fused_infer_attention_score` 的调用链如下：

```text
Gemma3DecoderLayer.forward                          vllm/model_executor/models/gemma3.py
└── Gemma3Attention.forward                         gemma3.py
    ├── qkv_proj → q_norm / k_norm → RoPE           gemma3.py:212-220
    └── Attention.forward(q, k, v)                  vllm/attention/layer.py
        │
        ├── ① output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
        │   │                                           layer.py:~367
        │   └── output_shape = (num_tokens, num_heads × head_size_v)
        │         decode 时 num_tokens = batch_size；内容 = 显存残留，未初始化
        │
        ├── ② output = output.view(-1, num_heads, head_size_v)
        │   3D 视图，与 ① 同一块存储 → (batch_size, 8, 256)
        │
        └── ③ torch.ops.vllm.unified_attention_with_output(q, k, v, output, layer_name)
            └── unified_attention_with_output()       # op 的 Python 实现
                ├── get_attention_context(layer_name) → attn_metadata, impl, kv_cache
                └── impl.forward(layer, q, k, v, kv_cache, attn_metadata, output=output)
                    └── AscendAttentionBackendImpl.forward      vllm_ascend/attention/attention_v1.py:~1479
                        ├── assert output is not None           # 契约：必须写入调用方给的 buffer
                        ├── reshape_and_cache(q, k, v, kv_cache, attn_metadata, output)
                        │   └── DeviceOperator.reshape_and_cache
                        │       └── torch_npu._npu_reshape_and_cache      # 写 KV cache
                        └── forward_impl(q, k, v, kv_cache, attn_metadata, output)   attention_v1.py:~1328
                            └── forward_fused_infer_attention(...)
                                └── 分支：self.sliding_window is not None（SWA 层）
                                    └── _forward_fia_slidingwindow(q, attn_metadata, output)  attention_v1.py:~716
                                        ├── key = self.key_cache.flatten(2, 3).contiguous()
                                        ├── value = self.value_cache.flatten(2, 3).contiguous()
                                        │
                                        ├── output, _ = torch_npu.npu_fused_infer_attention_score(
                                        │       query, key, value, ..., actual_seq_lengths_kv=seq_lens)
                                        │   ↑ 结果落在算子自己新分配的 tensor 上，
                                        │     上层传下来的 output buffer 完全没被写
                                        │
                                        ├── output = output.view(batch_size, num_heads, head_size)
                                        └── return output   ← ✗ 返回新对象，入参 output 从未赋值
                                                                   （上层消费的是那块 torch.empty → 读到残留）
```

社区修复 PR：https://github.com/vllm-project/vllm-ascend/pull/6469 。修复后（#6469）关键差异：

```text
                                        ├── attn_output, _ = torch_npu.npu_fused_infer_attention_score(...)
                                        ├── attn_output = attn_output.view(batch_size, num_heads, head_size)
                                        ├── output[:batch_size] = attn_output[:batch_size]   ← ✓ 原地写回
                                        └── return output
```

## 修复验证

```bash
# 容器内打修复 patch
cd /vllm-workspace/vllm-ascend
git apply --check -v /workspace/6469.patch    # 校验，不落盘
git apply /workspace/6469.patch               # 正式打
```

```bash
# server start fix
vllm serve "$MODEL_PATH" \
    --enforce-eager \
    --served-model-name auto \
    --tensor-parallel-size 1 \
    --max-model-len 4096 \
    --port 8000 \
    --gpu-memory-utilization 0.85
```

启动服务后 curl 请求，响应恢复正常：

![修复后响应正常](images/image-8.png)

```bash
# 容器内撤销 patch
cd /vllm-workspace/vllm-ascend
git apply -R /workspace/6469.patch
```

# 常见问题

### Q1. 为什么加 dump config 启动后，curl 乱码变成了 pad 字符？

因为 dump 换了那块未初始化内存里的残留内容。SWA 层的 `_forward_fia_slidingwindow` 从不把结果写回入参 `output`，上层读的是 `torch.empty` 分配的未初始化显存，输出完全由“这块内存上一次被谁写过”决定。

- **没开 msprobe 时**：显存池按“释放即还、下次原样复用”的节奏周转，`torch.empty` 申请到的多是被其他算子用过的**脏块**，里面残留着上一次计算留下的浮点数（别的算子的中间结果、上一步的 hidden state 等）。这些非零垃圾被当作真正的 attention 输出送进 `o_proj` 和残差，logits 被带偏 → 采样出来是多语言乱码。
- **开了 msprobe 后**：`PrecisionDebugger` 启动时会为 dump 额外申请、克隆、释放大量同尺寸 tensor，并在算子前后插同步点，这打乱了显存分配器的复用顺序——`torch.empty` 这次拿到的是**刚从驱动新申请的页**（mmap 页默认全零）或被重置的空闲块，残留内容变成 0（也可能带上 NaN/inf 的位模式）。零残留意味着这 29 层 SWA 输出恒为 0、在残差里等效 identity，logits 趋于常数 → argmax 落到 id 0，即 gemma-3 的 `<pad>`。
- 判据：`content` 只有“中国”，但 `completion_tokens` 打满、`finish_reason=length`；请求加 `"return_token_ids": true` 会看到一串 `0`。
- 结论：乱码 → pad 只是“垃圾换了内容”。

### Q2. 为什么“不写回”不会报错？

因为只静默读垃圾。`AscendAttentionBackend.accept_output_buffer = True`（`attention_v1.py:75`）让 vLLM 走 out-参数契约——它只认自己分配的 `output` buffer，不校验 backend 返回了什么。所以漏写不会抛异常，只会让上层拿到未初始化显存的原值。

### Q3. 6469.patch 文件怎么来的？

直接复制即可：https://patch-diff.githubusercontent.com/raw/vllm-project/vllm-ascend/pull/6469.patch