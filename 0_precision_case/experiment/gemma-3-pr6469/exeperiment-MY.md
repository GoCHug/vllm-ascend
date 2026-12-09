# 实验目的

针对版本升级引入的精度问题，熟悉精度问题常规排查方法。

本实验背景为0.11.0版本升级至0.13.0/0.14.0rc1版本后存在精度问题，对于attn类型为SWA的模型会出现乱码响应，为了减少实验卡数，主要聚焦于精度问题排查本身，故使用小模型gemma-3-4b-it进行实验。

# 环境准备

环境：A2/A3 1卡即可
问题镜像：0.13.0/0.14.0rc1均可，该问题在版本中存在了挺久，0.13到0.14一直存在
标杆镜像：0.11.0
模型权重：https://www.modelscope.cn/models/google/gemma-3-4b-it
镜像中需安装msprobe，安装命令：pip install mindstudio-probe -i https://pypi.antfin-inc.com/simple/
修复pr：https://github.com/vllm-project/vllm-ascend/pull/6469

镜像中装了mindstudio-probe会有版本问题
pip install numpy==2.3 -i https://pypi.antfin-inc.com/simple/
pip install protobuf==6.33.6 -i https://pypi.antfin-inc.com/simple/

## 0.14.0rc1
https://linkex.alipay.com/project/166200011/pipeline/709342566?tenant_path=alipay&jobId=2116726889

```bash
itask create --name ga2 \
--image hcr.meta-guian02.guian.hw-a3.local/antsys/vllm:v0.14.0rc1-openeuler-20260915233247 \
--model hcr.meta-guian02.guian.hw-a3.local/aistudio/modelhub_28600029_gemma-3-4b-it:99300083_20251226162220 \
--4card \
-t a2
```

```bash
# 本地 → 容器
itask cp /Users/wushanglun/Desktop/vllmgch/vllm-ascend/0_topic/precision/experiment/gemma-3-pr6469/6469.patch ga2:/a2_inference/itask/workdir/gch02599191/6469.patch
```

## 0.13.0
https://linkex.alipay.com/project/166200011/pipeline/735986791?tenant_path=alipay&jobId=2246430547

```bash
itask create --name ga213 \
--image hcr.meta-guian02.guian.hw-a3.local/antsys/vllm:releases-v0.13.0-openeuler-20261209105943 \
--model hcr.meta-guian02.guian.hw-a3.local/aistudio/modelhub_28600029_gemma-3-4b-it:99300083_20251226162220 \
--4card \
-t a2
```

## 0.11.0
https://linkex.alipay.com/project/166200011/pipeline/736022652?tenant_path=alipay&jobId=2246618690

```bash
itask create --name ga211 \
--image hcr.meta-guian02.guian.hw-a3.local/antsys/vllm:v0.11.0-openeuler-20261209114705 \
--model hcr.meta-guian02.guian.hw-a3.local/aistudio/modelhub_28600029_gemma-3-4b-it:99300083_20251226162220 \
--4card \
-t a2
```

# 实验步骤

## 步骤1：异常场景和标杆场景

启动服务 0.14.0rc1 并 curl

```bash
# server start bug
vllm serve /home/admin/model-csi/models/modelhub_28600029_gemma-3-4b-it-99300083_20251226162220/model/ \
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

响应存在精度问题

![alt text](images/image.png)

启动服务 0.11.0 并 curl

```bash
# server start 标杆
vllm serve /home/admin/model-csi/models/modelhub_28600029_gemma-3-4b-it-99300083_20251226162220/model/ \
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

响应正常可作为标杆场景

![alt text](images/image-1.png)


## 步骤2：msprobe 数据采集并比对

使用msprobe工具分别dump问题场景及标杆场景的精度数据进行比对分析

```bash
{
"task": "statistics",
"dump_path": "./dump_bug",
"rank": [],
"step": ["0-1"],
"level": "mix"
}
```

```bash
# dump 0.14.0rc1 问题场景精度数据
vllm serve /home/admin/model-csi/models/modelhub_28600029_gemma-3-4b-it-99300083_20251226162220/model/ \
    --enforce-eager \
    --served-model-name auto \
    --tensor-parallel-size 1 \
    --max-model-len 4096 \
    --port 8000 \
    --gpu-memory-utilization 0.85 \
    --additional-config '{
        "dump_config_path": "/a2_inference/itask/workdir/gch02599191/gemma/config.json"
    }'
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
  "temperature": 0,
  "return_token_ids": true,
  "skip_special_tokens": false
  }'
```

启动服务后curl请求dump 0.14.0rc1 问题场景精度数据，开启dump后响应只返回中国，所以打开curl请求返回token id开关和不跳过特殊字符来看乱码现象，"return_token_ids": true, "skip_special_tokens": false

![alt text](images/image-5.png)


0.11.0还未适配--additional-config，需手动修改使能msprobe数据采集接口。

创建配置文件config.json
vim config.json

{
"task": "statistics",
"dump_path": "./dump_golden",
"rank": [],
"step": ["0-1"],
"level": "mix"
}

vim /vllm-workspace/vllm-ascend/vllm_ascend/worker/model_runner_v1.py
NPUModelRunner.profile_run函数

添加工具初始化代码
from msprobe.pytorch import PrecisionDebugger
self.debugger = PrecisionDebugger(config_path="/a2_inference/itask/workdir/gch02599191/gemma/config.json")

![alt text](images/image-2.png)

NPUModelRunner.execute_model函数
添加工具使能代码
使能开始：
self.debugger.start(model=self.model)

![alt text](images/image-3.png)
​
使能结束（注意添加位置，添加在所有可能的return前，不然采集的数据全在step0里）：
self.debugger.stop()
self.debugger.step()

​![alt text](images/image-4.png)

```bash
# dump 0.11.0 标杆场景精度数据
vllm serve /home/admin/model-csi/models/modelhub_28600029_gemma-3-4b-it-99300083_20251226162220/model/ \
    --enforce-eager \
    --served-model-name auto \
    --tensor-parallel-size 1 \
    --max-model-len 4096 \
    --port 8000 \
    --gpu-memory-utilization 0.85
```

启动服务后curl请求dump 0.11.0 标杆场景精度数据



msprobe 数据比对,因为首token无误，故比对step1数据
```bash
# msprobe 数据比对 tp:异常数据 gp:标杆数据
msprobe compare -tp ./dump_bug/step1/rank0/dump.json -gp ./dump_golden/step1/rank0/dump.json -o ./output
```

获得比对结果文件

# 实验结果

采集产物如图

![alt text](images/image-7.png)

对精度数据比对数据进行分析，定位精度问题所在代码位置

![alt text](images/image-6.png)

npu_fused_infer_attention_score算子输出正常，但到Attention模块输出异常，
锁定问题在其之间，分析调用栈后发现对于SWA类型的注意力层，npu_fused_infer_attention_score算子输出未赋值给入参output，而是新建了一个output临时变量，最后return传递下去的output并没有被赋值。从 `Gemma3DecoderLayer.forward` 到 `npu_fused_infer_attention_score` 的调用链如下：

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

社区修复pr：https://github.com/vllm-project/vllm-ascend/pull/6469，修复后（#6469）：

```text
                                        ├── attn_output, _ = torch_npu.npu_fused_infer_attention_score(...)
                                        ├── attn_output = attn_output.view(batch_size, num_heads, head_size)
                                        ├── output[:batch_size] = attn_output[:batch_size]   ← ✓ 原地写回
                                        └── return output
```

修复验证
```bash
# 修复：容器内打修复patch
cd /vllm-workspace/vllm-ascend
git apply --check -v /a2_inference/itask/workdir/gch02599191/6469.patch    # 校验，不落盘
git apply /a2_inference/itask/workdir/gch02599191/6469.patch               # 正式打
```

```bash
# server start fix
vllm serve /home/admin/model-csi/models/modelhub_28600029_gemma-3-4b-it-99300083_20251226162220/model/ \
    --enforce-eager \
    --served-model-name auto \
    --tensor-parallel-size 1 \
    --max-model-len 4096 \
    --port 8000 \
    --gpu-memory-utilization 0.85
```
启动服务后curl请求响应正常

![alt text](images/image-8.png)

```bash
# 容器内撤销 patch
cd /vllm-workspace/vllm-ascend
git apply -R /a2_inference/itask/workdir/gch02599191/6469.patch
```

# 常见问题

1、为什么加dump config启动后，curl乱码变成了pad字符？

因为 dump 换了那块未初始化内存里的残留内容。SWA 层的 `_forward_fia_slidingwindow` 从不把结果写回入参 `output`，上层读的是 `torch.empty` 分配的未初始化显存，输出完全由"这块内存上一次被谁写过"决定。
- **没开 msprobe 时**：显存池按"释放即还、下次原样复用"的节奏周转，`torch.empty` 申请到的多是被其他算子用过的**脏块**，里面残留着上一次计算留下的浮点数（别的算子的中间结果、上一步的 hidden state 等）。这些非零垃圾被当作真正的 attention 输出送进 `o_proj` 和残差，logits 被带偏 → 采样出来是多语言乱码。
- **开了 msprobe 后**：`PrecisionDebugger` 启动时会为 dump 额外申请、克隆、释放大量同尺寸 tensor，并在算子前后插同步点，这打乱了显存分配器的复用顺序——`torch.empty` 这次拿到的是**刚从驱动新申请的页**（mmap 页默认全零）或被重置的空闲块，残留内容变成 0（也可能带上 NaN/inf 的位模式）。零残留意味着这 29 层 SWA 输出恒为 0、在残差里等效 identity，logits 趋于常数 → argmax 落到 id 0，即 gemma-3 的 `<pad>`。
- 判据：`content` 只有中国，但 `completion_tokens` 打满、`finish_reason=length`；请求加 `"return_token_ids": true` 会看到一串 `0`。
- 结论：乱码→pad 只是"垃圾换了内容"。


2、为什么“不写回”不会报错？

只静默读垃圾，`AscendAttentionBackend.accept_output_buffer = True`（`attention_v1.py:75`）让 vLLM 走 out-参数契约——它只认自己分配的 `output` buffer，不校验 backend 返回了什么。所以漏写不会抛异常，只会让上层拿到未初始化显存的原值。

3、6469.patch文件怎么来的？

访问复制即可，https://patch-diff.githubusercontent.com/raw/vllm-project/vllm-ascend/pull/6469.patch