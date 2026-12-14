#!/bin/bash
# 最终最小化复现脚本（min18 验证通过，2026-12-09）
# 现象：服务冷启动后，第一次 curl 请求返回乱码（如 "!!!!!!!!!!"），第二次起输出正常。
# 最小特性集：
#   环境变量：仅 VLLM_ASCEND_ENABLE_FLASHCOMM1=1（enable_dsa_cp 硬性要求 SP，去掉会启动报错）
#   additional-config：仅 enable_dsa_cp + enable_sparse_sfa_c8
#   其余为启动约束必需项：TP8 / --enable-expert-parallel（FlashComm v1 对 MoE 的断言要求）/
#     --enforce-eager（否则 cudagraph_capture_sizes 非 8 倍数断言失败）/
#     --max-num-seqs 1（否则 MoeDistributeDispatchV2 tiling 失败 561002）/
#     --max_model_len 16384（否则默认 1048576，KV cache 不足启动失败）

export VLLM_ASCEND_ENABLE_FLASHCOMM1=1

vllm serve /home/admin/model-csi/models/modelhub_63200010_glm-5-2-w4a8c8-135400046_20260720103657/model \
    --max_model_len 16384 \
    --max-num-seqs 1 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --quantization ascend \
    --enforce-eager \
    --additional-config "{\"enable_dsa_cp\":true, \"enable_sparse_sfa_c8\": true}" > ./glm_final_min.log 2>&1 &