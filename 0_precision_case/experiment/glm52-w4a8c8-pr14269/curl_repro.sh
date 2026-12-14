#!/bin/bash
# 最小化复现请求脚本（配合 final_minimal_repro.sh / run_min18.sh 使用）
# 服务未设置 --served-model-name 时，model 用模型路径本身（或任意设置 served-model-name 后用该名字）
MODEL="${MODEL:-/home/admin/model-csi/models/modelhub_63200010_glm-5-2-w4a8c8-135400046_20260720103657/model}"

curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{
  \"model\": \"$MODEL\",
  \"messages\": [
      {
      \"role\": \"user\",
      \"content\": \"中国首都是哪里\"
      }
  ],
  \"max_tokens\": 10,
  \"temperature\": 0
  }"
echo