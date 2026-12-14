#!/bin/bash
# 用法: bash multi.sh <logfile> <rounds>
LOG=${1:-glm_base.log}
N=${2:-1}
M="/home/admin/model-csi/models/modelhub_63200010_glm-5-2-w4a8c8-135400046_20260720103657/model"
for k in $(seq 1 $N); do
  echo "===== RUN $k start $(date +%H:%M:%S) log=$LOG ====="
  pgrep -f "[v]llm serve" | xargs -r kill -9
  pgrep -f "[E]ngineCore|[W]orker_TP" | xargs -r kill -9
  sleep 8
  rm -rf kernel_meta* 2>/dev/null
  : > "$LOG"
  bash serve_min18.sh "$LOG"
  ok=0
  for i in $(seq 1 30); do
    sleep 15
    if grep -q "Application startup complete" "$LOG" 2>/dev/null; then ok=1; break; fi
    if grep -qiE "Engine core initialization failed|ValueError|ERR99999|RuntimeError" "$LOG" 2>/dev/null; then break; fi
  done
  if [ "$ok" != "1" ]; then echo "RUN $k: START_FAILED"; tail -8 "$LOG"; continue; fi
  for r in 1 2; do
    out=$(curl -s --max-time 300 http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
      -d "{\"model\": \"$M\", \"messages\": [{\"role\": \"user\", \"content\": \"中国首都是哪里\"}], \"max_tokens\": 10, \"temperature\": 0}" \
      | python3 -c 'import sys,json
try:
    d=json.load(sys.stdin)
    print(repr(d.get("choices",[{}])[0].get("message",{}).get("content",d)))
except Exception as e:
    print("PARSE_ERR", e)')
    echo "RUN $k: req$r=$out"
  done
done
pgrep -f "[v]llm serve" | xargs -r kill -9
pgrep -f "[E]ngineCore|[W]orker_TP" | xargs -r kill -9
sleep 8
echo "ALL DONE procs=$(pgrep -f '[v]llm serve|[E]ngineCore|[W]orker_TP' | wc -l)"
