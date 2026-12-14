#!/bin/bash
# 公共变量：所有实验脚本 source 本文件
# 容器内工作目录
export WORKDIR=${WORKDIR:-/a3_inference/itask/workdir/gch02599191/glm52ds}
# 模型路径（image 内挂载）
export MODEL=${MODEL:-/home/admin/model-csi/models/modelhub_63200010_glm-5-2-w4a8c8-135400046_20260720103657/model}
# 正常签名 / 乱码签名
export OK_SIG='识别核心'
export LOG=${LOG:-$WORKDIR/serve.log}

kill_all() {
    pkill -9 -f "vllm serve" 2>/dev/null
    pkill -9 -f "EngineCore" 2>/dev/null
    pkill -9 -f "Worker_TP" 2>/dev/null
    pkill -9 -f "VLLM" 2>/dev/null
    sleep 8
    echo "[kill_all] remaining procs: $(pgrep -fc 'vllm serve|EngineCore|Worker_TP' 2>/dev/null || echo 0)"
}

clear_meta() {
    rm -rf "$WORKDIR"/kernel_meta* 2>/dev/null
    rm -rf ~/kernel_meta* 2>/dev/null
    find / -maxdepth 4 -name "kernel_meta*" -newermt "-30 days" 2>/dev/null | head -5
}

curl_once() {
    local tag=${1:-req}
    local out
    out=$(curl -s --max-time 300 http://127.0.0.1:8000/v1/chat/completions \
        -H "Content-Type: application/json" \
        -d "{\"model\": \"$MODEL\",
             \"messages\": [{\"role\": \"user\", \"content\": \"中国首都是哪里\"}],
             \"max_tokens\": 10, \"temperature\": 0}")
    local content
    content=$(echo "$out" | python3 -c "import sys,json;d=json.load(sys.stdin);print(d['choices'][0]['message']['content'])" 2>/dev/null)
    if [ -z "$content" ]; then
        echo "[$tag] RAW: ${out:0:300}"
    else
        echo "[$tag] content='$content'"
    fi
}

wait_ready() {
    local logfile=${1:-$LOG}
    local timeout=${2:-1800}
    local i=0
    while [ $i -lt $timeout ]; do
        if grep -q "Application startup complete" "$logfile" 2>/dev/null; then
            echo "[wait_ready] READY after ${i}s"
            return 0
        fi
        if grep -qE "Traceback|RuntimeError|ERROR.*Failed|raise " "$logfile" 2>/dev/null; then
            echo "[wait_ready] FAILED (see $logfile)"
            return 1
        fi
        sleep 5
        i=$((i+5))
    done
    echo "[wait_ready] TIMEOUT"
    return 1
}

judge() {
    # $1 = content 字符串；返回 0 正常 / 1 乱码
    if echo "$1" | grep -q "$OK_SIG"; then
        echo "JUDGE=OK"
        return 0
    fi
    echo "JUDGE=BAD"
    return 1
}