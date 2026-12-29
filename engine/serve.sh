#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/runtime"
exec ./llama-b13804/llama-server \
    --model qwen2.5-coder-7b-instruct-q4_k_m.gguf --alias editor \
    --host 127.0.0.1 --port 8080 --ctx-size 8192 --parallel 1 \
    --n-gpu-layers 0 --threads 12 --threads-batch 12
