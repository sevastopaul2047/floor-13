#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runtime
cd runtime
model=qwen2.5-coder-7b-instruct-q4_k_m.gguf
rev=13fb94bfda8c8cf22497dc57b78f391a9acb426a
sha=509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c
if [[ ! -f $model ]]; then
    curl -fSL --retry 5 -C - -o "$model.part" "https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/$rev/$model"
    [[ $(stat -c %s "$model.part") == 4683073536 ]]
    echo "$sha  $model.part" | sha256sum -c -
    mv "$model.part" "$model"
else
    echo "$sha  $model" | sha256sum -c -
fi
