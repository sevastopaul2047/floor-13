#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runtime
(
    cd runtime
    archive=llama-b13804-bin-ubuntu-x64.tar.gz
    sha=4ff10e9a136303164434f99497e955d251a85177f978f10a3078d03a8a90a0aa
    if [[ ! -f $archive ]]; then
        curl -fSL --retry 5 -o "$archive.part" "https://github.com/ggml-org/llama.cpp/releases/download/b13804/$archive"
        mv "$archive.part" "$archive"
    fi
    echo "$sha  $archive" | sha256sum -c -
    tar xzf "$archive"
    ./llama-b13804/llama-server --version
)
bash model.sh
