# Reproduce the CPU editor server

Use an x86-64 Ubuntu 24.04 machine with AVX2, 16 GiB RAM and at least 6 GiB free disk for the server. No GPU, account, API key or hosted inference service is needed. From `engine/`, install dependencies once as root (or use `sudo` for the apt commands):

```sh
apt-get update
apt-get install -y --no-install-recommends ca-certificates curl libgomp1 libstdc++6 python3
```

Run as an ordinary user. The server is a release binary, so no compilation is needed. `setup.sh` downloads and checks the files in `runtime/`; rerunning it rechecks cached downloads. If a checksum fails, remove the failed download (including any corresponding `.part`) and retry. Don't rerun setup over a running server.

```sh
bash setup.sh
bash serve.sh
```

Leave it running. In another terminal in `engine/`:

```sh
until curl -fsS http://127.0.0.1:8080/health; do sleep 1; done
python3 smoke.py
```

A 503 during model loading is normal. Check the server terminal if readiness stalls. The smoke test checks health and sends a trivial non-experiment request to `/v1/chat/completions` with model `editor`, `response_format: {"type":"json_object"}`, temperature 0 and seed 42. It expects a JSON object with `ok` set to true. Stop the foreground server with Ctrl+C after the experiment. Keep it on loopback: there is no authentication.

## Reference configuration

- [Qwen/Qwen2.5-Coder-7B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/tree/13fb94bfda8c8cf22497dc57b78f391a9acb426a), revision `13fb94bfda8c8cf22497dc57b78f391a9acb426a`, file `qwen2.5-coder-7b-instruct-q4_k_m.gguf`, 4,683,073,536 bytes, SHA-256 `509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c`.
- [llama.cpp b13804](https://github.com/ggml-org/llama.cpp/releases/tag/b13804), commit `756c589e3d7ad73e9165fb89d1070f691fc6159f`, `llama-b13804-bin-ubuntu-x64.tar.gz`, SHA-256 `4ff10e9a136303164434f99497e955d251a85177f978f10a3078d03a8a90a0aa`. Reported fingerprint `b13804-756c589e3`, GNU 11.4.0 build.
- Ubuntu 24.04.5 LTS, kernel reported as `4.19.0-gvisor`, 12 x86-64 vCPUs (AuthenticAMD, model not exposed, AVX2/FMA), 16 GiB RAM, 24 GiB disk, Python 3.12.3. Loaded CPU backend `libggml-cpu-haswell.so` (backend name, not the physical CPU model).
- CPU only, 12 generation and 12 batch threads, one slot, 8,192 tokens total for chat template, input and output. Other server settings use that release's defaults. Different hardware or backends can change speed and generated text even at temperature zero.
