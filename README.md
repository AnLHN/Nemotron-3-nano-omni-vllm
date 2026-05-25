# vLLM Nemotron 3 Nano Omni

Serve `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4` through the OpenAI-compatible vLLM API on ARM64/CUDA 13.

## Start

```bash
cp .env.example .env
# edit HF_TOKEN and VLLM_API_KEY if needed
docker compose up -d
docker compose logs -f vllm-nemotron
```

## OpenClaw OpenAI Provider

Use these values from the host machine:

```text
Base URL: http://localhost:8000/v1
API key:  sk-openclaw-local
Model:    nemotron-3-nano-omni
```

If OpenClaw runs in another container on the same Compose network, use:

```text
Base URL: http://vllm-nemotron:8000/v1
```

## Smoke Test

```bash
curl -sS http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer sk-openclaw-local" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "nemotron-3-nano-omni",
    "messages": [{"role": "user", "content": "Say hello in Vietnamese."}],
    "temperature": 0.2,
    "max_tokens": 128
  }'
```

## Benchmark

Run a simple concurrent benchmark against the local OpenAI-compatible endpoint:

```bash
python3 benchmark_vllm.py
```

Defaults:

```text
Base URL: http://localhost:8000/v1
API key:  sk-openclaw-local
Model:    nemotron-3-nano-omni
```

Example with custom load settings:

```bash
python3 benchmark_vllm.py \
  --requests 10 \
  --concurrency 2 \
  --max-tokens 64 \
  --prompt "Summarize the benefits of vLLM in Vietnamese."
```

## Tuning

Edit `.env` and restart with `docker compose up -d`.

For DGX Spark style unified memory pressure, lower these first:

```text
GPU_MEMORY_UTILIZATION=0.70
MAX_MODEL_LEN=32768
```

Tool calling is enabled with `--enable-auto-tool-choice` and `--tool-call-parser qwen3_coder`. Reasoning parsing is enabled with `--reasoning-parser nemotron_v3`.
