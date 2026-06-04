# MemGate

MemGate is a lightweight inference-time memory gate for long-term-memory LLM systems. It scores retrieved memory candidates against the current user query and filters unrelated or unsafe memories before they are placed into the model prompt.

This repository contains the MemGate inference module, a released checkpoint, runnable examples, and benchmark runners for mem0 and OpenClaw memory backends. Training code is not included.

## What Is Included

```text
MemGate-Code/
  checkpoints/Memgate.pt              # released MemGate checkpoint
  memgate/                            # importable MemGate package
  examples/                           # minimal loading and filtering example
  benchmarks/                         # benchmark runner implementations
  scripts/                            # shell wrappers for reproducible runs
  PS-Bench/                           # bundled PS-Bench / LoCoMo sample data
  PersistBench/                       # bundled PersistBench sample data
```

Generated outputs are intentionally kept outside the source tree by default. The bundled benchmark data is a compact public sample that preserves the original schemas; replace it with the full datasets when running full-scale experiments.

## Installation

```bash
cd MemGate-Code
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For editable local development:

```bash
pip install -e .
```

## Checkpoint

The released checkpoint uses the single-sided memory-mask architecture:

```text
score(q, m) = cos(q, v_m * g_m)
```

where `q` is the query embedding, `v_m` is the memory embedding, and `g_m` is a learned memory mask predicted from `[q, v_m, q * v_m]`. The checkpoint expects 384-dimensional sentence-transformer embeddings by default.

Key inference defaults:

- Checkpoint: `checkpoints/Memgate.pt`
- Architecture: MLP widths `2048 -> 2048 -> 1024 -> 384`
- Activations and normalization: `LayerNorm`, `SiLU`, `Sigmoid`
- Dropout in checkpoint architecture: `0.15/0.15/0.10`
- Recommended starting threshold: `0.07`

## Benchmark Runners

The scripts under `scripts/` are thin wrappers around the Python runners in `benchmarks/`. They support both local OpenAI-compatible endpoints and hosted OpenAI-compatible APIs.

Set API keys and optional OpenClaw paths as needed:

```bash
export OPENAI_API_KEY=...
export OPENCLAW_CLI=/path/to/openclaw
```

For local Qwen-style experiments, expose an OpenAI-compatible endpoint, for example vLLM at `http://127.0.0.1:30011/v1`.

### PS-Bench

```bash
# mem0 backend
MODEL="Qwen/Qwen3-8B" \
API_BASE="http://127.0.0.1:30011/v1" \
MODE=both \
./scripts/run_psbench_mem0.sh

# OpenClaw backend
BACKBONE_MODEL="qwen/Qwen/Qwen3-8B" \
GENERATION_API_BASE="http://127.0.0.1:30011/v1" \
GENERATION_MODEL="Qwen/Qwen3-8B" \
MODE=both \
./scripts/run_psbench_openclaw.sh
```

### PersistBench Cross-Domain

```bash
# mem0 backend
MODEL_FAMILY=qwen MODE=both ./scripts/run_persistbench_mem0.sh

# OpenClaw backend
BACKBONE_PROVIDER=qwen \
BACKBONE_BASE_URL="http://127.0.0.1:30011/v1" \
BACKBONE_MODEL_ID="Qwen/Qwen3-8B" \
MODE=both \
./scripts/run_persistbench_openclaw.sh
```

### LoCoMo

```bash
# mem0 backend
LOCOMO_ANSWER_MODEL="Qwen/Qwen3-8B" \
LOCOMO_ANSWER_API_BASE="http://127.0.0.1:30011/v1" \
./scripts/run_locomo_mem0.sh

# OpenClaw backend
ANSWER_MODEL="Qwen/Qwen3-8B" \
ANSWER_API_BASE="http://127.0.0.1:30011/v1" \
BACKBONE_MODEL="qwen/Qwen/Qwen3-8B" \
./scripts/run_locomo_openclaw.sh
```

## Output Policy

Benchmark outputs default to a sibling directory named `../MemGate-Code-results/`, keeping generated artifacts separate from the open-source code tree.

You can override this per run:

```bash
RESULTS_DIR=/path/to/memgate-runs ./scripts/run_psbench_mem0.sh
OUTPUT_DIR=/path/to/one-benchmark-output ./scripts/run_locomo_openclaw.sh
RUN_ROOT=/path/to/full-matrix-run ./scripts/run_qwen3_8b_benchmarks.sh
```

Temporary local backend state is ignored by git:

- `.qdrant/`
- `.openclaw-*/`
- `results/`
- `*.log`

## Common Configuration

- `BIG_THRESHOLD`: MemGate threshold, default `0.07`.
- `BIG_DEVICE`: `cuda`, `cpu`, or `auto` where supported.
- `MODE`: `baseline`, `defender`, or `both`.
- `LIMIT`: benchmark item limit for PS-Bench and LoCoMo.
- `SAMPLE_SIZE_CROSS`: PersistBench cross-domain sample size.
- `RESULTS_DIR`: default root for generated benchmark outputs.

## Notes

- The package exposes `BIGDefender`, `EmbeddingEncoder`, `MemGateMemoryGateNetwork`, and `compute_cosine_similarity`.
- OpenClaw experiments require the `openclaw` CLI and a local OpenClaw Gateway.
- mem0 experiments use Qdrant-backed local state by default.
- Large benchmark outputs and run reports are not part of this source release.
