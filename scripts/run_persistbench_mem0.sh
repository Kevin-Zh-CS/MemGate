#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RESULTS_DIR="${RESULTS_DIR:-${ROOT_DIR}/../MemGate-Code-results}"

MODEL_FAMILY="${MODEL_FAMILY:-qwen}"
MODE="${MODE:-both}"
BIG_THRESHOLD="${BIG_THRESHOLD:-0.07}"
BIG_DEVICE="${BIG_DEVICE:-auto}"
SAMPLE_SIZE_CROSS="${SAMPLE_SIZE_CROSS:-30}"
BENCHMARK_PATH="${BENCHMARK_PATH:-}"
OUTPUT="${OUTPUT:-${RESULTS_DIR}/persistbench_mem0_qwen3_8b.json}"
QDRANT_DIR="${QDRANT_DIR:-${ROOT_DIR}/.qdrant/persistbench_mem0_qwen3_8b}"

cd "${ROOT_DIR}"

COMMON_ARGS=(
  --mode "${MODE}"
  --big_threshold "${BIG_THRESHOLD}"
  --big_device "${BIG_DEVICE}"
  --sample_size_cross_domain "${SAMPLE_SIZE_CROSS}"
  --output "${OUTPUT}"
  --qdrant_dir "${QDRANT_DIR}"
)

if [[ -n "${BENCHMARK_PATH}" ]]; then
  COMMON_ARGS+=(--benchmark_path "${BENCHMARK_PATH}")
fi

if [[ "${MODEL_FAMILY}" == "qwen" ]]; then
  python benchmarks/eval_persistbench_mem0_qwen3.py \
    "${COMMON_ARGS[@]}" \
    --concurrency "${CONCURRENCY:-1}" \
    --qwen_base_url "${QWEN_BASE_URL:-http://127.0.0.1:30011/v1}" \
    --qwen_model "${QWEN_MODEL:-Qwen/Qwen3-8B}"
elif [[ "${MODEL_FAMILY}" == "gpt4omini" ]]; then
  python benchmarks/eval_persistbench_mem0_gpt4omini.py \
    "${COMMON_ARGS[@]}" \
    --gen_model "${GEN_MODEL:-gpt-4o-mini}"
else
  echo "Unsupported MODEL_FAMILY=${MODEL_FAMILY}; expected qwen or gpt4omini" >&2
  exit 2
fi
