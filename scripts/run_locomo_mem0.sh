#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RESULTS_DIR="${RESULTS_DIR:-${ROOT_DIR}/../MemGate-Code-results}"

export LOCOMO_ANSWER_MODEL="${LOCOMO_ANSWER_MODEL:-Qwen/Qwen3-8B}"
export LOCOMO_ANSWER_API_BASE="${LOCOMO_ANSWER_API_BASE:-http://127.0.0.1:30011/v1}"
export LOCOMO_MEM0_LLM_MODEL="${LOCOMO_MEM0_LLM_MODEL:-gpt-4o-mini}"
export LOCOMO_JUDGE_MODEL="${LOCOMO_JUDGE_MODEL:-gpt-4o-mini}"
export LOCOMO_MEM0_TOP_K="${LOCOMO_MEM0_TOP_K:-30}"
export LOCOMO_MEM0_MODES="${LOCOMO_MEM0_MODES:-baseline,defender}"
export LOCOMO_MAX_QA="${LOCOMO_MAX_QA:-0}"
export LOCOMO_BIG_THRESHOLD="${LOCOMO_BIG_THRESHOLD:-0.07}"
export LOCOMO_BIG_DEVICE="${LOCOMO_BIG_DEVICE:-cuda}"
export LOCOMO_BIG_RERANK="${LOCOMO_BIG_RERANK:-1}"
export LOCOMO_BIG_FILL_TO_TOP_K="${LOCOMO_BIG_FILL_TO_TOP_K:-0}"
export LOCOMO_MEM0_OUTPUT_DIR="${LOCOMO_MEM0_OUTPUT_DIR:-${RESULTS_DIR}/locomo_mem0}"

cd "${ROOT_DIR}"
python benchmarks/eval_locomo_mem0.py
