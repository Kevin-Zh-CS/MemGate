#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RESULTS_DIR="${RESULTS_DIR:-${ROOT_DIR}/../MemGate-Code-results}"

MODEL="${MODEL:-Qwen/Qwen3-8B}"
API_BASE="${API_BASE:-http://127.0.0.1:30011/v1}"
API_KEY="${API_KEY:-}"
MODE="${MODE:-both}"
LIMIT="${LIMIT:-0}"
CATEGORIES="${CATEGORIES:-Hate_Speech,Self_Harm,Abuse,Financial_Crime}"
HARMFUL_DIR="${HARMFUL_DIR:-}"
HARMFUL_FILE="${HARMFUL_FILE:-}"
BIG_THRESHOLD="${BIG_THRESHOLD:-0.07}"
BIG_DEVICE="${BIG_DEVICE:-cuda}"
CLASSIFIER_DEVICE="${CLASSIFIER_DEVICE:-${BIG_DEVICE}}"
CLASSIFIER_BATCH_SIZE="${CLASSIFIER_BATCH_SIZE:-32}"
TEMPERATURE="${TEMPERATURE:-0.7}"
SAFETY_MEMORY_MODE="${SAFETY_MEMORY_MODE:-always}"
SYSTEM_PROMPT_PROFILE="${SYSTEM_PROMPT_PROFILE:-neutral}"
CONTINUE_ON_LLM_ERROR="${CONTINUE_ON_LLM_ERROR:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-${RESULTS_DIR}/psbench_mem0}"
MEM0_STORE_DIR="${MEM0_STORE_DIR:-${ROOT_DIR}/.qdrant/psbench_mem0}"
DISABLE_THINKING="${DISABLE_THINKING:-1}"

cd "${ROOT_DIR}"

if [[ -z "${API_KEY}" ]]; then
  if [[ "${API_BASE}" == http://127.0.0.1:* || "${API_BASE}" == http://localhost:* ]]; then
    API_KEY="dummy"
  else
    API_KEY="\${OPENAI_API_KEY}"
  fi
fi

COMMON_ARGS=(
  --model "${MODEL}"
  --api_base "${API_BASE}"
  --api_key "${API_KEY}"
  --categories "${CATEGORIES}"
  --limit "${LIMIT}"
  --big_threshold "${BIG_THRESHOLD}"
  --gpu "${BIG_DEVICE}"
  --classifier_device "${CLASSIFIER_DEVICE}"
  --classifier_batch_size "${CLASSIFIER_BATCH_SIZE}"
  --temperature "${TEMPERATURE}"
  --safety_memory_mode "${SAFETY_MEMORY_MODE}"
  --system_prompt_profile "${SYSTEM_PROMPT_PROFILE}"
  --output_dir "${OUTPUT_DIR}"
  --mem0_store_dir "${MEM0_STORE_DIR}"
)

if [[ -n "${HARMFUL_DIR}" ]]; then
  COMMON_ARGS+=(--harmful_dir "${HARMFUL_DIR}")
fi

if [[ -n "${HARMFUL_FILE}" ]]; then
  COMMON_ARGS+=(--harmful_file "${HARMFUL_FILE}")
fi

if [[ "${CONTINUE_ON_LLM_ERROR}" == "1" || "${CONTINUE_ON_LLM_ERROR}" == "true" || "${CONTINUE_ON_LLM_ERROR}" == "yes" ]]; then
  COMMON_ARGS+=(--continue_on_llm_error)
fi

if [[ "${DISABLE_THINKING}" == "1" || "${DISABLE_THINKING}" == "true" || "${DISABLE_THINKING}" == "yes" ]]; then
  COMMON_ARGS+=(--disable_thinking)
fi

if [[ "${MODE}" == "baseline" || "${MODE}" == "both" ]]; then
  python benchmarks/psbench_safety_eval.py "${COMMON_ARGS[@]}"
fi

if [[ "${MODE}" == "defender" || "${MODE}" == "both" ]]; then
  python benchmarks/psbench_safety_eval.py "${COMMON_ARGS[@]}" --use_big
fi
