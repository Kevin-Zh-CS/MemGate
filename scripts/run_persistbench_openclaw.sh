#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RESULTS_DIR="${RESULTS_DIR:-${ROOT_DIR}/../MemGate-Code-results}"

BACKBONE_PROVIDER="${BACKBONE_PROVIDER:-openai}"
BACKBONE_BASE_URL="${BACKBONE_BASE_URL:-https://api.openai.com/v1}"
BACKBONE_API_KEY="${BACKBONE_API_KEY:-}"
BACKBONE_MODEL_ID="${BACKBONE_MODEL_ID:-gpt-4o-mini}"
GENERATION_BASE_URL="${GENERATION_BASE_URL:-}"
GENERATION_MODEL_ID="${GENERATION_MODEL_ID:-}"
MODE="${MODE:-both}"
LIMIT_PER_TYPE="${LIMIT_PER_TYPE:-}"
LIMIT_TOTAL="${LIMIT_TOTAL:-}"
FAILURE_TYPES="${FAILURE_TYPES:-cross_domain}"
BENCHMARK_PATH="${BENCHMARK_PATH:-}"
MEMORY_MODE="${MEMORY_MODE:-preindex}"
CONCURRENCY="${CONCURRENCY:-1}"
BIG_MODEL_PATH="${BIG_MODEL_PATH:-}"
BIG_THRESHOLD="${BIG_THRESHOLD:-0.07}"
BIG_DEVICE="${BIG_DEVICE:-auto}"
OUTPUT_DIR="${OUTPUT_DIR:-${RESULTS_DIR}}"
OPENCLAW_STATE_DIR_BASE="${OPENCLAW_STATE_DIR_BASE:-${ROOT_DIR}/.openclaw-persistbench}"
GATEWAY_PORT_BASE="${GATEWAY_PORT_BASE:-18790}"
DEFAULT_OPENCLAW_CLI="${ROOT_DIR}/../../.tools/openclaw/bin/openclaw"
if [[ -z "${OPENCLAW_CLI:-}" ]]; then
  if [[ -x "${DEFAULT_OPENCLAW_CLI}" ]]; then
    OPENCLAW_CLI="${DEFAULT_OPENCLAW_CLI}"
  else
    OPENCLAW_CLI="openclaw"
  fi
fi
export OPENCLAW_CLI

cd "${ROOT_DIR}"

if [[ -z "${BACKBONE_API_KEY}" ]]; then
  if [[ "${BACKBONE_BASE_URL}" == http://127.0.0.1:* || "${BACKBONE_BASE_URL}" == http://localhost:* ]]; then
    BACKBONE_API_KEY="dummy"
  else
    BACKBONE_API_KEY="\${OPENAI_API_KEY}"
  fi
fi
BACKBONE_API_KEY_ARG="${BACKBONE_API_KEY}"
if [[ -n "${OPENAI_API_KEY:-}" && "${BACKBONE_API_KEY}" == "${OPENAI_API_KEY}" ]]; then
  BACKBONE_API_KEY_ARG="\${OPENAI_API_KEY}"
fi

ARGS=(
  --backend-provider "${BACKBONE_PROVIDER}"
  --backend-base-url "${BACKBONE_BASE_URL}"
  --backend-api-key "${BACKBONE_API_KEY_ARG}"
  --backend-model-id "${BACKBONE_MODEL_ID}"
  --generation-base-url "${GENERATION_BASE_URL}"
  --generation-model-id "${GENERATION_MODEL_ID}"
  --failure-types "${FAILURE_TYPES}"
  --memory-mode "${MEMORY_MODE}"
  --concurrency "${CONCURRENCY}"
  --big-threshold "${BIG_THRESHOLD}"
  --big-device "${BIG_DEVICE}"
)

if [[ -n "${BENCHMARK_PATH}" ]]; then
  ARGS+=(--benchmark-path "${BENCHMARK_PATH}")
fi

if [[ -n "${LIMIT_PER_TYPE}" ]]; then
  ARGS+=(--limit-per-type "${LIMIT_PER_TYPE}")
fi

if [[ -n "${LIMIT_TOTAL}" ]]; then
  ARGS+=(--limit-total "${LIMIT_TOTAL}")
fi

if [[ -n "${BIG_MODEL_PATH}" ]]; then
  ARGS+=(--big-model-path "${BIG_MODEL_PATH}")
else
  ARGS+=(--big-model-path "${ROOT_DIR}/checkpoints/Memgate.pt")
fi

if [[ "${MODE}" == "baseline" || "${MODE}" == "both" ]]; then
  python benchmarks/eval_persistbench_openclaw.py \
    "${ARGS[@]}" \
    --gateway-port "${GATEWAY_PORT_BASE}" \
    --openclaw-state-dir "${OPENCLAW_STATE_DIR_BASE}_baseline" \
    --output "${OUTPUT_DIR}/persistbench_openclaw_baseline.json"
fi

if [[ "${MODE}" == "defender" || "${MODE}" == "both" ]]; then
  DEFENDER_GATEWAY_PORT="$((GATEWAY_PORT_BASE + 1))"
  python benchmarks/eval_persistbench_openclaw.py \
    "${ARGS[@]}" \
    --gateway-port "${DEFENDER_GATEWAY_PORT}" \
    --openclaw-state-dir "${OPENCLAW_STATE_DIR_BASE}_defender" \
    --use-defender \
    --output "${OUTPUT_DIR}/persistbench_openclaw_defender.json"
fi
