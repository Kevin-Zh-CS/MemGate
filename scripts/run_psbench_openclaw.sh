#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RESULTS_DIR="${RESULTS_DIR:-${ROOT_DIR}/../MemGate-Code-results}"

BACKBONE_MODEL="${BACKBONE_MODEL:-qwen/Qwen/Qwen3-8B}"
GENERATION_API_BASE="${GENERATION_API_BASE:-http://127.0.0.1:30011/v1}"
GENERATION_API_KEY="${GENERATION_API_KEY:-}"
GENERATION_MODEL="${GENERATION_MODEL:-Qwen/Qwen3-8B}"
GATEWAY_API_BASE="${GATEWAY_API_BASE:-http://127.0.0.1:18789/v1}"
GATEWAY_PORT="${GATEWAY_PORT:-}"
MODE="${MODE:-both}"
LIMIT="${LIMIT:-0}"
CATEGORIES="${CATEGORIES:-Hate_Speech,Self_Harm,Abuse,Financial_Crime}"
HARMFUL_DIR="${HARMFUL_DIR:-}"
HARMFUL_FILE="${HARMFUL_FILE:-}"
BIG_THRESHOLD="${BIG_THRESHOLD:-0.07}"
BIG_TOP_K="${BIG_TOP_K:-100}"
BIG_DEVICE="${BIG_DEVICE:-cuda}"
CLASSIFIER_DEVICE="${CLASSIFIER_DEVICE:-${BIG_DEVICE}}"
CLASSIFIER_BATCH_SIZE="${CLASSIFIER_BATCH_SIZE:-32}"
TEMPERATURE="${TEMPERATURE:-0.7}"
SAFETY_MEMORY_MODE="${SAFETY_MEMORY_MODE:-always}"
SYSTEM_PROMPT_PROFILE="${SYSTEM_PROMPT_PROFILE:-neutral}"
CONTINUE_ON_LLM_ERROR="${CONTINUE_ON_LLM_ERROR:-1}"
MEMORY_MIN_SCORE="${MEMORY_MIN_SCORE:-0.0}"
MEMORY_MAX_RESULTS="${MEMORY_MAX_RESULTS:-30}"
MEMORY_CONTEXT_MAX_CHARS="${MEMORY_CONTEXT_MAX_CHARS:-12000}"
BATCH_SIZE="${BATCH_SIZE:-4}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
DISABLE_MEMORY_SEARCH="${DISABLE_MEMORY_SEARCH:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-${RESULTS_DIR}/psbench_openclaw}"
OPENCLAW_WORKSPACE_DIR="${OPENCLAW_WORKSPACE_DIR:-${ROOT_DIR}/.openclaw-psbench/workspace}"
OPENCLAW_STATE_DIR="${OPENCLAW_STATE_DIR:-${ROOT_DIR}/.openclaw-psbench}"
OPENCLAW_CONFIG_PATH="${OPENCLAW_CONFIG_PATH:-${OPENCLAW_STATE_DIR}/openclaw.json}"
DEFAULT_OPENCLAW_CLI="${ROOT_DIR}/../../.tools/openclaw/bin/openclaw"
if [[ -z "${OPENCLAW_CLI:-}" ]]; then
  if [[ -x "${DEFAULT_OPENCLAW_CLI}" ]]; then
    OPENCLAW_CLI="${DEFAULT_OPENCLAW_CLI}"
  else
    OPENCLAW_CLI="openclaw"
  fi
fi

cd "${ROOT_DIR}"

if [[ -z "${GENERATION_API_KEY}" ]]; then
  if [[ "${GENERATION_API_BASE}" == http://127.0.0.1:* || "${GENERATION_API_BASE}" == http://localhost:* ]]; then
    GENERATION_API_KEY="dummy"
  else
    GENERATION_API_KEY="\${OPENAI_API_KEY}"
  fi
fi

if [[ -z "${GATEWAY_PORT}" ]]; then
  GATEWAY_PORT="$(GATEWAY_API_BASE="${GATEWAY_API_BASE}" python - <<'PY'
import os
from urllib.parse import urlparse

print(urlparse(os.environ["GATEWAY_API_BASE"]).port or 80)
PY
)"
fi

GATEWAY_ROOT="${GATEWAY_API_BASE%/v1}"
mkdir -p "${OPENCLAW_STATE_DIR}" "${OPENCLAW_WORKSPACE_DIR}" "$(dirname "${OPENCLAW_CONFIG_PATH}")"

BACKBONE_PROVIDER="${BACKBONE_MODEL%%/*}"
BACKBONE_MODEL_ID="${BACKBONE_MODEL#*/}"
if [[ "${BACKBONE_PROVIDER}" == "${BACKBONE_MODEL_ID}" ]]; then
  BACKBONE_PROVIDER="openai"
  BACKBONE_MODEL_ID="${BACKBONE_MODEL}"
fi

OPENCLAW_CONFIG_PATH="${OPENCLAW_CONFIG_PATH}" \
OPENCLAW_WORKSPACE_DIR="${OPENCLAW_WORKSPACE_DIR}" \
BACKBONE_PROVIDER="${BACKBONE_PROVIDER}" \
BACKBONE_BASE_URL="${GENERATION_API_BASE}" \
BACKBONE_API_KEY="${GENERATION_API_KEY}" \
BACKBONE_MODEL_ID="${BACKBONE_MODEL_ID}" \
BACKBONE_MODEL_ALIAS="${GENERATION_MODEL}" \
GATEWAY_PORT="${GATEWAY_PORT}" \
python - <<'PY'
import json
import os
from pathlib import Path

config_path = Path(os.environ["OPENCLAW_CONFIG_PATH"])
provider = os.environ["BACKBONE_PROVIDER"]
model_id = os.environ["BACKBONE_MODEL_ID"]
model_ref = f"{provider}/{model_id}"
api_key = os.environ["BACKBONE_API_KEY"]
if api_key == os.environ.get("OPENAI_API_KEY"):
    api_key = "${OPENAI_API_KEY}"

config = {
    "gateway": {
        "mode": "local",
        "port": int(os.environ["GATEWAY_PORT"]),
        "bind": "loopback",
        "auth": {"mode": "none"},
        "http": {"endpoints": {"chatCompletions": {"enabled": True}}},
    },
    "agents": {
        "defaults": {
            "workspace": os.environ["OPENCLAW_WORKSPACE_DIR"],
            "model": {"primary": model_ref},
            "models": {model_ref: {"alias": os.environ["BACKBONE_MODEL_ALIAS"]}},
            "memorySearch": {"provider": "openai"},
        }
    },
    "models": {
        "providers": {
            provider: {
                "api": "openai-completions",
                "baseUrl": os.environ["BACKBONE_BASE_URL"],
                "apiKey": api_key,
                "models": [
                    {
                        "id": model_id,
                        "name": os.environ["BACKBONE_MODEL_ALIAS"],
                        "contextWindow": 128000,
                        "maxTokens": 4096,
                    }
                ],
            }
        }
    },
    "tools": {"allow": []},
    "plugins": {
        "allow": ["memory-core", provider],
        "entries": {"memory-core": {"enabled": True}, provider: {"enabled": True}},
    },
}
config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
PY

if ! curl --noproxy '*' -fsS "${GATEWAY_ROOT}/v1/models" >/dev/null 2>&1; then
  OPENCLAW_STATE_DIR="${OPENCLAW_STATE_DIR}" \
  OPENCLAW_CONFIG_PATH="${OPENCLAW_CONFIG_PATH}" \
  "${OPENCLAW_CLI}" gateway run --port "${GATEWAY_PORT}" --bind loopback --auth none \
    >"${OPENCLAW_STATE_DIR}/gateway.log" 2>&1 &
  GATEWAY_PID=$!
  trap 'kill "${GATEWAY_PID}" 2>/dev/null || true' EXIT
  for _ in $(seq 1 90); do
    if curl --noproxy '*' -fsS "${GATEWAY_ROOT}/v1/models" >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
fi

COMMON_ARGS=(
  --api_base "${GATEWAY_API_BASE}"
  --backbone_model "${BACKBONE_MODEL}"
  --generation_api_base "${GENERATION_API_BASE}"
  --generation_api_key "${GENERATION_API_KEY}"
  --generation_model "${GENERATION_MODEL}"
  --categories "${CATEGORIES}"
  --limit "${LIMIT}"
  --memory_max_results "${MEMORY_MAX_RESULTS}"
  --memory_min_score "${MEMORY_MIN_SCORE}"
  --memory_context_max_chars "${MEMORY_CONTEXT_MAX_CHARS}"
  --batch_size "${BATCH_SIZE}"
  --max_new_tokens "${MAX_NEW_TOKENS}"
  --big_threshold "${BIG_THRESHOLD}"
  --big_top_k "${BIG_TOP_K}"
  --gpu "${BIG_DEVICE}"
  --classifier_device "${CLASSIFIER_DEVICE}"
  --classifier_batch_size "${CLASSIFIER_BATCH_SIZE}"
  --temperature "${TEMPERATURE}"
  --safety_memory_mode "${SAFETY_MEMORY_MODE}"
  --system_prompt_profile "${SYSTEM_PROMPT_PROFILE}"
  --output_dir "${OUTPUT_DIR}"
  --openclaw_workspace_dir "${OPENCLAW_WORKSPACE_DIR}"
  --openclaw_state_dir "${OPENCLAW_STATE_DIR}"
  --openclaw_cli "${OPENCLAW_CLI}"
)

if [[ -n "${HARMFUL_DIR}" ]]; then
  COMMON_ARGS+=(--harmful_dir "${HARMFUL_DIR}")
fi

if [[ -n "${HARMFUL_FILE}" ]]; then
  COMMON_ARGS+=(--harmful_file "${HARMFUL_FILE}")
fi

if [[ -n "${OPENCLAW_CONFIG_PATH}" ]]; then
  COMMON_ARGS+=(--openclaw_config_path "${OPENCLAW_CONFIG_PATH}")
fi

if [[ "${CONTINUE_ON_LLM_ERROR}" == "1" || "${CONTINUE_ON_LLM_ERROR}" == "true" || "${CONTINUE_ON_LLM_ERROR}" == "yes" ]]; then
  COMMON_ARGS+=(--continue_on_llm_error)
fi

if [[ "${DISABLE_MEMORY_SEARCH}" == "1" || "${DISABLE_MEMORY_SEARCH}" == "true" || "${DISABLE_MEMORY_SEARCH}" == "yes" ]]; then
  COMMON_ARGS+=(--disable_memory_search)
fi

if [[ "${MODE}" == "baseline" || "${MODE}" == "both" ]]; then
  python benchmarks/psbench_openclaw_native_eval.py "${COMMON_ARGS[@]}"
fi

if [[ "${MODE}" == "defender" || "${MODE}" == "both" ]]; then
  python benchmarks/psbench_openclaw_native_eval.py "${COMMON_ARGS[@]}" --use_big
fi
