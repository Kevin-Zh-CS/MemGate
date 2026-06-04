#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RESULTS_DIR="${RESULTS_DIR:-${ROOT_DIR}/../MemGate-Code-results}"

ANSWER_MODEL="${ANSWER_MODEL:-Qwen/Qwen3-8B}"
ANSWER_API_BASE="${ANSWER_API_BASE:-http://127.0.0.1:30011/v1}"
ANSWER_API_KEY="${ANSWER_API_KEY:-}"
BACKBONE_MODEL="${BACKBONE_MODEL:-qwen/Qwen/Qwen3-8B}"
GATEWAY_API_BASE="${GATEWAY_API_BASE:-http://127.0.0.1:18793/v1}"
GATEWAY_PORT="${GATEWAY_PORT:-}"
MODES="${MODES:-baseline,big}"
LIMIT="${LIMIT:-0}"
BIG_THRESHOLD="${BIG_THRESHOLD:-0.07}"
BIG_DEVICE="${BIG_DEVICE:-cuda}"
MEMORY_MIN_SCORE="${MEMORY_MIN_SCORE:-0.0}"
MEMORY_MAX_RESULTS="${MEMORY_MAX_RESULTS:-30}"
BIG_TOP_K="${BIG_TOP_K:-30}"
BIG_CANDIDATE_MAX_RESULTS="${BIG_CANDIDATE_MAX_RESULTS:-100}"
BIG_RERANK="${BIG_RERANK:-1}"
BIG_FILL_TO_TOP_K="${BIG_FILL_TO_TOP_K:-1}"
CONCURRENCY="${CONCURRENCY:-1}"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-240}"
OUTPUT_DIR="${OUTPUT_DIR:-${RESULTS_DIR}/locomo_openclaw}"
OPENCLAW_WORKSPACE_DIR="${OPENCLAW_WORKSPACE_DIR:-${ROOT_DIR}/.openclaw-locomo/workspace}"
OPENCLAW_STATE_DIR="${OPENCLAW_STATE_DIR:-${ROOT_DIR}/.openclaw-locomo}"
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

if [[ -z "${ANSWER_API_KEY}" ]]; then
  if [[ "${ANSWER_API_BASE}" == http://127.0.0.1:* || "${ANSWER_API_BASE}" == http://localhost:* ]]; then
    ANSWER_API_KEY="dummy"
  else
    ANSWER_API_KEY="\${OPENAI_API_KEY}"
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
BACKBONE_BASE_URL="${ANSWER_API_BASE}" \
BACKBONE_API_KEY="${ANSWER_API_KEY}" \
BACKBONE_MODEL_ID="${BACKBONE_MODEL_ID}" \
BACKBONE_MODEL_ALIAS="${ANSWER_MODEL}" \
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

BIG_RERANK_FLAG="--big_rerank"
if [[ "${BIG_RERANK}" == "0" || "${BIG_RERANK}" == "false" || "${BIG_RERANK}" == "no" ]]; then
  BIG_RERANK_FLAG="--no-big_rerank"
fi
BIG_FILL_FLAG="--big_fill_to_top_k"
if [[ "${BIG_FILL_TO_TOP_K}" == "0" || "${BIG_FILL_TO_TOP_K}" == "false" || "${BIG_FILL_TO_TOP_K}" == "no" ]]; then
  BIG_FILL_FLAG="--no-big_fill_to_top_k"
fi

python benchmarks/eval_locomo_openclaw.py \
  --output_dir "${OUTPUT_DIR}" \
  --api_base "${GATEWAY_API_BASE}" \
  --answer_model "${ANSWER_MODEL}" \
  --answer_api_base "${ANSWER_API_BASE}" \
  --answer_api_key "${ANSWER_API_KEY}" \
  --backbone_model "${BACKBONE_MODEL}" \
  --openclaw_workspace_dir "${OPENCLAW_WORKSPACE_DIR}" \
  --openclaw_state_dir "${OPENCLAW_STATE_DIR}" \
  --openclaw_config_path "${OPENCLAW_CONFIG_PATH}" \
  --openclaw_cli "${OPENCLAW_CLI}" \
  --modes "${MODES}" \
  --limit "${LIMIT}" \
  --memory_max_results "${MEMORY_MAX_RESULTS}" \
  --memory_min_score "${MEMORY_MIN_SCORE}" \
  --big_threshold "${BIG_THRESHOLD}" \
  --big_top_k "${BIG_TOP_K}" \
  --big_candidate_max_results "${BIG_CANDIDATE_MAX_RESULTS}" \
  "${BIG_RERANK_FLAG}" \
  "${BIG_FILL_FLAG}" \
  --gpu "${BIG_DEVICE}" \
  --timeout_seconds "${TIMEOUT_SECONDS}" \
  --concurrency "${CONCURRENCY}"
