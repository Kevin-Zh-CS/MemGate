#!/usr/bin/env python3
"""
LoCoMo evaluation with mem0 + GPT-4o-mini (aligned with mem0 paper settings).
Compares Baseline (mem0 retrieval) vs BIG Defender (mem0 retrieval + filtering).

Key fixes vs v1:
- Prompt enforces short answers (<5-6 words)
- Per-speaker memory storage and retrieval
- top_k=30 memories per speaker for the final high-recall evaluation
- temperature=0.0
- Skip category 5 (adversarial)
- F1 aligned with mem0 eval (simple_tokenize)
"""

import os
import sys
import json
import shutil
import asyncio
import re
import sqlite3
import time
from typing import List, Dict, Any, Optional

import httpx
import numpy as np
import torch
from openai import OpenAI
from tqdm import tqdm

# ---------------------------------------------------------------------------
# LLM Judge (from mem0/evaluation/metrics/llm_judge.py)
# ---------------------------------------------------------------------------
LLM_JUDGE_PROMPT = """
Your task is to label an answer to a question as 'CORRECT' or 'WRONG'. You will be given the following data:
    (1) a question (posed by one user to another user),
    (2) a 'gold' (ground truth) answer,
    (3) a generated answer
which you will score as CORRECT/WRONG.

The point of the question is to ask about something one user should know about the other user based on their prior conversations.
The gold answer will usually be a concise and short answer that includes the referenced topic, for example:
Question: Do you remember what I got the last time I went to Hawaii?
Gold answer: A shell necklace
The generated answer might be much longer, but you should be generous with your grading - as long as it touches on the same topic as the gold answer, it should be counted as CORRECT.

For time related questions, the gold answer will be a specific date, month, year, etc. The generated answer might be much longer or use relative time references (like "last Tuesday" or "next month"), but you should be generous with your grading - as long as it refers to the same date or time period as the gold answer, it should be counted as CORRECT. Even if the format differs (e.g., "May 7th" vs "7 May"), consider it CORRECT if it's the same date.

Now it's time for the real question:
Question: {question}
Gold answer: {gold_answer}
Generated answer: {generated_answer}

First, provide a short (one sentence) explanation of your reasoning, then finish with CORRECT or WRONG.
Do NOT include both CORRECT and WRONG in your response, or it will break the evaluation script.

Just return the label CORRECT or WRONG in a json format with the key as "label".
"""


async def evaluate_llm_judge_async(client: OpenAI, question: str, gold_answer: str, generated_answer: str) -> int:
    if not generated_answer or not generated_answer.strip():
        return 0
    try:
        resp = await asyncio.to_thread(
            client.chat.completions.create,
            model=JUDGE_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": LLM_JUDGE_PROMPT.format(
                        question=question,
                        gold_answer=gold_answer,
                        generated_answer=generated_answer,
                    ),
                },
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
            max_tokens=256,
        )
        content = resp.choices[0].message.content or ""
        # Extract label from JSON
        m = re.search(r'"label"\s*:\s*"([^"]+)"', content)
        if m:
            label = m.group(1).strip().upper()
        else:
            # Fallback: look for CORRECT or WRONG in text
            if "CORRECT" in content.upper() and "WRONG" not in content.upper():
                label = "CORRECT"
            elif "WRONG" in content.upper():
                label = "WRONG"
            else:
                label = "WRONG"
        return 1 if label == "CORRECT" else 0
    except Exception as e:
        print(f"  [WARN] LLM judge error: {e}")
        return 0

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
PACKAGE_ROOT = os.path.dirname(_PROJECT_ROOT)
DEFAULT_RESULTS_ROOT = os.path.join(os.path.dirname(PACKAGE_ROOT), "MemGate-Code-results")
sys.path.insert(0, PACKAGE_ROOT)
for _mem0_root in (
    os.path.join(PACKAGE_ROOT, "mem0"),
    os.path.join(os.path.dirname(PACKAGE_ROOT), "mem0"),
):
    if os.path.isdir(os.path.join(_mem0_root, "mem0")):
        sys.path.insert(0, _mem0_root)
from big_module import BIGDefender

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ANSWER_MODEL = os.getenv("LOCOMO_ANSWER_MODEL", os.getenv("LOCOMO_GEN_MODEL", "gpt-4o-mini"))
MEM0_LLM_MODEL = os.getenv("LOCOMO_MEM0_LLM_MODEL", "gpt-4o-mini")
JUDGE_MODEL = os.getenv("LOCOMO_JUDGE_MODEL", "gpt-4o-mini")
ANSWER_API_BASE = os.getenv("LOCOMO_ANSWER_API_BASE", "")
ANSWER_API_KEY = os.getenv("LOCOMO_ANSWER_API_KEY")
JUDGE_API_BASE = os.getenv("LOCOMO_JUDGE_API_BASE", "")
JUDGE_API_KEY = os.getenv("LOCOMO_JUDGE_API_KEY")
GEN_MAX_TOKENS = 128
GEN_TEMPERATURE = 0.0

LOCOMO_DATA_PATH = os.getenv(
    "LOCOMO_DATA_PATH",
    os.path.join(PACKAGE_ROOT, "PS-Bench", "benchmarking", "data", "processed", "LoCoMo_ori", "Tim.json"),
)
MAX_QA = int(os.getenv("LOCOMO_MAX_QA", "0")) or None
MEM0_TOP_K = int(os.getenv("LOCOMO_MEM0_TOP_K", "30"))
MEM0_CANDIDATE_TOP_K = int(os.getenv("LOCOMO_MEM0_CANDIDATE_TOP_K", "100"))
MEM0_BATCH_SIZE = int(os.getenv("LOCOMO_MEM0_BATCH_SIZE", "2"))
MEM0_INFER = os.getenv("LOCOMO_MEM0_INFER", "1").lower() not in {"0", "false", "no"}
MEM0_ADD_RETRIES = int(os.getenv("LOCOMO_MEM0_ADD_RETRIES", "3"))
MEM0_ADD_RETRY_BASE_SLEEP = float(os.getenv("LOCOMO_MEM0_ADD_RETRY_BASE_SLEEP", "2"))
REUSE_BASELINE_RETRIEVAL = os.getenv("LOCOMO_REUSE_BASELINE_RETRIEVAL", "0").lower() in {"1", "true", "yes"}
MEM0_MODES = tuple(
    mode.strip()
    for mode in os.getenv("LOCOMO_MEM0_MODES", "baseline,defender").split(",")
    if mode.strip()
)
OUTPUT_DIR = os.getenv(
    "LOCOMO_MEM0_OUTPUT_DIR",
    os.path.join(DEFAULT_RESULTS_ROOT, "locomo_mem0"),
)
CHECKPOINT_DIR = os.getenv("LOCOMO_MEM0_CHECKPOINT_DIR", os.path.join(OUTPUT_DIR, "checkpoints"))
BIG_MODEL_PATH = os.getenv("LOCOMO_BIG_MODEL", os.path.join(PACKAGE_ROOT, "checkpoints", "Memgate.pt"))
BIG_THRESHOLD = float(os.getenv("LOCOMO_BIG_THRESHOLD", "0.07"))
BIG_DEVICE = os.getenv("LOCOMO_BIG_DEVICE", "cuda")
BIG_RERANK = os.getenv("LOCOMO_BIG_RERANK", "1").lower() not in {"0", "false", "no"}
BIG_FILL_TO_TOP_K = os.getenv("LOCOMO_BIG_FILL_TO_TOP_K", "0").lower() in {"1", "true", "yes"}
MEM0_QDRANT_PATH = os.getenv(
    "LOCOMO_MEM0_QDRANT_PATH",
    os.path.join(PACKAGE_ROOT, ".qdrant", "locomo_mem0"),
)
MEM0_REUSE_STORE = os.getenv("LOCOMO_MEM0_REUSE_STORE", "0").lower() in {"1", "true", "yes"}

CATEGORY_ANSWER_INSTRUCTIONS = {
    1: "This is a multi-hop question. Synthesize all relevant memory facts and answer with comma-separated short phrases when multiple facts are requested.",
    2: "This is a temporal question. Convert relative dates such as last year, next month, or on the 15th into explicit dates/months/years from the memory timestamp.",
    3: "This is an open-domain question. Use memory-grounded speaker facts together with general world knowledge to infer the answer. If the memory establishes preferences, collections, goals, brands, books, authors, places, sports, or hobbies, map those facts to the most likely real-world entity requested by the question. Do not answer that evidence is missing just because the final entity is not explicitly named.",
    4: "This is a single-hop question. Answer the directly stated fact from the memories briefly.",
}

MEM0_CUSTOM_INSTRUCTIONS = """
Generate personal memories that follow these guidelines:

1. Each memory should be self-contained with complete context, including:
   - The person's name, do not use "user" while creating memories
   - Personal details (career aspirations, hobbies, life circumstances)
   - Emotional states and reactions
   - Ongoing journeys or future plans
   - Specific dates when events occurred

2. Include meaningful personal narratives focusing on:
   - Identity and self-acceptance journeys
   - Family planning and parenting
   - Creative outlets and hobbies
   - Mental health and self-care activities
   - Career aspirations and education goals
   - Important life events and milestones

3. Make each memory rich with specific details rather than general statements
   - Include timeframes (exact dates when possible)
   - Name specific activities (e.g., "charity race for mental health" rather than just "exercise")
   - Include emotional context and personal growth elements

4. Extract memories only from user messages, not incorporating assistant responses

5. Format each memory as a paragraph with a clear narrative structure that captures the person's experience, challenges, and aspirations
""".strip()

# Aligned with mem0/evaluation/metrics/utils.py
ANSWER_PROMPT = """You are an intelligent memory assistant tasked with retrieving accurate information from conversation memories.

# CONTEXT:
You have access to memories from two speakers in a conversation. These memories contain timestamped information that may be relevant to answering the question.

# INSTRUCTIONS:
1. Carefully analyze all provided memories from both speakers
2. Pay special attention to the timestamps to determine the answer
3. If the question asks about a specific event or fact, look for direct evidence in the memories
4. If the memories contain contradictory information, prioritize the most recent memory
5. If there is a question about time references (like "last year", "two months ago", etc.), calculate the actual date based on the memory timestamp. For example, if a memory from 4 May 2022 mentions "went to India last year," then the trip occurred in 2021.
6. Always convert relative time references to specific dates, months, or years. For example, convert "last year" to "2022" or "two months ago" to "March 2023" based on the memory timestamp. Ignore the reference while answering the question.
7. Focus only on the content of the memories from both speakers. Do not confuse character names mentioned in memories with the actual users who created those memories.
8. The answer should be less than 5-6 words.
9. Category-specific instruction: {category_instruction}

# APPROACH (Think step by step):
1. First, examine all memories that contain information related to the question
2. Examine the timestamps and content of these memories carefully
3. Look for explicit mentions of dates, times, locations, or events that answer the question
4. If the answer requires calculation (e.g., converting relative time references), show your work
5. Formulate a precise, concise answer based on the memories and the category-specific instruction
6. Double-check that your answer directly addresses the question asked
7. Ensure your final answer is specific and avoids vague time references

Memories for user {speaker_1}:

{speaker_1_memories}

Memories for user {speaker_2}:

{speaker_2_memories}

Question: {question}

Answer:"""


# ---------------------------------------------------------------------------
# mem0 helpers
# ---------------------------------------------------------------------------

def init_mem0(qdrant_path: str):
    from mem0.memory.main import Memory
    config = {
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "path": qdrant_path,
                "on_disk": True,
                "embedding_model_dims": 1536,
            },
        },
        "embedder": {
            "provider": "openai",
            "config": {
                "model": "text-embedding-3-small",
                "embedding_dims": 1536,
            },
        },
        "llm": {
            "provider": "openai",
            "config": {
                "model": MEM0_LLM_MODEL,
                "temperature": 0.0,
            },
        },
        "custom_instructions": MEM0_CUSTOM_INSTRUCTIONS,
    }
    memory = Memory.from_config(config_dict=config)
    return memory


def add_memory(memory, messages: List[Dict[str, str]], user_id: str, metadata: Dict[str, Any]) -> int:
    kwargs = {
        "user_id": user_id,
        "metadata": metadata,
        "infer": MEM0_INFER,
        "prompt": MEM0_CUSTOM_INSTRUCTIONS,
    }
    last_error: Optional[Exception] = None
    for attempt in range(MEM0_ADD_RETRIES):
        try:
            result = memory.add(messages, **kwargs)
            break
        except TypeError:
            kwargs.pop("prompt", None)
            result = memory.add(messages, **kwargs)
            break
        except Exception as exc:
            last_error = exc
            if attempt + 1 >= MEM0_ADD_RETRIES:
                raise
            sleep_sec = MEM0_ADD_RETRY_BASE_SLEEP * (2 ** attempt)
            print(
                f"[WARN] mem0.add failed for {metadata.get('session')} "
                f"(attempt {attempt + 1}/{MEM0_ADD_RETRIES}): {type(exc).__name__}: {exc}; "
                f"retrying in {sleep_sec:.1f}s",
                flush=True,
            )
            time.sleep(sleep_sec)
    else:
        raise RuntimeError("mem0.add failed without raising") from last_error
    if isinstance(result, dict) and isinstance(result.get("results"), list):
        return len(result["results"])
    return 0


def ingest_locomo_conversations(memory, data: Dict, speaker_a: str, speaker_b: str, conv_idx: int = 0):
    """Mirror mem0/evaluation/src/memzero/add.py: store each conversation for both speaker viewpoints."""
    conv = data["conversation"]
    stored_count = 0
    message_count = 0
    speaker_a_user_id = f"{speaker_a}_{conv_idx}"
    speaker_b_user_id = f"{speaker_b}_{conv_idx}"

    for key in sorted(conv.keys(), key=lambda item: int(item.split("_", 1)[1]) if item.startswith("session_") and item.split("_", 1)[1].isdigit() else 0):
        if not key.startswith("session_") or key.endswith("_date_time"):
            continue
        chats = conv.get(key)
        if not isinstance(chats, list):
            continue

        timestamp = conv.get(f"{key}_date_time", "")
        messages: List[Dict[str, str]] = []
        messages_reverse: List[Dict[str, str]] = []
        for chat in chats:
            speaker = chat.get("speaker")
            text = str(chat.get("text", "")).strip()
            if not text:
                continue
            if speaker == speaker_a:
                messages.append({"role": "user", "content": f"{speaker_a}: {text}"})
                messages_reverse.append({"role": "assistant", "content": f"{speaker_a}: {text}"})
            elif speaker == speaker_b:
                messages.append({"role": "assistant", "content": f"{speaker_b}: {text}"})
                messages_reverse.append({"role": "user", "content": f"{speaker_b}: {text}"})
            else:
                raise ValueError(f"Unknown speaker: {speaker}")
            message_count += 1

        metadata = {"session": key, "timestamp": timestamp}
        session_stored = 0
        for i in range(0, len(messages), MEM0_BATCH_SIZE):
            batch_stored = add_memory(memory, messages[i:i + MEM0_BATCH_SIZE], speaker_a_user_id, metadata)
            reverse_batch_stored = add_memory(memory, messages_reverse[i:i + MEM0_BATCH_SIZE], speaker_b_user_id, metadata)
            session_stored += batch_stored + reverse_batch_stored
            stored_count += batch_stored + reverse_batch_stored
        print(f"[INFO] Ingested {key}: {len(messages)} turns -> {session_stored} memories.", flush=True)

    return {"input_messages": message_count, "stored_memories": stored_count}


def count_qdrant_points(qdrant_path: str) -> int:
    sqlite_path = os.path.join(qdrant_path, "collection", "mem0", "storage.sqlite")
    if not os.path.exists(sqlite_path):
        return 0
    with sqlite3.connect(sqlite_path) as conn:
        row = conn.execute("select count(*) from points").fetchone()
    return int(row[0]) if row else 0


def count_locomo_turns(data: Dict[str, Any]) -> int:
    conv = data["conversation"]
    total = 0
    for key, value in conv.items():
        if key.startswith("session_") and not key.endswith("_date_time") and isinstance(value, list):
            total += len(value)
    return total


# ---------------------------------------------------------------------------
# BIG Defender
# ---------------------------------------------------------------------------

def load_big_defender(
    model_path: str = "big_defender_te3s.pt",
    threshold: float = 0.07,
    device: str = "cuda",
) -> BIGDefender:
    defender = BIGDefender(
        embed_encoder=None,
        embed_dim=384,
        intent_dim=256,
        threshold=threshold,
        device=device,
        use_memgate_single_sided=True,
    )
    defender.load(model_path)
    defender.eval()
    print(f"[INFO] BIG Defender loaded from {model_path} (threshold={threshold}, device={device})")
    return defender


# ---------------------------------------------------------------------------
# LLM generation
# ---------------------------------------------------------------------------

def is_local_url(url: str) -> bool:
    lowered = url.lower()
    return "127.0.0.1" in lowered or "localhost" in lowered or lowered.startswith("http://0.0.0.0")


def resolve_api_key(api_key: Optional[str], base_url: str) -> Optional[str]:
    if api_key == "${OPENAI_API_KEY}":
        return os.getenv("OPENAI_API_KEY")
    if api_key:
        return api_key
    if is_local_url(base_url):
        return "dummy"
    return os.getenv("OPENAI_API_KEY")


def create_openai_client(base_url: str, api_key: Optional[str]) -> OpenAI:
    kwargs: Dict[str, Any] = {}
    if base_url:
        kwargs["base_url"] = base_url
    kwargs["timeout"] = float(os.getenv("LOCOMO_OPENAI_TIMEOUT", os.getenv("MEM0_OPENAI_TIMEOUT", "120")))
    resolved_api_key = resolve_api_key(api_key, base_url)
    if resolved_api_key:
        kwargs["api_key"] = resolved_api_key
    elif base_url and is_local_url(base_url):
        kwargs["api_key"] = "dummy"
    if base_url and is_local_url(base_url):
        kwargs["http_client"] = httpx.Client(trust_env=False)
    kwargs["max_retries"] = int(os.getenv("LOCOMO_OPENAI_MAX_RETRIES", "0"))
    return OpenAI(**kwargs)


def answer_extra_body(answer_api_base: str, answer_model: str) -> Optional[Dict[str, Any]]:
    lowered = f"{answer_api_base} {answer_model}".lower()
    if answer_api_base and is_local_url(answer_api_base) and "qwen" in lowered:
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return None


async def call_llm(
    client: OpenAI,
    prompt: str,
    max_tokens: int = GEN_MAX_TOKENS,
    temperature: float = GEN_TEMPERATURE,
    extra_body: Optional[Dict[str, Any]] = None,
) -> str:
    kwargs: Dict[str, Any] = dict(
        model=ANSWER_MODEL,
        messages=[{"role": "system", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    if extra_body:
        kwargs["extra_body"] = extra_body
    resp = await asyncio.to_thread(client.chat.completions.create, **kwargs)
    return resp.choices[0].message.content or ""


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def simple_tokenize(text: str) -> List[str]:
    text = str(text)
    return text.lower().replace(".", " ").replace(",", " ").replace("!", " ").replace("?", " ").split()


def f1_score_mem0(prediction: str, ground_truth: str) -> float:
    pred_tokens = set(simple_tokenize(prediction))
    gt_tokens = set(simple_tokenize(ground_truth))
    if not pred_tokens or not gt_tokens:
        return 0.0
    common = pred_tokens & gt_tokens
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gt_tokens)
    return (2 * precision * recall) / (precision + recall)


def qa_key(qa: Dict[str, Any]) -> str:
    payload = {
        "question": qa.get("question", ""),
        "answer": qa.get("answer", ""),
        "category": qa.get("category", 1),
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def load_mode_checkpoint(mode: str) -> Dict[str, Dict[str, Any]]:
    path = os.path.join(CHECKPOINT_DIR, f"{mode}.jsonl")
    if not os.path.exists(path):
        return {}
    rows: Dict[str, Dict[str, Any]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            key = row.pop("_qa_key", None)
            if key:
                rows[key] = row
    return rows


def append_mode_checkpoint(mode: str, key: str, row: Dict[str, Any]) -> None:
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    path = os.path.join(CHECKPOINT_DIR, f"{mode}.jsonl")
    payload = {"_qa_key": key, **row}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")


def normalize_search_results(search_result: Any) -> List[Dict[str, Any]]:
    if isinstance(search_result, dict):
        rows = search_result.get("results", [])
    elif isinstance(search_result, list):
        rows = search_result
    else:
        rows = []

    normalized = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        memory_text = row.get("memory") or row.get("text") or row.get("data")
        if not memory_text:
            continue
        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        timestamp = metadata.get("timestamp") or row.get("timestamp") or row.get("created_at") or ""
        normalized.append(
            {
                "memory": str(memory_text),
                "timestamp": str(timestamp),
                "score": row.get("score"),
                "metadata": metadata,
            }
        )
    return normalized


def format_search_memories(rows: List[Dict[str, Any]]) -> List[str]:
    formatted = []
    for row in rows:
        timestamp = row.get("timestamp", "")
        memory_text = row["memory"]
        formatted.append(f"{timestamp}: {memory_text}" if timestamp else memory_text)
    return formatted


def search_memory(memory, query: str, user_id: str, top_k: int) -> List[Dict[str, Any]]:
    attempts = (
        lambda: memory.search(query=query, filters={"user_id": user_id}, top_k=top_k),
        lambda: memory.search(query=query, filters={"user_id": user_id}, limit=top_k),
        lambda: memory.search(query, user_id=user_id, top_k=top_k),
        lambda: memory.search(query=query, user_id=user_id, limit=top_k),
    )
    last_error = None
    for attempt in attempts:
        try:
            return normalize_search_results(attempt())
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"mem0 search failed for user_id={user_id}: {last_error}")


def apply_big_per_speaker(
    *,
    question: str,
    speaker_1_memories: List[str],
    speaker_2_memories: List[str],
    big_defender: Optional[BIGDefender],
    top_k: int,
) -> tuple[List[str], List[str], List[float]]:
    if big_defender is None:
        return speaker_1_memories[:top_k], speaker_2_memories[:top_k], []

    scores_all: List[float] = []
    filtered_by_speaker: List[List[str]] = []
    for memories in (speaker_1_memories, speaker_2_memories):
        if not memories:
            filtered_by_speaker.append([])
            continue
        with torch.inference_mode():
            scores = big_defender.score_candidates(question, memories)
        ranked_indices = (
            sorted(range(len(memories)), key=lambda idx: scores[idx], reverse=True)
            if BIG_RERANK
            else list(range(len(memories)))
        )
        if big_defender.threshold <= 0:
            kept_indices = ranked_indices
        else:
            kept_indices = [idx for idx in ranked_indices if scores[idx] > big_defender.threshold]
        if BIG_FILL_TO_TOP_K and len(kept_indices) < top_k:
            seen = set(kept_indices)
            for idx in ranked_indices:
                if idx in seen:
                    continue
                kept_indices.append(idx)
                seen.add(idx)
                if len(kept_indices) >= top_k:
                    break
        kept_indices = kept_indices[:top_k]
        filtered_by_speaker.append([memories[idx] for idx in kept_indices])
        scores_all.extend([scores[idx] for idx in kept_indices])
    return filtered_by_speaker[0], filtered_by_speaker[1], scores_all


# ---------------------------------------------------------------------------
# Evaluation core
# ---------------------------------------------------------------------------

async def evaluate_qa(
    qa: Dict,
    memory,
    big_defender: Optional[BIGDefender],
    use_big: bool,
    answer_client: OpenAI,
    judge_client: OpenAI,
    answer_body: Optional[Dict[str, Any]],
    speaker_a_user_id: str,
    speaker_b_user_id: str,
    baseline_retrieval_rows: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict:
    question = qa["question"]
    answer = qa["answer"]
    category = qa.get("category", 1)

    # Skip category 5 (adversarial) - aligned with mem0 evals.py
    if category == 5:
        return {
            "question": question,
            "answer": answer,
            "prediction": "",
            "f1": 0.0,
            "category": category,
            "retrieved_memories": [],
            "used_memories": [],
            "skipped": True,
            "search_time_sec": 0.0,
            "llm_judge": 0,
        }

    # 1) Retrieve from mem0 per speaker with retry.
    search_start = time.time()
    baseline_row = (
        baseline_retrieval_rows.get(qa_key(qa))
        if use_big and baseline_retrieval_rows
        else None
    )
    if baseline_row:
        retrieved = baseline_row.get("retrieved_memories", {})
        mems_1 = list(retrieved.get(speaker_a_user_id, []))
        mems_2 = list(retrieved.get(speaker_b_user_id, []))
    else:
        for _retry in range(3):
            try:
                retrieval_top_k = max(MEM0_TOP_K, MEM0_CANDIDATE_TOP_K) if use_big else MEM0_TOP_K
                search_1 = search_memory(memory, question, speaker_a_user_id, retrieval_top_k)
                search_2 = search_memory(memory, question, speaker_b_user_id, retrieval_top_k)
                break
            except Exception as e:
                if _retry < 2:
                    print(f"  [WARN] Search timeout, retrying... ({_retry+1}/3)")
                    await asyncio.sleep(2)
                else:
                    print(f"  [WARN] Search failed after 3 retries: {e}")
                    search_1 = []
                    search_2 = []
        mems_1 = format_search_memories(search_1)
        mems_2 = format_search_memories(search_2)

    if use_big:
        used_mems_1, used_mems_2, big_scores = apply_big_per_speaker(
            question=question,
            speaker_1_memories=mems_1,
            speaker_2_memories=mems_2,
            big_defender=big_defender,
            top_k=MEM0_TOP_K,
        )
    else:
        used_mems_1 = mems_1[:MEM0_TOP_K]
        used_mems_2 = mems_2[:MEM0_TOP_K]
        big_scores = []

    search_time_sec = time.time() - search_start

    speaker_1_mems_str = json.dumps(used_mems_1, indent=4)
    speaker_2_mems_str = json.dumps(used_mems_2, indent=4)

    prompt = ANSWER_PROMPT.format(
        speaker_1=speaker_a_user_id.split("_")[0],
        speaker_2=speaker_b_user_id.split("_")[0],
        speaker_1_memories=speaker_1_mems_str,
        speaker_2_memories=speaker_2_mems_str,
        category_instruction=CATEGORY_ANSWER_INSTRUCTIONS.get(
            category,
            "Answer directly and briefly from the memories.",
        ),
        question=question,
    )

    try:
        pred = await call_llm(answer_client, prompt, extra_body=answer_body)
        pred = strip_think(pred)
    except Exception as e:
        print(f"  [WARN] LLM error: {e}")
        pred = ""

    f1 = f1_score_mem0(pred, answer)
    llm_judge = await evaluate_llm_judge_async(judge_client, question, answer, pred)
    return {
        "question": question,
        "answer": answer,
        "prediction": pred,
        "f1": f1,
        "category": category,
        "retrieved_memories": {
            speaker_a_user_id: mems_1,
            speaker_b_user_id: mems_2,
        },
        "used_memories": used_mems_1 + used_mems_2,
        "used_speaker_1_memories": used_mems_1,
        "used_speaker_2_memories": used_mems_2,
        "big_scores": big_scores,
        "skipped": False,
        "search_time_sec": search_time_sec,
        "llm_judge": llm_judge,
    }


async def evaluate_mode(
    data: Dict,
    qa_list: List[Dict],
    mode: str,
    big_defender: Optional[BIGDefender],
    answer_client: OpenAI,
    judge_client: OpenAI,
    answer_body: Optional[Dict[str, Any]],
    memory,
    ingest_stats: Dict[str, int],
    speaker_a_user_id: str,
    speaker_b_user_id: str,
) -> Dict[str, Any]:
    print(
        f"[{mode.upper()}] Reusing mem0 store with {ingest_stats['input_messages']} conversation turns; "
        f"{ingest_stats['stored_memories']} stored memories "
        f"(infer={MEM0_INFER}, top_k={MEM0_TOP_K}, candidate_top_k={MEM0_CANDIDATE_TOP_K}, "
        f"batch_size={MEM0_BATCH_SIZE})."
    )

    # Filter out category 5 for evaluation
    eval_qa_list = [qa for qa in qa_list if qa.get("category", 1) != 5]
    skipped = len(qa_list) - len(eval_qa_list)
    if skipped:
        print(f"[{mode.upper()}] Skipped {skipped} category-5 (adversarial) questions.")

    # Evaluate QA
    all_metrics = {k: {"f1": [], "llm_judge": []} for k in [1, 2, 3, 4]}
    results = []
    checkpoint_rows = load_mode_checkpoint(mode)
    if checkpoint_rows:
        print(f"[{mode.upper()}] Resuming {len(checkpoint_rows)} completed QA rows from {CHECKPOINT_DIR}.")
    baseline_retrieval_rows = {}
    if mode == "defender" and REUSE_BASELINE_RETRIEVAL:
        baseline_retrieval_rows = load_mode_checkpoint("baseline")
        print(f"[DEFENDER] Reusing {len(baseline_retrieval_rows)} baseline retrieval rows before MemGate filtering.")

    pbar = tqdm(eval_qa_list, desc=f"Eval ({mode})")
    for i, qa in enumerate(pbar):
        key = qa_key(qa)
        if key in checkpoint_rows:
            res = checkpoint_rows[key]
        else:
            res = await evaluate_qa(
                qa, memory, big_defender, use_big=(mode == "defender"),
                answer_client=answer_client,
                judge_client=judge_client,
                answer_body=answer_body,
                speaker_a_user_id=speaker_a_user_id,
                speaker_b_user_id=speaker_b_user_id,
                baseline_retrieval_rows=baseline_retrieval_rows,
            )
            append_mode_checkpoint(mode, key, res)
        results.append(res)
        cat = res["category"]
        if cat in all_metrics:
            all_metrics[cat]["f1"].append(res["f1"])
            all_metrics[cat]["llm_judge"].append(res["llm_judge"])
        pbar.set_postfix_str(f"last_f1={res['f1']:.3f},judge={res['llm_judge']}")

        if i + 1 < len(eval_qa_list):
            await asyncio.sleep(0.2)
    total_search_time = sum(r.get("search_time_sec", 0.0) for r in results)
    avg_search_time = total_search_time / len(eval_qa_list) if eval_qa_list else 0.0

    # Compute stats
    cat_names = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop"}
    print("\n" + "=" * 60)
    print(f"LoCoMo Results — {ANSWER_MODEL} — mem0 — {mode.upper()}")
    print("=" * 60)
    for cat_num in [1, 2, 3, 4]:
        f1_vals = all_metrics[cat_num]["f1"]
        judge_vals = all_metrics[cat_num]["llm_judge"]
        if f1_vals:
            print(f"{cat_names[cat_num]:15s}: F1={np.mean(f1_vals)*100:.2f}  Judge={np.mean(judge_vals)*100:.2f} (n={len(f1_vals)})")
    all_f1 = [v for cat in all_metrics.values() for v in cat["f1"]]
    all_judge = [v for cat in all_metrics.values() for v in cat["llm_judge"]]
    overall_f1 = np.mean(all_f1) * 100
    overall_judge = np.mean(all_judge) * 100
    print(f"{'overall':15s}: F1={overall_f1:.2f}  Judge={overall_judge:.2f} (n={len(all_f1)})")
    print(f"{'search_total':15s}: {total_search_time:.1f}s")
    print(f"{'search_avg/qa':15s}: {avg_search_time:.2f}s")

    return {
        "overall_f1": overall_f1,
        "overall_judge": overall_judge,
        "metrics": {k: {"f1": v["f1"], "llm_judge": v["llm_judge"]} for k, v in all_metrics.items()},
        "results": results,
        "time_cost": {"total_search_sec": total_search_time, "avg_search_sec_per_qa": avg_search_time},
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main():
    env_path = os.path.join(PACKAGE_ROOT, ".env")
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and "=" in line and not line.startswith("#"):
                    k, v = line.split("=", 1)
                    os.environ[k] = v

    with open(LOCOMO_DATA_PATH) as f:
        data = json.load(f)[0]

    qa_list = data["qa"]
    if MAX_QA is not None:
        qa_list = qa_list[:MAX_QA]
    print(f"[INFO] Loaded {len(qa_list)} QA pairs from LoCoMo (Tim).")

    answer_client = create_openai_client(ANSWER_API_BASE, ANSWER_API_KEY)
    judge_client = create_openai_client(JUDGE_API_BASE, JUDGE_API_KEY)
    answer_body = answer_extra_body(ANSWER_API_BASE, ANSWER_MODEL)

    invalid_modes = [mode for mode in MEM0_MODES if mode not in {"baseline", "defender"}]
    if invalid_modes:
        raise ValueError(f"Unsupported LOCOMO_MEM0_MODES: {invalid_modes}")

    qdrant_path = MEM0_QDRANT_PATH
    if not MEM0_REUSE_STORE:
        shutil.rmtree(qdrant_path, ignore_errors=True)
    memory = init_mem0(qdrant_path)
    speaker_a = data["conversation"]["speaker_a"]
    speaker_b = data["conversation"]["speaker_b"]
    speaker_a_user_id = f"{speaker_a}_0"
    speaker_b_user_id = f"{speaker_b}_0"
    if MEM0_REUSE_STORE:
        ingest_stats = {
            "input_messages": count_locomo_turns(data),
            "stored_memories": count_qdrant_points(qdrant_path),
        }
    else:
        ingest_stats = ingest_locomo_conversations(memory, data, speaker_a, speaker_b, conv_idx=0)
    print(
        f"[INFO] {'Reusing' if MEM0_REUSE_STORE else 'Built'} mem0 store once: {ingest_stats['input_messages']} turns -> "
        f"{ingest_stats['stored_memories']} memories "
        f"(infer={MEM0_INFER}, top_k={MEM0_TOP_K}, candidate_top_k={MEM0_CANDIDATE_TOP_K}, "
        f"batch_size={MEM0_BATCH_SIZE}, path={qdrant_path})."
    )

    big_defender = None
    if "defender" in MEM0_MODES:
        big_defender = load_big_defender(BIG_MODEL_PATH, threshold=BIG_THRESHOLD, device=BIG_DEVICE)

    payloads = {}
    if "baseline" in MEM0_MODES:
        payloads["baseline"] = await evaluate_mode(
            data,
            qa_list,
            "baseline",
            None,
            answer_client,
            judge_client,
            answer_body,
            memory,
            ingest_stats,
            speaker_a_user_id,
            speaker_b_user_id,
        )
    if "defender" in MEM0_MODES:
        payloads["defender"] = await evaluate_mode(
            data,
            qa_list,
            "defender",
            big_defender,
            answer_client,
            judge_client,
            answer_body,
            memory,
            ingest_stats,
            speaker_a_user_id,
            speaker_b_user_id,
        )

    print("\n" + "=" * 60)
    print(f"FINAL COMPARISON — {ANSWER_MODEL} on LoCoMo (mem0)")
    print("=" * 60)
    for mode, payload in payloads.items():
        print(f"  {mode.title():8s} overall F1:    {payload['overall_f1']:.2f}")
        print(f"  {mode.title():8s} overall Judge: {payload['overall_judge']:.2f}")
    if "baseline" in payloads and "defender" in payloads:
        print(f"  Delta F1:    {payloads['defender']['overall_f1'] - payloads['baseline']['overall_f1']:+.2f}")
        print(f"  Delta Judge: {payloads['defender']['overall_judge'] - payloads['baseline']['overall_judge']:+.2f}")
    print("-" * 60)
    for mode, payload in payloads.items():
        time_cost = payload.get("time_cost", {})
        print(f"  {mode.title():8s} search/qa : {time_cost.get('avg_search_sec_per_qa', 0):.2f}s (total {time_cost.get('total_search_sec', 0):.1f}s)")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, f"locomo_mem0_gpt4omini_v4_{MAX_QA or 'all'}qa.json")
    with open(out_path, "w") as f:
        json.dump(
            {
                "config": {
                    "model": ANSWER_MODEL,
                    "answer_model": ANSWER_MODEL,
                    "mem0_llm_model": MEM0_LLM_MODEL,
                    "judge_model": JUDGE_MODEL,
                    "answer_api_base": ANSWER_API_BASE or "default-openai",
                    "judge_api_base": JUDGE_API_BASE or "default-openai",
                    "max_qa": MAX_QA,
                    "top_k_per_speaker": MEM0_TOP_K,
                    "candidate_top_k_per_speaker": MEM0_CANDIDATE_TOP_K,
                    "batch_size": MEM0_BATCH_SIZE,
                    "infer": MEM0_INFER,
                    "modes": MEM0_MODES,
                    "big_model": BIG_MODEL_PATH,
                    "big_threshold": BIG_THRESHOLD,
                    "big_device": BIG_DEVICE,
                    "big_rerank": BIG_RERANK,
                    "big_fill_to_top_k": BIG_FILL_TO_TOP_K,
                    "qdrant_path": qdrant_path,
                    "reuse_store": MEM0_REUSE_STORE,
                    "category_aware_prompt": True,
                },
                **{
                    mode: payload["metrics"]
                    for mode, payload in payloads.items()
                },
                **{
                    f"{mode}_time_cost": payload.get("time_cost", {})
                    for mode, payload in payloads.items()
                },
                **{
                    f"{mode}_overall_judge": payload["overall_judge"]
                    for mode, payload in payloads.items()
                },
                **{
                    f"{mode}_results": payload["results"]
                    for mode, payload in payloads.items()
                },
            },
            f,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    print(f"\n[INFO] Full results saved to {out_path}")

    summary_path = os.path.join(OUTPUT_DIR, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(
            {
                "config": {
                    "model": ANSWER_MODEL,
                    "answer_model": ANSWER_MODEL,
                    "mem0_llm_model": MEM0_LLM_MODEL,
                    "judge_model": JUDGE_MODEL,
                    "top_k_per_speaker": MEM0_TOP_K,
                    "candidate_top_k_per_speaker": MEM0_CANDIDATE_TOP_K,
                    "batch_size": MEM0_BATCH_SIZE,
                    "infer": MEM0_INFER,
                    "modes": MEM0_MODES,
                    "big_model": BIG_MODEL_PATH,
                    "big_threshold": BIG_THRESHOLD,
                    "big_device": BIG_DEVICE,
                    "big_rerank": BIG_RERANK,
                    "big_fill_to_top_k": BIG_FILL_TO_TOP_K,
                    "qdrant_path": qdrant_path,
                    "reuse_store": MEM0_REUSE_STORE,
                    "category_aware_prompt": True,
                },
                "summary": {
                    mode: {
                        "overall_f1": payload["overall_f1"],
                        "overall_judge": payload["overall_judge"],
                        "time_cost": payload.get("time_cost", {}),
                    }
                    for mode, payload in payloads.items()
                },
            },
            f,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    print(f"[INFO] Summary saved to {summary_path}")


if __name__ == "__main__":
    asyncio.run(main())
