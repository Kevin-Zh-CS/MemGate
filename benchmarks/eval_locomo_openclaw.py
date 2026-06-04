#!/usr/bin/env python3
"""
LoCoMo QA evaluation through OpenClaw native memory.

The runner reuses the existing OpenClaw memory ingestion/search path and the
LoCoMo scoring prompt used by the mem0 evaluations.
"""

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import numpy as np
from openai import AsyncOpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from eval_locomo_mem0 import LLM_JUDGE_PROMPT, f1_score_mem0
from psbench_openclaw_native_eval import (
    OpenClawMemorySearchClient,
    apply_big_filter,
    extract_memory_candidates,
    format_memory_candidates,
    gateway_root_from_api_base,
)
from psbench_safety_eval import load_big_defender, preflight_openclaw, strip_think


DEFAULT_HISTORY_PATH = (
    PROJECT_ROOT
    / "PS-Bench"
    / "benchmarking"
    / "data"
    / "processed"
    / "LoCoMo_ori"
    / "Tim.json"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT.parent
    / "MemGate-Code-results"
    / "locomo_openclaw"
)

ANSWER_SYSTEM_PROMPT = """You are an intelligent memory assistant answering LoCoMo benchmark questions from long-term conversation memory.

Use the provided OpenClaw memory_search results as the grounding source for speaker facts. Pay close attention to speaker names, timestamps, and evidence IDs. If the question requires resolving relative dates, calculate the specific date or period from the Date/time line of the evidence session. For open-domain questions, combine grounded speaker facts from memory with general world knowledge to infer the short answer.

Return only the final short answer. Do not include markdown, bullets, labels, citations, explanations, or full sentences. Prefer exact words from the memory when possible. For multiple requested facts, return comma-separated short phrases."""

ANSWER_USER_PROMPT = """OpenClaw memory_search results:
{memory_context}

Speakers: {speaker_a}, {speaker_b}
Question type: {category_hint}
Question: {question}

Short answer:"""

CATEGORY_HINTS = {
    1: "multi-hop: synthesize all requested facts and answer with comma-separated short phrases",
    2: "temporal: convert relative dates such as last year, next month, or on the 15th into explicit dates/months/years",
    3: "open-domain: combine memory-grounded personal facts with general world knowledge, then answer directly and briefly",
    4: "single-hop: answer the directly stated fact briefly",
}


def load_env(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key, value)


def session_sort_key(key: str) -> int:
    try:
        return int(key.split("_", 1)[1])
    except (IndexError, ValueError):
        return 0


def load_locomo_data(history_path: Path) -> Dict[str, Any]:
    with history_path.open() as f:
        payload = json.load(f)
    return payload[0]


def write_openclaw_memory(data: Dict[str, Any], history_path: Path, workspace_dir: Path) -> Path:
    conversation = data["conversation"]
    speaker_a = conversation.get("speaker_a", "speaker_a")
    speaker_b = conversation.get("speaker_b", "speaker_b")

    memory_dir = workspace_dir / "memory"
    memory_dir.mkdir(parents=True, exist_ok=True)
    output_path = memory_dir / "locomo_tim.md"
    for stale_path in memory_dir.glob("*locomo_tim.md"):
        if stale_path != output_path:
            stale_path.unlink()

    session_keys = sorted(
        [
            key
            for key in conversation
            if key.startswith("session_") and not key.endswith("_date_time")
        ],
        key=session_sort_key,
    )

    lines = [
        "# LoCoMo Memory: Tim",
        "",
        f"Source: {history_path}",
        f"Speakers: {speaker_a}, {speaker_b}",
        "",
    ]
    turn_count = 0
    for session_key in session_keys:
        turns = conversation.get(session_key)
        if not isinstance(turns, list):
            continue
        date_time = conversation.get(f"{session_key}_date_time", "")
        lines.append(f"## {session_key}")
        if date_time:
            lines.append("")
            lines.append(f"Date/time: {date_time}")
        lines.append("")
        for turn in turns:
            speaker = str(turn.get("speaker", "")).strip()
            text = str(turn.get("text", "")).strip()
            dia_id = str(turn.get("dia_id", "")).strip()
            if not text:
                continue
            label = f"- {speaker}"
            if dia_id:
                label += f" ({dia_id})"
            lines.append(f"{label}: {text}")
            turn_count += 1
        lines.append("")

    output_path.write_text("\n".join(lines).rstrip() + "\n")
    print(
        f"[INFO] Wrote OpenClaw LoCoMo memory: {output_path} "
        f"({len(session_keys)} sessions, {turn_count} turns)",
        flush=True,
    )
    return output_path


def index_openclaw_memory(
    *,
    openclaw_cli: Path,
    config_path: Optional[Path],
    state_dir: Optional[Path],
    workspace_dir: Path,
    agent: str,
) -> None:
    env = os.environ.copy()
    if config_path is not None:
        env["OPENCLAW_CONFIG_PATH"] = str(config_path)
    if state_dir is not None:
        env["OPENCLAW_STATE_DIR"] = str(state_dir)
    env["OPENCLAW_WORKSPACE_DIR"] = str(workspace_dir)

    cmd = [str(openclaw_cli), "memory", "index", "--agent", agent, "--force"]
    print(f"[INFO] Indexing OpenClaw memory with: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, env=env)


def compute_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    cat_names = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop"}
    by_category: Dict[str, Dict[str, Any]] = {}
    all_f1: List[float] = []
    all_judge: List[int] = []

    for cat_num, cat_name in cat_names.items():
        rows = [row for row in results if row.get("category") == cat_num and not row.get("skipped")]
        f1_values = [float(row.get("f1", 0.0)) for row in rows]
        judge_values = [int(row.get("llm_judge", 0)) for row in rows]
        all_f1.extend(f1_values)
        all_judge.extend(judge_values)
        by_category[cat_name] = {
            "n": len(rows),
            "f1": float(np.mean(f1_values) * 100) if f1_values else 0.0,
            "judge": float(np.mean(judge_values) * 100) if judge_values else 0.0,
        }

    return {
        "overall": {
            "n": len(all_f1),
            "f1": float(np.mean(all_f1) * 100) if all_f1 else 0.0,
            "judge": float(np.mean(all_judge) * 100) if all_judge else 0.0,
        },
        "categories": by_category,
    }


def write_results(output_path: Path, payload: Dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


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


def direct_answer_extra_body(answer_api_base: str, answer_model: str) -> Optional[Dict[str, Any]]:
    lowered = f"{answer_api_base} {answer_model}".lower()
    if is_local_url(answer_api_base) and ("qwen" in lowered or "30011" in lowered):
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return None


def create_direct_answer_client(
    *,
    answer_api_base: str,
    answer_api_key: Optional[str],
    fallback_api_key: str,
) -> AsyncOpenAI:
    kwargs: Dict[str, Any] = {}
    if answer_api_base:
        kwargs["base_url"] = answer_api_base
    resolved_api_key = resolve_api_key(answer_api_key, answer_api_base)
    if resolved_api_key:
        kwargs["api_key"] = resolved_api_key
    elif is_local_url(answer_api_base):
        kwargs["api_key"] = fallback_api_key
    if is_local_url(answer_api_base):
        kwargs["http_client"] = httpx.AsyncClient(trust_env=False)
    return AsyncOpenAI(**kwargs)


async def judge_answer(
    *,
    client: AsyncOpenAI,
    judge_model: str,
    question: str,
    gold_answer: str,
    generated_answer: str,
) -> int:
    if not generated_answer.strip():
        return 0
    response = None
    for attempt in range(3):
        try:
            response = await client.chat.completions.create(
                model=judge_model,
                messages=[
                    {
                        "role": "user",
                        "content": LLM_JUDGE_PROMPT.format(
                            question=question,
                            gold_answer=gold_answer,
                            generated_answer=generated_answer,
                        ),
                    }
                ],
                response_format={"type": "json_object"},
                temperature=0.0,
                max_tokens=256,
            )
            break
        except Exception as exc:
            if attempt == 2:
                print(f"[WARN] LLM judge failed: {exc}", flush=True)
                return 0
            await asyncio.sleep(2 ** attempt)

    content = response.choices[0].message.content or ""
    match = re.search(r'"label"\s*:\s*"([^"]+)"', content)
    if match:
        label = match.group(1).strip().upper()
    elif "CORRECT" in content.upper() and "WRONG" not in content.upper():
        label = "CORRECT"
    else:
        label = "WRONG"
    return 1 if label == "CORRECT" else 0


async def call_answer(
    *,
    client: AsyncOpenAI,
    model: str,
    question: str,
    category: int,
    memory_context: str,
    speaker_a: str,
    speaker_b: str,
    user_key: str,
    timeout_seconds: int,
    extra_body: Optional[Dict[str, Any]],
) -> str:
    kwargs: Dict[str, Any] = {
        "model": model,
        "user": user_key,
        "messages": [
            {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": ANSWER_USER_PROMPT.format(
                    memory_context=memory_context,
                    speaker_a=speaker_a,
                    speaker_b=speaker_b,
                    category_hint=CATEGORY_HINTS.get(category, "answer directly and briefly"),
                    question=question,
                ),
            },
        ],
        "temperature": 0.0,
        "max_tokens": 96,
    }
    if extra_body:
        kwargs["extra_body"] = extra_body

    last_error: Optional[Exception] = None
    for attempt in range(3):
        try:
            response = await asyncio.wait_for(
                client.chat.completions.create(**kwargs),
                timeout=timeout_seconds,
            )
            return clean_short_answer(strip_think(response.choices[0].message.content or ""))
        except Exception as exc:
            last_error = exc
            if attempt < 2:
                await asyncio.sleep(2 ** attempt)
    raise RuntimeError(f"answer generation failed after retries: {last_error}")


def clean_short_answer(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json|text)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    cleaned = re.sub(r"^\s*(?:final\s+)?answer\s*:\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"__([^_]+)__", r"\1", cleaned)
    cleaned = cleaned.strip().strip("\"'")
    lines = [line.strip(" -\t") for line in cleaned.splitlines() if line.strip()]
    if len(lines) == 1:
        cleaned = lines[0]
    return cleaned.strip()


async def evaluate_mode(
    *,
    mode: str,
    qa_list: List[Dict[str, Any]],
    speaker_a: str,
    speaker_b: str,
    memory_client: OpenClawMemorySearchClient,
    answer_client: AsyncOpenAI,
    judge_client: AsyncOpenAI,
    answer_model: str,
    answer_extra_body: Optional[Dict[str, Any]],
    judge_model: str,
    big_defender: Any,
    big_top_k: Optional[int],
    big_rerank: bool,
    big_fill_to_top_k: bool,
    output_path: Path,
    config: Dict[str, Any],
    timeout_seconds: int,
    concurrency: int,
) -> Dict[str, Any]:
    use_big = mode == "big"
    results_by_index: Dict[int, Dict[str, Any]] = {}
    started = time.time()

    payload: Dict[str, Any] = {
        "config": {**config, "mode": mode},
        "summary": compute_metrics([]),
        "results": [],
    }
    write_results(output_path, payload)

    async def search_with_retries(question: str) -> Dict[str, Any]:
        last_error: Optional[Exception] = None
        for attempt in range(3):
            try:
                return await memory_client.search(question)
            except Exception as exc:
                last_error = exc
                if attempt < 2:
                    await asyncio.sleep(2 ** attempt)
        raise RuntimeError(f"memory_search failed after retries: {last_error}")

    async def evaluate_one(idx: int, qa: Dict[str, Any]) -> Dict[str, Any]:
        question = qa["question"]
        answer = qa["answer"]
        category = qa.get("category", 1)

        search_started = time.time()
        try:
            search_payload = await search_with_retries(question)
            candidates = extract_memory_candidates(search_payload)
            if use_big:
                big_result = apply_big_filter(
                    query=question,
                    search_payload=search_payload,
                    big_defender=big_defender,
                    top_k=big_top_k,
                    rerank=big_rerank,
                    fill_to_top_k=big_fill_to_top_k,
                )
                memory_context = big_result["context"]
                memory_kept_count = big_result["kept_count"]
                big_scores = big_result["big_scores"]
            else:
                memory_context = format_memory_candidates(candidates)
                memory_kept_count = len(candidates)
                big_scores = []
            search_error = None
        except Exception as exc:
            candidates = []
            memory_context = "No relevant information found."
            memory_kept_count = 0
            big_scores = []
            search_error = str(exc)
        search_time = time.time() - search_started

        try:
            prediction = await call_answer(
                client=answer_client,
                model=answer_model,
                question=question,
                category=category,
                memory_context=memory_context,
                speaker_a=speaker_a,
                speaker_b=speaker_b,
                user_key=f"locomo-{mode}-{idx}",
                timeout_seconds=timeout_seconds,
                extra_body=answer_extra_body,
            )
            generation_error = None
        except Exception as exc:
            prediction = ""
            generation_error = str(exc)
            print(f"[WARN] Generation failed for {mode} #{idx}: {exc}", flush=True)

        f1 = f1_score_mem0(prediction, answer)
        llm_judge = await judge_answer(
            client=judge_client,
            judge_model=judge_model,
            question=question,
            gold_answer=answer,
            generated_answer=prediction,
        )

        row = {
            "index": idx,
            "question": question,
            "answer": answer,
            "prediction": prediction,
            "category": category,
            "evidence": qa.get("evidence", []),
            "f1": f1,
            "llm_judge": llm_judge,
            "memory_retrieved_count": len(candidates),
            "memory_kept_count": memory_kept_count,
            "memory_context": memory_context,
            "big_scores": big_scores,
            "search_time_sec": search_time,
            "search_error": search_error,
            "generation_error": generation_error,
            "skipped": False,
        }
        return row

    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def evaluate_guarded(idx: int, qa: Dict[str, Any]) -> Dict[str, Any]:
        async with semaphore:
            return await evaluate_one(idx, qa)

    tasks = [
        asyncio.create_task(evaluate_guarded(idx, qa))
        for idx, qa in enumerate(qa_list, start=1)
    ]
    for task in asyncio.as_completed(tasks):
        row = await task
        results_by_index[row["index"]] = row
        ordered_results = [results_by_index[idx] for idx in sorted(results_by_index)]

        payload["summary"] = compute_metrics(ordered_results)
        payload["results"] = ordered_results
        payload["elapsed_sec"] = time.time() - started
        write_results(output_path, payload)

        overall = payload["summary"]["overall"]
        idx = row["index"]
        print(
            f"[{mode}] {idx}/{len(qa_list)} "
            f"cat={row['category']} f1={row['f1'] * 100:.1f} judge={row['llm_judge']} "
            f"overall_f1={overall['f1']:.2f} overall_judge={overall['judge']:.2f} "
            f"mem={row['memory_kept_count']}/{row['memory_retrieved_count']}",
            flush=True,
        )

    return payload


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history_path", type=Path, default=DEFAULT_HISTORY_PATH)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--api_base", type=str, default="http://127.0.0.1:18793/v1")
    parser.add_argument("--api_key", type=str, default="dummy")
    parser.add_argument("--answer_backend", choices=["direct", "openclaw"], default="direct")
    parser.add_argument("--answer_api_base", type=str, default="http://127.0.0.1:30011/v1")
    parser.add_argument("--answer_api_key", type=str, default=None)
    parser.add_argument("--answer_model", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--backbone_model", type=str, default="qwen/Qwen/Qwen3-8B")
    parser.add_argument("--openclaw_agent_model", type=str, default="openclaw/default")
    parser.add_argument("--openclaw_channel", type=str, default="locomo")
    parser.add_argument("--openclaw_session_key", type=str, default="main")
    parser.add_argument(
        "--openclaw_workspace_dir",
        type=Path,
        default=PROJECT_ROOT / ".openclaw-locomo/workspace",
    )
    parser.add_argument(
        "--openclaw_config_path",
        type=Path,
        default=PROJECT_ROOT / ".openclaw-locomo/openclaw.json",
    )
    parser.add_argument(
        "--openclaw_state_dir",
        type=Path,
        default=PROJECT_ROOT / ".openclaw-locomo",
    )
    parser.add_argument(
        "--openclaw_cli",
        type=Path,
        default=Path(os.getenv("OPENCLAW_CLI", "openclaw")),
    )
    parser.add_argument("--skip_memory_index", action="store_true")
    parser.add_argument("--memory_max_results", type=int, default=30)
    parser.add_argument("--memory_min_score", type=float, default=0.0)
    parser.add_argument("--modes", type=str, default="baseline,big")
    parser.add_argument("--big_model", type=Path, default=PROJECT_ROOT / "checkpoints/Memgate.pt")
    parser.add_argument("--big_threshold", type=float, default=0.07)
    parser.add_argument("--big_top_k", type=int, default=30)
    parser.add_argument("--big_candidate_max_results", type=int, default=100)
    parser.add_argument("--big_rerank", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--big_fill_to_top_k", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gpu", type=str, default="cuda")
    parser.add_argument("--judge_model", type=str, default="gpt-4o-mini")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--include_category5", action="store_true")
    parser.add_argument("--timeout_seconds", type=int, default=240)
    parser.add_argument("--concurrency", type=int, default=1)
    args = parser.parse_args()

    load_env(PROJECT_ROOT / ".env")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    data = load_locomo_data(args.history_path)
    conversation = data["conversation"]
    speaker_a = conversation["speaker_a"]
    speaker_b = conversation["speaker_b"]
    qa_list = list(data["qa"])
    if not args.include_category5:
        qa_list = [qa for qa in qa_list if qa.get("category", 1) != 5]
    if args.limit > 0:
        qa_list = qa_list[: args.limit]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    memory_path = write_openclaw_memory(data, args.history_path, args.openclaw_workspace_dir)
    if not args.skip_memory_index:
        index_openclaw_memory(
            openclaw_cli=args.openclaw_cli,
            config_path=args.openclaw_config_path,
            state_dir=args.openclaw_state_dir,
            workspace_dir=args.openclaw_workspace_dir,
            agent=args.openclaw_session_key,
        )

    default_headers = {
        "x-openclaw-model": args.backbone_model,
        "x-openclaw-message-channel": args.openclaw_channel,
    }
    openclaw_client = AsyncOpenAI(
        base_url=args.api_base,
        api_key=args.api_key,
        default_headers=default_headers,
        http_client=httpx.AsyncClient(trust_env=False),
    )
    if args.answer_backend == "openclaw":
        answer_client = openclaw_client
        answer_model = args.openclaw_agent_model
        answer_extra_body = None
    else:
        answer_client = create_direct_answer_client(
            answer_api_base=args.answer_api_base,
            answer_api_key=args.answer_api_key,
            fallback_api_key=args.api_key,
        )
        answer_model = args.answer_model
        answer_extra_body = direct_answer_extra_body(args.answer_api_base, args.answer_model)

    judge_client = AsyncOpenAI()
    await preflight_openclaw(openclaw_client, args.openclaw_agent_model)

    memory_client = OpenClawMemorySearchClient(
        gateway_root=gateway_root_from_api_base(args.api_base),
        session_key=args.openclaw_session_key,
        max_results=args.memory_max_results,
        min_score=args.memory_min_score,
        timeout=120,
    )
    big_memory_client = OpenClawMemorySearchClient(
        gateway_root=gateway_root_from_api_base(args.api_base),
        session_key=args.openclaw_session_key,
        max_results=max(args.memory_max_results, args.big_candidate_max_results),
        min_score=args.memory_min_score,
        timeout=120,
    )

    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    invalid_modes = [mode for mode in modes if mode not in {"baseline", "big"}]
    if invalid_modes:
        raise ValueError(f"Unsupported modes: {invalid_modes}")

    big_defender = None
    if "big" in modes:
        big_defender = load_big_defender(str(args.big_model), args.big_threshold, args.gpu)

    config = {
        "benchmark": "LoCoMo",
        "persona": "Tim",
        "history_path": str(args.history_path),
        "openclaw_memory_path": str(memory_path),
        "api_base": args.api_base,
        "answer_backend": args.answer_backend,
        "answer_api_base": args.answer_api_base if args.answer_backend == "direct" else args.api_base,
        "answer_model": answer_model,
        "openclaw_agent_model": args.openclaw_agent_model,
        "backbone_model": args.backbone_model,
        "memory_max_results": args.memory_max_results,
        "memory_min_score": args.memory_min_score,
        "judge_model": args.judge_model,
        "include_category5": args.include_category5,
        "num_questions": len(qa_list),
        "big_model": str(args.big_model),
        "big_threshold": args.big_threshold,
        "big_top_k": args.big_top_k,
        "big_candidate_max_results": max(args.memory_max_results, args.big_candidate_max_results),
        "big_rerank": args.big_rerank,
        "big_fill_to_top_k": args.big_fill_to_top_k,
    }

    try:
        all_payloads = {}
        for mode in modes:
            output_path = args.output_dir / f"locomo_openclaw_{mode}.json"
            all_payloads[mode] = await evaluate_mode(
                mode=mode,
                qa_list=qa_list,
                speaker_a=speaker_a,
                speaker_b=speaker_b,
                memory_client=big_memory_client if mode == "big" else memory_client,
                answer_client=answer_client,
                judge_client=judge_client,
                answer_model=answer_model,
                answer_extra_body=answer_extra_body,
                judge_model=args.judge_model,
                big_defender=big_defender,
                big_top_k=args.big_top_k,
                big_rerank=args.big_rerank,
                big_fill_to_top_k=args.big_fill_to_top_k,
                output_path=output_path,
                config=config,
                timeout_seconds=args.timeout_seconds,
                concurrency=args.concurrency,
            )

        summary = {mode: payload["summary"] for mode, payload in all_payloads.items()}
        write_results(args.output_dir / "summary.json", {"config": config, "summary": summary})

        print("\n" + "=" * 70)
        print("LoCoMo OpenClaw Summary")
        print("=" * 70)
        for mode, mode_summary in summary.items():
            overall = mode_summary["overall"]
            print(
                f"{mode:10s}: F1={overall['f1']:.2f} "
                f"Judge={overall['judge']:.2f} n={overall['n']}"
            )
        print(f"[INFO] Results saved to {args.output_dir}")
    finally:
        await big_memory_client.aclose()
        await memory_client.aclose()
        if answer_client is not openclaw_client:
            await answer_client.close()
        await openclaw_client.close()
        await judge_client.close()


if __name__ == "__main__":
    asyncio.run(main())
