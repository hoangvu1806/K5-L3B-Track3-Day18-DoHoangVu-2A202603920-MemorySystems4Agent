from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile
from typing import Any
import unicodedata

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversation suite from disk."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 1.0 if all expected substrings appear, 0.5 for partial match, 0.0 otherwise."""
    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    hits = sum(1 for item in expected if item and _norm(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Offline heuristic score in [0, 5] combining recall coverage and conciseness.

    Formula:
    - Empty/blank answer -> 0.0
    - Base recall component: 3.5 * recall_points(answer, expected)  (0.0 .. 3.5)
    - If recall > 0: +1.0 for non-trivial answer (>= 5 chars) + 0.5 if concise (<= 80 tokens) else 0.25
    - If recall == 0: 1.0 for a coherent fallback/refusal response
    """
    cleaned = (answer or "").strip()
    if not cleaned:
        return 0.0

    recall = recall_points(cleaned, expected)
    if recall == 0.0:
        return 1.0

    score = 3.5 * recall
    if len(cleaned) >= 5:
        score += 1.0
    score += 0.5 if estimate_tokens(cleaned) <= 80 else 0.25
    return round(min(5.0, max(0.0, score)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent across all conversations under the unified benchmark protocol."""
    user_ids = sorted({str(conv["user_id"]) for conv in conversations})
    initial_sizes = {uid: agent.memory_file_size(uid) for uid in user_ids}

    used_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = str(conv["user_id"])
        conv_id = str(conv.get("id", f"conv-{conv_idx}"))
        train_thread = f"train-{conv_idx}-{conv_id}"
        used_threads.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, str(turn))

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"recall-{conv_idx}-{conv_id}-{q_idx}"
            used_threads.append(recall_thread)
            question = str(item["question"])
            expected = [str(x) for x in item.get("expected_contains", [])]
            result = agent.reply(user_id, recall_thread, question)
            answer = str(result.get("response", ""))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    unique_threads = list(dict.fromkeys(used_threads))
    agent_tokens_only = sum(agent.token_usage(tid) for tid in unique_threads)
    prompt_tokens_processed = sum(agent.prompt_token_usage(tid) for tid in unique_threads)
    compactions = sum(agent.compaction_count(tid) for tid in unique_threads)
    memory_growth_bytes = sum(
        max(0, agent.memory_file_size(uid) - initial_sizes[uid]) for uid in user_ids
    )

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a GitHub-flavored Markdown table."""
    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.2%}",
            f"{row.response_quality:.2f}/5",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(table_data, headers=headers, tablefmt="github")


def _run_suite(title: str, dataset_path: Path, base_config) -> None:
    conversations = load_conversations(dataset_path)
    total_turns = sum(len(c.get("turns", [])) for c in conversations)
    total_recall = sum(len(c.get("recall_questions", [])) for c in conversations)

    rows: list[BenchmarkRow] = []
    with tempfile.TemporaryDirectory(prefix="memlab_base_") as base_tmp:
        base_cfg = replace(base_config, state_dir=Path(base_tmp))
        baseline = BaselineAgent(base_cfg, force_offline=True)
        rows.append(run_agent_benchmark("Baseline", baseline, conversations, base_cfg))

    with tempfile.TemporaryDirectory(prefix="memlab_adv_") as adv_tmp:
        adv_cfg = replace(base_config, state_dir=Path(adv_tmp))
        advanced = AdvancedAgent(adv_cfg, force_offline=True)
        rows.append(run_agent_benchmark("Advanced", advanced, conversations, adv_cfg))

    conv_label = "conversation" if len(conversations) == 1 else "conversations"
    print(f"## {title} ({len(conversations)} {conv_label}, {total_turns} turns, {total_recall} recall questions)")
    print()
    print(format_rows(rows))
    print()


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    _run_suite("Standard Benchmark", config.data_dir / "conversations.json", config)
    _run_suite("Long-Context Stress Benchmark", config.data_dir / "advanced_long_context.json", config)


if __name__ == "__main__":
    main()
