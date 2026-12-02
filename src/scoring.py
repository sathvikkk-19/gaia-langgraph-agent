"""GAIA-style exact-match and normalized evaluation helpers."""

from __future__ import annotations

import re
import string
from dataclasses import dataclass
from typing import Any


def clean_agent_answer(raw: str) -> str:
    """Strip common conversational prefixes and trailing whitespace/punctuation."""
    text = (raw or "").strip()
    prefixes = (
        "FINAL ANSWER:",
        "Final Answer:",
        "Answer:",
        "ANSWER:",
    )
    for prefix in prefixes:
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        text = text[1:-1].strip()
    return text


def normalize_answer(text: str) -> str:
    """Normalize text for lenient comparison (case, punctuation, numeric commas)."""
    cleaned = clean_agent_answer(text).lower()
    # Normalize numbers like "1,250" -> "1250"
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", cleaned)
    # Remove trailing period/punctuation while preserving internal decimals
    cleaned = cleaned.rstrip(string.punctuation + " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


@dataclass
class TaskEvalResult:
    """Evaluation outcome for a single benchmark task."""

    task_id: str
    question: str
    expected: str
    predicted: str
    strict_match: bool
    normalized_match: bool
    tool_calls: int
    latency_sec: float
    error: str | None = None


def score_prediction(predicted: str, expected: str) -> tuple[bool, bool]:
    """Return `(strict_exact_match, normalized_match)`."""
    pred_clean = clean_agent_answer(predicted)
    exp_clean = clean_agent_answer(expected)
    strict = pred_clean == exp_clean
    normalized = normalize_answer(pred_clean) == normalize_answer(exp_clean)
    return strict, normalized


def compute_eval_summary(results: list[TaskEvalResult]) -> dict[str, Any]:
    """Aggregate accuracy, latency, and tool usage metrics across evaluated tasks."""
    total = len(results)
    if total == 0:
        return {
            "total": 0,
            "strict_correct": 0,
            "normalized_correct": 0,
            "strict_accuracy": 0.0,
            "normalized_accuracy": 0.0,
            "avg_latency_sec": 0.0,
            "avg_tool_calls": 0.0,
            "errors": 0,
        }

    strict_correct = sum(1 for r in results if r.strict_match)
    normalized_correct = sum(1 for r in results if r.normalized_match)
    errors = sum(1 for r in results if r.error)
    return {
        "total": total,
        "strict_correct": strict_correct,
        "normalized_correct": normalized_correct,
        "strict_accuracy": round(strict_correct / total, 4),
        "normalized_accuracy": round(normalized_correct / total, 4),
        "avg_latency_sec": round(sum(r.latency_sec for r in results) / total, 2),
        "avg_tool_calls": round(sum(r.tool_calls for r in results) / total, 2),
        "errors": errors,
    }
