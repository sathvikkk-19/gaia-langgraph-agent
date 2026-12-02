"""Unit tests for GAIA answer normalization and summary metrics."""

from src.scoring import (
    TaskEvalResult,
    clean_agent_answer,
    compute_eval_summary,
    normalize_answer,
    score_prediction,
)


def test_clean_agent_answer_strips_prefixes_and_quotes() -> None:
    assert clean_agent_answer("FINAL ANSWER: 42") == "42"
    assert clean_agent_answer('Answer: "Paris"') == "Paris"
    assert clean_agent_answer("  328  ") == "328"


def test_normalize_answer_handles_commas_and_case() -> None:
    assert normalize_answer("1,250.") == "1250"
    assert normalize_answer("Ashish Vaswani!") == "ashish vaswani"


def test_score_prediction_strict_vs_normalized() -> None:
    strict, norm = score_prediction("FINAL ANSWER: 1,250.", "1250")
    assert strict is False
    assert norm is True

    strict2, norm2 = score_prediction("328", "328")
    assert strict2 is True
    assert norm2 is True


def test_compute_eval_summary() -> None:
    results = [
        TaskEvalResult("t1", "q1", "328", "328", True, True, 1, 1.5),
        TaskEvalResult("t2", "q2", "1250", "1,250", False, True, 2, 2.5),
    ]
    summary = compute_eval_summary(results)
    assert summary["total"] == 2
    assert summary["strict_accuracy"] == 0.5
    assert summary["normalized_accuracy"] == 1.0
    assert summary["avg_latency_sec"] == 2.0
    assert summary["avg_tool_calls"] == 1.5
