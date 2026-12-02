"""Automated evaluation harness for local sample tasks or live GAIA Level 1 questions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx

from src.agent import build_agent_graph, solve_task
from src.config import PROJECT_ROOT, settings
from src.scoring import TaskEvalResult, compute_eval_summary, score_prediction


def load_local_tasks(path: Path) -> list[dict]:
    """Load local JSON benchmark tasks."""
    return json.loads(path.read_text(encoding="utf-8"))


def fetch_gaia_questions(limit: int | None = None) -> list[dict]:
    """Fetch public Unit 4 GAIA Level 1 validation questions from the scoring API."""
    resp = httpx.get(f"{settings.gaia_api_url}/questions", timeout=20.0)
    resp.raise_for_status()
    questions = resp.json()
    return questions[:limit] if limit else questions


def download_gaia_file(task_id: str, file_name: str) -> str | None:
    """Download an attached file for a GAIA task if `file_name` is non-empty."""
    if not file_name:
        return None
    settings.ensure_dirs()
    target = settings.downloads_dir / f"{task_id}_{Path(file_name).name}"
    if not target.exists():
        resp = httpx.get(f"{settings.gaia_api_url}/files/{task_id}", timeout=30.0)
        resp.raise_for_status()
        target.write_bytes(resp.content)
    return str(target)


def run_benchmark(
    source: str = "local",
    limit: int | None = None,
    output_path: Path | None = None,
) -> dict:
    """Execute the agent across benchmark tasks and save detailed metrics."""
    graph = build_agent_graph()
    results: list[TaskEvalResult] = []

    if source == "local":
        tasks = load_local_tasks(PROJECT_ROOT / "benchmarks" / "sample_tasks.json")
        if limit:
            tasks = tasks[:limit]
    elif source == "gaia":
        tasks = fetch_gaia_questions(limit=limit)
    else:
        raise ValueError("source must be 'local' or 'gaia'")

    for idx, task in enumerate(tasks, start=1):
        task_id = str(task.get("task_id", f"task-{idx}"))
        question = task["question"]
        expected = str(task.get("expected_answer", ""))
        attached_file = None

        if source == "gaia" and task.get("file_name"):
            try:
                attached_file = download_gaia_file(task_id, task["file_name"])
            except Exception as exc:
                print(f"[{idx}/{len(tasks)}] File download failed for {task_id}: {exc}")

        print(f"[{idx}/{len(tasks)}] Running {task_id}: {question[:80]}...")
        try:
            run = solve_task(
                question=question,
                attached_file=attached_file,
                exact_mode=True,
                thread_id=f"eval-{task_id}",
                graph=graph,
            )
            strict, norm = (
                score_prediction(run.answer, expected) if expected else (False, False)
            )
            res = TaskEvalResult(
                task_id=task_id,
                question=question,
                expected=expected,
                predicted=run.answer,
                strict_match=strict,
                normalized_match=norm,
                tool_calls=len(run.tool_calls),
                latency_sec=run.latency_sec,
            )
        except Exception as exc:
            res = TaskEvalResult(
                task_id=task_id,
                question=question,
                expected=expected,
                predicted="",
                strict_match=False,
                normalized_match=False,
                tool_calls=0,
                latency_sec=0.0,
                error=str(exc),
            )
        results.append(res)
        status_label = (
            "PASS" if res.strict_match else ("NORM" if res.normalized_match else "RUN")
        )
        print(
            f"   -> [{status_label}] predicted='{res.predicted}' "
            f"| expected='{res.expected or 'N/A (hidden)'}' "
            f"| tools={res.tool_calls} | {res.latency_sec}s"
        )

    summary = compute_eval_summary(results)
    payload = {
        "source": source,
        "model": settings.gemini_model,
        "summary": summary,
        "results": [res.__dict__ for res in results],
    }

    out_file = output_path or (PROJECT_ROOT / f"eval_results_{source}.json")
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== Benchmark Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved report to: {out_file}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Mini-GAIA LangGraph evaluation.")
    parser.add_argument(
        "--source",
        choices=["local", "gaia"],
        default="local",
        help="Evaluate on local sample tasks or live public GAIA Level 1 questions.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of tasks to run.",
    )
    args = parser.parse_args()
    run_benchmark(source=args.source, limit=args.limit)


if __name__ == "__main__":
    main()
