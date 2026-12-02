"""Offline integration test for the LangGraph StateGraph + SqliteSaver."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.sqlite import SqliteSaver

from src.agent import TaskPlan, build_agent_graph, solve_task


class _MockModel:
    """Minimal mock supporting bind_tools, with_structured_output, and invoke."""

    def __init__(self) -> None:
        self._executor_calls = 0

    def with_structured_output(self, schema: Any):
        assert schema is TaskPlan
        return RunnableLambda(
            lambda _prompt: TaskPlan(
                goal="Compute sum of primes below 10",
                steps=["Run python_sandbox", "Return exact total"],
                suggested_tools=["python_sandbox"],
            )
        )

    def bind_tools(self, _tools: list[Any]):
        return RunnableLambda(self._executor_invoke)

    def _executor_invoke(self, _messages: list[Any]) -> AIMessage:
        self._executor_calls += 1
        if self._executor_calls == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "python_sandbox",
                        "args": {"code": "sum([2, 3, 5, 7])"},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="The sum of primes below 10 is 17.")

    def invoke(self, _messages: list[Any]) -> AIMessage:
        return AIMessage(content="17")


def test_langgraph_plan_tool_verify_with_sqlite(tmp_path: Path) -> None:
    db_path = tmp_path / "checkpoints.sqlite"
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    saver = SqliteSaver(conn)

    graph = build_agent_graph(llm=_MockModel(), checkpointer=saver)
    result = solve_task(
        question="What is the sum of primes below 10?",
        exact_mode=True,
        thread_id="test-thread-1",
        graph=graph,
    )

    assert result.answer == "17"
    assert result.tool_calls == ["python_sandbox"]
    assert result.steps == 2
    assert db_path.exists()
    conn.close()
