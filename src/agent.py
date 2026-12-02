"""Stateful Plan -> Execute -> Verify LangGraph agent with SQLite checkpointing."""

from __future__ import annotations

import sqlite3
import time
import uuid
from dataclasses import dataclass
from typing import Annotated, Any, Generator, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from src.config import settings
from src.scoring import clean_agent_answer
from src.tools import ALL_TOOLS

EXECUTOR_SYSTEM_PROMPT = """You are a precise, tool-using research and reasoning agent.
Use the available tools whenever facts, web lookups, calculations, local documents, or file inspections are needed.
Never guess a calculation or current fact if you can verify it with `python_sandbox`, `web_search`, `wikipedia_lookup`, `semantic_doc_search`, or `inspect_local_file`.
If an attached file path is provided, inspect it early using `inspect_local_file` (and `python_sandbox` for CSV/Excel calculations).
When you have verified the answer, write a clear, factual final response."""

VERIFIER_EXACT_PROMPT = """You are an exact-match answer extractor for GAIA-style evaluation.
Given the user's question and the agent's research output, output ONLY the final answer string and nothing else.
Rules:
- Do NOT include prefixes like "FINAL ANSWER:" or "Answer:".
- Do NOT include explanations, markdown formatting, or trailing periods unless part of the entity.
- For numbers, give the exact numeric value without units unless asked, and without commas unless requested.
- For lists, use comma-separated values in the requested order.
- If the research failed to find an answer, output: UNKNOWN"""


class TaskPlan(BaseModel):
    """Structured execution plan produced before tool calling."""

    goal: str = Field(description="Restatement of what needs to be determined.")
    steps: list[str] = Field(description="Ordered 1-4 concrete steps to solve the task.")
    suggested_tools: list[str] = Field(description="Names of tools likely needed.")


class AgentState(TypedDict):
    """State persisted across LangGraph nodes and SQLite checkpoints."""

    messages: Annotated[list[AnyMessage], add_messages]
    task_question: str
    attached_file: str | None
    plan: str
    step_count: int
    final_answer: str
    exact_mode: bool


@dataclass
class AgentRunResult:
    """Result and execution telemetry returned by `solve_task`."""

    answer: str
    plan: str
    tool_calls: list[str]
    steps: int
    latency_sec: float
    thread_id: str
    trace_log: str


def _build_llm(model_name: str | None = None) -> ChatGoogleGenerativeAI:
    if not settings.google_api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is missing. Copy .env.example to .env and set your Gemini API key."
        )
    return ChatGoogleGenerativeAI(
        model=model_name or settings.gemini_model,
        google_api_key=settings.google_api_key,
        max_retries=2,
        timeout=30,
    )


def _extract_text(content: Any) -> str:
    """Normalize LangChain message content (str or list of content blocks) into text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()


def build_agent_graph(
    llm: ChatGoogleGenerativeAI | None = None,
    checkpointer: SqliteSaver | None = None,
):
    """Compile the Plan -> Execute <-> Tools -> Verify LangGraph workflow."""
    settings.ensure_dirs()
    if llm is None:
        model = _build_llm()
        fallback = _build_llm(settings.gemini_fallback_model)
        model_with_tools = model.bind_tools(ALL_TOOLS).with_fallbacks(
            [fallback.bind_tools(ALL_TOOLS)]
        )
        verifier_model = model.with_fallbacks([fallback])
    else:
        model = llm
        model_with_tools = model.bind_tools(ALL_TOOLS)
        verifier_model = model

    if checkpointer is None:
        conn = sqlite3.connect(str(settings.checkpoint_db), check_same_thread=False)
        checkpointer = SqliteSaver(conn)

    def planner_node(state: AgentState) -> dict[str, Any]:
        question = state["task_question"]
        file_hint = (
            f"\nAttached local file: {state['attached_file']}"
            if state.get("attached_file")
            else ""
        )
        prompt = (
            "Create a concise 1-4 step plan to answer this task accurately.\n"
            f"Question: {question}{file_hint}"
        )
        try:
            structured = model.with_structured_output(TaskPlan)
            plan_obj = structured.invoke(prompt)
            plan_text = (
                f"Goal: {plan_obj.goal}\n"
                + "\n".join(f"- {s}" for s in plan_obj.steps)
                + (
                    f"\nTools: {', '.join(plan_obj.suggested_tools)}"
                    if plan_obj.suggested_tools
                    else ""
                )
            )
        except Exception:
            plan_text = f"Goal: Answer '{question}' directly using available tools."

        user_prompt = f"Question: {question}{file_hint}\n\nExecution Plan:\n{plan_text}"
        return {
            "plan": plan_text,
            "step_count": 0,
            "messages": [HumanMessage(content=user_prompt)],
        }

    def executor_node(state: AgentState) -> dict[str, Any]:
        sys_msg = SystemMessage(content=EXECUTOR_SYSTEM_PROMPT)
        response = model_with_tools.invoke([sys_msg, *state["messages"]])
        return {
            "messages": [response],
            "step_count": state.get("step_count", 0) + 1,
        }

    def route_after_executor(state: AgentState) -> str:
        last_msg = state["messages"][-1]
        has_tool_calls = isinstance(last_msg, AIMessage) and bool(last_msg.tool_calls)
        within_budget = state.get("step_count", 0) < settings.max_agent_steps
        if has_tool_calls and within_budget:
            return "tools"
        return "verifier"

    def verifier_node(state: AgentState) -> dict[str, Any]:
        draft = ""
        for msg in reversed(state["messages"]):
            if isinstance(msg, AIMessage) and not msg.tool_calls:
                draft = _extract_text(msg.content)
                if draft:
                    break

        if not draft:
            draft = "UNKNOWN"

        if not state.get("exact_mode", True):
            return {"final_answer": draft}

        verify_prompt = (
            f"Question: {state['task_question']}\n\n"
            f"Agent Research Output:\n{draft}\n\n"
            "Extract the exact final answer string:"
        )
        verified_msg = verifier_model.invoke(
            [
                SystemMessage(content=VERIFIER_EXACT_PROMPT),
                HumanMessage(content=verify_prompt),
            ]
        )
        final = clean_agent_answer(_extract_text(verified_msg.content))
        return {"final_answer": final}

    builder = StateGraph(AgentState)
    builder.add_node("planner", planner_node)
    builder.add_node("executor", executor_node)
    builder.add_node("tools", ToolNode(ALL_TOOLS))
    builder.add_node("verifier", verifier_node)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "executor")
    builder.add_conditional_edges(
        "executor",
        route_after_executor,
        {"tools": "tools", "verifier": "verifier"},
    )
    builder.add_edge("tools", "executor")
    builder.add_edge("verifier", END)

    return builder.compile(checkpointer=checkpointer)


def _format_node_event(node_name: str, payload: dict[str, Any]) -> tuple[str, list[str]]:
    """Format a LangGraph node update into a readable trace snippet + tool call names."""
    tools_used: list[str] = []
    if node_name == "planner":
        return f"### Planner\n{payload.get('plan', '')}", tools_used

    if node_name == "executor":
        msgs = payload.get("messages", [])
        if msgs and isinstance(msgs[-1], AIMessage):
            ai_msg = msgs[-1]
            if ai_msg.tool_calls:
                calls = []
                for tc in ai_msg.tool_calls:
                    name = tc.get("name", "tool")
                    tools_used.append(name)
                    calls.append(f"- `{name}({tc.get('args', {})})`")
                return "### Executor (Tool Calls)\n" + "\n".join(calls), tools_used
            return f"### Executor (Draft)\n{_extract_text(ai_msg.content)}", tools_used

    if node_name == "tools":
        snippets = []
        for msg in payload.get("messages", []):
            if isinstance(msg, ToolMessage):
                preview = _extract_text(msg.content)[:400]
                snippets.append(f"- **{msg.name}**: {preview}")
        return "### Tool Output\n" + "\n".join(snippets), tools_used

    if node_name == "verifier":
        return f"### Verifier (Final Answer)\n`{payload.get('final_answer', '')}`", tools_used

    return f"### {node_name}", tools_used


def stream_task_events(
    question: str,
    attached_file: str | None = None,
    exact_mode: bool = True,
    thread_id: str | None = None,
    graph=None,
) -> Generator[dict[str, Any], None, None]:
    """Yield structured LangGraph node events for SSE / UI streaming."""
    compiled = graph or build_agent_graph()
    tid = thread_id or f"run-{uuid.uuid4().hex[:10]}"
    config = {"configurable": {"thread_id": tid}}
    initial_state: AgentState = {
        "messages": [],
        "task_question": question.strip(),
        "attached_file": attached_file,
        "plan": "",
        "step_count": 0,
        "final_answer": "",
        "exact_mode": exact_mode,
    }

    start = time.perf_counter()
    trace_sections: list[str] = []
    tool_calls: list[str] = []
    plan_text = ""
    final_answer = ""
    steps = 0

    for event in compiled.stream(initial_state, config=config, stream_mode="updates"):
        for node_name, payload in event.items():
            if not isinstance(payload, dict):
                continue

            structured_payload: dict[str, Any] = {"node": node_name}
            if node_name == "planner":
                plan_text = payload.get("plan", plan_text)
                structured_payload["plan"] = plan_text
            elif node_name == "executor":
                steps = payload.get("step_count", steps)
                structured_payload["step_count"] = steps
                msgs = payload.get("messages", [])
                if msgs and isinstance(msgs[-1], AIMessage):
                    ai_msg = msgs[-1]
                    if ai_msg.tool_calls:
                        structured_payload["kind"] = "tool_calls"
                        structured_payload["calls"] = [
                            {"name": tc.get("name", "tool"), "args": tc.get("args", {})}
                            for tc in ai_msg.tool_calls
                        ]
                    else:
                        structured_payload["kind"] = "draft"
                        structured_payload["draft"] = _extract_text(ai_msg.content)
            elif node_name == "tools":
                outputs = []
                for msg in payload.get("messages", []):
                    if isinstance(msg, ToolMessage):
                        outputs.append(
                            {"name": msg.name, "output": _extract_text(msg.content)[:1200]}
                        )
                structured_payload["outputs"] = outputs
            elif node_name == "verifier":
                final_answer = payload.get("final_answer", final_answer)
                structured_payload["final_answer"] = final_answer

            section, used = _format_node_event(node_name, payload)
            tool_calls.extend(used)
            trace_sections.append(section)
            structured_payload["trace_markdown"] = "\n\n".join(trace_sections)
            structured_payload["tool_calls_total"] = list(tool_calls)
            structured_payload["steps_total"] = steps
            yield {"event": "node_update", "data": structured_payload}

    latency = round(time.perf_counter() - start, 2)
    result = AgentRunResult(
        answer=final_answer,
        plan=plan_text,
        tool_calls=tool_calls,
        steps=steps,
        latency_sec=latency,
        thread_id=tid,
        trace_log="\n\n".join(trace_sections),
    )
    yield {
        "event": "complete",
        "data": {
            "answer": result.answer,
            "plan": result.plan,
            "tool_calls": result.tool_calls,
            "steps": result.steps,
            "latency_sec": result.latency_sec,
            "thread_id": result.thread_id,
            "trace_log": result.trace_log,
        },
    }


def stream_task(
    question: str,
    attached_file: str | None = None,
    exact_mode: bool = True,
    thread_id: str | None = None,
    graph=None,
) -> Generator[tuple[str, str, AgentRunResult | None], None, None]:
    """Stream intermediate `(trace_markdown, current_answer, final_result)` updates."""
    current_answer = ""
    for item in stream_task_events(
        question=question,
        attached_file=attached_file,
        exact_mode=exact_mode,
        thread_id=thread_id,
        graph=graph,
    ):
        if item["event"] == "node_update":
            data = item["data"]
            if "final_answer" in data:
                current_answer = data["final_answer"]
            yield data["trace_markdown"], current_answer, None
        elif item["event"] == "complete":
            d = item["data"]
            res = AgentRunResult(
                answer=d["answer"],
                plan=d["plan"],
                tool_calls=d["tool_calls"],
                steps=d["steps"],
                latency_sec=d["latency_sec"],
                thread_id=d["thread_id"],
                trace_log=d["trace_log"],
            )
            yield res.trace_log, res.answer, res


def solve_task(
    question: str,
    attached_file: str | None = None,
    exact_mode: bool = True,
    thread_id: str | None = None,
    graph=None,
) -> AgentRunResult:
    """Run the LangGraph agent synchronously and return `AgentRunResult`."""
    final_result: AgentRunResult | None = None
    for _, _, res in stream_task(
        question=question,
        attached_file=attached_file,
        exact_mode=exact_mode,
        thread_id=thread_id,
        graph=graph,
    ):
        if res is not None:
            final_result = res
    assert final_result is not None
    return final_result
