"""Localhost Gradio UI for the LangGraph + Gemini + Hugging Face Task Solver."""

from __future__ import annotations

import uuid

import gradio as gr
import httpx

from src.agent import build_agent_graph, stream_task
from src.config import settings
from src.tools import get_memory


def run_agent_ui(
    question: str,
    uploaded_file: str | None,
    exact_mode: bool,
    thread_id: str,
):
    """Stream LangGraph node updates live to the Gradio UI."""
    if not question.strip():
        yield "Please enter a question.", "", thread_id
        return

    tid = thread_id.strip() or f"ui-{uuid.uuid4().hex[:8]}"
    try:
        graph = build_agent_graph()
        for trace_md, answer, final_res in stream_task(
            question=question,
            attached_file=uploaded_file,
            exact_mode=exact_mode,
            thread_id=tid,
            graph=graph,
        ):
            if final_res is not None:
                stats = (
                    f"\n\n---\n**Metrics:** {final_res.steps} step(s) | "
                    f"{len(final_res.tool_calls)} tool call(s) "
                    f"({', '.join(final_res.tool_calls) or 'none'}) | "
                    f"{final_res.latency_sec}s | Thread `{final_res.thread_id}`"
                )
                yield trace_md + stats, final_res.answer, tid
            else:
                yield trace_md, answer, tid
    except Exception as exc:
        yield f"**Error:** {exc}", "", tid


def index_documents_ui(files: list[str] | None) -> str:
    """Index uploaded documents into the local Hugging Face + FAISS store."""
    if not files:
        return "No files selected."
    memory = get_memory()
    total_chunks = 0
    names = []
    for fpath in files:
        count = memory.ingest_file(fpath)
        total_chunks += count
        names.append(fpath.split("\\")[-1].split("/")[-1])
    return f"Indexed {total_chunks} chunk(s) from: {', '.join(names)}"


def clear_index_ui() -> str:
    """Clear the local FAISS vector index."""
    get_memory().clear()
    return "Cleared local FAISS document index."


def fetch_random_gaia_ui() -> tuple[str, str | None, str]:
    """Fetch one random Level 1 question (and attachment if any) from the GAIA API."""
    try:
        resp = httpx.get(f"{settings.gaia_api_url}/random-question", timeout=15.0)
        resp.raise_for_status()
        data = resp.json()
        task_id = str(data.get("task_id", "rand"))
        file_name = data.get("file_name")
        downloaded_path = None
        if file_name:
            settings.ensure_dirs()
            target = settings.downloads_dir / f"{task_id}_{file_name.split('/')[-1]}"
            if not target.exists():
                f_resp = httpx.get(f"{settings.gaia_api_url}/files/{task_id}", timeout=30.0)
                f_resp.raise_for_status()
                target.write_bytes(f_resp.content)
            downloaded_path = str(target)
        return data.get("question", ""), downloaded_path, f"gaia-{task_id}"
    except Exception as exc:
        return f"Could not fetch random GAIA question: {exc}", None, "ui-session"


def build_ui() -> gr.Blocks:
    """Construct the Gradio interface."""
    with gr.Blocks(title="LangGraph Multi-Agent Task Solver (Mini-GAIA)") as demo:
        gr.Markdown(
            "# LangGraph Multi-Agent Task Solver (Mini-GAIA)\n"
            f"Powered by **LangGraph + Gemini (`{settings.gemini_model}`) + "
            f"Hugging Face (`{settings.hf_embedding_model}`) + FAISS + SQLite**"
        )

        with gr.Tab("Agent Solver"):
            with gr.Row():
                with gr.Column(scale=2):
                    question_box = gr.Textbox(
                        label="Task / Question",
                        placeholder="Ask a multi-step research, math, web, or file-analysis question...",
                        lines=4,
                    )
                    file_input = gr.File(
                        label="Optional Task File (CSV, Excel, PDF, Image, Audio, TXT)",
                        type="filepath",
                    )
                    with gr.Row():
                        exact_toggle = gr.Checkbox(
                            label="GAIA Exact-Answer Mode",
                            value=True,
                        )
                        thread_box = gr.Textbox(
                            label="SQLite Thread ID",
                            value="demo-session-1",
                        )
                    with gr.Row():
                        run_btn = gr.Button("Run Agent", variant="primary")
                        gaia_btn = gr.Button("Load Random GAIA Level 1 Question")

                with gr.Column(scale=2):
                    answer_box = gr.Textbox(label="Final Answer", lines=3)
                    trace_box = gr.Markdown(label="Live LangGraph Execution Trace")

            run_btn.click(
                fn=run_agent_ui,
                inputs=[question_box, file_input, exact_toggle, thread_box],
                outputs=[trace_box, answer_box, thread_box],
            )
            gaia_btn.click(
                fn=fetch_random_gaia_ui,
                inputs=[],
                outputs=[question_box, file_input, thread_box],
            )

        with gr.Tab("Local RAG Knowledge Base (HF + FAISS)"):
            gr.Markdown(
                "Upload PDFs, Markdown, TXT, or CSV files here so the agent's "
                "`semantic_doc_search` tool can retrieve from them using local Hugging Face embeddings."
            )
            rag_files = gr.File(
                label="Upload Documents to Index",
                file_count="multiple",
                type="filepath",
            )
            with gr.Row():
                index_btn = gr.Button("Index Documents", variant="primary")
                clear_btn = gr.Button("Clear Index")
            rag_status = gr.Textbox(label="Index Status", interactive=False)

            index_btn.click(fn=index_documents_ui, inputs=[rag_files], outputs=[rag_status])
            clear_btn.click(fn=clear_index_ui, inputs=[], outputs=[rag_status])

    return demo


if __name__ == "__main__":
    settings.ensure_dirs()
    app = build_ui()
    app.launch(server_name="127.0.0.1", server_port=7860)
