"""FastAPI backend serving the custom web UI and SSE LangGraph stream."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import AsyncGenerator

import httpx
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import iterate_in_threadpool
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src.agent import build_agent_graph, stream_task_events
from src.config import PROJECT_ROOT, settings
from src.tools import get_memory

STATIC_DIR = PROJECT_ROOT / "static"

app = FastAPI(
    title="LangGraph Multi-Agent Task Solver (Mini-GAIA)",
    version="0.2.0",
)

if settings.custom_domain:
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=[settings.custom_domain, "localhost", "127.0.0.1", "testserver"],
    )

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _sse_line(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.get("/")
async def serve_index() -> FileResponse:
    """Serve the single-page web dashboard."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)


@app.get("/privacy")
async def serve_privacy() -> FileResponse:
    """Serve the Privacy Policy page."""
    return FileResponse(STATIC_DIR / "privacy.html")


@app.get("/terms")
async def serve_terms() -> FileResponse:
    """Serve the Terms and Conditions page."""
    return FileResponse(STATIC_DIR / "terms.html")


@app.get("/favicon.ico")
async def serve_favicon() -> FileResponse:
    """Serve the application favicon."""
    return FileResponse(STATIC_DIR / "favicon.svg", media_type="image/svg+xml")


@app.get("/api/health")
async def health() -> dict:
    """Return active model and runtime configuration."""
    return {
        "status": "ok",
        "gemini_model": settings.gemini_model,
        "fallback_model": settings.gemini_fallback_model,
        "hf_embedding_model": settings.hf_embedding_model,
        "custom_domain": settings.custom_domain,
        "api_key_configured": bool(settings.google_api_key)
        and settings.google_api_key != "your_gemini_api_key_here",
    }


@app.get("/api/gaia/random")
async def random_gaia_question() -> dict:
    """Fetch a random public GAIA Level 1 question and download any attachment."""
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(f"{settings.gaia_api_url}/random-question")
            resp.raise_for_status()
            data = resp.json()
            task_id = str(data.get("task_id", "rand"))
            file_name = data.get("file_name") or ""
            attached_file = None
            if file_name:
                settings.ensure_dirs()
                safe_name = Path(file_name).name
                target = settings.downloads_dir / f"{task_id}_{safe_name}"
                if not target.exists():
                    f_resp = await client.get(f"{settings.gaia_api_url}/files/{task_id}")
                    f_resp.raise_for_status()
                    target.write_bytes(f_resp.content)
                attached_file = str(target)
            return {
                "task_id": task_id,
                "question": data.get("question", ""),
                "file_name": Path(file_name).name if file_name else "",
                "attached_file": attached_file,
            }
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"GAIA API error: {exc}") from exc


@app.post("/api/solve/stream")
async def solve_stream(
    question: str = Form(...),
    exact_mode: bool = Form(True),
    thread_id: str = Form("web-session-1"),
    attached_path: str = Form(""),
    file: UploadFile | None = File(None),
) -> StreamingResponse:
    """Run the LangGraph agent and stream node-by-node updates via SSE."""
    if not question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    settings.ensure_dirs()
    resolved_file: str | None = attached_path.strip() or None

    if file is not None and file.filename:
        safe_name = Path(file.filename).name
        dest = settings.downloads_dir / f"upload_{uuid.uuid4().hex[:8]}_{safe_name}"
        dest.write_bytes(await file.read())
        resolved_file = str(dest)

    tid = thread_id.strip() or f"web-{uuid.uuid4().hex[:8]}"

    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            graph = build_agent_graph()
            yield _sse_line("run_started", {"thread_id": tid, "attached_file": resolved_file})
            async for item in iterate_in_threadpool(
                stream_task_events(
                    question=question,
                    attached_file=resolved_file,
                    exact_mode=exact_mode,
                    thread_id=tid,
                    graph=graph,
                )
            ):
                yield _sse_line(item["event"], item["data"])
        except Exception as exc:
            yield _sse_line("error", {"message": str(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/rag/index")
async def rag_index(files: list[UploadFile] = File(...)) -> dict:
    """Index uploaded documents into the local Hugging Face + FAISS store."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    settings.ensure_dirs()
    memory = get_memory()
    total_chunks = 0
    indexed_names: list[str] = []

    for item in files:
        if not item.filename:
            continue
        safe_name = Path(item.filename).name
        dest = settings.downloads_dir / f"rag_{uuid.uuid4().hex[:6]}_{safe_name}"
        dest.write_bytes(await item.read())
        total_chunks += memory.ingest_file(dest)
        indexed_names.append(safe_name)

    return {"chunks": total_chunks, "files": indexed_names}


@app.post("/api/rag/clear")
async def rag_clear() -> dict:
    """Clear the local FAISS index."""
    get_memory().clear()
    return {"status": "cleared"}


@app.get("/api/eval/latest")
async def latest_eval() -> dict:
    """Return latest saved benchmark report if available."""
    for fname in ("eval_results_gaia.json", "eval_results_local.json"):
        path = PROJECT_ROOT / fname
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    return {"source": None, "summary": None, "results": []}


if __name__ == "__main__":
    settings.ensure_dirs()
    uvicorn.run("server:app", host=settings.app_host, port=settings.app_port, reload=False)
