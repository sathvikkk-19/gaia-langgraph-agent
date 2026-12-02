"""Tool suite for the LangGraph multi-agent task solver."""

from __future__ import annotations

import ast
import json
import mimetypes
import subprocess
import sys
from pathlib import Path

import httpx
import pandas as pd
from bs4 import BeautifulSoup
from ddgs import DDGS
from langchain_core.tools import tool
from pypdf import PdfReader

from src.config import settings
from src.memory import LocalSemanticMemory

_shared_memory: LocalSemanticMemory | None = None


def get_memory() -> LocalSemanticMemory:
    """Return the shared LocalSemanticMemory instance."""
    global _shared_memory
    if _shared_memory is None:
        _shared_memory = LocalSemanticMemory()
    return _shared_memory


def set_memory(memory: LocalSemanticMemory) -> None:
    """Override the shared LocalSemanticMemory instance (useful for testing)."""
    global _shared_memory
    _shared_memory = memory


@tool
def web_search(query: str, max_results: int = 5) -> str:
    """Search the public web via DuckDuckGo and return titles, URLs, and snippets."""
    try:
        results = list(DDGS().text(query, max_results=min(max_results, 8)))
    except Exception as exc:
        return f"Web search error: {exc}"

    if not results:
        return f"No web search results found for: {query}"

    lines: list[str] = []
    for idx, item in enumerate(results, start=1):
        title = item.get("title", "Untitled")
        href = item.get("href", "")
        body = item.get("body", "")
        lines.append(f"[{idx}] {title}\nURL: {href}\nSnippet: {body}")
    return "\n\n".join(lines)


@tool
def fetch_webpage(url: str) -> str:
    """Fetch a webpage URL and extract readable plain text (up to 6000 characters)."""
    try:
        resp = httpx.get(
            url,
            timeout=12.0,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (compatible; GaiaLangGraphAgent/1.0)"},
        )
        resp.raise_for_status()
    except Exception as exc:
        return f"Failed to fetch {url}: {exc}"

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
        tag.decompose()
    text = "\n".join(
        line.strip() for line in soup.get_text("\n").splitlines() if line.strip()
    )
    if len(text) > 6000:
        text = text[:6000] + "\n\n[Truncated at 6000 characters]"
    return text or "Page contained no readable text."


@tool
def wikipedia_lookup(topic: str) -> str:
    """Look up a Wikipedia article summary and key sections for a factual topic."""
    headers = {"User-Agent": "GaiaLangGraphAgent/1.0 (https://localhost)"}
    try:
        search_resp = httpx.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": topic,
                "format": "json",
                "srlimit": 3,
            },
            headers=headers,
            timeout=10.0,
        )
        search_resp.raise_for_status()
        hits = search_resp.json().get("query", {}).get("search", [])
        if not hits:
            return f"No Wikipedia page found for '{topic}'."

        title = hits[0]["title"]
        page_resp = httpx.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "prop": "extracts",
                "explaintext": True,
                "titles": title,
                "format": "json",
                "redirects": 1,
            },
            headers=headers,
            timeout=10.0,
        )
        page_resp.raise_for_status()
        pages = page_resp.json().get("query", {}).get("pages", {})
        extract = next(iter(pages.values()), {}).get("extract", "")
        if not extract:
            return f"Wikipedia page '{title}' had empty content."
        if len(extract) > 6000:
            extract = extract[:6000] + "\n\n[Truncated at 6000 characters]"
        return f"Wikipedia: {title}\n\n{extract}"
    except Exception as exc:
        return f"Wikipedia lookup error: {exc}"


@tool
def semantic_doc_search(query: str, top_k: int = 4) -> str:
    """Search locally indexed documents using Hugging Face embeddings and FAISS."""
    try:
        docs = get_memory().search(query, k=min(max(top_k, 1), 8))
    except Exception as exc:
        return f"Semantic search error: {exc}"

    if not docs:
        return "No indexed local documents matched your query (or the index is empty)."

    chunks: list[str] = []
    for idx, doc in enumerate(docs, start=1):
        src = doc.metadata.get("source", "unknown")
        chunk_id = doc.metadata.get("chunk", 0)
        chunks.append(f"[{idx}] Source: {src} (chunk {chunk_id})\n{doc.page_content}")
    return "\n\n".join(chunks)


def _prepare_python_script(code: str) -> str:
    """If the final AST statement is a bare expression, print its repr automatically."""
    tree = ast.parse(code)
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last_expr = tree.body[-1]
        if not (
            isinstance(last_expr.value, ast.Call)
            and isinstance(last_expr.value.func, ast.Name)
            and last_expr.value.func.id == "print"
        ):
            print_call = ast.Expr(
                value=ast.Call(
                    func=ast.Name(id="print", ctx=ast.Load()),
                    args=[last_expr.value],
                    keywords=[],
                )
            )
            tree.body[-1] = ast.fix_missing_locations(print_call)
            return ast.unparse(tree)
    return code


@tool
def python_sandbox(code: str) -> str:
    """Execute Python code in an isolated subprocess (8s timeout) for math, dates, or data analysis."""
    try:
        prepared = _prepare_python_script(code)
    except SyntaxError as exc:
        return f"Python syntax error: {exc}"

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", prepared],
            capture_output=True,
            text=True,
            timeout=8,
            cwd=str(settings.data_dir if settings.data_dir.exists() else Path.cwd()),
        )
    except subprocess.TimeoutExpired:
        return "Python execution timed out after 8 seconds."
    except Exception as exc:
        return f"Python execution error: {exc}"

    stdout = proc.stdout.strip()
    stderr = proc.stderr.strip()
    if proc.returncode != 0:
        return f"Python exited with code {proc.returncode}:\n{stderr or stdout}"
    output = stdout or "(Code ran successfully with no stdout output)"
    return output[:4000]


def _inspect_with_gemini_multimodal(path: Path, question: str) -> str:
    """Use google-genai SDK directly for images, audio, or scanned PDFs."""
    if not settings.google_api_key:
        return "Cannot run multimodal inspection: GOOGLE_API_KEY is not configured."

    from google import genai
    from google.genai import types

    mime_type, _ = mimetypes.guess_type(str(path))
    if not mime_type:
        mime_type = "application/octet-stream"

    raw_bytes = path.read_bytes()
    client = genai.Client(api_key=settings.google_api_key)
    prompt = (
        f"Inspect the attached file '{path.name}' carefully and answer this question "
        f"concisely and accurately:\n{question}"
    )
    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=[
            types.Part.from_text(text=prompt),
            types.Part.from_bytes(data=raw_bytes, mime_type=mime_type),
        ],
    )
    return (response.text or "").strip() or "No text returned from multimodal model."


@tool
def inspect_local_file(file_path: str, question: str = "Summarize the contents.") -> str:
    """Inspect a local CSV, Excel, JSON, text, PDF, image, or audio file."""
    path = Path(file_path)
    if not path.exists():
        return f"File not found: {file_path}"

    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            df = pd.read_csv(path)
            return (
                f"CSV shape: {df.shape}\nColumns: {list(df.columns)}\n\n"
                f"Preview:\n{df.head(30).to_string(index=False)}"
            )[:6000]

        if suffix in {".xlsx", ".xls"}:
            sheets = pd.read_excel(path, sheet_name=None)
            parts = []
            for name, df in sheets.items():
                parts.append(
                    f"Sheet '{name}' shape={df.shape}, cols={list(df.columns)}\n"
                    f"{df.head(25).to_string(index=False)}"
                )
            return "\n\n".join(parts)[:6000]

        if suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            return json.dumps(data, indent=2)[:6000]

        if suffix in {".txt", ".md", ".py", ".log", ".yaml", ".yml"}:
            return path.read_text(encoding="utf-8", errors="replace")[:6000]

        if suffix == ".pdf":
            reader = PdfReader(str(path))
            extracted = "\n\n".join(page.extract_text() or "" for page in reader.pages).strip()
            if extracted:
                return extracted[:6000]
            return _inspect_with_gemini_multimodal(path, question)

        if suffix in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp3", ".wav", ".ogg", ".m4a"}:
            return _inspect_with_gemini_multimodal(path, question)

        return f"Unsupported file type '{suffix}' for {path.name}."
    except Exception as exc:
        return f"Error inspecting '{path.name}': {exc}"


ALL_TOOLS = [
    web_search,
    fetch_webpage,
    wikipedia_lookup,
    semantic_doc_search,
    python_sandbox,
    inspect_local_file,
]
