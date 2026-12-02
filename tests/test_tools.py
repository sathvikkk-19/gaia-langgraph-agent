"""Offline unit tests for local tools, Python sandbox, and FAISS memory."""

from pathlib import Path

from langchain_core.embeddings import FakeEmbeddings

from src.memory import LocalSemanticMemory
from src.tools import inspect_local_file, python_sandbox, semantic_doc_search, set_memory


def test_python_sandbox_auto_prints_final_expression() -> None:
    out = python_sandbox.invoke({"code": "sum(n for n in range(2, 10))"})
    assert out.strip() == "44"


def test_python_sandbox_reports_syntax_error() -> None:
    out = python_sandbox.invoke({"code": "def broken(:"})
    assert "syntax error" in out.lower()


def test_inspect_local_file_csv_and_json(tmp_path: Path) -> None:
    csv_file = tmp_path / "metrics.csv"
    csv_file.write_text("model,score\ngemini,0.85\n", encoding="utf-8")
    csv_out = inspect_local_file.invoke({"file_path": str(csv_file)})
    assert "CSV shape: (1, 2)" in csv_out
    assert "gemini" in csv_out

    json_file = tmp_path / "sample.json"
    json_file.write_text('{"framework": "langgraph"}', encoding="utf-8")
    json_out = inspect_local_file.invoke({"file_path": str(json_file)})
    assert '"framework": "langgraph"' in json_out


def test_local_semantic_memory_with_fake_embeddings(tmp_path: Path) -> None:
    mem = LocalSemanticMemory(
        index_dir=tmp_path / "faiss",
        embeddings=FakeEmbeddings(size=32),
    )
    doc = tmp_path / "notes.txt"
    doc.write_text(
        "LangGraph uses StateGraph and SqliteSaver for persistent multi-agent workflows.",
        encoding="utf-8",
    )
    chunks = mem.ingest_file(doc)
    assert chunks == 1

    set_memory(mem)
    res = semantic_doc_search.invoke({"query": "SqliteSaver workflows", "top_k": 1})
    assert "notes.txt" in res
    assert "StateGraph" in res
