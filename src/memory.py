"""Local Hugging Face + FAISS semantic document store for RAG."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from src.config import settings


def _load_text_from_file(file_path: Path) -> str:
    """Extract plain text from .txt, .md, .csv, .py, .json, or .pdf files."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages).strip()
    return file_path.read_text(encoding="utf-8", errors="replace").strip()


class LocalSemanticMemory:
    """Manages local Hugging Face embeddings backed by a persisted FAISS index."""

    def __init__(
        self,
        index_dir: Path | None = None,
        embeddings: Embeddings | None = None,
    ) -> None:
        self.index_dir = index_dir or settings.faiss_dir
        self._embeddings = embeddings
        self._vectorstore: FAISS | None = None
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=700,
            chunk_overlap=100,
        )

    @property
    def embeddings(self) -> Embeddings:
        """Lazy-load Hugging Face sentence-transformer embeddings on first use."""
        if self._embeddings is None:
            from langchain_huggingface import HuggingFaceEmbeddings

            self._embeddings = HuggingFaceEmbeddings(
                model_name=settings.hf_embedding_model,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
        return self._embeddings

    def _ensure_loaded(self) -> FAISS | None:
        if self._vectorstore is not None:
            return self._vectorstore
        index_file = self.index_dir / "index.faiss"
        if index_file.exists():
            self._vectorstore = FAISS.load_local(
                str(self.index_dir),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
        return self._vectorstore

    def ingest_texts(self, items: Iterable[tuple[str, str]]) -> int:
        """Chunk and index `(source_name, raw_text)` pairs into FAISS."""
        docs: list[Document] = []
        for source, raw_text in items:
            cleaned = raw_text.strip()
            if not cleaned:
                continue
            for idx, chunk in enumerate(self._splitter.split_text(cleaned)):
                docs.append(
                    Document(
                        page_content=chunk,
                        metadata={"source": source, "chunk": idx},
                    )
                )
        if not docs:
            return 0

        existing = self._ensure_loaded()
        if existing is None:
            self._vectorstore = FAISS.from_documents(docs, self.embeddings)
        else:
            existing.add_documents(docs)

        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._vectorstore.save_local(str(self.index_dir))
        return len(docs)

    def ingest_file(self, file_path: str | Path) -> int:
        """Load a local document file and index its chunks into FAISS."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")
        text = _load_text_from_file(path)
        return self.ingest_texts([(path.name, text)])

    def search(self, query: str, k: int = 4) -> list[Document]:
        """Return top-k semantically similar document chunks."""
        store = self._ensure_loaded()
        if store is None:
            return []
        return store.similarity_search(query, k=k)

    def clear(self) -> None:
        """Reset the in-memory and on-disk FAISS index."""
        self._vectorstore = None
        for fname in ("index.faiss", "index.pkl"):
            fpath = self.index_dir / fname
            if fpath.exists():
                fpath.unlink()
