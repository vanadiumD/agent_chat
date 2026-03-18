# -*- coding: utf-8 -*-
"""
RAG.py
A lightweight local RAG engine for the Ollama-based agent.

Design choices:
- Default to *local* embeddings via Ollama OpenAI-compatible endpoint.
- Avoid coupling to any "answer model" (this file provides retrieval only).
- Keep dependencies optional: if `faiss` is unavailable, fall back to a simple numpy cosine search.

Expected public API used by agent.py:
- set_params(k: int)
- refresh()
- clear_cache()
- retrieve(query: str, k: int) -> list[str]
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from glob import glob
from pathlib import Path
from typing import List, Optional, Tuple, Any

import config

# Optional dependencies
from typing import Any

try:
    import numpy as np
except Exception:
    np = None  # type: ignore

try:
    import faiss  # type: ignore
except Exception:
    faiss = None  # type: ignore

# Optional document parsers
try:
    import fitz  # PyMuPDF
except Exception:
    fitz = None  # type: ignore

try:
    import docx  # python-docx
except Exception:
    docx = None  # type: ignore

from openai import OpenAI


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()


def _clean_text(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _chunk_text(text: str, threshold: int) -> List[str]:
    text = _clean_text(text)
    if not text:
        return []
    if len(text) <= threshold:
        return [text]
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + threshold)
        # Try to cut at paragraph boundary
        cut = text.rfind("\n\n", start, end)
        if cut == -1 or cut <= start + threshold // 3:
            cut = end
        chunk = text[start:cut].strip()
        if chunk:
            chunks.append(chunk)
        start = cut
    return chunks


def _read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _read_pdf(path: Path) -> str:
    if fitz is None:
        return ""
    doc = fitz.open(str(path))
    parts = []
    for page in doc:
        parts.append(page.get_text("text"))
    return "\n".join(parts)


def _read_docx(path: Path) -> str:
    if docx is None:
        return ""
    d = docx.Document(str(path))
    return "\n".join([p.text for p in d.paragraphs])


def _iter_files(folder: Path) -> List[Path]:
    exts = {".txt", ".md", ".pdf", ".docx"}
    out: List[Path] = []
    if not folder.exists():
        return out
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            out.append(p)
    return out


def _empty_vectors() -> Any:
    if np is None:
        # RAGEngine.__init__ will raise anyway; this is just a safe fallback.
        raise RuntimeError("numpy is required for RAGEngine")
    return np.zeros((0, 1), dtype=np.float32)


@dataclass
class _IndexData:
    chunks: List[str] = field(default_factory=list)
    vectors: Any = field(default_factory=_empty_vectors)  # (N, D)
    ids: List[str] = field(default_factory=list)


class RAGEngine:
    def __init__(
        self,
        folder_path: str = config.RAG_FOLDER,
        embedding_model: str = config.DEFAULT_RAG_EMBEDDING_MODEL,
        default_k: int = config.DEFAULT_RAG_K,
        chunk_threshold: int = config.RAG_CHUNK_THRESHOLD,
    ) -> None:
        if np is None:
            raise RuntimeError("RAGEngine requires numpy. Please install numpy.")

        self.folder = Path(folder_path)
        self.embedding_model = embedding_model
        self.default_k = int(default_k)
        self.chunk_threshold = int(chunk_threshold)

        self._client = OpenAI(base_url=config.RAG_EMBEDDING_MODEL_URL, api_key=config.OPENAI_API_KEY)
        self._k = self.default_k

        self._cache_dir = self.folder / ".rag_cache"
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self._cache_dir / "index.json"

        self._index: Optional[_IndexData] = None
        self._faiss_index = None  # type: ignore

        self.refresh()

    def set_params(self, *, k: Optional[int] = None) -> None:
        if k is not None:
            self._k = max(1, min(10, int(k)))

    def clear_cache(self) -> None:
        if self._cache_dir.exists():
            for p in self._cache_dir.glob("*"):
                try:
                    p.unlink()
                except Exception:
                    pass
        self._index = None
        self._faiss_index = None

    def refresh(self) -> None:
        """Rebuild the index if sources changed (simple checksum-based)."""
        files = _iter_files(self.folder)
        # Compute a simple signature: names + mtimes
        sig_items = [f"{p.as_posix()}::{int(p.stat().st_mtime)}" for p in files]
        signature = _sha256_text("\n".join(sig_items))

        # Load existing cache
        if self._index_path.exists():
            try:
                meta = json.loads(self._index_path.read_text(encoding="utf-8"))
                if meta.get("signature") == signature:
                    # load vectors
                    vec_path = self._cache_dir / "vectors.npy"
                    chunks_path = self._cache_dir / "chunks.json"
                    ids_path = self._cache_dir / "ids.json"
                    if vec_path.exists() and chunks_path.exists() and ids_path.exists():
                        vectors = np.load(str(vec_path))
                        chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
                        ids = json.loads(ids_path.read_text(encoding="utf-8"))
                        self._index = _IndexData(chunks=chunks, vectors=vectors, ids=ids)
                        self._build_faiss()
                        return
            except Exception:
                pass

        # Rebuild
        chunks: List[str] = []
        ids: List[str] = []

        for p in files:
            txt = ""
            try:
                if p.suffix.lower() in {".txt", ".md"}:
                    txt = _read_txt(p)
                elif p.suffix.lower() == ".pdf":
                    txt = _read_pdf(p)
                elif p.suffix.lower() == ".docx":
                    txt = _read_docx(p)
            except Exception:
                txt = ""

            for i, ch in enumerate(_chunk_text(txt, self.chunk_threshold)):
                cid = _sha256_text(f"{p.as_posix()}::{i}::{ch[:200]}")
                chunks.append(f"[{p.name}#{i}]\n{ch}")
                ids.append(cid)

        if not chunks:
            # empty index
            vectors = np.zeros((0, 1), dtype="float32")
            self._index = _IndexData(chunks=[], vectors=vectors, ids=[])
            self._faiss_index = None
            self._persist(signature)
            return

        vectors = self._embed_texts(chunks)
        self._index = _IndexData(chunks=chunks, vectors=vectors, ids=ids)
        self._build_faiss()
        self._persist(signature)

    def _persist(self, signature: str) -> None:
        if self._index is None:
            return
        (self._cache_dir / "chunks.json").write_text(json.dumps(self._index.chunks, ensure_ascii=False, indent=2), encoding="utf-8")
        (self._cache_dir / "ids.json").write_text(json.dumps(self._index.ids, ensure_ascii=False, indent=2), encoding="utf-8")
        # vectors
        np.save(str(self._cache_dir / "vectors.npy"), self._index.vectors)
        # meta
        self._index_path.write_text(json.dumps({"signature": signature}, indent=2), encoding="utf-8")

    def _embed_texts(self, texts: List[str]) -> Any:
        """Embed texts using local Ollama (OpenAI-compatible embeddings)."""
        if np is None:
            raise RuntimeError("numpy required")

        vecs: List[Any] = []
        bs = max(1, int(getattr(config, "EMBEDDING_BATCH_SIZE", 16)))

        for i in range(0, len(texts), bs):
            batch = texts[i:i+bs]
            resp = self._client.embeddings.create(model=self.embedding_model, input=batch)
            # OpenAI compatible: resp.data[j].embedding is a list[float]
            for item in resp.data:
                v = np.array(item.embedding, dtype="float32")
                vecs.append(v)

        mat = np.stack(vecs, axis=0) if vecs else np.zeros((0, 1), dtype="float32")
        # normalize for cosine
        norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
        mat = mat / norms
        return mat

    def _build_faiss(self) -> None:
        if self._index is None or faiss is None:
            self._faiss_index = None
            return
        vecs = self._index.vectors
        if vecs.size == 0:
            self._faiss_index = None
            return
        d = vecs.shape[1]
        # Use inner product on normalized vectors = cosine similarity
        idx = faiss.IndexFlatIP(d)
        idx.add(vecs)
        self._faiss_index = idx

    def retrieve(self, query: str, k: Optional[int] = None) -> List[str]:
        if self._index is None or np is None:
            return []
        if not self._index.chunks:
            return []

        kk = self._k if k is None else max(1, min(10, int(k)))

        q_vec = self._embed_texts([query])
        if q_vec.shape[0] == 0:
            return []

        if self._faiss_index is not None:
            scores, ids = self._faiss_index.search(q_vec, kk)
            idxs = ids[0].tolist()
        else:
            # numpy cosine (inner product on normalized)
            sims = (self._index.vectors @ q_vec[0])
            idxs = sims.argsort()[::-1][:kk].tolist()

        out = []
        for ii in idxs:
            if 0 <= ii < len(self._index.chunks):
                out.append(self._index.chunks[ii])
        return out