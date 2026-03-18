# -*- coding: utf-8 -*-
"""memory_rag.py
Two-level long-term memory for chat:

Level 1 (Notes):
- Short "sparse" notes meant for retrieval (cheap to inject).
- Stored in notes.jsonl with embeddings cached in vectors.npy.

Level 2 (Docs):
- Full archived content (e.g., full derivations / long explanations).
- Stored in docs.jsonl as chunked text, referenced by note.doc_refs.

This is intentionally simple and local-file based. No databases, no drama.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import config

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None  # type: ignore

from openai import OpenAI


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


def _clip(s: str, n: int) -> str:
    s = (s or "").strip()
    if len(s) <= n:
        return s
    return s[: max(0, n - 1)].rstrip() + "…"


def _empty_vectors() -> Any:
    if np is None:
        raise RuntimeError("numpy is required for MemoryRAG")
    return np.zeros((0, 1), dtype=np.float32)


@dataclass
class _NotesIndex:
    note_texts: List[str] = field(default_factory=list)   # (N,) text used for retrieval/injection
    vectors: Any = field(default_factory=_empty_vectors)  # (N, D)
    note_ids: List[str] = field(default_factory=list)     # (N,) ids aligned with note_texts
    note_meta: List[Dict[str, Any]] = field(default_factory=list)  # per-note metadata (doc refs etc.)


class MemoryRAG:
    """Two-level long-term memory.
    - add_turn(): creates a doc archive + a sparse note (if worth storing)
    - retrieve(): returns sparse notes (strings) for cheap injection
    - retrieve_docs_for_query(): returns doc chunks for deeper RAG-style recall
    - probe(): returns top similarity score against notes (useful for the scheduler)
    """

    def __init__(
        self,
        *,
        folder: str = getattr(config, "MEMORY_FOLDER", "memory"),
        embedding_model: str = getattr(config, "DEFAULT_RAG_EMBEDDING_MODEL", "nomic-embed-text"),
    ) -> None:
        if np is None:
            raise RuntimeError("MemoryRAG requires numpy. Please install numpy.")

        base = Path(__file__).resolve().parent
        self.folder = (base / folder).resolve()
        self.folder.mkdir(parents=True, exist_ok=True)

        self.embedding_model = embedding_model
        self._client = OpenAI(base_url=config.RAG_EMBEDDING_MODEL_URL, api_key=config.OPENAI_API_KEY)

        self._notes_path = self.folder / "notes.jsonl"
        self._docs_path = self.folder / "docs.jsonl"

        self._cache_dir = self.folder / ".mem_cache"
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._meta_path = self._cache_dir / "meta.json"

        self._index: Optional[_NotesIndex] = None
        self._faiss_index = None  # type: ignore
        self._doc_chunk_cache: Dict[Tuple[str, str], str] = {}

        # Tunables
        self.note_min_chars = int(getattr(config, "MEMORY_NOTE_MIN_CHARS", 280))
        self.doc_chunk_chars = int(getattr(config, "MEMORY_DOC_CHUNK_CHARS", 1200))
        self.inject_max_chars = int(getattr(config, "MEMORY_INJECT_MAX_CHARS", 900))
        self.doc_inject_max_chars = int(getattr(config, "MEMORY_DOC_INJECT_MAX_CHARS", 1600))
        self.probe_threshold = float(getattr(config, "MEMORY_PROBE_THRESHOLD", 0.38))

        self.refresh()

    # -----------------
    # Public API
    # -----------------
    def add_turn(self, *, user: str, assistant: str, timestamp: Optional[str] = None) -> None:
        """Incremental memory write: store a doc and (optionally) a sparse note.

        Notes are created only when the assistant output seems "worth keeping" to avoid
        polluting memory with every tiny chat.
        """
        u = (user or "").strip()
        a = (assistant or "").strip()
        if not u and not a:
            return

        ts = (timestamp or "").strip() or _now_iso()
        doc_id = _sha256_text(f"{ts}\nU:{u}\nA:{a}")[:16]

        doc_rec: Optional[Dict[str, Any]] = None

        # 1) Conditionally archive doc to reduce long-term memory pollution.
        if self._should_archive_doc(user=u, assistant=a):
            doc_rec = self._make_doc_record(doc_id=doc_id, ts=ts, user=u, assistant=a)
            self._append_jsonl(self._docs_path, doc_rec)

        # 2) Create a sparse note only if worthwhile.
        if not self._should_create_note(user=u, assistant=a):
            return

        if doc_rec is None:
            doc_rec = {
                "id": doc_id,
                "timestamp": ts,
                "user": u,
                "assistant": a,
                "chunks": [],
            }

        note_rec, note_text = self._make_note_record(doc_rec)
        self._append_jsonl(self._notes_path, note_rec)

        # Incremental vector index update
        try:
            self._append_note_to_index(note_text=note_text, note_id=note_rec["id"], meta=note_rec)
        except Exception:
            self._index = None
            self._faiss_index = None

    # Backward-compatible method used by older code paths.
    def add(self, *, role: str, content: str, timestamp: Optional[str] = None) -> None:
        # We no longer store raw single messages as notes automatically.
        # This method remains for compatibility (no-op unless it's "assistant" and long enough).
        role = (role or "").strip().lower()
        content = (content or "").strip()
        if role == "assistant" and content:
            self.add_turn(user="", assistant=content, timestamp=timestamp)

    def retrieve(self, query: str, *, k: int = 4, min_score: Optional[float] = None) -> List[str]:
        """Retrieve sparse notes for injection."""
        notes = self.retrieve_notes(query=query, k=k, min_score=min_score)
        # Convert to compact strings for system injection
        out: List[str] = []
        budget = self.inject_max_chars
        for n in notes:
            if budget <= 0:
                break
            s = n.strip()
            if not s:
                continue
            if len(s) > budget:
                s = _clip(s, budget)
            out.append(s)
            budget -= (len(s) + 2)
        return out

    def retrieve_notes_scored(self, *, query: str, k: int = 4, min_score: Optional[float] = None) -> List[Tuple[str, float, int]]:
        if np is None:
            return []
        if self._index is None:
            self.refresh()
        if self._index is None or not self._index.note_texts:
            return []

        kk = max(1, min(10, int(k)))
        q_vec = self._embed_texts([query])
        if q_vec.shape[0] == 0:
            return []

        idxs_scores = self._search_with_scores(q_vec, kk)
        thr = None if min_score is None else float(min_score)
        out: List[Tuple[str, float, int]] = []
        for i, score in idxs_scores:
            if not (0 <= i < len(self._index.note_texts)):
                continue
            s = float(score)
            if thr is not None and s < thr:
                continue
            out.append((self._index.note_texts[i], s, i))
        return out

    def retrieve_notes(self, *, query: str, k: int = 4, min_score: Optional[float] = None) -> List[str]:
        scored = self.retrieve_notes_scored(query=query, k=k, min_score=min_score)
        return [t for t, _s, _i in scored]

    def retrieve_docs_for_query(self, *, query: str, k_notes: int = 2, max_chars: Optional[int] = None, min_score: Optional[float] = None) -> List[str]:
        """Retrieve deeper doc chunks for a query via top notes."""
        maxc = int(max_chars or self.doc_inject_max_chars)
        if maxc <= 0:
            return []
        if np is None:
            return []

        if self._index is None:
            self.refresh()
        if self._index is None or not self._index.note_texts:
            return []

        kk = max(1, min(5, int(k_notes)))
        q_vec = self._embed_texts([query])
        if q_vec.shape[0] == 0:
            return []

        idxs_scores = self._search_with_scores(q_vec, kk)
        thr = None if min_score is None else float(min_score)
        doc_refs: List[Tuple[str, str]] = []
        for i, score in idxs_scores:
            if thr is not None and float(score) < thr:
                continue
            if 0 <= i < len(self._index.note_meta):
                meta = self._index.note_meta[i]
                for ref in meta.get("doc_refs", []):
                    # ref like "docid#chunk_03"
                    if isinstance(ref, str) and "#" in ref:
                        doc_id, chunk_id = ref.split("#", 1)
                        doc_refs.append((doc_id, chunk_id))

        if not doc_refs:
            return []

        # Load relevant doc chunks (simple scan; ok for small JSONL)
        chunks: List[str] = []
        budget = maxc
        seen = set()
        for doc_id, chunk_id in doc_refs:
            key = (doc_id, chunk_id)
            if key in seen:
                continue
            seen.add(key)
            text = self._load_doc_chunk(doc_id=doc_id, chunk_id=chunk_id)
            if not text:
                continue
            if len(text) > budget:
                text = _clip(text, budget)
            chunks.append(text)
            budget -= (len(text) + 2)
            if budget <= 0:
                break
        return chunks

    def probe(self, query: str) -> float:
        """Return the top cosine similarity score for the query against notes."""
        if np is None:
            return 0.0
        if self._index is None:
            self.refresh()
        if self._index is None or self._index.vectors.shape[0] == 0:
            return 0.0

        q = (query or "").strip()
        if not q:
            return 0.0
        q_vec = self._embed_texts([q])
        if q_vec.shape[0] == 0:
            return 0.0

        if self._faiss_index is not None:
            sims, _ = self._faiss_index.search(q_vec, 1)
            return float(sims[0][0])
        sims = (self._index.vectors @ q_vec[0])
        return float(sims.max()) if sims.size else 0.0

    def clear(self) -> None:
        for p in [self._notes_path, self._docs_path]:
            if p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass
        if self._cache_dir.exists():
            for p in self._cache_dir.glob("*"):
                try:
                    p.unlink()
                except Exception:
                    pass
        self._index = _NotesIndex()
        self._faiss_index = None
        self._doc_chunk_cache = {}

    def refresh(self) -> None:
        """Rebuild notes index if notes file changed."""
        if np is None:
            return

        self._refresh_doc_cache()

        sig = self._signature()
        if self._meta_path.exists():
            try:
                meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
                if meta.get("signature") == sig:
                    vec_path = self._cache_dir / "vectors.npy"
                    texts_path = self._cache_dir / "note_texts.json"
                    ids_path = self._cache_dir / "note_ids.json"
                    meta_path = self._cache_dir / "note_meta.json"
                    if vec_path.exists() and texts_path.exists() and ids_path.exists() and meta_path.exists():
                        vectors = np.load(str(vec_path))
                        note_texts = json.loads(texts_path.read_text(encoding="utf-8"))
                        note_ids = json.loads(ids_path.read_text(encoding="utf-8"))
                        note_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                        self._index = _NotesIndex(note_texts=note_texts, vectors=vectors, note_ids=note_ids, note_meta=note_meta)
                        self._build_faiss()
                        return
            except Exception:
                pass

        # Full rebuild from notes.jsonl
        notes = self._read_all_jsonl(self._notes_path)
        note_texts: List[str] = []
        note_ids: List[str] = []
        note_meta: List[Dict[str, Any]] = []
        for rec in notes:
            txt = rec.get("_note_text") or self._format_note_for_injection(rec)
            note_texts.append(txt)
            note_ids.append(rec.get("id", _sha256_text(txt)[:16]))
            note_meta.append(rec)

        if not note_texts:
            self._index = _NotesIndex(note_texts=[], vectors=np.zeros((0, 1), dtype=np.float32), note_ids=[], note_meta=[])
            self._faiss_index = None
            self._persist(sig)
            return

        vecs = self._embed_texts([self._note_embed_text(m) for m in note_meta])
        self._index = _NotesIndex(note_texts=note_texts, vectors=vecs, note_ids=note_ids, note_meta=note_meta)
        self._build_faiss()
        self._persist(sig)

    # -----------------
    # Internals
    # -----------------
    def _signature(self) -> str:
        if not self._notes_path.exists():
            return _sha256_text("empty-notes")
        st = self._notes_path.stat()
        return _sha256_text(f"{st.st_size}::{int(st.st_mtime)}")

    def _persist(self, signature: str) -> None:
        if np is None or self._index is None:
            return
        (self._cache_dir / "note_texts.json").write_text(json.dumps(self._index.note_texts, ensure_ascii=False, indent=2), encoding="utf-8")
        (self._cache_dir / "note_ids.json").write_text(json.dumps(self._index.note_ids, ensure_ascii=False, indent=2), encoding="utf-8")
        (self._cache_dir / "note_meta.json").write_text(json.dumps(self._index.note_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        np.save(str(self._cache_dir / "vectors.npy"), self._index.vectors)
        self._meta_path.write_text(json.dumps({"signature": signature}, indent=2), encoding="utf-8")

    @staticmethod
    def _append_jsonl(path: Path, rec: Dict[str, Any]) -> None:
        line = json.dumps(rec, ensure_ascii=False)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    @staticmethod
    def _read_all_jsonl(path: Path) -> List[Dict[str, Any]]:
        if not path.exists():
            return []
        out: List[Dict[str, Any]] = []
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    out.append(json.loads(ln))
                except Exception:
                    continue
        return out

    def _should_create_note(self, *, user: str, assistant: str) -> bool:
        a = (assistant or "").strip()
        if len(a) >= self.note_min_chars:
            return True
        # math / derivation markers
        if re.search(r"[$\\]|\\begin\{|\\end\{|=|∑|∫|∂|∇|→|≅", a):
            return True
        if re.search(r"\b(proof|derive|derivation|lemma|theorem|corollary|regularity|sobolev|navier|stokes)\b", a, re.I):
            return True
        if re.search(r"(证明|推导|定理|引理|命题|收敛|边界条件|正则性)", a):
            return True
        # If user explicitly requests to remember
        if re.search(r"(记住|记一下|保存|长期记忆|note|remember)", user, re.I):
            return True
        return False

    def _should_archive_doc(self, *, user: str, assistant: str) -> bool:
        a = (assistant or "").strip()
        u = (user or "").strip()
        if not a:
            return False
        min_chars = int(getattr(config, "MEMORY_DOC_ARCHIVE_MIN_CHARS", 120))
        if len(a) >= min_chars:
            return True
        if re.search(r"(记住|记一下|保存|长期记忆|note|remember)", u, re.I):
            return True
        # structured / technical content often worth archiving
        if re.search(r"[$\\]|\\begin\{|\\end\{|=|∑|∫|∂|∇|→|≅", a):
            return True
        return False

    def _make_doc_record(self, *, doc_id: str, ts: str, user: str, assistant: str) -> Dict[str, Any]:
        chunks = self._chunk_text(assistant, max_chars=self.doc_chunk_chars)
        chunk_recs = [{"chunk_id": f"chunk_{i:02d}", "text": c} for i, c in enumerate(chunks)]
        return {
            "id": doc_id,
            "timestamp": ts,
            "user": user,
            "assistant": assistant,
            "chunks": chunk_recs,
        }

    def _make_note_record(self, doc_rec: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
        ts = doc_rec.get("timestamp", "")
        user = (doc_rec.get("user", "") or "").strip()
        assistant = (doc_rec.get("assistant", "") or "").strip()
        doc_id = doc_rec.get("id", "")

        title = self._make_title(user=user, assistant=assistant)
        keywords = self._extract_keywords(user=user, assistant=assistant, k=6)
        summary = self._make_summary(assistant, user=user)

        doc_refs = []
        for ch in doc_rec.get("chunks", [])[:4]:
            cid = ch.get("chunk_id")
            if cid:
                doc_refs.append(f"{doc_id}#{cid}")

        note_id = _sha256_text(f"{ts}\n{title}\n{summary}\n{doc_id}")[:16]
        note_rec = {
            "id": note_id,
            "timestamp": ts,
            "title": title,
            "keywords": keywords,
            "summary": summary,
            "doc_refs": doc_refs,
        }
        note_text = self._format_note_for_injection(note_rec)
        note_rec["_note_text"] = note_text  # cached presentation
        return note_rec, note_text

    @staticmethod
    def _make_title(*, user: str, assistant: str) -> str:
        u = (user or "").strip()
        a = (assistant or "").strip()
        if u:
            return _clip(u.replace("\n", " "), 64)
        return _clip(a.replace("\n", " "), 64)

    @staticmethod
    def _make_summary(assistant: str, user: str = "") -> str:
        a = re.sub(r"\s+", " ", (assistant or "").strip())
        u = re.sub(r"\s+", " ", (user or "").strip())
        # For explicit memory-style user instructions, prefer summarizing the user text
        # instead of a potentially noisy assistant reply.
        if re.search(r"(记住|记一下|保存|偏好|我喜欢|我的项目|我的研究|remember|preference|i prefer|i like|my project|my research)", u, re.I):
            return _clip(u, 220)
        # Prefer first 1-2 sentences from the assistant body.
        m = re.split(r"(?<=[.!?。！？])\s+", a)
        if m and len(m[0]) >= 40:
            s = m[0]
            if len(m) > 1 and len(s) < 140:
                s = (s + " " + m[1]).strip()
            return _clip(s, 220)
        if a:
            return _clip(a, 220)
        return _clip(u, 220)

    @staticmethod
    def _extract_keywords(*, user: str, assistant: str, k: int = 6) -> List[str]:
        text = f"{user}\n{assistant}".lower()
        # crude keyword extraction: keep meaningful tokens
        tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9_\-]{2,}", text)
        stop = {
            "the","and","for","with","that","this","from","into","your","you","are","was","were","what","how","why",
            "can","could","should","would","about","when","where","which","then","than","also","just","very","more",
            "like","have","has","had","will","may","might","not","but","its","it's","they","them","their","there",
            "equation","example","examples","step","steps","use","using","used",
        }
        freq: Dict[str,int] = {}
        for t in tokens:
            if t in stop:
                continue
            freq[t] = freq.get(t, 0) + 1
        top = sorted(freq.items(), key=lambda x: (-x[1], x[0]))[: max(0, int(k))]
        return [w for w,_ in top]

    @staticmethod
    def _chunk_text(text: str, max_chars: int) -> List[str]:
        t = (text or "").strip()
        if not t:
            return []
        paras = [p.strip() for p in re.split(r"\n\s*\n+", t) if p.strip()]
        chunks: List[str] = []
        cur = ""
        for p in paras:
            if not cur:
                cur = p
                continue
            if len(cur) + 2 + len(p) <= max_chars:
                cur = cur + "\n\n" + p
            else:
                chunks.append(cur)
                cur = p
        if cur:
            chunks.append(cur)
        # fallback if single paragraph is still huge
        out: List[str] = []
        for c in chunks:
            if len(c) <= max_chars:
                out.append(c)
            else:
                for i in range(0, len(c), max_chars):
                    out.append(c[i:i+max_chars])
        return out

    def _format_note_for_injection(self, rec: Dict[str, Any]) -> str:
        ts = rec.get("timestamp", "")
        title = rec.get("title", "")
        kws = rec.get("keywords", [])
        summary = rec.get("summary", "")
        kw = ", ".join(kws) if isinstance(kws, list) else str(kws)
        return f"[{ts}] {title}\nkeywords: {kw}\nsummary: {summary}".strip()

    def _note_embed_text(self, rec: Dict[str, Any]) -> str:
        title = rec.get("title", "")
        kws = rec.get("keywords", [])
        summary = rec.get("summary", "")
        kw = ", ".join(kws) if isinstance(kws, list) else str(kws)
        return f"{title}\nkeywords: {kw}\nsummary: {summary}".strip()

    def _append_note_to_index(self, *, note_text: str, note_id: str, meta: Dict[str, Any]) -> None:
        if np is None:
            return
        if self._index is None:
            self.refresh()
        if self._index is None:
            self._index = _NotesIndex()

        embed_text = self._note_embed_text(meta)
        v = self._embed_texts([embed_text])
        if v.shape[0] == 0:
            return

        # Normalize + append
        if self._index.vectors.shape[1] != v.shape[1]:
            # dimension mismatch -> rebuild
            self._index = None
            self._faiss_index = None
            self.refresh()
            return

        self._index.note_texts.append(note_text)
        self._index.note_ids.append(note_id)
        self._index.note_meta.append(meta)
        self._index.vectors = np.vstack([self._index.vectors, v])

        self._build_faiss()
        self._persist(self._signature())

    def _load_doc_chunk(self, *, doc_id: str, chunk_id: str) -> str:
        key = (str(doc_id), str(chunk_id))
        if key in self._doc_chunk_cache:
            return self._doc_chunk_cache.get(key, "")

        if not self._docs_path.exists():
            return ""
        with open(self._docs_path, "r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rec = json.loads(ln)
                except Exception:
                    continue
                if rec.get("id") != doc_id:
                    continue
                for ch in rec.get("chunks", []) or []:
                    if ch.get("chunk_id") == chunk_id:
                        txt = (ch.get("text") or "").strip()
                        self._doc_chunk_cache[key] = txt
                        return txt
                return ""
        return ""

    def _refresh_doc_cache(self) -> None:
        self._doc_chunk_cache = {}
        if not self._docs_path.exists():
            return
        with open(self._docs_path, "r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rec = json.loads(ln)
                except Exception:
                    continue
                did = str(rec.get("id", "")).strip()
                if not did:
                    continue
                for ch in rec.get("chunks", []) or []:
                    cid = str(ch.get("chunk_id", "")).strip()
                    if not cid:
                        continue
                    txt = (ch.get("text") or "").strip()
                    self._doc_chunk_cache[(did, cid)] = txt

    def _build_faiss(self) -> None:
        if np is None or faiss is None or self._index is None:
            self._faiss_index = None
            return
        if self._index.vectors.shape[0] == 0:
            self._faiss_index = None
            return
        dim = int(self._index.vectors.shape[1])
        try:
            index = faiss.IndexFlatIP(dim)
            index.add(self._index.vectors.astype(np.float32))
            self._faiss_index = index
        except Exception:
            self._faiss_index = None

    def _search(self, q_vec: Any, k: int) -> List[int]:
        if self._faiss_index is not None:
            sims, ids = self._faiss_index.search(q_vec, k)
            idxs = ids[0].tolist()
            return [i for i in idxs if i >= 0]
        sims = (self._index.vectors @ q_vec[0])
        idxs = sims.argsort()[::-1][:k].tolist()
        return idxs

    def _search_with_scores(self, q_vec: Any, k: int) -> List[Tuple[int, float]]:
        if self._faiss_index is not None:
            sims, ids = self._faiss_index.search(q_vec, k)
            out: List[Tuple[int, float]] = []
            for idx, score in zip(ids[0].tolist(), sims[0].tolist()):
                if idx >= 0:
                    out.append((int(idx), float(score)))
            return out
        sims = (self._index.vectors @ q_vec[0])
        idxs = sims.argsort()[::-1][:k].tolist()
        return [(int(i), float(sims[i])) for i in idxs]

    def _embed_texts(self, texts: List[str]) -> Any:
        if np is None:
            return np.zeros((0, 1), dtype=np.float32)  # type: ignore
        texts = [(t or "").strip() for t in texts if (t or "").strip()]
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)

        # Call local embedding endpoint (OpenAI-compatible)
        resp = self._client.embeddings.create(model=self.embedding_model, input=texts)
        vecs = [d.embedding for d in resp.data]
        arr = np.array(vecs, dtype=np.float32)

        # Normalize for cosine similarity via dot product
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
        arr = arr / norms
        return arr
