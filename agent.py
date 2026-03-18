# -*- coding: utf-8 -*-
"""agent.py
Orchestrator: history + system prompt + scheduler + segmented output + (optional) RAG.
"""

from __future__ import annotations

import json
import re
import time
import queue
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from agent_basic import LLMClient, GenerationConfig
from llm_output import SegmentedGenerator, LongFormPolicy
from scheduler import RouterScheduler, ScheduleDecision

import config

try:
    from RAG import RAGEngine  # keep your existing RAG implementation
except Exception:
    RAGEngine = None

try:
    from memory_rag import MemoryRAG
except Exception:
    MemoryRAG = None


@dataclass
class ChatTurn:
    turn_id: int
    user: str
    assistant: str
    timestamp: str


@dataclass
class ArchiveJob:
    job_type: str   # pop_turn | finalize_session
    payload: Any
    created_at: str


class ArchiveWorker:
    def __init__(self, memory):
        self.memory = memory
        self.q: "queue.Queue[ArchiveJob]" = queue.Queue()
        self.stop_event = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.last_status: str = "idle"
        self.last_job_type: Optional[str] = None
        self.last_error: Optional[str] = None
        self.jobs_processed: int = 0
        if self.memory is not None:
            self.thread = threading.Thread(target=self._run, name="archive-worker", daemon=True)
            self.thread.start()

    def enqueue(self, job: ArchiveJob) -> None:
        if self.memory is None:
            return
        self.q.put(job)

    def pending_count(self) -> int:
        try:
            return self.q.qsize()
        except Exception:
            return 0

    def flush(self, timeout: float = 2.0) -> None:
        if self.memory is None:
            return
        end = time.time() + max(0.0, float(timeout))
        while time.time() < end:
            if self.q.unfinished_tasks == 0:
                return
            time.sleep(0.02)

    def shutdown(self, timeout: float = 2.0) -> None:
        if self.memory is None:
            return
        self.flush(timeout=timeout)
        self.stop_event.set()
        self.q.put(ArchiveJob(job_type="_stop", payload=None, created_at=datetime.now().isoformat()))
        if self.thread is not None:
            self.thread.join(timeout=max(0.1, float(timeout)))

    def _run(self) -> None:
        while not self.stop_event.is_set():
            job = self.q.get()
            try:
                if job.job_type == "_stop":
                    self.last_status = "stopped"
                    return
                self.last_job_type = job.job_type
                self.last_status = "running"
                self._handle(job)
                self.jobs_processed += 1
                self.last_error = None
                self.last_status = "ok"
            except Exception as e:
                self.last_error = f"{type(e).__name__}: {e}"
                self.last_status = "error"
            finally:
                try:
                    self.q.task_done()
                except Exception:
                    pass

    def _handle(self, job: ArchiveJob) -> None:
        if self.memory is None:
            return
        if job.job_type == "pop_turn":
            turn = job.payload
            self.memory.add_turn(user=turn.user, assistant=turn.assistant, timestamp=turn.timestamp)
            return
        if job.job_type == "finalize_session":
            for turn in list(job.payload or []):
                self.memory.add_turn(user=turn.user, assistant=turn.assistant, timestamp=turn.timestamp)
            return


class App:
    PERSONAL_PATTERNS = [
        r"\b(my|i\s+prefer|i\s+like|for me|based on my|remember that i|my preference|my project|my research|my style|my workflow)\b",
        r"(我的|我喜欢|我的偏好|根据我的|记住我|我的项目|我的研究|我的风格|我的习惯)",
    ]
    CONTEXT_PATTERNS = [
        r"\b(previous|earlier|before|continue|last time|we discussed|we talked|that project|this project|current project|progress|status|constraint|decision)\b",
        r"(之前|上次|刚才|继续|那个项目|这个项目|当前项目|进展|状态|约束|决定|延续)",
    ]
    ARCHIVE_PATTERNS = [
        r"\b(remember|preference|prefer|project|research|constraint|decision|decide|milestone|completed|finish(?:ed)?|status|plan|next step|todo)\b",
        r"(记住|偏好|喜欢|项目|研究|约束|决定|里程碑|完成了|进展|计划|下一步|待办)",
    ]

    def __init__(
        self,
        *,
        llm: Optional[LLMClient] = None,
        main_cfg: Optional[GenerationConfig] = None,
        scheduler: Optional[RouterScheduler] = None,
        enable_rag: bool = True,
        max_history_turns: int = 20,
    ):
        self.llm = llm or LLMClient()
        self.system_prompt: Optional[str] = None
        self.history: List[Dict[str, str]] = []
        # Deprecated turn-based cap; kept for compatibility with old constructor.
        self.max_history_turns = max_history_turns
        self.short_memory_max_messages = max(6, int(getattr(config, "SHORT_MEMORY_MAX_MESSAGES", 20)))
        self.short_memory_turn_cap = max(1, self._conversation_cap() // 2)

        self.main_cfg = main_cfg or GenerationConfig(model=config.MAIN_MODEL, temperature=float(config.MAIN_TEMPERATURE), top_p=float(config.MAIN_TOP_P), max_tokens=int(config.MAIN_MAX_TOKENS_NORMAL), repeat_penalty=float(config.MAIN_REPEAT_PENALTY))
        self.policy = LongFormPolicy.from_config()
        self.segmenter = SegmentedGenerator(self.llm, self.main_cfg, self.policy)
        self.scheduler = scheduler or RouterScheduler(self.llm)

        self.rag_enabled = enable_rag and (RAGEngine is not None)
        self.rag_engine = RAGEngine() if self.rag_enabled else None
        self.rag_mode: str = ("ON" if config.RAG_ENABLED_DEFAULT else "OFF")
        self.rag_k: int = int(config.DEFAULT_RAG_K)

        self.last_feedback: Dict[str, Any] = {"confidence": None, "last_rag_feedback": "", "is_rag_open": False}
        self._scheduler_cache: "OrderedDict[str, ScheduleDecision]" = OrderedDict()
        self._reflect_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._recall_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._probe_cache: "OrderedDict[str, Tuple[float, float]]" = OrderedDict()
        self.last_debug_view: Dict[str, Any] = {}

        self.memory_enabled = MemoryRAG is not None
        self.memory = MemoryRAG() if self.memory_enabled else None
        self.archive_worker = ArchiveWorker(self.memory)
        self.turn_history: List[ChatTurn] = []
        self.next_turn_id: int = 1
        self.session_id: str = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
        self.finalize_called: bool = False

        from user import UIState
        self.state = UIState(
            stream_mode=True,
            segmented_mode=True,
            long_reply_mode=str(getattr(config, "LONG_REPLY_MODE_DEFAULT", "auto") or "auto").lower(),
            quick_reply_mode=str(getattr(config, "QUICK_REPLY_MODE_DEFAULT", "on") or "on").lower(),
        )

    @staticmethod
    def _cache_put(cache: "OrderedDict[str, Any]", key: str, value: Any, limit: int) -> None:
        if key in cache:
            cache.move_to_end(key)
        cache[key] = value
        while len(cache) > max(1, int(limit)):
            cache.popitem(last=False)

    @staticmethod
    def _normalize_key(s: str, max_len: int = 240) -> str:
        t = re.sub(r"\s+", " ", (s or "").strip())
        if len(t) > max_len:
            t = t[:max_len]
        return t.lower()

    @staticmethod
    def _is_low_info_query(s: str) -> bool:
        q = (s or "").strip().lower()
        if not q:
            return True
        low_set = {
            "hi", "hello", "hey", "ok", "okay", "yo", "thanks", "thank you",
            "你好", "嗨", "在吗", "好的", "嗯", "行", "谢谢", "收到",
        }
        return q in low_set

    @staticmethod
    def _is_code_like_query(s: str) -> bool:
        t = (s or "").strip()
        if not t:
            return False
        return bool(re.search(r"\b(import|from\s+\w+\s+import|def\s+\w+\(|class\s+\w+\(|pip\s+install|python\s+-m)\b", t, re.I))

    @staticmethod
    def _contains_internal_leak(text: str) -> bool:
        s = (text or "").lower()
        patterns = [
            "memory score",
            "reflect",
            "scheduler",
            "query=",
            "long-term memory index",
            "recall summary",
            "i recall that the memory score",
        ]
        return any(p in s for p in patterns)

    def _retry_response_if_internal_leak(self, *, user_input: str, text: str) -> str:
        if not self._contains_internal_leak(text):
            return text
        msgs = [
            {
                "role": "system",
                "content": (
                    "You are in RESPONSE MODE. Answer user intent directly. "
                    "Never mention internal memory/recall/reflect/scheduler/state/score."
                ),
            },
            {"role": "user", "content": user_input},
        ]
        retry = self._direct_one_call(msgs, max_tokens=self.main_cfg.max_tokens, stream=False).strip()
        return self._sanitize_response_text(retry)

    def _conversation_cap(self) -> int:
        return max(2, self.short_memory_max_messages - 3)

    def _trim_history(self) -> None:
        cap = self._conversation_cap()
        if len(self.history) > cap:
            self.history = self.history[-cap:]

    def add(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content, "timestamp": datetime.now().isoformat()})
        self._trim_history()

    def _register_turn_and_archive_if_needed(self, *, user: str, assistant: str) -> None:
        turn = ChatTurn(turn_id=self.next_turn_id, user=user, assistant=assistant, timestamp=datetime.now().isoformat())
        self.next_turn_id += 1
        self.turn_history.append(turn)
        while len(self.turn_history) > self.short_memory_turn_cap:
            old = self.turn_history.pop(0)
            if self._should_archive_turn(old):
                self.archive_worker.enqueue(ArchiveJob(job_type="pop_turn", payload=old, created_at=datetime.now().isoformat()))

    def _record_memory_turn(self, *, user: str, assistant: str) -> None:
        self._register_turn_and_archive_if_needed(user=user, assistant=assistant)

    def _decision_instruction(self) -> str:
        user_sys = (self.system_prompt or "").strip()
        return (
            (f"User system prompt:\n{user_sys}\n\n" if user_sys else "")
            + "Decide only output mode token (normal|long). "
            + "Do not answer user content in this step."
        )

    def _state_slot_text(self, *, for_long: bool) -> str:
        return (
            "Runtime state/meta:\n"
            f"- stream_mode={self.state.stream_mode}\n"
            f"- segmented_mode={self.state.segmented_mode}\n"
            f"- long_reply_mode={self.state.long_reply_mode}\n"
            f"- selected_mode={'long' if for_long else 'normal'}\n"
            f"- rag_mode={self.rag_mode} rag_k={self.rag_k}"
        )

    @staticmethod
    def _memory_slot_text(
        *,
        recall_query: str,
        memory_score: Optional[float],
        mem_notes: Optional[List[str]],
        doc_chunks: Optional[List[str]],
        rag_ctx: Optional[str],
    ) -> str:
        max_items = max(1, int(getattr(config, "MEMORY_SUMMARY_MAX_ITEMS", 4)))
        max_chars = max(40, int(getattr(config, "MEMORY_SUMMARY_ITEM_MAX_CHARS", 180)))

        def _summ(items: Optional[List[str]]) -> List[str]:
            out: List[str] = []
            for it in (items or []):
                s = (it or "").strip().replace("\n", " ")
                if not s:
                    continue
                if len(s) > max_chars:
                    s = s[: max_chars - 1].rstrip() + "…"
                out.append(s)
                if len(out) >= max_items:
                    break
            return out

        parts: List[str] = ["MEMCTX"]
        q = (recall_query or "").strip()
        if q:
            parts.append(f"RQ={q}")
        if memory_score is not None:
            parts.append(f"MS={memory_score:.3f}")
        note_s = _summ(mem_notes)
        if note_s:
            parts.append("NS:\n- " + "\n- ".join(note_s))
        doc_s = _summ(doc_chunks)
        if doc_s:
            parts.append("DS:\n- " + "\n- ".join(doc_s))
        if rag_ctx:
            rs = (rag_ctx or "").strip().replace("\n", " ")
            if len(rs) > max_chars:
                rs = rs[: max_chars - 1].rstrip() + "…"
            parts.append("FR:\n- " + rs)
        if len(parts) == 1:
            parts.append("(none)")
        return "\n".join(parts)

    def _matches_any(self, text: str, patterns: List[str]) -> bool:
        s = (text or "").strip()
        return any(re.search(p, s, re.I) for p in patterns)

    def _should_try_reflect(self, user_input: str) -> Tuple[bool, str]:
        q = (user_input or "").strip()
        if not q:
            return False, "empty"
        if self._is_low_info_query(q):
            return False, "low_info_query"
        if self._is_code_like_query(q):
            return False, "code_like_query"
        if len(q) < 18 and not self._matches_any(q, self.PERSONAL_PATTERNS + self.CONTEXT_PATTERNS):
            return False, "too_short_for_ltm"
        if self._matches_any(q, self.PERSONAL_PATTERNS):
            return True, "personalized_query"
        if self._matches_any(q, self.CONTEXT_PATTERNS):
            return True, "project_or_context_query"
        # generic how/what style prompts should not hit LTM
        if re.search(r"^(how|what|why|when|where|who)\b", q, re.I) or re.search(r"^(如何|什么|为什么|哪里|谁)", q):
            return False, "general_qa_skip"
        return False, "no_personal_or_project_signal"

    def _should_archive_turn(self, turn: ChatTurn) -> bool:
        combined = f"{turn.user}\n{turn.assistant}".strip()
        if not combined:
            return False
        if self._is_low_info_query(turn.user):
            return False
        if self._matches_any(turn.user, [r"\b(remember|note this|save this)\b", r"(记住|保存这个|记一下)"]):
            return True
        if self._matches_any(combined, self.ARCHIVE_PATTERNS):
            return True
        if re.search(r"\b(i am|i'm|my name is|i prefer|i like|we decided|we finished|completed|done|next step)\b", combined, re.I):
            return True
        if re.search(r"(我是|我叫|我更喜欢|我们决定|已经完成|下一步)", combined):
            return True
        return False

    def finalize_session_memory(self) -> None:
        if self.finalize_called:
            return
        self.finalize_called = True
        turns = [t for t in self.turn_history if self._should_archive_turn(t)]
        if turns:
            self.archive_worker.enqueue(ArchiveJob(job_type="finalize_session", payload=turns, created_at=datetime.now().isoformat()))

    def shutdown(self, timeout: float = 2.0) -> None:
        self.finalize_session_memory()
        self.archive_worker.shutdown(timeout=timeout)

    def _reflect_plan(self, user_input: str, memory_score: Optional[float]) -> Dict[str, Any]:
        no_tok = str(getattr(config, "REFLECT_NO_TOKEN", "@NO") or "@NO").strip()
        mem_prefix = str(getattr(config, "REFLECT_MEM_PREFIX", "@MEM") or "@MEM").strip()
        plan = {
            "need_recall": False,
            "recall_query": user_input,
            "symbol": no_tok,
            "raw": "",
            "cache_hit": False,
        }
        if not bool(getattr(config, "REFLECT_ENABLED", True)):
            return plan

        should_reflect, reflect_reason = self._should_try_reflect(user_input)
        plan["gate_reason"] = reflect_reason
        if not should_reflect:
            return plan

        rkey = self._normalize_key(user_input)
        cached = self._reflect_cache.get(rkey)
        if cached is not None:
            out = dict(cached)
            out["cache_hit"] = True
            out["gate_reason"] = reflect_reason
            return out

        max_tok = max(16, int(getattr(config, "REFLECT_MAX_TOKENS", 64)))
        thr = float(getattr(config, "MEMORY_RECALL_MIN_SCORE", 0.33))
        score_s = "none" if memory_score is None else f"{float(memory_score):.3f}"
        reflect_prompt = (
            "You are in REFLECT MODE (hidden from user).\n"
            "Output exactly one line ONLY in one of the 2 formats:\n"
            f"1) {no_tok}\n"
            f"2) {mem_prefix} <short retrieval query>\n"
            "Use recall only for personalized facts, prior-project continuity, preferences, or previously discussed decisions.\n"
            "Do not output answer content. Do not output explanations.\n\n"
            f"User input: {user_input}\n"
            f"memory_score: {score_s}\n"
            f"recall_threshold: {thr:.3f}\n"
        )

        cfg = GenerationConfig(
            model=self.main_cfg.model,
            temperature=0.0,
            top_p=1.0,
            max_tokens=max_tok,
            repeat_penalty=1.0,
        )

        try:
            comp = self.llm.chat(
                messages=[
                    {"role": "system", "content": "Hidden reflection step. Output one compact control line only."},
                    {"role": "user", "content": reflect_prompt},
                ],
                cfg=cfg,
                stream=False,
            )
            raw = (comp.choices[0].message.content or "").strip()
            plan["raw"] = raw
            s = raw.strip()
            if s.startswith(mem_prefix):
                q = s[len(mem_prefix):].strip(" :：\t")
                if q:
                    plan["need_recall"] = True
                    plan["recall_query"] = q
                    plan["symbol"] = mem_prefix
            elif s.startswith(no_tok):
                plan["need_recall"] = False
                plan["symbol"] = no_tok
        except Exception:
            pass

        if memory_score is not None and float(memory_score) >= thr and should_reflect:
            plan["need_recall"] = True
            if plan.get("symbol") != mem_prefix:
                plan["symbol"] = mem_prefix
        self._cache_put(
            self._reflect_cache,
            rkey,
            dict(plan),
            int(getattr(config, "REFLECT_CACHE_SIZE", 128)),
        )
        return plan

    def _sanitize_response_text(self, text: str) -> str:
        s = (text or "")
        no_tok = str(getattr(config, "REFLECT_NO_TOKEN", "@NO") or "@NO").strip()
        mem_prefix = str(getattr(config, "REFLECT_MEM_PREFIX", "@MEM") or "@MEM").strip()
        lines = []
        for ln in s.splitlines():
            t = ln.lstrip()
            if t.startswith(no_tok) or t.startswith(mem_prefix):
                continue
            lines.append(ln)
        cleaned = "\n".join(lines).strip()
        return cleaned

    def _retry_response_if_empty(self, *, user_input: str, text: str) -> str:
        if text.strip():
            return text
        if not bool(getattr(config, "RESPONSE_EMPTY_RETRY_ENABLED", True)):
            return text

        msgs = [
            {
                "role": "system",
                "content": (
                    "You are in RESPONSE MODE. Answer the user directly in plain text. "
                    "Never output control tokens such as @NO or @MEM."
                ),
            },
            {"role": "user", "content": user_input},
        ]
        retry = self._direct_one_call(msgs, max_tokens=self.main_cfg.max_tokens, stream=False).strip()
        return self._sanitize_response_text(retry)

    def _build_system_prompt(self, *, for_long: bool, mem_notes=None, doc_chunks=None, rag_ctx=None) -> str:
        parts: List[str] = []
        if self.system_prompt:
            parts.append(self.system_prompt)
        if for_long:
            parts.append(
                "Long-form mode enabled. Write a detailed multi-section answer with clear structure, and only conclude at the end."
            )
            parts.append(f"If continuing across chunks, only output stop mark at final completion: {self.policy.stop_mark}")
        else:
            parts.append("Normal mode enabled. Provide a direct, complete answer in normal length.")
        return "\n\n".join([p for p in parts if str(p).strip()])

    def _build_response_messages(self, *, for_long: bool, include_latest_user: bool, recall_query: str, memory_score: Optional[float], mem_notes=None, doc_chunks=None, rag_ctx=None) -> List[Dict[str, str]]:
        sys_prompt = self._build_system_prompt(for_long=for_long, mem_notes=mem_notes, doc_chunks=doc_chunks, rag_ctx=rag_ctx)
        msgs: List[Dict[str, str]] = []
        if sys_prompt.strip():
            msgs.append({"role": "system", "content": sys_prompt})
        msgs.append({"role": "system", "content": self._state_slot_text(for_long=for_long)})
        msgs.append({"role": "system", "content": self._memory_slot_text(recall_query=recall_query, memory_score=memory_score, mem_notes=mem_notes, doc_chunks=doc_chunks, rag_ctx=rag_ctx)})
        hist = self.history if include_latest_user else self.history[:-1]
        msgs.extend([{"role": m["role"], "content": m["content"]} for m in hist])
        max_total = max(6, int(self.short_memory_max_messages))
        if len(msgs) > max_total:
            msgs = msgs[:3] + msgs[-(max_total - 3):]
        return msgs

    def build_api_messages(self, extra: Optional[List[Dict[str, str]]] = None) -> List[Dict[str, str]]:
        msgs: List[Dict[str, str]] = []
        if self.system_prompt:
            msgs.append({"role": "system", "content": self.system_prompt})
        msgs.extend([{"role": m["role"], "content": m["content"]} for m in self.history])
        if extra:
            msgs.extend(extra)
        return msgs

    def set_system_prompt(self, prompt: str) -> None:
        self.system_prompt = prompt.strip() if prompt else None

    def set_long_reply_mode(self, mode: str) -> str:
        m = str(mode or "").strip().lower()
        if m not in {"auto", "on", "off"}:
            return "Usage: /long_mode <auto|on|off>"
        self.state.long_reply_mode = m
        return f"long_reply_mode={m}"

    def set_quick_reply_mode(self, mode: str) -> str:
        m = str(mode or "").strip().lower()
        if m not in {"on", "off"}:
            return "Usage: /quick_mode <on|off>"
        self.state.quick_reply_mode = m
        return f"quick_reply_mode={m}"

    def set_rag_mode(self, mode: Optional[str]) -> str:
        if not self.rag_enabled:
            self.rag_mode = "OFF"
            return "RAG unavailable"
        if mode is None:
            self.rag_mode = "SMART"
            return "RAG SMART"
        self.rag_mode = mode.upper()
        if self.rag_mode not in {"ON", "OFF"}:
            self.rag_mode = "OFF"
        return f"RAG {self.rag_mode}"

    def set_rag_k(self, k: int) -> str:
        self.rag_k = max(1, min(10, int(k)))
        if self.rag_engine:
            self.rag_engine.set_params(k=self.rag_k)
        return f"rag_k={self.rag_k}"

    def refresh_rag(self) -> str:
        if not self.rag_engine:
            return "RAG OFF"
        self.rag_engine.refresh()
        return "OK"

    def clear_rag_cache(self) -> str:
        if not self.rag_engine:
            return "RAG OFF"
        self.rag_engine.clear_cache()
        return "OK"

    def _direct_one_call(self, messages: List[Dict[str, str]], max_tokens: int, stream: bool) -> str:
        cfg = GenerationConfig(model=self.main_cfg.model, temperature=self.main_cfg.temperature, top_p=self.main_cfg.top_p, max_tokens=max_tokens, repeat_penalty=self.main_cfg.repeat_penalty)
        comp = self.llm.chat(messages=messages, cfg=cfg, stream=stream)
        if not stream:
            return comp.choices[0].message.content or ""
        full = ""
        for ch in comp:
            delta = ch.choices[0].delta
            if getattr(delta, "content", None):
                full += delta.content
                print(delta.content, end="", flush=True)
        print()
        return full

    def _maybe_rag_context(self, user_input: str, decision: ScheduleDecision, *, force_on: bool = False) -> Optional[str]:
        if not self.rag_engine:
            return None
        mode = self.rag_mode
        if mode == "SMART":
            mode = decision.rag_mode
        if force_on:
            mode = "ON"
        if mode != "ON":
            return None
        k = decision.rag_k or self.rag_k
        self.rag_engine.set_params(k=k)
        docs = self.rag_engine.retrieve(user_input, k=k)
        if not docs:
            return None
        return "\n\n".join(docs)

    def chat(self, user_input: str) -> str:
        t_total = time.perf_counter()
        now_ts = time.time()
        quick_reply_mode = str(getattr(self.state, "quick_reply_mode", "on") or "on").lower()
        if quick_reply_mode != "off" and self._is_low_info_query(user_input):
            self.add("user", user_input)
            t1 = time.perf_counter()
            msgs: List[Dict[str, str]] = []
            if self.system_prompt:
                msgs.append({"role": "system", "content": self.system_prompt})
            msgs.append({"role": "system", "content": ("Give a brief, friendly greeting reply in plain text. Do not mention any internal memory/state/score/recall.")})
            msgs.append({"role": "user", "content": user_input})
            text = self._direct_one_call(msgs, max_tokens=min(96, self.main_cfg.max_tokens), stream=self.state.stream_mode)
            text = self._sanitize_response_text(text)
            text = self._retry_response_if_empty(user_input=user_input, text=text)
            text = self._retry_response_if_internal_leak(user_input=user_input, text=text)
            leak_flag = self._contains_internal_leak(text)
            if leak_flag:
                text = "你好！我在这。"
            gen_ms = int((time.perf_counter() - t1) * 1000)
            if not self.state.stream_mode:
                print(text)
            self.add("assistant", text)
            self._register_turn_and_archive_if_needed(user=user_input, assistant=text)
            self.last_debug_view = {
                "timestamp": datetime.now().isoformat(),
                "user_input": user_input,
                "route_type": "greeting_light_route",
                "memory_score": None,
                "probe_cache_hit": False,
                "reflect": {"skipped": True, "gate_reason": "low_info_query"},
                "scheduler": {"skipped": True},
                "recall": {"query": user_input, "should_recall": False, "low_info_query": True, "block_reason": "low_info_query", "top_scores": [], "notes": [], "doc_chunks": [], "notes_cache_hit": False, "docs_cache_hit": False},
                "short_term_memory": {"turn_count": len(self.turn_history), "turn_cap": self.short_memory_turn_cap},
                "archive": {"pending_jobs": self.archive_worker.pending_count(), "last_status": self.archive_worker.last_status, "last_job_type": self.archive_worker.last_job_type, "jobs_processed": self.archive_worker.jobs_processed},
                "state_slot": self._state_slot_text(for_long=False),
                "memory_slot": "MEMCTX\n(none)",
                "system_prompt": self.system_prompt,
                "quick_reply_mode": quick_reply_mode,
                "assembled_messages": msgs,
                "response": text,
                "response_internal_leak_detected": leak_flag,
                "history_writeback_allowed": True,
                "memory_writeback_allowed": False,
                "timing_ms": {"probe": 0, "reflect": 0, "scheduler": 0, "recall": 0, "rag": 0, "generation": gen_ms, "total": int((time.perf_counter() - t_total) * 1000)},
            }
            return text

        t0 = time.perf_counter()
        should_probe, probe_reason = self._should_try_reflect(user_input)
        memory_score = None
        probe_cache_hit = False
        pkey = self._normalize_key(user_input)
        probe_ttl = int(getattr(config, "PROBE_CACHE_TTL_S", 60))
        if should_probe:
            cached_probe = self._probe_cache.get(pkey)
            if cached_probe is not None and (now_ts - float(cached_probe[0]) <= probe_ttl):
                memory_score = float(cached_probe[1])
                probe_cache_hit = True
            elif self.memory:
                try:
                    memory_score = self.memory.probe(user_input)
                    self._cache_put(self._probe_cache, pkey, (now_ts, float(memory_score)), int(getattr(config, "PROBE_CACHE_SIZE", 128)))
                except Exception:
                    memory_score = None
        probe_ms = int((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        reflect = self._reflect_plan(user_input, memory_score)
        if not should_probe:
            reflect["gate_reason"] = probe_reason
        reflect_ms = int((time.perf_counter() - t0) * 1000)
        recall_query = str(reflect.get("recall_query") or user_input).strip() or user_input
        if len(recall_query) > 200:
            recall_query = recall_query[:200].rstrip()

        skey = self._normalize_key(user_input)
        sc = self._scheduler_cache.get(skey)
        t0 = time.perf_counter()
        scheduler_cache_hit = sc is not None
        if sc is None:
            decision = self.scheduler.decide(user_input, last_feedback=self.last_feedback, memory_score=memory_score, decision_instruction=self._decision_instruction())
            self._cache_put(self._scheduler_cache, skey, decision, int(getattr(config, "SCHEDULER_CACHE_SIZE", 128)))
        else:
            decision = sc
        scheduler_ms = int((time.perf_counter() - t0) * 1000)
        if self.rag_mode in {"ON", "OFF"}:
            decision.rag_mode = self.rag_mode
        self.add("user", user_input)

        mem_recall_thr = float(getattr(config, "MEMORY_RECALL_MIN_SCORE", 0.33))
        mem_recall_gap = float(getattr(config, "MEMORY_RECALL_MIN_GAP", 0.06))
        mem_doc_thr = float(getattr(config, "MEMORY_DOC_RECALL_MIN_SCORE", 0.45))
        mem_notes: List[str] = []
        doc_chunks: List[str] = []
        recall_notes_cache_hit = False
        recall_docs_cache_hit = False
        low_info_query = self._is_low_info_query(recall_query)
        code_like_query = self._is_code_like_query(recall_query)
        recall_block_reason = ""
        recall_top_scores: List[float] = []
        t0 = time.perf_counter()
        should_recall = bool(reflect.get("need_recall", False)) or (should_probe and memory_score is not None and float(memory_score) >= mem_recall_thr)
        if not should_probe:
            should_recall = False
            recall_block_reason = probe_reason
        elif low_info_query:
            should_recall = False
            recall_block_reason = "low_info_query"
        elif code_like_query:
            should_recall = False
            recall_block_reason = "code_like_query"

        scored_notes = []
        if self.memory and should_recall:
            try:
                scored_notes = self.memory.retrieve_notes_scored(query=recall_query, k=max(2, int(getattr(config, "DEFAULT_MEMORY_K", 4))), min_score=None)
            except Exception:
                scored_notes = []
            recall_top_scores = [round(float(s), 4) for _t, s, _i in scored_notes[:3]]
            top1 = float(scored_notes[0][1]) if scored_notes else 0.0
            top2 = float(scored_notes[1][1]) if len(scored_notes) > 1 else 0.0
            gap = top1 - top2
            gate_reason = str(reflect.get("gate_reason") or "")
            personalized = gate_reason == "personalized_query"
            eff_gap = mem_recall_gap
            # Slightly relax ambiguity filtering for explicitly personalized questions.
            if personalized:
                eff_gap = max(0.02, mem_recall_gap - 0.02)
            if top1 < mem_recall_thr:
                should_recall = False
                recall_block_reason = f"top1_below_threshold:{top1:.3f}"
            elif gap < eff_gap:
                should_recall = False
                recall_block_reason = f"low_top1_top2_gap:{gap:.3f}"

        if self.memory and should_recall:
            try:
                rckey = self._normalize_key(recall_query)
                cached_recall = self._recall_cache.get(rckey)
                recall_ttl = int(getattr(config, "RECALL_CACHE_TTL_S", 120))
                cache_valid = bool(cached_recall is not None and (now_ts - float(cached_recall.get("ts", 0.0)) <= recall_ttl))
                if cache_valid:
                    mem_notes = list(cached_recall.get("notes", []))
                    recall_notes_cache_hit = True
                else:
                    mem_notes = [t for t, s, _i in scored_notes if float(s) >= mem_recall_thr][: int(getattr(config, "DEFAULT_MEMORY_K", 4))]
                    self._cache_put(self._recall_cache, rckey, {"ts": now_ts, "notes": mem_notes, "docs": [], "top_scores": recall_top_scores}, int(getattr(config, "RECALL_RESULT_CACHE_SIZE", 128)))
            except Exception:
                mem_notes = []
            if memory_score is not None and float(memory_score) >= mem_doc_thr:
                try:
                    rckey = self._normalize_key(recall_query)
                    cached_recall = self._recall_cache.get(rckey)
                    if cached_recall is not None and (now_ts - float(cached_recall.get("ts", 0.0)) <= int(getattr(config, "RECALL_CACHE_TTL_S", 120))) and cached_recall.get("docs"):
                        recall_docs_cache_hit = True
                        doc_chunks = list(cached_recall.get("docs", []))
                    else:
                        doc_chunks = self.memory.retrieve_docs_for_query(query=recall_query, k_notes=2, min_score=float(getattr(config, "MEMORY_DOC_RECALL_MIN_SCORE", 0.45)))
                        merged = {"ts": now_ts, "notes": mem_notes, "docs": doc_chunks, "top_scores": recall_top_scores}
                        self._cache_put(self._recall_cache, rckey, merged, int(getattr(config, "RECALL_RESULT_CACHE_SIZE", 128)))
                except Exception:
                    doc_chunks = []
        recall_ms = int((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        rag_ctx = self._maybe_rag_context(recall_query, decision, force_on=False)
        rag_ms = int((time.perf_counter() - t0) * 1000)

        is_long = bool(decision.use_longform or decision.strategy == "long")
        lrm = str(getattr(self.state, "long_reply_mode", "auto") or "auto").lower()
        if lrm == "off":
            is_long = False
        elif lrm == "on":
            is_long = True

        if is_long and self.state.segmented_mode and self.policy.total_max_tokens > self.policy.chunk_max_tokens:
            t0 = time.perf_counter()
            base_wo_last = self._build_response_messages(for_long=True, include_latest_user=False, recall_query=recall_query, memory_score=memory_score, mem_notes=mem_notes, doc_chunks=doc_chunks, rag_ctx=rag_ctx)
            text = self.segmenter.generate(base_messages=base_wo_last, user_input=user_input, stream=self.state.stream_mode)
            text = self._sanitize_response_text(text)
            text = self._retry_response_if_empty(user_input=user_input, text=text)
            text = self._retry_response_if_internal_leak(user_input=user_input, text=text)
            leak_flag = self._contains_internal_leak(text)
            if leak_flag:
                text = "我理解你的问题。请补充你希望我执行的具体操作（例如修改哪个文件、期望输出什么）。"
            gen_ms = int((time.perf_counter() - t0) * 1000)
            if not self.state.stream_mode:
                print(text)
            self.add("assistant", text)
            self._register_turn_and_archive_if_needed(user=user_input, assistant=text)
            self.last_debug_view = {"timestamp": datetime.now().isoformat(), "user_input": user_input, "memory_score": memory_score, "probe_cache_hit": probe_cache_hit, "reflect": reflect, "scheduler": {"strategy": decision.strategy, "use_longform": decision.use_longform, "rag_mode": decision.rag_mode, "rag_k": decision.rag_k, "reason": decision.reason, "cache_hit": scheduler_cache_hit}, "recall": {"query": recall_query, "should_recall": should_recall, "low_info_query": low_info_query, "block_reason": recall_block_reason, "top_scores": recall_top_scores, "notes": mem_notes, "doc_chunks": doc_chunks, "notes_cache_hit": recall_notes_cache_hit, "docs_cache_hit": recall_docs_cache_hit}, "short_term_memory": {"turn_count": len(self.turn_history), "turn_cap": self.short_memory_turn_cap}, "archive": {"pending_jobs": self.archive_worker.pending_count(), "last_status": self.archive_worker.last_status, "last_job_type": self.archive_worker.last_job_type, "jobs_processed": self.archive_worker.jobs_processed, "last_error": self.archive_worker.last_error}, "state_slot": self._state_slot_text(for_long=True), "memory_slot": self._memory_slot_text(recall_query=recall_query, memory_score=memory_score, mem_notes=mem_notes, doc_chunks=doc_chunks, rag_ctx=rag_ctx), "system_prompt": self.system_prompt, "assembled_messages": base_wo_last, "response": text, "route_type": "long" if is_long else "normal", "response_internal_leak_detected": leak_flag, "history_writeback_allowed": True, "memory_writeback_allowed": False, "timing_ms": {"probe": probe_ms, "reflect": reflect_ms, "scheduler": scheduler_ms, "recall": recall_ms, "rag": rag_ms, "generation": gen_ms, "total": int((time.perf_counter() - t_total) * 1000)}}
            return text

        t0 = time.perf_counter()
        base = self._build_response_messages(for_long=False, include_latest_user=True, recall_query=recall_query, memory_score=memory_score, mem_notes=mem_notes, doc_chunks=doc_chunks, rag_ctx=rag_ctx)
        text = self._direct_one_call(base, max_tokens=self.main_cfg.max_tokens, stream=self.state.stream_mode)
        text = self._sanitize_response_text(text)
        text = self._retry_response_if_empty(user_input=user_input, text=text)
        text = self._retry_response_if_internal_leak(user_input=user_input, text=text)
        leak_flag = self._contains_internal_leak(text)
        if leak_flag:
            text = "我理解你的问题。请补充你希望我执行的具体操作（例如修改哪个文件、期望输出什么）。"
        gen_ms = int((time.perf_counter() - t0) * 1000)
        if not self.state.stream_mode:
            print(text)
        self.add("assistant", text)
        self._register_turn_and_archive_if_needed(user=user_input, assistant=text)
        self.last_debug_view = {"timestamp": datetime.now().isoformat(), "user_input": user_input, "memory_score": memory_score, "probe_cache_hit": probe_cache_hit, "reflect": reflect, "scheduler": {"strategy": decision.strategy, "use_longform": decision.use_longform, "rag_mode": decision.rag_mode, "rag_k": decision.rag_k, "reason": decision.reason, "cache_hit": scheduler_cache_hit}, "recall": {"query": recall_query, "should_recall": should_recall, "low_info_query": low_info_query, "block_reason": recall_block_reason, "top_scores": recall_top_scores, "notes": mem_notes, "doc_chunks": doc_chunks, "notes_cache_hit": recall_notes_cache_hit, "docs_cache_hit": recall_docs_cache_hit}, "short_term_memory": {"turn_count": len(self.turn_history), "turn_cap": self.short_memory_turn_cap}, "archive": {"pending_jobs": self.archive_worker.pending_count(), "last_status": self.archive_worker.last_status, "last_job_type": self.archive_worker.last_job_type, "jobs_processed": self.archive_worker.jobs_processed, "last_error": self.archive_worker.last_error}, "state_slot": self._state_slot_text(for_long=False), "memory_slot": self._memory_slot_text(recall_query=recall_query, memory_score=memory_score, mem_notes=mem_notes, doc_chunks=doc_chunks, rag_ctx=rag_ctx), "system_prompt": self.system_prompt, "assembled_messages": base, "response": text, "route_type": "normal", "response_internal_leak_detected": leak_flag, "history_writeback_allowed": True, "memory_writeback_allowed": False, "timing_ms": {"probe": probe_ms, "reflect": reflect_ms, "scheduler": scheduler_ms, "recall": recall_ms, "rag": rag_ms, "generation": gen_ms, "total": int((time.perf_counter() - t_total) * 1000)}}
        return text

    def debug_view(self) -> str:
        if not self.last_debug_view:
            return "(no debug snapshot yet)"
        return json.dumps(self.last_debug_view, ensure_ascii=False, indent=2)

    def status(self) -> str:
        return (
            f"model={self.main_cfg.model}\n"
            f"stream_mode={self.state.stream_mode}\n"
            f"segmented_mode={self.state.segmented_mode}\n"
            f"long_reply_mode={self.state.long_reply_mode}\n"
            f"rag_enabled={self.rag_enabled}\n"
            f"rag_mode={self.rag_mode} rag_k={self.rag_k}\n"
            f"history_messages={len(self.history)} cap={self._conversation_cap()} total_prompt_cap={self.short_memory_max_messages}\n"
            f"short_term_turns={len(self.turn_history)} turn_cap={self.short_memory_turn_cap}\n"
            f"archive_pending={self.archive_worker.pending_count()} processed={self.archive_worker.jobs_processed} status={self.archive_worker.last_status}"
        )

    def build_profile(self) -> str:
        if not self.memory:
            return "(memory disabled)"
        snippets = self.memory.retrieve("User background, preferences, long-term goals, projects, constraints, writing style", k=8)
        if not snippets:
            return "(no long-term memory yet)"
        msgs = self.build_api_messages(extra=[{"role": "system", "content": "You summarize a user's profile from chat snippets. Be factual, concise, and structured. If uncertain, say so."}, {"role": "system", "content": "Chat snippets:\n" + "\n\n".join(snippets)}, {"role": "user", "content": "Write a user profile with sections: Background, Current projects, Preferences, Constraints, Things to remember. Use bullet points."}])
        return self._direct_one_call(msgs, max_tokens=512, stream=False).strip()

    def show_history(self) -> str:
        out = []
        out.append("=== System Prompt ===")
        out.append(self.system_prompt or "(none)")
        out.append("=== History ===")
        for i, m in enumerate(self.history):
            out.append(f"{i}. [{m['role']}] {m.get('timestamp','')}")
            out.append(m["content"])
            out.append("")
        return "\n".join(out)

    def clear_history(self) -> None:
        self.history = []
        self.turn_history = []

    def save(self, filename: Optional[str]) -> str:
        if not filename:
            filename = f"conversation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        payload = {"system_prompt": self.system_prompt, "history": self.history, "state": {"stream_mode": bool(getattr(self.state, "stream_mode", True)), "segmented_mode": bool(getattr(self.state, "segmented_mode", True)), "long_reply_mode": str(getattr(self.state, "long_reply_mode", "auto")), "quick_reply_mode": str(getattr(self.state, "quick_reply_mode", "on")), "rag_mode": self.rag_mode, "rag_k": self.rag_k}, "turn_history": [{"turn_id": t.turn_id, "user": t.user, "assistant": t.assistant, "timestamp": t.timestamp} for t in self.turn_history], "session_id": self.session_id, "next_turn_id": self.next_turn_id}
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return f"saved: {filename}"

    def load(self, filename: str) -> str:
        with open(filename, "r", encoding="utf-8") as f:
            payload = json.load(f)
        self.system_prompt = payload.get("system_prompt")
        self.history = payload.get("history", [])
        self.turn_history = [ChatTurn(turn_id=int(t.get("turn_id", i + 1)), user=str(t.get("user", "")), assistant=str(t.get("assistant", "")), timestamp=str(t.get("timestamp", ""))) for i, t in enumerate(payload.get("turn_history", [])) if isinstance(t, dict)]
        self.session_id = str(payload.get("session_id", self.session_id))
        try:
            self.next_turn_id = max(int(payload.get("next_turn_id", self.next_turn_id)), len(self.turn_history) + 1)
        except Exception:
            self.next_turn_id = len(self.turn_history) + 1
        st = payload.get("state", {}) if isinstance(payload.get("state", {}), dict) else {}
        if "stream_mode" in st:
            self.state.stream_mode = bool(st.get("stream_mode"))
        if "segmented_mode" in st:
            self.state.segmented_mode = bool(st.get("segmented_mode"))
        lrm = str(st.get("long_reply_mode", self.state.long_reply_mode)).lower()
        if lrm in {"auto", "on", "off"}:
            self.state.long_reply_mode = lrm
        qrm = str(st.get("quick_reply_mode", self.state.quick_reply_mode)).lower()
        if qrm in {"on", "off"}:
            self.state.quick_reply_mode = qrm
        rm = str(st.get("rag_mode", self.rag_mode)).upper()
        if rm in {"ON", "OFF", "SMART"}:
            self.rag_mode = rm
        try:
            self.rag_k = max(1, min(10, int(st.get("rag_k", self.rag_k))))
        except Exception:
            pass
        return "OK"

    def show_scheduler_history(self, n: int = 200) -> str:
        if hasattr(self.scheduler, "format_history"):
            return self.scheduler.format_history(n=n)
        return "(scheduler history not available)"

    def clear_scheduler_history(self) -> str:
        if hasattr(self.scheduler, "clear_history"):
            self.scheduler.clear_history()
            return "Scheduler history cleared."
        return "(scheduler history not available)"


def main() -> None:
    from user import UserInteractionHandler
    import traceback

    app = App()
    ui = UserInteractionHandler(app=app)

    print("=== Multi-turn Chat (modular) ===")
    print("Type /help for commands.\n")

    try:
        while True:
            try:
                line = input(ui.prompt_label())
                resp = ui.handle(line)
                if resp is None:
                    continue
                if line.lstrip().startswith("/"):
                    if resp:
                        print(resp)
                    continue
                if resp and not app.state.stream_mode:
                    print(resp)
            except (KeyboardInterrupt, EOFError, SystemExit):
                print("\nbye")
                break
            except Exception as e:
                print("发生错误:", type(e).__name__, e)
                print(traceback.format_exc())
    finally:
        try:
            app.shutdown(timeout=float(getattr(config, "ARCHIVE_SHUTDOWN_FLUSH_TIMEOUT_S", 2.0)))
        except Exception:
            pass


if __name__ == "__main__":
    main()
