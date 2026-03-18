# -*- coding: utf-8 -*-
"""scheduler.py
主模型前置决策器：优先启发式，必要时让主模型仅输出极简模式（normal|long）。
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from dataclasses import dataclass
from typing import Any, Dict, Optional

import config
from agent_basic import LLMClient, GenerationConfig


@dataclass
class ScheduleDecision:
    strategy: str  # normal|long
    use_longform: bool
    rag_mode: str  # ON|OFF
    rag_k: int
    reason: str = ""


class RouterScheduler:
    """兼容旧名称的调度器。"""

    def __init__(
        self,
        llm: LLMClient,
        *,
        router_model: Optional[str] = None,
        enabled: Optional[bool] = None,
        default_rag_k: Optional[int] = None,
    ) -> None:
        self.llm = llm
        self.enabled = bool(getattr(config, "ROUTER_ENABLED", True)) if enabled is None else bool(enabled)
        self.router_model = (router_model or getattr(config, "MAIN_MODEL", "")).strip()
        self.default_rag_k = int(config.DEFAULT_RAG_K) if default_rag_k is None else int(default_rag_k)

        # In-memory scheduler decision log (used by /scd_history).
        # Must exist even when router is disabled.
        self._history: list[dict[str, Any]] = []

        # 主模型极简决策配置（默认 deterministic）
        self.router_cfg = GenerationConfig(
            model=self.router_model,
            temperature=float(getattr(config, "MAIN_DECISION_TEMPERATURE", 0.0)),
            top_p=float(getattr(config, "MAIN_DECISION_TOP_P", 1.0)),
            max_tokens=int(getattr(config, "MAIN_DECISION_MAX_TOKENS", 96)),
            repeat_penalty=float(getattr(config, "MAIN_DECISION_REPEAT_PENALTY", 1.0)),
        )

    @staticmethod
    def _heuristic_strategy(user_input: str) -> str:
        s = (user_input or "").strip()
        sl = s.lower()

        # 默认普通输出
        if len(s) <= 40:
            return "normal"

        # Heuristic: long/complex prompts
        long_markers = ["explain", "derive", "证明", "推导", "详细", "why", "how", "compare", "implementation", "代码", "原理", "数学", "公式"]
        if any(k in sl for k in long_markers) and len(s) > 60:
            return "long"

        # Default
        return "normal"

    @staticmethod
    def _heuristic_user_rag_trigger(user_input: str) -> bool:
        s = (user_input or "").strip()
        if len(s) < int(getattr(config, "USER_RAG_MIN_QUERY_LEN", 16)):
            return False
        sl = s.lower()
        # Conservative: require retrieval-ish keywords and explicit query intent.
        keys = [
            "rag", "知识库", "资料", "文档", "文件", "readme", "pdf", "docx",
            "根据资料", "根据文档", "检索", "索引", "reference", "source",
        ]
        intents = ["?", "？", "有没有", "哪", "哪里", "根据", "查", "找", "总结"]
        return any(k in sl for k in keys) and any(i in s for i in intents)

    def _router_prompt(self, user_input: str, last_feedback: Optional[Dict[str, Any]], decision_instruction: str = "") -> str:
        extra = (decision_instruction or "").strip()
        if extra:
            extra = "\nDecision policy hint:\n" + extra + "\n"
        return (
            "You are the main model's pre-answer mode selector.\n"
            "Return ONLY ONE token: normal OR long.\n"
            "No JSON. No markdown. No explanation.\n\n"
            f"User input:\n{user_input}\n\n"
            f"Last feedback (may be empty):\n{json.dumps(last_feedback or {}, ensure_ascii=False)}\n"
            f"{extra}"
        )

    @staticmethod
    def _parse_mode_text(raw: str, default_mode: str) -> str:
        txt = (raw or "").strip().lower()
        if txt in {"normal", "long"}:
            return txt
        # tolerant fallback
        if "long" in txt:
            return "long"
        if "normal" in txt:
            return "normal"
        return default_mode

    def clear_history(self) -> None:
        self._history.clear()

    def format_history(self, n: int = 200) -> str:
        items = self._history[-max(1, int(n)):] if self._history else []
        if not items:
            return "(no scheduler history)"
        lines = []
        for it in items:
            ts = it.get('ts', '')
            used = it.get('used', '')
            strat = it.get('strategy', '')
            rag = it.get('rag_mode', '')
            k = it.get('rag_k', '')
            extra = ''
            if it.get('error'):
                extra = f"\n  error={it['error']}"
            elif it.get('router_raw'):
                rr = it['router_raw']
                if len(rr) > 160:
                    rr = rr[:160] + '…'
                extra = f"\n  router_raw={rr}"
            mode = "long" if it.get("use_longform", False) else "normal"
            lines.append(f"[{ts}] used={used} strategy={strat} mode={mode} rag={rag} k={k}" + extra)
        return "\n".join(lines)

    def decide(self, user_input: str, *, last_feedback: Optional[Dict[str, Any]] = None, memory_score: Optional[float] = None, decision_instruction: str = "") -> ScheduleDecision:
        # Default decision
        strategy = self._heuristic_strategy(user_input)
        use_longform = strategy == "long"
        rag_mode = "OFF"
        rag_k = self.default_rag_k
        reason = "heuristic"
        if self._heuristic_user_rag_trigger(user_input):
            rag_mode = "ON"
            reason = "heuristic+user_rag"

        # Skip router for commands or short inputs (speed + less model switching).
        s = (user_input or '').strip()
        if s.startswith('/'):
            used = 'heuristic'
            dec = ScheduleDecision(strategy=strategy, use_longform=use_longform, rag_mode=rag_mode, rag_k=rag_k, reason=reason)
            self._history.append({'ts': datetime.utcnow().isoformat(timespec='seconds')+'Z', 'used': used, 'strategy': dec.strategy, 'use_longform': dec.use_longform, 'rag_mode': dec.rag_mode, 'rag_k': dec.rag_k, 'reason': dec.reason, 'memory_score': (None if memory_score is None else float(memory_score))})
            return dec
        if bool(getattr(config, 'ROUTER_HYBRID', True)) and len(s) <= int(getattr(config, 'ROUTER_SKIP_IF_LEN_LE', 60)):
            used = 'heuristic'
            dec = ScheduleDecision(strategy=strategy, use_longform=use_longform, rag_mode=rag_mode, rag_k=rag_k, reason=reason)
            self._history.append({'ts': datetime.utcnow().isoformat(timespec='seconds')+'Z', 'used': used, 'strategy': dec.strategy, 'use_longform': dec.use_longform, 'rag_mode': dec.rag_mode, 'rag_k': dec.rag_k, 'reason': dec.reason, 'memory_score': (None if memory_score is None else float(memory_score))})
            return dec

        if not self.enabled or not self.router_model:
            dec = ScheduleDecision(strategy=strategy, use_longform=use_longform, rag_mode=rag_mode, rag_k=rag_k, reason=reason)
            self._history.append({'ts': datetime.utcnow().isoformat(timespec='seconds')+'Z', 'used': 'heuristic', 'strategy': dec.strategy, 'use_longform': dec.use_longform, 'rag_mode': dec.rag_mode, 'rag_k': dec.rag_k, 'reason': dec.reason})
            return dec

        try:
            t0 = time.time()
            used = 'main_model_mode'
            messages = [
                {"role": "system", "content": "You are a strict mode selector. Output ONLY: normal OR long."},
                {"role": "user", "content": self._router_prompt(user_input, last_feedback, decision_instruction=decision_instruction)},
            ]
            comp = self.llm.chat(messages=messages, cfg=self.router_cfg, stream=False)
            raw = (comp.choices[0].message.content or "").strip()

            strategy = self._parse_mode_text(raw, default_mode=strategy)
            if strategy == "long":
                use_longform = True
            reason = "main_model_mode"
        except Exception as e:
            # Fallback: heuristics
            used = 'heuristic'
            err = f"{type(e).__name__}: {e}"
            strategy = self._heuristic_strategy(user_input)
            use_longform = strategy == "long"
            rag_mode = 'OFF'
            rag_k = self.default_rag_k
            reason = "heuristic_after_mode_error"
            # Record router failure
            try:
                self._history.append({'ts': datetime.utcnow().isoformat(timespec='seconds')+'Z', 'used': 'main_model_mode', 'strategy': strategy, 'use_longform': use_longform, 'rag_mode': rag_mode, 'rag_k': rag_k, 'reason': reason, 'error': err, 'router_raw': locals().get('raw','')})
            except Exception:
                pass

        dec = ScheduleDecision(strategy=strategy, use_longform=use_longform, rag_mode=rag_mode, rag_k=rag_k, reason=reason)
        # Record history
        try:
            self._history.append({'ts': datetime.utcnow().isoformat(timespec='seconds')+'Z', 'used': locals().get('used','heuristic'), 'strategy': dec.strategy, 'use_longform': dec.use_longform, 'rag_mode': dec.rag_mode, 'rag_k': dec.rag_k, 'reason': dec.reason, 'router_ms': int((time.time()-locals().get('t0', time.time()))*1000) if locals().get('used')=='main_model_mode' else 0, 'router_raw': locals().get('raw','') if locals().get('used')=='main_model_mode' else ''})
        except Exception:
            pass
        return dec
