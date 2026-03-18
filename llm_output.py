# -*- coding: utf-8 -*-
"""llm_output.py
Segmented long-form generation (STOP mark + lightweight rule review).
Internal prompts are NOT persisted into conversation history.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import config
from typing import Any, Dict, List, Optional

from agent_basic import LLMClient, GenerationConfig



@dataclass
class LongFormPolicy:
    stop_mark: str = "⟂⟂END⟂⟂"
    min_chars: int = 1500
    min_sections: int = 6
    min_examples: int = 2
    max_rounds: int = 6
    total_max_tokens: int = 2048
    chunk_max_tokens: int = 512

    @classmethod
    def from_config(cls) -> "LongFormPolicy":
        return cls(
            stop_mark=config.LONGFORM_STOP_MARK,
            min_chars=int(config.LONGFORM_MIN_CHARS),
            min_sections=int(config.LONGFORM_MIN_SECTIONS),
            min_examples=int(config.LONGFORM_MIN_EXAMPLES),
            max_rounds=int(config.LONGFORM_MAX_ROUNDS),
            total_max_tokens=int(config.LONGFORM_TOTAL_MAX_TOKENS),
            chunk_max_tokens=int(config.LONGFORM_CHUNK_MAX_TOKENS),
        )

    @classmethod
    def from_env(cls) -> "LongFormPolicy":
        """Backward-compatible alias (no .env)."""
        return cls.from_config()


class LongFormReviewer:
    def __init__(self, policy: LongFormPolicy):
        self.p = policy

    def _count_sections(self, text: str) -> int:
        n = 0
        for ln in text.splitlines():
            s = ln.strip()
            if not s:
                continue
            if re.match(r"^#{1,6}\s+\S+", s):
                n += 1
            elif re.match(r"^\d{1,2}[\.\)]\s+\S+", s):
                n += 1
            elif re.match(r"^[一二三四五六七八九十]{1,3}、\s*\S+", s):
                n += 1
        return n

    def _count_examples(self, text: str) -> int:
        keys = ["例如", "比如", "举例", "example", "for example", "e.g."]
        low = text.lower()
        return sum(low.count(k.lower()) for k in keys)

    def _has_early_conclusion(self, text: str) -> bool:
        if self.p.stop_mark in text:
            return False
        concl = ["总之", "最后", "结论", "综上", "in conclusion", "to sum up", "finally", "overall"]
        low = text.lower()
        return any(k in low for k in concl)

    def review(self, text: str) -> Dict[str, Any]:
        chars_ok = len(text.strip()) >= self.p.min_chars
        sections = self._count_sections(text)
        examples = self._count_examples(text)
        sections_ok = sections >= self.p.min_sections
        examples_ok = examples >= self.p.min_examples
        early_concl = self._has_early_conclusion(text)

        ok = chars_ok and sections_ok and examples_ok and (not early_concl)
        missing: List[str] = []
        if not chars_ok:
            missing.append(f"长度不足(>= {self.p.min_chars} chars)")
        if not sections_ok:
            missing.append(f"小节不足(>= {self.p.min_sections})")
        if not examples_ok:
            missing.append(f"例子不足(>= {self.p.min_examples})")
        if early_concl:
            missing.append("过早总结/结论")

        return {"ok": ok, "len": len(text.strip()), "sections": sections, "examples": examples, "missing": missing}


class SegmentedGenerator:
    def __init__(self, llm: LLMClient, main_cfg: GenerationConfig, policy: Optional[LongFormPolicy] = None):
        self.llm = llm
        self.cfg = main_cfg
        self.p = policy or LongFormPolicy.from_config()
        self.reviewer = LongFormReviewer(self.p)

    def generate(
        self,
        *,
        base_messages: List[Dict[str, str]],
        user_input: str,
        stream: bool,
    ) -> str:
        stop = self.p.stop_mark

        working = list(base_messages)
        working.append({"role": "user", "content": user_input})

        continue_user = (
            "Continue with the NEXT section(s). Do NOT repeat earlier text. Do NOT conclude yet. "
            f"Only output the stop mark at the very end: {stop}"
        )
        expand_user = (
            "Your answer is still too short. Expand significantly with more sections/details/examples. "
            f"Do NOT conclude yet. End with: {stop}"
        )

        full = ""
        used = 0
        model_done = False
        leak_markers = ["System:", "User:", "Assistant:", "You are a precise assistant"]

        for _ in range(self.p.max_rounds):
            this_max = min(self.p.chunk_max_tokens, self.p.total_max_tokens - used)
            if this_max <= 0:
                break

            cfg = GenerationConfig(
                model=self.cfg.model,
                temperature=self.cfg.temperature,
                top_p=self.cfg.top_p,
                max_tokens=this_max,
                repeat_penalty=self.cfg.repeat_penalty,
            )

            completion = self.llm.chat(messages=working, cfg=cfg, stream=stream)

            chunk_text = ""
            if not stream:
                chunk_text = completion.choices[0].message.content or ""
            else:
                for ch in completion:
                    delta = ch.choices[0].delta
                    if getattr(delta, "content", None):
                        chunk_text += delta.content
                        print(delta.content, end="", flush=True)
                print()

            if not chunk_text.strip():
                break

            for m in leak_markers:
                idx = chunk_text.find(m)
                if idx != -1:
                    chunk_text = chunk_text[:idx].rstrip()
                    break

            if stop in chunk_text:
                before = chunk_text.split(stop, 1)[0].rstrip()
                full += before
                model_done = True
            else:
                full += chunk_text

            used += this_max
            review = self.reviewer.review(full)
            if model_done and bool(review["ok"]):
                break

            assistant_ctx = (chunk_text.split(stop, 1)[0] if stop in chunk_text else chunk_text).rstrip()
            working.append({"role": "assistant", "content": assistant_ctx})

            if model_done and (not bool(review["ok"])):
                working.append({"role": "user", "content": expand_user})
                model_done = False
            else:
                working.append({"role": "user", "content": continue_user})

        return full