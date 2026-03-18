# -*- coding: utf-8 -*-
"""agent_basic.py
Minimal OpenAI-SDK client wrapper for a local Ollama OpenAI-compatible endpoint.

Key points:
- Reads defaults from config.py (no .env required).
- Uses httpx with trust_env=False by default to avoid proxy hijacking localhost.
- Provides a tiny GenerationConfig to keep parameters explicit and not shared accidentally.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Union

import httpx
from openai import OpenAI

import config


def _maybe_reconfigure_stdout() -> None:
    """Best-effort UTF-8 stdout on Windows."""
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


@dataclass
class GenerationConfig:
    model: str
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 512
    repeat_penalty: float = 1.10


class LLMClient:
    """Thin wrapper around the official OpenAI Python SDK."""

    def __init__(
        self,
        *,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        debug: Optional[bool] = None,
        timeout_s: float = 60.0,
        trust_env: bool = False,
    ) -> None:
        _maybe_reconfigure_stdout()

        self.debug = bool(config.DEBUG) if debug is None else bool(debug)
        logging.basicConfig(
            level=logging.DEBUG if self.debug else logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
        )
        self.log = logging.getLogger("agent_basic")

        self.http_client = httpx.Client(
            trust_env=trust_env,
            timeout=timeout_s,
            limits=httpx.Limits(max_keepalive_connections=0, max_connections=10),
        )

        self.base_url = base_url or config.OPENAI_BASE_URL
        self.api_key = api_key or config.OPENAI_API_KEY

        # OpenAI() client
        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key, http_client=self.http_client)

        # Reduce noise from httpx/openai unless debug
        if not self.debug:
            for name in ("httpx", "httpcore", "openai", "stainless"):
                logging.getLogger(name).setLevel(logging.WARNING)

    def chat(self, *, messages: List[Dict[str, str]], cfg: GenerationConfig, stream: bool):
        """Chat completions. Returns either a completion object or an iterator for streaming."""
        payload: Dict[str, Any] = {
            "model": cfg.model,
            "messages": messages,
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "max_tokens": cfg.max_tokens,
            "stream": stream,
        }

        # Ollama-specific extras MUST go into extra_body, not the SDK payload.
        # Otherwise the OpenAI SDK will reject unknown kwargs (e.g. keep_alive).
        extra_json: Dict[str, Any] = {"repeat_penalty": cfg.repeat_penalty}

        ka = getattr(config, "OLLAMA_KEEP_ALIVE", None)
        if ka:
            extra_json["keep_alive"] = ka

        return self.client.chat.completions.create(**payload, extra_body=extra_json)
