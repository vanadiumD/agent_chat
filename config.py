# -*- coding: utf-8 -*-
"""chat/config.py
chat 子项目独立配置。

说明：
- 本文件仅服务 chat 项目（可单独作为工作区运行）。
- 与根目录 langgraph 的 config.py 解耦，互不影响。
"""

from __future__ import annotations

# -----------------------
# Server / Auth
# -----------------------
OPENAI_BASE_URL: str = "http://127.0.0.1:11434/v1"
OPENAI_API_KEY: str = "ollama"  # placeholder

# -----------------------
# Main model (the one that answers users)
# -----------------------
MAIN_MODEL: str = "Llama-3.1-8B-Instruct:latest"

MAIN_TEMPERATURE: float = 0.7
MAIN_TOP_P: float = 0.9
MAIN_REPEAT_PENALTY: float = 1.10

# Token budgets
MAIN_MAX_TOKENS_NORMAL: int = 512     # normal single-call answers
MAIN_MAX_TOKENS_QUICK: int = 128      # greetings / trivial asks

# Long-form segmented generation (upper bound across all chunks)
LONGFORM_TOTAL_MAX_TOKENS: int = 2048
LONGFORM_CHUNK_MAX_TOKENS: int = 512
LONGFORM_MAX_ROUNDS: int = 6

# STOP mark for "I'm done" in segmented mode
LONGFORM_STOP_MARK: str = "⟂⟂END⟂⟂"

# Lightweight rule-based review thresholds (to prevent short/early-concluding answers)
LONGFORM_MIN_CHARS: int = 1500
LONGFORM_MIN_SECTIONS: int = 6
LONGFORM_MIN_EXAMPLES: int = 2

# -----------------------
# 主模型 JSON 决策（是否 longform）
# -----------------------
ROUTER_ENABLED: bool = True
ROUTER_MODEL: str = MAIN_MODEL

# 兼容字段（保留）
ROUTER_TEMPERATURE: float = 0.0
ROUTER_TOP_P: float = 1.0
ROUTER_REPEAT_PENALTY: float = 1.0
ROUTER_MAX_TOKENS: int = 96

# 新字段：主模型前置 JSON 决策采样参数
MAIN_DECISION_TEMPERATURE: float = 0.0
MAIN_DECISION_TOP_P: float = 1.0
MAIN_DECISION_REPEAT_PENALTY: float = 1.0
MAIN_DECISION_MAX_TOKENS: int = 96

# -----------------------
# RAG defaults (optional)
# -----------------------
RAG_ENABLED_DEFAULT: bool = False
DEFAULT_RAG_K: int = 4

# -----------------------
# Long-term chat memory (vector store)
# -----------------------
DEFAULT_MEMORY_K: int = 4
MEMORY_FOLDER: str = "memory"  # persisted chat memories (jsonl + vector cache)

# -----------------------
# Short-term memory (prompt message list)
# -----------------------
# The prompt list is organized as:
#   1) system prompt
#   2) runtime state/meta
#   3) long-term memory index/recall summary
#   4+) normal user/assistant conversation messages
SHORT_MEMORY_MAX_MESSAGES: int = 20

# Long-reply permission controlled by user setting: auto|on|off
LONG_REPLY_MODE_DEFAULT: str = "auto"

# Low-info quick route controlled by user setting: on|off
QUICK_REPLY_MODE_DEFAULT: str = "on"

# Background reflect stage (hidden from user): user -> reflect -> recall -> answer
REFLECT_ENABLED: bool = True
REFLECT_MAX_TOKENS: int = 64
REFLECT_NO_TOKEN: str = "@NO"
REFLECT_MEM_PREFIX: str = "@MEM"

# User-facing RAG trigger (scheduler-side): keep conservative
USER_RAG_MIN_QUERY_LEN: int = 16

# Memory note/doc behavior
MEMORY_NOTE_MIN_CHARS: int = 280          # create a note if assistant output is long-ish
MEMORY_DOC_ARCHIVE_MIN_CHARS: int = 120   # skip archiving trivial assistant outputs
MEMORY_DOC_CHUNK_CHARS: int = 1200        # chunk size for archived docs
MEMORY_INJECT_MAX_CHARS: int = 900        # max chars of note text injected per request
MEMORY_DOC_INJECT_MAX_CHARS: int = 1600   # max chars of doc chunks injected per request
MEMORY_PROBE_THRESHOLD: float = 0.38      # scheduler hint: similarity above this suggests recalling past content
MEMORY_RECALL_MIN_SCORE: float = 0.33     # skip memory injection if top score is too low
MEMORY_RECALL_MIN_GAP: float = 0.06       # require top1-top2 margin to avoid ambiguous recalls
MEMORY_DOC_RECALL_MIN_SCORE: float = 0.45 # only pull doc chunks when match is strong

# Recall summary compression (slot #3)
MEMORY_SUMMARY_MAX_ITEMS: int = 4
MEMORY_SUMMARY_ITEM_MAX_CHARS: int = 180

# If response is cleaned to empty (e.g., leaked reflect markers), do one safe retry.
RESPONSE_EMPTY_RETRY_ENABLED: bool = True

# Lightweight in-process caches (speed-up)
SCHEDULER_CACHE_SIZE: int = 128
REFLECT_CACHE_SIZE: int = 128
RECALL_RESULT_CACHE_SIZE: int = 128
PROBE_CACHE_SIZE: int = 128
PROBE_CACHE_TTL_S: int = 60
RECALL_CACHE_TTL_S: int = 120


# -----------------------
# Debug / Logging
# -----------------------
DEBUG: bool = False


# -----------------------
# RAG (local embeddings) configuration
# -----------------------
# Folder containing your documents for retrieval
RAG_FOLDER: str = "RAG"

# Default embedding model (local Ollama). Example name; adjust to what `ollama list` shows.
DEFAULT_RAG_EMBEDDING_MODEL: str = "Qwen3-Embedding-8B-GGUF:latest"

# Embedding endpoint. For local Ollama, keep it the same as OPENAI_BASE_URL.
# (Ollama provides OpenAI-compatible /v1/embeddings on newer versions; otherwise you may need /api/embeddings.)
RAG_EMBEDDING_MODEL_URL: str = OPENAI_BASE_URL

# Document chunking
RAG_CHUNK_THRESHOLD: int = 1000  # characters per chunk

# Optional: embed in batches/threads
EMBEDDING_BATCH_SIZE: int = 16
EMBEDDING_THREAD_NUMBER: int = 8

# Enable/disable RAG by default (can be toggled in UI)
# (Keep a single source of truth; duplicated definitions cause needless confusion.)


# 决策加速
ROUTER_HYBRID = True  # skip router for short inputs
ROUTER_SKIP_IF_LEN_LE = 60

# Ollama: keep models warm (ignored if unsupported)
OLLAMA_KEEP_ALIVE = '10m'

