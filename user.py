# -*- coding: utf-8 -*-
"""user.py
CLI command parsing + user interaction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional


@dataclass
class UIState:
    stream_mode: bool = True
    segmented_mode: bool = True
    long_reply_mode: str = "auto"  # auto|on|off
    quick_reply_mode: str = "on"   # on|off


@dataclass
class PendingMultilineCommand:
    command: str
    buffer: List[str] = field(default_factory=list)


class UserInteractionHandler:
    MULTILINE_DELIM = '"""'

    def __init__(self, *, app):
        self.app = app
        self.pending_multiline: Optional[PendingMultilineCommand] = None
        self.handlers: Dict[str, Callable[[List[str]], str]] = {
            "/help": self.help,
            "/": self.help,
            "/set": self.set_help,
            "/mode": self.toggle_stream,
            "/long": self.toggle_segmented,
            "/long_mode": self.set_long_reply_mode,
            "/quick_mode": self.set_quick_reply_mode,
            "/system": self.set_system,
            "/system-show": self.show_system,
            "/system-clear": self.clear_system,
            "/status": self.status,
            "/history": self.history,
            "/debug_view": self.debug_view,
            "/scd_history": self.scd_history,
            "/scd_clear": self.scd_clear,
            "/clear": self.clear,
            "/save": self.save,
            "/load": self.load,
            "/rag": self.rag,
            "/rag_k": self.rag_k,
            "/refresh_rag": self.refresh_rag,
            "/clear_rag_cache": self.clear_rag_cache,
            "/profile": self.profile,
            "/memory_clear": self.memory_clear,
            "/quit": self.quit,
            "/exit": self.quit,
        }

    def handle(self, line: str) -> Optional[str]:
        line = line.rstrip("\n")

        if self.pending_multiline is not None:
            return self._handle_multiline_continuation(line)

        if not line:
            return ""

        if line.startswith("/"):
            cmd, args = self._split_command(line)
            multiline = self._maybe_begin_multiline_command(cmd, args)
            if multiline is not None:
                return multiline
            fn = self.handlers.get(cmd)
            if fn:
                return fn(args)
            return "Unknown command. Use /help."

        return self.app.chat(line)

    def prompt_label(self) -> str:
        return "... " if self.pending_multiline is not None else "你: "

    @staticmethod
    def _split_command(line: str) -> tuple[str, List[str]]:
        parts = line.split()
        if not parts:
            return "", []
        return parts[0].lower(), parts[1:]

    def _maybe_begin_multiline_command(self, cmd: str, args: List[str]) -> Optional[str]:
        if cmd not in {"/system"}:
            return None

        raw = " ".join(args)
        if self.MULTILINE_DELIM not in raw:
            return None

        first = raw.find(self.MULTILINE_DELIM)
        after = raw[first + len(self.MULTILINE_DELIM):]
        second = after.find(self.MULTILINE_DELIM)

        if second >= 0:
            content = after[:second]
            self._apply_multiline_command(cmd, content)
            return "OK"

        self.pending_multiline = PendingMultilineCommand(command=cmd, buffer=[after])
        return f"Entering multi-line {cmd} mode. End with {self.MULTILINE_DELIM} on a later line."

    def _handle_multiline_continuation(self, line: str) -> str:
        pending = self.pending_multiline
        assert pending is not None
        idx = line.find(self.MULTILINE_DELIM)
        if idx >= 0:
            pending.buffer.append(line[:idx])
            content = "\n".join(pending.buffer)
            cmd = pending.command
            self.pending_multiline = None
            self._apply_multiline_command(cmd, content)
            return "OK"

        pending.buffer.append(line)
        return ""

    def _apply_multiline_command(self, cmd: str, content: str) -> None:
        if cmd == "/system":
            self.app.set_system_prompt(content)
            return
        raise ValueError(f"Unsupported multi-line command: {cmd}")

    def help(self, _: List[str]) -> str:
        return (
            "=== Commands ===\n"
            "/help                 show help\n"
            "/mode                 toggle stream/batch\n"
            "/long                 toggle segmented long output on/off\n"
            "/long_mode <auto|on|off>  set long-reply permission\n"
            "/system <text>        set system prompt\n"
            "/system-show          show current system prompt\n"
            "/system-clear         clear system prompt\n"
            "/rag [ON|OFF]         set RAG mode or SMART if no arg\n"
            "/rag_k <1-10>          set RAG k\n"
            "/status               show status\n"
            "/history              show conversation history\n"
            "/debug_view           show full pipeline debug snapshot\n"
            "/qucik_mode           quick respond when receving simple questions"
            "/clear                clear history\n"
            "/save [file]          save\n"
            "/load <file>          load\n"
            "/refresh_rag          reload RAG docs\n"
            "/clear_rag_cache      delete RAG cache\n"
            "/profile              summarize user profile from long-term memory\n"
            "/memory_clear         clear long-term memory store\n"
            "/quit /exit           exit\n"
        )

    def set_help(self, _: List[str]) -> str:
        return "No global /set. Use /mode, /long, /long_mode, /quick_mode, /rag, /rag_k, /system (or /help)."


    def toggle_stream(self, _: List[str]) -> str:
        self.app.state.stream_mode = not self.app.state.stream_mode
        return "流式回复" if self.app.state.stream_mode else "批量回复"

    def toggle_segmented(self, _: List[str]) -> str:
        self.app.state.segmented_mode = not self.app.state.segmented_mode
        return "分段长输出" if self.app.state.segmented_mode else "单次输出"

    def set_long_reply_mode(self, args: List[str]) -> str:
        if not args:
            return f"long_reply_mode={self.app.state.long_reply_mode}"
        return self.app.set_long_reply_mode(args[0])

    def set_quick_reply_mode(self, args: List[str]) -> str:
        if not args:
            return f"quick_reply_mode={self.app.state.quick_reply_mode}"
        return self.app.set_quick_reply_mode(args[0])

    def set_system(self, args: List[str]) -> str:
        if not args:
            return 'Usage: /system <text> or /system """ ... """'
        self.app.set_system_prompt(" ".join(args))
        return "OK"

    def show_system(self, _: List[str]) -> str:
        return self.app.system_prompt or "(none)"

    def clear_system(self, _: List[str]) -> str:
        self.app.set_system_prompt("")
        return "OK"

    def status(self, _: List[str]) -> str:
        return self.app.status()

    def history(self, _: List[str]) -> str:
        return self.app.show_history()

    def debug_view(self, _: List[str]) -> str:
        return self.app.debug_view()

    def scd_history(self, args: List[str]) -> str:
        n = 200
        if args:
            try:
                n = int(args[0])
            except Exception:
                n = 200
        return self.app.show_scheduler_history(n=n)

    def scd_clear(self, _: List[str]) -> str:
        return self.app.clear_scheduler_history()

    def clear(self, _: List[str]) -> str:
        self.app.clear_history()
        return "OK"

    def save(self, args: List[str]) -> str:
        name = args[0] if args else None
        return self.app.save(name)

    def load(self, args: List[str]) -> str:
        if not args:
            return "Usage: /load <file>"
        return self.app.load(args[0])

    def rag(self, args: List[str]) -> str:
        mode = args[0].upper() if args and args[0].upper() in {"ON", "OFF"} else None
        return self.app.set_rag_mode(mode)

    def rag_k(self, args: List[str]) -> str:
        if not args or not args[0].isdigit():
            return "Usage: /rag_k <1-10>"
        return self.app.set_rag_k(int(args[0]))

    def refresh_rag(self, _: List[str]) -> str:
        return self.app.refresh_rag()

    def clear_rag_cache(self, _: List[str]) -> str:
        return self.app.clear_rag_cache()

    def profile(self, _: List[str]) -> str:
        # If memory is unavailable, be explicit.
        if not getattr(self.app, "memory", None):
            return "Long-term memory is unavailable (missing deps or init failed)."
        return self.app.build_profile()

    def memory_clear(self, _: List[str]) -> str:
        if not getattr(self.app, "memory", None):
            return "Long-term memory is unavailable (missing deps or init failed)."
        self.app.memory.clear()
        return "OK"

    def quit(self, _: List[str]) -> str:
        raise SystemExit
