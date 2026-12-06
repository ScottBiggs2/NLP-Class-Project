"""Qwen fixer served by Ollama. Implements the `Fixer` protocol from interfaces.py."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Protocol

from ..schemas import ChangelogEntry, Finding
from .prompt import build_messages, parse_fixed_code

DEFAULT_MODEL = "qwen2.5-coder:3b"  # Ollama tag for Qwen2.5-Coder-3B-Instruct (4-bit)
DEFAULT_HOST = "http://localhost:11434"


class ChatClient(Protocol):
    def chat(self, messages: list[dict[str, str]]) -> str: ...


class OllamaClient:
    """Minimal client for Ollama's /api/chat (stdlib only, no extra dependency)."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        host: str = DEFAULT_HOST,
        timeout: float = 120.0,
        temperature: float = 0.0,
    ):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature

    def chat(self, messages: list[dict[str, str]]) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": self.temperature},
            }
        ).encode()
        req = urllib.request.Request(
            f"{self.host}/api/chat", data=body, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read())["message"]["content"]
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            raise RuntimeError(f"Ollama returned HTTP {e.code}: {detail}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.host} ({e.reason}). Is `ollama serve` running "
                f"and has `ollama pull {self.model}` been done?"
            ) from e


class LLMFixer:
    """Asks a chat model to rewrite the file so the flagged usage becomes current.

    Returns the original code unchanged when the reply contains no usable code, so a bad
    generation counts as a failed fix in evaluation instead of crashing it."""

    def __init__(self, client: ChatClient | None = None):
        self.client = client or OllamaClient()
        self.last_reply: str | None = None  # raw model output, for debugging

    def fix(self, code: str, finding: Finding, context: list[ChangelogEntry]) -> str:
        self.last_reply = self.client.chat(build_messages(code, finding, context))
        fixed = parse_fixed_code(self.last_reply)
        return fixed if fixed is not None else code
