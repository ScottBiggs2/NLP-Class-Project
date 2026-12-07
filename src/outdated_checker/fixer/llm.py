"""Qwen fixer served by Ollama. Implements the `Fixer` protocol from interfaces.py."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Protocol

from ..schemas import ChangelogEntry, Finding
from ..weights import HF_QWEN_REPO, is_placeholder
from .prompt import build_messages, parse_fixed_code

DEFAULT_MODEL = "hf"  # our published DPO model (weights.HF_QWEN_REPO), run with transformers
OLLAMA_3B = "qwen2.5-coder:3b"  # alternative: stock Qwen2.5-Coder-3B-Instruct (4-bit) via Ollama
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


class HFChatClient:
    """Runs a HuggingFace causal LM in-process with transformers (needs the `ml` extra).

    Downloads the weights on first use. Greedy decoding, like the Ollama client."""

    def __init__(self, repo: str, max_new_tokens: int = 1024):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if is_placeholder(repo):
            raise RuntimeError(f"{repo} has not been replaced with a real HuggingFace repo id yet")
        self.repo = repo
        self.max_new_tokens = max_new_tokens
        if torch.cuda.is_available():
            self.device, dtype = "cuda", torch.bfloat16
        elif torch.backends.mps.is_available():
            self.device, dtype = "mps", torch.float32  # fp16 can produce NaNs on MPS
        else:
            self.device, dtype = "cpu", torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(repo)
        self.model = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype).to(self.device)
        self.model.eval()

    def chat(self, messages: list[dict[str, str]]) -> str:
        import torch

        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = out[0, inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)


def make_client(model: str, host: str = DEFAULT_HOST) -> ChatClient:
    """`model` is an Ollama tag, or `hf` (the published DPO model) / `hf:<repo-or-path>`."""
    if model == "hf":
        return HFChatClient(HF_QWEN_REPO)
    if model.startswith("hf:"):
        return HFChatClient(model[3:])
    return OllamaClient(model=model, host=host)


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
