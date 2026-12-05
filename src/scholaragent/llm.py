"""LLM access. Any OpenAI-compatible chat endpoint works (hosted or local)."""
from __future__ import annotations

import json
import os
import re
from typing import Any, Protocol

import httpx


class LLM(Protocol):
    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        """Return the model's answer parsed as a JSON object."""
        ...


def extract_json(text: str) -> dict[str, Any]:
    """Parse the first JSON object in a model reply (tolerates ```json fences)."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = fenced.group(1) if fenced else text[text.find("{"): text.rfind("}") + 1]
    if not candidate:
        raise ValueError(f"No JSON object in model reply: {text[:200]!r}")
    return json.loads(candidate)


class OpenAICompatibleLLM:
    """Chat-completions client for OpenAI, vLLM, Ollama, LM Studio and similar."""

    def __init__(self, model: str | None = None, base_url: str | None = None,
                 api_key: str | None = None, temperature: float = 0.2, timeout: float = 120):
        self.model = model or os.environ.get("LLM_MODEL", "gpt-4o-mini")
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "not-needed")
        self.temperature = temperature
        self.client = httpx.Client(timeout=timeout)

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        response = self.client.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": self.temperature,
                "messages": [
                    {"role": "system", "content": system + "\nReply with a single JSON object only."},
                    {"role": "user", "content": user},
                ],
            },
        )
        response.raise_for_status()
        return extract_json(response.json()["choices"][0]["message"]["content"])


class ScriptedLLM:
    """Deterministic stand-in for tests: returns queued replies per agent role.

    The role is read from the system prompt ("You are the <role> agent"). A reply may be a
    function of the user prompt, for replies that must refer to ids in the evidence.
    """

    def __init__(self, replies: dict[str, list[Any]]):
        self.replies = {role: list(items) for role, items in replies.items()}
        self.calls: list[tuple[str, str]] = []

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        match = re.search(r"You are the (\w+) agent", system)
        role = match.group(1) if match else "unknown"
        self.calls.append((role, user))
        queue = self.replies.get(role)
        if not queue:
            raise AssertionError(f"No scripted reply left for role {role!r}")
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        return reply(user) if callable(reply) else reply
