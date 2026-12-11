from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx

from .spec import ROOT, PromptSpec

# Published list prices per 1M tokens (input, output), used only for reporting.
PRICES = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
}


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    model: str


class Provider(Protocol):
    name: str

    def complete(self, spec: PromptSpec, prompt: str, system: str, case_id: str | None = None) -> Completion: ...


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    price = PRICES.get(model)
    if not price:
        return 0.0
    return (prompt_tokens * price[0] + completion_tokens * price[1]) / 1_000_000


def extract_json(text: str) -> dict:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("response does not contain a JSON object") from None
        value = json.loads(cleaned[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("response JSON is not an object")
    return value


class FixtureProvider:
    """Replays recorded JSON responses. Used for deterministic tests and CI."""

    name = "fixture"

    def __init__(self, fixture_dir: Path | None = None) -> None:
        self.fixture_dir = fixture_dir or ROOT / "evals" / "fixtures"
        self._cache: dict[Path, dict] = {}

    def _responses(self, spec: PromptSpec) -> dict:
        path = self.fixture_dir / f"{spec.id}-v{spec.version}.json"
        if path not in self._cache:
            self._cache[path] = json.loads(path.read_text(encoding="utf-8"))
        return self._cache[path]

    def complete(self, spec: PromptSpec, prompt: str, system: str, case_id: str | None = None) -> Completion:
        responses = self._responses(spec)
        key = case_id or "_default"
        if key not in responses:
            raise KeyError(f"no fixture for {spec.id} v{spec.version}: {key}")
        text = json.dumps(responses[key], ensure_ascii=False)
        return Completion(
            text=text,
            prompt_tokens=estimate_tokens(system + prompt),
            completion_tokens=estimate_tokens(text),
            cost_usd=0.0,
            model="fixture",
        )


class OllamaProvider:
    name = "ollama"

    def __init__(self, model: str = "qwen2.5:0.5b", base_url: str | None = None) -> None:
        self.model = model
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434").rstrip("/")

    def complete(self, spec: PromptSpec, prompt: str, system: str, case_id: str | None = None) -> Completion:
        response = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "format": "json",
                "options": {"temperature": spec.temperature, "num_predict": spec.max_tokens},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=180,
        )
        response.raise_for_status()
        data = response.json()
        text = data.get("message", {}).get("content", "")
        return Completion(
            text=text,
            prompt_tokens=int(data.get("prompt_eval_count", 0)),
            completion_tokens=int(data.get("eval_count", 0)),
            cost_usd=0.0,
            model=self.model,
        )


class OpenAIProvider:
    name = "openai"

    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None, base_url: str | None = None) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for the openai provider")

    def complete(self, spec: PromptSpec, prompt: str, system: str, case_id: str | None = None) -> Completion:
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": spec.temperature,
                "max_tokens": spec.max_tokens,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=120,
        )
        response.raise_for_status()
        data = response.json()
        usage = data.get("usage", {})
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        return Completion(
            text=data["choices"][0]["message"]["content"],
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=estimate_cost(self.model, prompt_tokens, completion_tokens),
            model=self.model,
        )


class GeminiProvider:
    name = "gemini"

    def __init__(self, model: str = "gemini-2.0-flash", api_key: str | None = None) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required for the gemini provider")

    def complete(self, spec: PromptSpec, prompt: str, system: str, case_id: str | None = None) -> Completion:
        response = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            params={"key": self.api_key},
            json={
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": spec.temperature,
                    "maxOutputTokens": spec.max_tokens,
                    "responseMimeType": "application/json",
                },
            },
            timeout=120,
        )
        response.raise_for_status()
        data = response.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        usage = data.get("usageMetadata", {})
        prompt_tokens = int(usage.get("promptTokenCount", 0))
        completion_tokens = int(usage.get("candidatesTokenCount", 0))
        return Completion(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=estimate_cost(self.model, prompt_tokens, completion_tokens),
            model=self.model,
        )


def make_provider(name: str) -> Provider:
    if name == "fixture":
        return FixtureProvider()
    if name == "ollama":
        return OllamaProvider(os.getenv("OLLAMA_MODEL", "qwen2.5:0.5b"))
    if name == "openai":
        return OpenAIProvider(os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    if name == "gemini":
        return GeminiProvider(os.getenv("GEMINI_MODEL", "gemini-2.0-flash"))
    raise ValueError(f"unknown provider: {name}")
