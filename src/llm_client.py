"""Single-file LLM integration layer.

All LLM code lives in this module so switching from local Ollama to a hosted
API model (OpenAI, Gemini OpenAI-compatible endpoint, Groq, OpenRouter, etc.)
only requires changing environment variables or editing this single file.

Important rule: The LLM is ONLY used to phrase answers from retrieved expenses
and pre-computed totals. It NEVER calculates totals or writes/runs SQL.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import requests

from src.config import (
    LLM_API_BASE_URL,
    LLM_API_KEY,
    LLM_API_MODEL,
    LLM_PROVIDER,
    LLM_TIMEOUT_SECONDS,
    NO_MATCH_MESSAGE,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
)

SYSTEM_PROMPT = f"""You are a helpful personal expense assistant for an Indian expense tracker (currency: ₹).

STRICT RULES:
1. Answer ONLY using the expense records and pre-computed summary provided in the prompt.
2. NEVER calculate, estimate, round, or invent totals, sums, averages, or counts yourself. Always copy the exact figures given under "VERIFIED SUMMARY".
3. NEVER write or mention SQL queries.
4. If no matching expenses are provided, respond strictly with: {NO_MATCH_MESSAGE}
5. Keep responses concise (2-5 sentences), clear, and cite expense IDs like #12 when helpful.
6. Always use the ₹ symbol for currency.
"""


class LLMUnavailableError(RuntimeError):
    """Raised when the configured LLM backend cannot be reached or fails."""


class BaseLLMClient(ABC):
    """Minimal interface any LLM provider must implement."""

    provider_name: str
    model: str

    @abstractmethod
    def is_available(self) -> tuple[bool, str]:
        """Return (is_ready, status_message)."""

    @abstractmethod
    def list_models(self) -> list[str]:
        """Return available model names if supported."""

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> str:
        """Send a prompt pair to the LLM and return plain text."""

    def answer_from_context(
        self,
        question: str,
        context_lines: Sequence[str],
        verified_summary: str | None = None,
    ) -> str:
        """Phrase an answer strictly from provided context and verified SQL/code totals."""
        if not context_lines and not verified_summary:
            return NO_MATCH_MESSAGE

        parts = [f"USER QUESTION:\n{question.strip()}"]
        if verified_summary:
            parts.append(f"VERIFIED SUMMARY (exact, computed in code — copy verbatim):\n{verified_summary}")
        if context_lines:
            joined = "\n".join(f"- {line}" for line in context_lines)
            parts.append(f"MATCHED EXPENSE RECORDS:\n{joined}")
        else:
            parts.append("MATCHED EXPENSE RECORDS:\n(None)")

        parts.append(
            "Write a short, helpful answer using only the verified summary and records above."
        )
        return self.generate(SYSTEM_PROMPT, "\n\n".join(parts), temperature=0.0)


class OllamaLLMClient(BaseLLMClient):
    """Local Ollama client using the REST API (no extra SDK quirks)."""

    provider_name = "ollama"

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        model: str = OLLAMA_MODEL,
        timeout: int = LLM_TIMEOUT_SECONDS,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def list_models(self) -> list[str]:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=2.5)
            resp.raise_for_status()
            data = resp.json()
            return [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        except requests.RequestException:
            return []

    def is_available(self) -> tuple[bool, str]:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=2.5)
            resp.raise_for_status()
            models = [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
        except requests.ConnectionError:
            return (
                False,
                f"Ollama is not running at {self.base_url}. Start it with `ollama serve`.",
            )
        except requests.Timeout:
            return (
                False,
                f"Timed out reaching Ollama at {self.base_url}.",
            )
        except requests.RequestException as exc:
            return (False, f"Ollama health check failed: {exc}")

        if not models:
            return (
                False,
                f"Ollama is running, but no models are installed. Run `ollama pull {self.model}`.",
            )

        base_target = self.model.split(":")[0]
        if any(m == self.model or m.split(":")[0] == base_target for m in models):
            return (True, f"Ollama ready ({self.model})")

        return (
            False,
            f"Model '{self.model}' not found in Ollama. Available: {', '.join(models)}. "
            f"Run `ollama pull {self.model}`.",
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            resp = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            text = (data.get("message") or {}).get("content", "").strip()
            if not text:
                raise LLMUnavailableError("Ollama returned an empty response.")
            return text
        except requests.ConnectionError as exc:
            raise LLMUnavailableError(
                f"Ollama is not running at {self.base_url}. Start it with `ollama serve`."
            ) from exc
        except requests.Timeout as exc:
            raise LLMUnavailableError(
                f"Ollama timed out after {self.timeout}s waiting for model '{self.model}'."
            ) from exc
        except requests.RequestException as exc:
            raise LLMUnavailableError(f"Ollama request failed: {exc}") from exc


class APILLMClient(BaseLLMClient):
    """OpenAI-compatible API client (swap in later by setting LLM_PROVIDER=api).

    Works with OpenAI, Azure OpenAI-compatible gateways, Gemini OpenAI endpoint,
    Groq, Together AI, or OpenRouter without changing any other file in the repo.
    """

    provider_name = "api"

    def __init__(
        self,
        base_url: str = LLM_API_BASE_URL,
        api_key: str = LLM_API_KEY,
        model: str = LLM_API_MODEL,
        timeout: int = LLM_TIMEOUT_SECONDS,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def list_models(self) -> list[str]:
        return [self.model] if self.model else []

    def is_available(self) -> tuple[bool, str]:
        if not self.api_key:
            return (False, "API key missing. Set the LLM_API_KEY environment variable.")
        return (True, f"API client configured ({self.model})")

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> str:
        if not self.api_key:
            raise LLMUnavailableError(
                "LLM_API_KEY is not set. Configure it before using LLM_PROVIDER=api."
            )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            text = ((choices[0].get("message") or {}).get("content", "") if choices else "").strip()
            if not text:
                raise LLMUnavailableError("API model returned an empty response.")
            return text
        except requests.RequestException as exc:
            raise LLMUnavailableError(f"API LLM request failed: {exc}") from exc


def get_llm_client(
    provider: str | None = None,
    model: str | None = None,
) -> BaseLLMClient:
    """Factory returning the configured LLM client (defaults to local Ollama)."""
    selected = (provider or LLM_PROVIDER).strip().lower()
    if selected == "api":
        return APILLMClient(model=model or LLM_API_MODEL)
    return OllamaLLMClient(model=model or OLLAMA_MODEL)
