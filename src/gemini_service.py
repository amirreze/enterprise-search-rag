"""Shared Gemini API access with spacing and transient-error retries."""

import os
import time
from collections.abc import Callable
from typing import TypeVar

from google import genai
from google.genai import types

T = TypeVar("T")


class GeminiService:
    def __init__(
        self,
        api_key: str | None = None,
        min_interval_seconds: float = 5.0,
        max_retries: int = 3,
    ) -> None:
        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is missing. Copy .env.example to .env and add your key.")
        self.client = genai.Client(api_key=key)
        self.min_interval_seconds = min_interval_seconds
        self.max_retries = max_retries
        self._last_call_at: float | None = None

    def _wait_for_spacing(self) -> None:
        if self._last_call_at is None:
            return
        elapsed = time.monotonic() - self._last_call_at
        remaining = self.min_interval_seconds - elapsed
        if remaining > 0:
            time.sleep(remaining)

    @staticmethod
    def _status_code(error: Exception) -> int | None:
        for value in (
            getattr(error, "code", None),
            getattr(error, "status_code", None),
            getattr(getattr(error, "response", None), "status_code", None),
        ):
            try:
                if value is not None:
                    return int(value)
            except (TypeError, ValueError):
                continue
        return None

    def _call(self, operation: Callable[[], T]) -> T:
        for attempt in range(self.max_retries + 1):
            self._wait_for_spacing()
            self._last_call_at = time.monotonic()
            try:
                return operation()
            except Exception as error:
                if self._status_code(error) not in (429, 503) or attempt >= self.max_retries:
                    raise
                time.sleep(max(self.min_interval_seconds, 2**attempt))
        raise RuntimeError("Gemini request failed after retries")

    def embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        if not texts:
            return []
        response = self._call(
            lambda: self.client.models.embed_content(
                model="gemini-embedding-001",
                contents=texts,
                config=types.EmbedContentConfig(task_type=task_type),
            )
        )
        return [list(item.values) for item in response.embeddings]

    def generate(self, prompt: str, response_model: type[T], model: str) -> T:
        response = self._call(
            lambda: self.client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=response_model,
                    temperature=0,
                ),
            )
        )
        if response.parsed is not None:
            return response_model.model_validate(response.parsed)
        if response.text:
            return response_model.model_validate_json(response.text)
        raise ValueError("Gemini returned an empty response")