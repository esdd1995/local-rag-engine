"""Generation: a minimal Ollama client over plain HTTP (no SDK, nothing hidden)."""

from __future__ import annotations

import json
from collections.abc import Callable

import requests


class LLMError(RuntimeError):
    """Ollama is unreachable, has no such model, or returned an error."""


class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434", timeout: int = 300):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def list_models(self) -> list[str]:
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=10)
            response.raise_for_status()
        except requests.ConnectionError as error:
            raise LLMError(f"Can't reach Ollama at {self.base_url}. Is it running?") from error
        except requests.RequestException as error:
            raise LLMError(f"Ollama error: {error}") from error
        return [m["name"] for m in response.json()["models"]]

    def resolve_model(self, wanted: str = "") -> str:
        """`wanted`, if installed; the first installed model if `wanted` is empty."""
        models = self.list_models()
        if not models:
            raise LLMError("Ollama has no models yet. Try: ollama pull llama3.2")
        if not wanted:
            return models[0]
        if wanted in models or f"{wanted}:latest" in models:
            return wanted
        raise LLMError(f"Model '{wanted}' is not installed. Installed: {', '.join(models)}")

    def chat(self, model: str, system: str, user: str,
             on_token: Callable[[str], None] | None = None) -> str:
        """One chat turn, streamed. `on_token` sees each piece as it arrives.

        temperature 0: we want the most likely, document-faithful wording,
        not creativity.
        """
        body = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": True,
            "options": {"temperature": 0},
        }
        answer = []
        try:
            with requests.post(f"{self.base_url}/api/chat", json=body, stream=True,
                               timeout=self.timeout) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    piece = json.loads(line)
                    if "error" in piece:
                        raise LLMError(piece["error"])
                    token = piece.get("message", {}).get("content", "")
                    if on_token:
                        on_token(token)
                    answer.append(token)
                    if piece.get("done"):
                        break
        except requests.RequestException as error:
            raise LLMError(f"Ollama error: {error}") from error
        return "".join(answer)
