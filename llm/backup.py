"""Optional Gemini backup for explicitly approved demonstration requests."""
from __future__ import annotations

import json
import re

import httpx

from prompts.prompt import JSON_SCHEMA_INSTRUCTION
from rag.models import PolicyLensError
from .groq_client import GroqUnavailable, _schema_errors


class GeminiClient:
    def __init__(self, key: str, model: str):
        self.key = key
        self.model = model

    def complete_json(self, system: str, user: str, schema: dict) -> dict:
        if not self.key or not re.fullmatch(r"gemini-[a-z0-9.-]+", self.model):
            raise PolicyLensError("Invalid Gemini configuration.")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": system + JSON_SCHEMA_INSTRUCTION + json.dumps(schema)}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"responseMimeType": "application/json", "maxOutputTokens": 4096},
        }
        try:
            response = httpx.post(url, headers={"x-goog-api-key": self.key}, json=payload,
                                  timeout=25.0, follow_redirects=False)
            response.raise_for_status()
            candidate = response.json()["candidates"][0]
            if candidate.get("finishReason") != "STOP":
                raise PolicyLensError("Gemini did not complete the response.")
            parts = candidate["content"]["parts"]
            value = json.loads("".join(p["text"] for p in parts if not p.get("thought")))
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status == 429:
                raise PolicyLensError("Gemini rate limit reached. Try again later.") from None
            if status in (401, 403):
                raise PolicyLensError("Gemini access was denied. Check the server key and permissions.") from None
            raise PolicyLensError(f"Gemini request failed (HTTP {status}).") from None
        except httpx.TimeoutException:
            raise PolicyLensError("Gemini request timed out.") from None
        except (httpx.HTTPError, ValueError, TypeError, AttributeError, KeyError, IndexError):
            raise PolicyLensError("Gemini could not return a usable response.") from None
        if not isinstance(value, dict) or _schema_errors(value, schema, root=schema):
            raise PolicyLensError("Gemini response failed validation.")
        return value


class GenerationClient:
    """One interactive action. No retries or failover on refusals or invalid output."""
    def __init__(self, primary, backup=None):
        self.primary = primary
        self.backup = backup
        self.used = None

    def complete_json(self, system, user, schema):
        try:
            value = self.primary.complete_json(system, user, schema)
        except GroqUnavailable:
            if self.backup is None:
                raise
        else:
            self.used = "Groq"
            return value
        value = self.backup.complete_json(system, user, schema)
        self.used = "Gemini"
        return value
