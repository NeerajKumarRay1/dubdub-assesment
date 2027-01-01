"""Thin Gemini API wrapper with JSON parsing and clean retries.

Uses the official `google-genai` SDK when GEMINI_API_KEY is present.
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Optional

from .config import DEFAULT_MODEL


class LLMClient:
    def __init__(self, model: str = DEFAULT_MODEL, dry_run: bool = False):
        self.model = os.environ.get("GEMINI_MODEL", model)
        self.dry_run = dry_run
        self._client = None
        self._last_call_time: Optional[float] = None
        if not dry_run:
            api_key = os.environ.get("GEMINI_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is not set. Add it to your environment/.env file, "
                    "or pass --dry-run to test the pipeline offline."
                )
            from google import genai  # imported lazily so offline tests need zero extra packages
            self._client = genai.Client(api_key=api_key)

    def generate_json(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.4,
        retries: int = 6,
    ) -> Any:
        if self.dry_run:
            raise RuntimeError("generate_json() called in dry_run mode")

        from google.genai import types

        cfg = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            response_mime_type="application/json",
        )
        last_err: Optional[Exception] = None
        for attempt in range(retries):
            if self._last_call_time is not None:
                elapsed = time.monotonic() - self._last_call_time
                if elapsed < 4.5:
                    time.sleep(4.5 - elapsed)
            self._last_call_time = time.monotonic()
            try:
                resp = self._client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=cfg,
                )
                return _parse_json(resp.text or "")
            except Exception as err:
                last_err = err
                if attempt + 1 < retries:
                    error_text = str(err).upper()
                    if "429" in error_text or "RESOURCE_EXHAUSTED" in error_text:
                        time.sleep(20 * (attempt + 1))
                    else:
                        time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Gemini JSON call failed after {retries} attempts: {last_err}")


def _parse_json(text: str) -> Any:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return json.loads(text)
