"""The LLM 'brain': any OpenAI-compatible endpoint, read from LLM_BASE_URL, LLM_MODEL, LLM_API_KEY.

The LLM only ever reads and writes English. Indian-language text comes from Bodhan models.
"""

import hashlib
import json
import logging
import os
import re
import threading
import time
from pathlib import Path

from openai import OpenAI

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(self, cache_dir: Path):
        self.model = os.environ.get("LLM_MODEL", "")
        self.client = OpenAI(base_url=os.environ.get("LLM_BASE_URL"), api_key=os.environ.get("LLM_API_KEY"), max_retries=0)
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.calls = 0
        self._lock = threading.Lock()

    def ask_json(self, prompt: str) -> dict:
        """Send one prompt, return the JSON object in the reply. Cached by prompt."""
        key = hashlib.sha256(f"{self.model}\0{prompt}".encode()).hexdigest()[:32]
        path = self.cache / f"llm-{key}.json"
        if path.exists():
            return json.loads(path.read_text())

        reply = self._chat(prompt)
        value = _parse_json(reply)
        path.write_text(json.dumps(value, ensure_ascii=False))
        return value

    def _chat(self, prompt: str) -> str:
        problem = ""
        for attempt in range(3):
            try:
                r = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    timeout=120,
                )
                with self._lock:
                    self.calls += 1
                return r.choices[0].message.content or ""
            except Exception as e:  # rate limits, overloads, timeouts: all worth a retry
                problem = str(e)[:200]
            wait = 2 ** (attempt + 1)
            log.warning("LLM call failed (%s), retry in %ss", problem, wait)
            time.sleep(wait)
        raise LLMError(f"LLM still failing after retries: {problem}")


def _parse_json(text: str) -> dict:
    """Pull the first JSON object out of a reply, with or without ```json fences."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise LLMError(f"no JSON in LLM reply: {text[:200]!r}")
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError as e:
        raise LLMError(f"bad JSON in LLM reply: {e}") from e
