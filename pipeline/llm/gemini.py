"""
The one place the pipeline talks to Gemini.

    gem = Gemini.from_settings()
    r = gem.ask("extract", prompt, system=..., schema=MyPydanticModel)
    r.parsed      # the answer, already checked against MyPydanticModel
    r.model       # which model actually answered

What it handles so the rest of the code doesn't have to:
  * Roles: each job ("extract", "review", "plan", "write", "sort") has its own
    list of models in study_defaults.yaml, tried in order.
  * Daily limits: requests are counted per model per day (Pacific time, as
    Google counts). A used-up model is skipped; when every model for a job is
    used up, it stops with QuotaExhausted saying when the limits reset.
  * Per-minute limits: waits between calls so it never goes over a model's
    requests-per-minute.
  * Busy servers (503) and short-term 429s: waits and retries with growing pauses.
  * Structured answers: with schema=..., Gemini must answer in that exact
    JSON shape, and the answer is checked before it is returned.
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Optional
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

from pipeline.config import ROOT, StudyDefaults, load_defaults

PACIFIC = ZoneInfo("America/Los_Angeles")
USAGE_FILE = ROOT / "cache" / "gemini_usage.json"
RETRY_WAITS = [5, 15, 45]          # seconds between retries on busy/limit errors


class GeminiError(Exception):
    """Gemini refused the request for a reason retrying won't fix (bad model name, bad key…)."""


class QuotaExhausted(Exception):
    """Every model for this job has used its daily limit."""


@dataclass
class GeminiResult:
    text: str
    parsed: Any
    model: str
    tokens: int


# ------------------------------------------------------------------ usage
class Usage:
    """Requests per model for the current Pacific day, kept in a small JSON file."""

    def __init__(self, path: Path, now: Callable[[], datetime]):
        self.path, self.now = path, now
        self.day, self.counts = self._today(), {}
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("day") == self.day:
                self.counts = data.get("requests", {})

    def _today(self) -> str:
        return self.now().astimezone(PACIFIC).date().isoformat()

    def _roll(self):
        if self._today() != self.day:          # a new day: counts start again
            self.day, self.counts = self._today(), {}

    def used(self, model: str) -> int:
        self._roll()
        return self.counts.get(model, 0)

    def add(self, model: str, n: int = 1):
        self._roll()
        self.counts[model] = self.counts.get(model, 0) + n
        self._save()

    def mark_used_up(self, model: str, rpd: int):
        self._roll()
        self.counts[model] = max(self.counts.get(model, 0), rpd)
        self._save()

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"day": self.day, "requests": self.counts}, indent=2), encoding="utf-8")

    def resets_at(self) -> datetime:
        """Next midnight Pacific, shown in the laptop's local time."""
        pt = self.now().astimezone(PACIFIC)
        nxt = datetime.combine(pt.date() + timedelta(days=1), datetime.min.time(), tzinfo=PACIFIC)
        return nxt.astimezone()


# ------------------------------------------------------------ answer shape
def flat_schema(model: type[BaseModel]) -> dict:
    """
    The JSON shape of a Pydantic model with every $ref written out in place,
    so nested parts (e.g. a source inside an item inside a list) are sent as
    one plain shape.
    """
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].split("/")[-1]
                return walk({k: v for k, v in defs[name].items()})
            return {k: walk(v) for k, v in node.items() if not (k == "title" and isinstance(v, str))}
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node
    return walk(schema)


# ----------------------------------------------------------------- caller
class Gemini:
    def __init__(self, settings: StudyDefaults, client: Any,
                 usage_file: Path = USAGE_FILE,
                 sleep: Callable[[float], None] = time.sleep,
                 now: Callable[[], datetime] = lambda: datetime.now().astimezone(),
                 clock: Callable[[], float] = time.monotonic):
        self.models = settings.models
        self.client, self.sleep, self.clock = client, sleep, clock
        self.usage = Usage(usage_file, now)
        self.recent: dict[str, deque] = defaultdict(deque)   # call times, for per-minute pacing

    @classmethod
    def from_settings(cls, env_file: Path = ROOT / ".env", **kw) -> "Gemini":
        load_dotenv(env_file, override=False)
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            raise GeminiError(f"No GEMINI_API_KEY found in {env_file}")
        from google import genai
        return cls(load_defaults(), genai.Client(api_key=key), **kw)

    # ------------------------------------------------------------- pacing
    def _pace(self, model: str):
        rpm = self.models.limits[model].rpm
        q = self.recent[model]
        while q and self.clock() - q[0] >= 60:
            q.popleft()
        if len(q) >= rpm:
            self.sleep(60 - (self.clock() - q[0]) + 0.5)
            q.popleft()
        q.append(self.clock())

    # ---------------------------------------------------------------- ask
    def ask(self, role: str, prompt: str, system: Optional[str] = None,
            schema: Optional[type[BaseModel]] = None, temperature: float = 0.0) -> GeminiResult:
        from google.genai import errors, types

        chain = getattr(self.models.roles, role, None)
        if chain is None:
            raise GeminiError(f"unknown role '{role}'")

        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            response_mime_type="application/json" if schema else None,
            response_json_schema=flat_schema(schema) if schema else None,
        )

        tried = []
        for model in chain:
            rpd = self.models.limits[model].rpd
            if self.usage.used(model) >= rpd:
                tried.append(f"{model} (used up today)")
                continue

            for attempt in range(len(RETRY_WAITS) + 1):
                self._pace(model)
                try:
                    r = self.client.models.generate_content(model=model, contents=prompt, config=config)
                except errors.ClientError as e:
                    if e.code == 429:
                        text = f"{e.message} {getattr(e, 'details', '')}".lower()
                        if "per_day" in text or "perday" in text:
                            self.usage.mark_used_up(model, rpd)
                            tried.append(f"{model} (daily limit reached)")
                            break
                        if attempt < len(RETRY_WAITS):
                            self.sleep(RETRY_WAITS[attempt])
                            continue
                        tried.append(f"{model} (kept hitting limits)")
                        break
                    raise GeminiError(f"{model}: {e.code} {e.message}") from e
                except errors.ServerError as e:
                    if attempt < len(RETRY_WAITS):
                        self.sleep(RETRY_WAITS[attempt])
                        continue
                    tried.append(f"{model} (server busy: {e.code})")
                    break

                self.usage.add(model)
                text = (r.text or "").strip()
                tokens = r.usage_metadata.total_token_count if r.usage_metadata else 0
                parsed = None
                if schema:
                    try:
                        parsed = schema.model_validate_json(text)
                    except ValidationError:
                        if attempt < len(RETRY_WAITS):
                            continue                 # ask again; the shape was wrong
                        tried.append(f"{model} (answer never matched the required shape)")
                        break
                return GeminiResult(text=text, parsed=parsed, model=model, tokens=tokens)

        if all("used up" in t or "daily limit" in t for t in tried):
            raise QuotaExhausted(
                f"All models for '{role}' have used today's limit ({', '.join(tried)}). "
                f"Limits reset at {self.usage.resets_at():%d %b %H:%M} your time."
            )
        raise GeminiError(f"No model for '{role}' gave an answer: {'; '.join(tried)}")