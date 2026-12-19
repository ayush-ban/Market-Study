"""
Tests for the Gemini caller, using a fake Gemini so no internet or quota is used.
Run with:  python -m pytest
"""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from google.genai import errors
from pydantic import BaseModel

from pipeline.config import load_defaults
from pipeline.llm.gemini import Gemini, GeminiError, QuotaExhausted

NOW = datetime(2026, 12, 20, 8, 0, tzinfo=timezone.utc)     # 20 Dec, 00:00 PT


class FakeModels:
    """Plays back a list of outcomes: a string answer, or an exception to raise."""
    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), []

    def generate_content(self, model, contents, config):
        self.calls.append(model)
        o = self.outcomes.pop(0)
        if isinstance(o, Exception):
            raise o
        return SimpleNamespace(text=o, usage_metadata=SimpleNamespace(total_token_count=10))


def make(outcomes, tmp_path):
    fake = FakeModels(outcomes)
    waits = []
    g = Gemini(load_defaults(), SimpleNamespace(models=fake),
               usage_file=tmp_path / "usage.json",
               sleep=waits.append, now=lambda: NOW, clock=lambda: 0.0)
    return g, fake, waits


def busy():
    return errors.ServerError(503, {"error": {"message": "high demand", "status": "UNAVAILABLE"}})


def daily():
    return errors.ClientError(429, {"error": {"status": "RESOURCE_EXHAUSTED",
        "message": "Quota exceeded for metric: generate_requests_per_model_per_day"}})


def per_minute():
    return errors.ClientError(429, {"error": {"status": "RESOURCE_EXHAUSTED",
        "message": "Quota exceeded for metric: generate_requests_per_model_per_minute"}})


class Price(BaseModel):
    value: float
    quote: str


# ---------------------------------------------------------------------------

def test_plain_answer(tmp_path):
    g, fake, _ = make(["OK"], tmp_path)
    r = g.ask("extract", "Say OK")
    assert r.text == "OK" and r.model == "gemini-3.5-flash-lite"


def test_structured_answer_is_checked(tmp_path):
    g, _, _ = make(['{"value": 2499, "quote": "Now ₹2,499"}'], tmp_path)
    r = g.ask("extract", "price?", schema=Price)
    assert r.parsed.value == 2499


def test_wrong_shape_is_asked_again(tmp_path):
    g, fake, _ = make(['{"price": "cheap"}', '{"value": 1, "quote": "x"}'], tmp_path)
    r = g.ask("extract", "price?", schema=Price)
    assert r.parsed.value == 1 and len(fake.calls) == 2


def test_busy_server_waits_and_retries(tmp_path):
    g, fake, waits = make([busy(), busy(), "OK"], tmp_path)
    assert g.ask("extract", "x").text == "OK"
    assert waits == [5, 15]
    assert fake.calls == ["gemini-3.5-flash-lite"] * 3


def test_per_minute_limit_waits_on_same_model(tmp_path):
    g, fake, waits = make([per_minute(), "OK"], tmp_path)
    assert g.ask("extract", "x").model == "gemini-3.5-flash-lite"
    assert waits == [5]


def test_daily_limit_moves_to_next_model(tmp_path):
    g, fake, _ = make([daily(), "OK"], tmp_path)
    r = g.ask("extract", "x")
    assert r.model == "gemini-3.1-flash-lite"
    # the used-up model is now skipped without calling it
    g.client.models.outcomes.append("OK again")
    assert g.ask("extract", "x").model == "gemini-3.1-flash-lite"
    assert fake.calls == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.1-flash-lite"]


def test_all_used_up_says_when_it_resets(tmp_path):
    g, _, _ = make([daily(), daily()], tmp_path)
    with pytest.raises(QuotaExhausted, match="reset"):
        g.ask("extract", "x")


def test_usage_count_survives_a_restart(tmp_path):
    g, _, _ = make(["OK"], tmp_path)
    g.ask("review", "x")
    g2, _, _ = make([], tmp_path)
    assert g2.usage.used("gemini-3.8-flash") == 1


def test_known_daily_limit_is_respected_without_calling(tmp_path):
    g, fake, _ = make(["OK"], tmp_path)
    g.usage.mark_used_up("gemini-3.8-flash", 20)
    assert g.ask("review", "x").model == "gemini-3.6-flash"
    assert fake.calls == ["gemini-3.6-flash"]


def test_per_minute_pacing(tmp_path):
    g, _, waits = make(["OK"] * 6, tmp_path)          # 3.8 flash allows 5 per minute
    for _ in range(6):
        g.ask("review", "x")
    assert len(waits) == 1 and waits[0] > 59


def test_bad_request_is_not_retried(tmp_path):
    bad = errors.ClientError(404, {"error": {"message": "model not found", "status": "NOT_FOUND"}})
    g, fake, waits = make([bad], tmp_path)
    with pytest.raises(GeminiError, match="404"):
        g.ask("extract", "x")
    assert waits == []


def test_unknown_role(tmp_path):
    g, _, _ = make([], tmp_path)
    with pytest.raises(GeminiError, match="unknown role"):
        g.ask("dance", "x")


def test_reviewer_can_never_be_the_extractor():
    d = load_defaults().model_dump()
    d["models"]["roles"]["review"] = ["gemini-3.5-flash-lite"]
    from pipeline.config import StudyDefaults
    with pytest.raises(Exception, match="reviewer"):
        StudyDefaults.model_validate(d)