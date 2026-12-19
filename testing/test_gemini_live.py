"""
Live tests: these call the real Gemini with your key.

Skipped in a normal `python -m pytest` run. Run them on purpose with:
    python -m pytest -m live

They use 2 requests on gemini-3.5-flash-lite (500/day on the free tier),
and are counted in cache/gemini_usage.json like any other call.
"""

import pytest
from pydantic import BaseModel

from pipeline.llm.gemini import Gemini, GeminiError

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def gem():
    try:
        return Gemini.from_settings()
    except GeminiError as e:
        pytest.skip(str(e))       # no key in .env


def test_live_plain_answer(gem):
    r = gem.ask("extract", "Reply with exactly: OK")
    print(f"\n{r.model} answered {r.text!r} using {r.tokens} tokens")
    assert "OK" in r.text.upper()
    assert r.model in gem.models.roles.extract


class PriceFound(BaseModel):
    value: float
    currency: str
    quote: str


def test_live_extraction_with_exact_sentence(gem):
    page = (
        "Home > Cameras > IP Cameras\n"
        "CP Plus 2MP Wi-Fi Bullet Camera (CP-E25A)\n"
        "Deal of the day: ₹2,149 M.R.P.: ₹3,600 (40% off)\n"
        "Inclusive of all taxes. Free delivery."
    )
    r = gem.ask(
        "extract",
        f"From the page text below, give the selling price (not the M.R.P.), its currency "
        f"code, and the exact line it came from, copied word for word.\n\n{page}",
        schema=PriceFound,
    )
    print(f"\n{r.model}: {r.parsed}")
    assert r.parsed.value == 2149
    assert r.parsed.currency == "INR"
    assert r.parsed.quote.strip() in page          # the quote really is on the page