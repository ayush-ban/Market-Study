"""Tests for the Search stage, with fake search tools. Run with:  python -m pytest"""

from pipeline.config import load_defaults
from pipeline.research.search import (
    Searcher, SearchBlocked, clean_url, is_blocked,
)


def rows(*urls):
    return [{"url": u, "title": f"Title {i}", "snippet": "…"} for i, u in enumerate(urls)]


def make(providers):
    waits = []
    return Searcher(load_defaults(), providers=providers, sleep=waits.append), waits


# ---- url helpers --------------------------------------------------------

def test_clean_url_drops_tracking_and_fragments():
    assert clean_url("https://WWW.Example.com/page/?utm_source=x&id=5#top") == "https://www.example.com/page?id=5"
    assert clean_url("ftp://example.com/file") is None
    assert clean_url("not a link") is None


def test_blocked_sites_including_subdomains():
    blocked = load_defaults().blocked_sources
    assert is_blocked("https://www.reddit.com/r/cctv", blocked)
    assert is_blocked("https://m.facebook.com/page", blocked)
    assert not is_blocked("https://www.bis.gov.in/notice", blocked)
    assert not is_blocked("https://notreddit.com.example.org", blocked)


# ---- searching -----------------------------------------------------------

def test_results_are_cleaned_deduplicated_and_ranked():
    s, _ = make({"ddgs": lambda q, r, n: rows(
        "https://bis.gov.in/a", "https://bis.gov.in/a/", "https://reddit.com/x", "https://cpplus.in/b")})
    out = s.search("BIS IP camera", country="India")
    assert [r.url for r in out.results] == ["https://bis.gov.in/a", "https://cpplus.in/b"]
    assert [r.rank for r in out.results] == [1, 2]
    assert out.removed_blocked == 1
    assert out.region == "in-en" and out.provider_used == "ddgs"


def test_country_sets_region():
    seen = {}
    def fake(q, region, n):
        seen["region"] = region
        return rows("https://a.com")
    s, _ = make({"ddgs": fake})
    s.search("x", country="USA")
    assert seen["region"] == "us-en"
    s.search("x")
    assert seen["region"] == "wt-wt"


def test_blocked_tool_is_retried_then_skipped():
    calls = []
    def always_blocked(q, r, n):
        calls.append(1)
        raise SearchBlocked("202 Ratelimit")
    s, waits = make({"ddgs": always_blocked})
    out = s.search("x")
    assert len(calls) == 3 and 10 in waits and 30 in waits
    assert out.results == []
    assert any("ddgs: blocked" in t for t in out.tried)
    assert any("tavily: not set up yet" in t for t in out.tried)


def test_retry_succeeds():
    outcomes = [SearchBlocked("limit"), rows("https://a.com")]
    def flaky(q, r, n):
        o = outcomes.pop(0)
        if isinstance(o, Exception):
            raise o
        return o
    s, _ = make({"ddgs": flaky})
    assert len(s.search("x").results) == 1


def test_falls_back_to_next_tool_when_nothing_usable():
    s, _ = make({
        "ddgs": lambda q, r, n: rows("https://reddit.com/only-forum"),
        "tavily": lambda q, r, n: rows("https://report.example.com/market"),
    })
    out = s.search("x")
    assert out.provider_used == "tavily"
    assert out.tried[0] == "ddgs: no usable results"


def test_nothing_found_lists_everything_tried():
    s, _ = make({"ddgs": lambda q, r, n: []})
    out = s.search("x")
    assert out.results == [] and out.provider_used is None
    assert out.tried == ["ddgs: no usable results", "tavily: not set up yet",
                         "exa: not set up yet", "linkup: not set up yet"]