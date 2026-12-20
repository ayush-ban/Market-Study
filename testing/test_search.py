"""Tests for the Search stage, with fake search tools. Run with:  python -m pytest"""

from pipeline.config import load_defaults
from pipeline.research.search import (
    Searcher, SearchBlocked, clean_url, is_blocked, load_searches,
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


def test_empty_answer_is_asked_once_more():
    answers = [[], rows("https://bis.gov.in/a")]
    s, waits = make({"ddgs": lambda q, r, n: answers.pop(0)})
    out = s.search("x")
    assert out.provider_used == "ddgs" and len(out.results) == 1
    assert 5 in waits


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


def test_searches_are_saved_to_a_file(tmp_path):
    log = tmp_path / "cache" / "searches.jsonl"
    s = Searcher(load_defaults(), providers={"ddgs": lambda q, r, n: rows("https://bis.gov.in/a", "https://cpplus.in/b")},
                 sleep=lambda x: None, log_file=log)
    s.search("BIS IP camera", country="India")
    s.search("nothing here", country="India")
    saved = load_searches(log)
    assert [o.query for o in saved] == ["BIS IP camera", "nothing here"]
    assert [r.url for r in saved[0].results] == ["https://bis.gov.in/a", "https://cpplus.in/b"]
    assert saved[0].country == "India" and saved[0].provider_used == "ddgs"


def test_no_file_without_log_file(tmp_path):
    s, _ = make({"ddgs": lambda q, r, n: rows("https://a.com")})
    s.search("x")
    assert not any(tmp_path.iterdir())


def test_show_links_lists_search_links_and_read_status(tmp_path, capsys):
    from datetime import datetime, timezone
    from pipeline.research.read import PageRecord
    from pipeline.show_links import main

    cache = tmp_path / "demo" / "cache"
    s = Searcher(load_defaults(), providers={"ddgs": lambda q, r, n: rows("https://bis.gov.in/a", "https://cpplus.in/b")},
                 sleep=lambda x: None, log_file=cache / "searches.jsonl")
    s.search("BIS IP camera", country="India")
    (cache / "pages").mkdir(parents=True)
    rec = PageRecord(url="https://bis.gov.in/a", status="ok", method="crawl4ai",
                     fetched_at=datetime.now(timezone.utc))
    (cache / "pages" / "pages.jsonl").write_text(rec.model_dump_json() + "\n", encoding="utf-8")

    assert main(["demo"], studies_dir=tmp_path) == 0
    out = capsys.readouterr().out
    assert "BIS IP camera [India]" in out
    assert "ok via crawl4ai" in out and "not read" in out
    assert "https://cpplus.in/b" in out


def test_ddgs_tries_other_engines_when_empty(monkeypatch):
    import ddgs
    from pipeline.research.search import make_ddgs_provider
    used = []

    class FakeDDGS:
        def __init__(self, timeout):
            pass

        def text(self, query, region, safesearch, max_results, backend):
            used.append(backend)
            if backend == "auto":
                raise ddgs.exceptions.DDGSException("No results found.")
            return [{"href": "https://bis.gov.in/a", "title": "BIS", "body": "…"}]

    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    waits = []
    provider = make_ddgs_provider(["auto", "bing,brave", "mojeek"], pause=5, sleep=waits.append)
    out = provider("IP camera price India", "in-en", 10)
    assert out[0]["url"] == "https://bis.gov.in/a"
    assert used == ["auto", "bing,brave"] and waits == [5]


# ---- reuse and ads ---------------------------------------------------------

def test_recent_search_is_reused_not_repeated(tmp_path):
    from datetime import datetime, timedelta, timezone
    log = tmp_path / "searches.jsonl"
    calls = []
    def provider(q, r, n):
        calls.append(q)
        return rows("https://bis.gov.in/a")
    now = [datetime(2026, 12, 20, 6, 0, tzinfo=timezone.utc)]
    s = Searcher(load_defaults(), providers={"ddgs": provider}, sleep=lambda x: None,
                 log_file=log, now=lambda: now[0])
    s.search("what is a IP camera", country="India")
    again = s.search("what is a IP camera", country="India")
    assert again.reused and again.results[0].url == "https://bis.gov.in/a" and len(calls) == 1
    assert len(load_searches(log)) == 1                          # reused searches are not logged again
    s.search("what is a IP camera", country="USA")               # different country: searched
    assert len(calls) == 2
    now[0] += timedelta(days=8)                                  # too old: searched again
    s.search("what is a IP camera", country="India")
    assert len(calls) == 3


def test_failed_search_is_not_reused(tmp_path):
    answers = [[], [], rows("https://bis.gov.in/a")]
    s = Searcher(load_defaults(), providers={"ddgs": lambda q, r, n: answers.pop(0)},
                 sleep=lambda x: None, log_file=tmp_path / "s.jsonl")
    assert s.search("x").results == []
    assert s.search("x").results[0].url == "https://bis.gov.in/a"


def test_ad_links_are_removed():
    from pipeline.research.search import is_ad
    assert is_ad("https://www.bing.com/aclick?ld=abc&u=xyz")
    assert is_ad("https://ad.doubleclick.net/searchads/link")
    assert not is_ad("https://www.bing.com/search?q=x")
    s, _ = make({"ddgs": lambda q, r, n: rows("https://www.bing.com/aclick?ld=1", "https://bis.gov.in/a")})
    out = s.search("x")
    assert [r.url for r in out.results] == ["https://bis.gov.in/a"] and out.removed_ads == 1