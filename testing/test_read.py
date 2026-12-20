"""Tests for the Read stage, with fake fetchers. Run with:  python -m pytest"""

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from pipeline.research.read import Fetched, Reader, judge, looks_like_pdf

GOOD = "IS 13252 (Part 1): 2010 applies to IP cameras sold in India. " * 20
NOW = datetime(2026, 12, 20, 6, 0, tzinfo=timezone.utc)


def fake(*outcomes):
    """A fetcher that plays back Fetched results in order and records the links asked for."""
    queue = list(outcomes)
    calls = []

    async def fetch(url):
        calls.append(url)
        return queue.pop(0)
    fetch.calls = calls
    return fetch


def make(tmp_path, now=NOW, **fetchers):
    waits = []

    async def sleep(s):
        waits.append(s)
    r = Reader(tmp_path / "study", fetchers=fetchers, sleep=sleep, clock=lambda: 0.0, now=lambda: now)
    return r, waits


def run(coro):
    return asyncio.run(coro)


# ---- judging ------------------------------------------------------------

@pytest.mark.parametrize("f, expected", [
    (Fetched(status_code=200, text=GOOD), "ok"),
    (Fetched(status_code=403), "blocked"),
    (Fetched(status_code=429), "blocked"),
    (Fetched(status_code=404), "not_found"),
    (Fetched(status_code=200, text="Loading…"), "too_short"),
    (Fetched(status_code=200, text="Access denied. Please verify you are human."), "blocked"),
    (Fetched(status_code=200, text="", title="Client Challenge"), "blocked"),
    (Fetched(status_code=200, text=GOOD, title="Just a moment..."), "blocked"),
    (Fetched(robots_disallowed=True, error="robots.txt"), "not_allowed"),
    (Fetched(timed_out=True, error="timeout"), "timeout"),
    (Fetched(error="DNS failure"), "error"),
])
def test_judge(f, expected):
    assert judge(f) == expected


def test_pdf_links():
    assert looks_like_pdf("https://bis.gov.in/notice.PDF")
    assert looks_like_pdf("https://x.com/a.pdf?download=1")
    assert not looks_like_pdf("https://x.com/pdf-guide")


# ---- reading ------------------------------------------------------------

def test_good_page_is_saved(tmp_path):
    r, _ = make(tmp_path, crawl4ai=fake(Fetched(status_code=200, text=GOOD, title=" BIS ")))
    rec = run(r.read("https://bis.gov.in/a"))
    assert rec.status == "ok" and rec.method == "crawl4ai" and rec.title == "BIS"
    assert rec.text(tmp_path / "study") == GOOD
    assert rec.text_file.startswith("cache/pages/")
    assert (tmp_path / "study" / "cache" / "pages" / "pages.jsonl").exists()


def test_blocked_page_tries_the_browser(tmp_path):
    r, _ = make(tmp_path,
                crawl4ai=fake(Fetched(status_code=403)),
                crawl4ai_browser=fake(Fetched(status_code=200, text=GOOD)))
    rec = run(r.read("https://shop.example.com/cams"))
    assert rec.method == "crawl4ai_browser"
    assert rec.tried == ["crawl4ai: blocked (403)", "crawl4ai_browser: ok (200)"]


def test_empty_shell_page_tries_the_browser(tmp_path):
    r, _ = make(tmp_path,
                crawl4ai=fake(Fetched(status_code=200, text="Loading…")),
                crawl4ai_browser=fake(Fetched(status_code=200, text=GOOD)))
    assert run(r.read("https://shop.example.com/cams")).status == "ok"


def test_pdf_link_goes_straight_to_pdf_reader(tmp_path):
    crawl = fake()
    r, _ = make(tmp_path, pdf=fake(Fetched(status_code=200, text=GOOD)), crawl4ai=crawl)
    rec = run(r.read("https://bis.gov.in/notice.pdf"))
    assert rec.method == "pdf" and crawl.calls == []


def test_link_that_turns_out_to_be_pdf(tmp_path):
    r, _ = make(tmp_path,
                crawl4ai=fake(Fetched(status_code=200, content_type="application/pdf")),
                pdf=fake(Fetched(status_code=200, text=GOOD)))
    rec = run(r.read("https://bis.gov.in/download?id=7"))
    assert rec.method == "pdf"
    assert rec.tried[0] == "crawl4ai: is a PDF"


def test_robots_refusal_is_respected(tmp_path):
    browser = fake()
    r, _ = make(tmp_path, crawl4ai=fake(Fetched(robots_disallowed=True, error="robots.txt")),
                crawl4ai_browser=browser)
    rec = run(r.read("https://private.example.com/x"))
    assert rec.status == "not_allowed" and browser.calls == []


def test_missing_page_stops(tmp_path):
    browser = fake()
    r, _ = make(tmp_path, crawl4ai=fake(Fetched(status_code=404)), crawl4ai_browser=browser)
    assert run(r.read("https://gone.example.com/x")).status == "not_found"
    assert browser.calls == []


def test_everything_fails_is_logged_with_what_was_tried(tmp_path):
    r, _ = make(tmp_path, crawl4ai=fake(Fetched(status_code=403)),
                crawl4ai_browser=fake(Fetched(timed_out=True, error="timeout")))
    rec = run(r.read("https://hard.example.com/x"))
    assert rec.status == "timeout" and rec.text_file is None
    assert rec.tried == ["crawl4ai: blocked (403)", "crawl4ai_browser: timeout"]


def test_recent_page_is_reused(tmp_path):
    crawl = fake(Fetched(status_code=200, text=GOOD))
    r, _ = make(tmp_path, crawl4ai=crawl)
    run(r.read("https://bis.gov.in/a"))
    again = run(r.read("https://bis.gov.in/a"))
    assert again.reused and len(crawl.calls) == 1


def test_old_page_is_read_again(tmp_path):
    r, _ = make(tmp_path, crawl4ai=fake(Fetched(status_code=200, text=GOOD)))
    run(r.read("https://bis.gov.in/a"))
    later, _ = make(tmp_path, now=NOW + timedelta(days=8),
                    crawl4ai=fake(Fetched(status_code=200, text=GOOD + " updated")))
    rec = run(later.read("https://bis.gov.in/a"))
    assert not rec.reused and rec.text(tmp_path / "study").endswith("updated")


def test_same_site_is_not_hammered(tmp_path):
    r, waits = make(tmp_path, crawl4ai=fake(*[Fetched(status_code=200, text=GOOD)] * 3))
    run(r.read_many(["https://bis.gov.in/a", "https://bis.gov.in/b", "https://other.org/c"]))
    assert waits == [3.0]           # one pause: second bis.gov.in page; other.org needs none


def test_repeated_links_read_once(tmp_path):
    crawl = fake(Fetched(status_code=200, text=GOOD))
    r, _ = make(tmp_path, crawl4ai=crawl)
    out = run(r.read_many(["https://bis.gov.in/a", "https://bis.gov.in/a"]))
    assert len(out) == 1 and len(crawl.calls) == 1