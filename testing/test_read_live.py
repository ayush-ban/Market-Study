"""
Live test: searches, then reads the top results with Crawl4AI.
Skipped in a normal run. Run on purpose with:  python -m pytest -m live -s testing\\test_read_live.py
Saved pages go to studies/_live_test/cache/pages/ so you can open and look at them.
"""

import pytest

from pipeline.config import ROOT
from pipeline.research.read import read_pages
from pipeline.research.search import Searcher

pytestmark = pytest.mark.live


def test_live_search_then_read():
    study = ROOT / "studies" / "_live_test"
    searcher = Searcher.from_settings(log_file=study / "cache" / "searches.jsonl")
    found = searcher.search("BIS registration IP camera India", country="India")
    urls = [r.url for r in found.results[:4]]
    pages = read_pages(urls, study)

    print()
    for p in pages:
        print(f"  {p.status:<11} {p.method or '-':<17} {p.chars:>7} chars  {p.url}")
        print(f"              tried: {p.tried}")
    ok = [p for p in pages if p.status == "ok"]
    if ok:
        print(f"\nFirst 300 characters of {ok[0].url}:\n{ok[0].text(study)[:300]}")
    assert len(ok) >= 2