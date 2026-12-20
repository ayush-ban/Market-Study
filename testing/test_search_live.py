"""
Live test: runs a real search through ddgs.
Skipped in a normal run. Run on purpose with:  python -m pytest -m live -s
"""

import pytest

from pipeline.config import ROOT
from pipeline.research.search import Searcher, is_blocked

pytestmark = pytest.mark.live


def test_live_search_india():
    log = ROOT / "studies" / "_live_test" / "cache" / "searches.jsonl"
    s = Searcher.from_settings(log_file=log)
    out = s.search("BIS registration IP camera India", country="India")
    print(f"\nTried: {out.tried}  (blocked sites removed: {out.removed_blocked})")
    for r in out.results:
        print(f"  {r.rank:>2}. {r.domain:<30} {r.title[:70]}")
    print(f"Saved to {log}")
    assert out.provider_used == "ddgs"
    assert len(out.results) >= 3
    assert not any(is_blocked(r.url, s.settings.blocked_sources) for r in out.results)