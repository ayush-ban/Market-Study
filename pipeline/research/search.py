"""
The Search stage: turn a question into a list of links.

    searcher = Searcher.from_settings()
    outcome = searcher.search("BIS certification IP camera India", country="India")
    for r in outcome.results:
        print(r.rank, r.url, r.title)
    outcome.tried      # what was tried, for "not found" records (rule 5)

Search tools are tried in the order set in study_defaults.yaml
(research.search_fallback). Only ddgs is set up so far; Tavily, Exa and
Linkup are added when their keys are set up, and are skipped until then.

Every result passes through the blocked-sites list (social media and forums)
and duplicates are removed before anything is returned.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Callable, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import BaseModel, Field

from pipeline.config import StudyDefaults, load_defaults

# A provider takes (query, region, max_results) and returns a list of
# {"url": ..., "title": ..., "snippet": ...}. It raises SearchBlocked when the
# service refuses or limits us, and returns [] when it simply found nothing.
Provider = Callable[[str, str, int], list[dict]]

RETRY_WAITS = [10, 30]                  # seconds, when a search tool limits us
TRACKING_PARAMS = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
                   "gclid", "fbclid", "ref", "ref_", "srsltid"}


class SearchBlocked(Exception):
    """The search tool refused or rate-limited the request."""


class SearchResult(BaseModel):
    url: str
    title: str = ""
    snippet: str = ""
    rank: int = Field(ge=1)
    provider: str
    query: str
    found_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def domain(self) -> str:
        return host_of(self.url)


class SearchOutcome(BaseModel):
    query: str
    region: str
    results: list[SearchResult] = []
    provider_used: Optional[str] = None
    tried: list[str] = []
    removed_blocked: int = 0


# ------------------------------------------------------------ url helpers
def host_of(url: str) -> str:
    host = urlsplit(url).hostname or ""
    return host.removeprefix("www.").lower()


def is_blocked(url: str, blocked: list[str]) -> bool:
    host = host_of(url)
    return any(host == d or host.endswith("." + d) for d in blocked)


def clean_url(url: str) -> Optional[str]:
    """Drop tracking parameters and #fragments; refuse anything not http(s)."""
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return None
    query = urlencode([(k, v) for k, v in parse_qsl(parts.query) if k.lower() not in TRACKING_PARAMS])
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme, parts.netloc.lower(), path, query, ""))


# -------------------------------------------------------------- providers
def ddgs_provider(query: str, region: str, max_results: int) -> list[dict]:
    from ddgs import DDGS
    from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

    try:
        rows = DDGS(timeout=10).text(query, region=region, safesearch="moderate",
                                     max_results=max_results, backend="auto")
    except (RatelimitException, TimeoutException) as e:
        raise SearchBlocked(str(e)) from e
    except DDGSException as e:
        if "no results" in str(e).lower():
            return []
        raise SearchBlocked(str(e)) from e
    return [{"url": r.get("href", ""), "title": r.get("title", ""), "snippet": r.get("body", "")} for r in rows]


PROVIDERS: dict[str, Provider] = {"ddgs": ddgs_provider}


# --------------------------------------------------------------- searcher
class Searcher:
    def __init__(self, settings: StudyDefaults,
                 providers: Optional[dict[str, Provider]] = None,
                 sleep: Callable[[float], None] = time.sleep):
        self.settings = settings
        self.providers = PROVIDERS if providers is None else providers
        self.sleep = sleep
        self._last_call: dict[str, float] = {}

    @classmethod
    def from_settings(cls, **kw) -> "Searcher":
        return cls(load_defaults(), **kw)

    def region_for(self, country: Optional[str]) -> str:
        if not country:
            return "wt-wt"
        official = self.settings.find_country(country)
        return self.settings.countries[official].search_region if official else "wt-wt"

    def _polite_pause(self, name: str):
        gap = self.settings.research.search_pause_seconds
        last = self._last_call.get(name)
        if last is not None:
            wait = gap - (time.monotonic() - last)
            if wait > 0:
                self.sleep(wait)
        self._last_call[name] = time.monotonic()

    def search(self, query: str, country: Optional[str] = None,
               max_results: Optional[int] = None) -> SearchOutcome:
        region = self.region_for(country)
        n = max_results or self.settings.research.search_results_per_query
        blocked = self.settings.blocked_sources
        outcome = SearchOutcome(query=query, region=region)

        for name in self.settings.research.search_fallback:
            provider = self.providers.get(name)
            if provider is None:
                outcome.tried.append(f"{name}: not set up yet")
                continue

            rows = None
            for attempt in range(len(RETRY_WAITS) + 1):
                self._polite_pause(name)
                try:
                    rows = provider(query, region, n)
                    break
                except SearchBlocked as e:
                    if attempt < len(RETRY_WAITS):
                        self.sleep(RETRY_WAITS[attempt])
                        continue
                    outcome.tried.append(f"{name}: blocked ({e})")
            if rows is None:
                continue

            seen, kept = set(), []
            for row in rows:
                url = clean_url(row.get("url", ""))
                if not url or url in seen:
                    continue
                seen.add(url)
                if is_blocked(url, blocked):
                    outcome.removed_blocked += 1
                    continue
                kept.append(SearchResult(url=url, title=row.get("title", "").strip(),
                                         snippet=row.get("snippet", "").strip(),
                                         rank=len(kept) + 1, provider=name, query=query))

            if kept:
                outcome.results, outcome.provider_used = kept, name
                outcome.tried.append(f"{name}: {len(kept)} results")
                return outcome
            outcome.tried.append(f"{name}: no usable results")

        return outcome