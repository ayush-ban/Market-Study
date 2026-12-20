"""
The Search stage: turn a question into a list of links.

    searcher = Searcher.from_settings()
    outcome = searcher.search("BIS certification IP camera India", country="India")
    for r in outcome.results:
        print(r.rank, r.url, r.title)
    outcome.tried      # what was tried, for "not found" records (rule 5)

With log_file set (e.g. studies/<study>/cache/searches.jsonl), every search is
saved as one line: the question, country, region, tools tried, and every link
returned with its rank, title, snippet and which tool found it.

Search tools are tried in the order set in study_defaults.yaml
(research.search_fallback). Only ddgs is set up so far; Tavily, Exa and
Linkup are added when their keys are set up, and are skipped until then.

Every result passes through the blocked-sites list (social media and forums)
and duplicates are removed before anything is returned.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import BaseModel, Field

from pipeline.config import StudyDefaults, load_defaults

# A provider takes (query, region, max_results) and returns a list of
# {"url": ..., "title": ..., "snippet": ...}. It raises SearchBlocked when the
# service refuses or limits us, and returns [] when it simply found nothing.
Provider = Callable[[str, str, int], list[dict]]

RETRY_WAITS = [10, 30]                  # seconds, when a search tool limits us
REUSE_DAYS = 7                          # a successful search this recent is reused, not repeated
AD_HOSTS = ("doubleclick.net", "googleadservices.com", "googlesyndication.com", "adservice.google.com")
EMPTY_RETRY_WAIT = 5                    # seconds, before asking again after an empty answer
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
    country: Optional[str] = None
    region: str
    searched_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    results: list[SearchResult] = []
    provider_used: Optional[str] = None
    tried: list[str] = []
    removed_blocked: int = 0
    removed_ads: int = 0
    reused: bool = False


# ------------------------------------------------------------ url helpers
def host_of(url: str) -> str:
    host = urlsplit(url).hostname or ""
    return host.removeprefix("www.").lower()


def is_blocked(url: str, blocked: list[str]) -> bool:
    host = host_of(url)
    return any(host == d or host.endswith("." + d) for d in blocked)


def is_ad(url: str) -> bool:
    """Paid adverts that search engines mix into results."""
    parts = urlsplit(url)
    host = host_of(url)
    if any(host == h or host.endswith("." + h) for h in AD_HOSTS):
        return True
    if host.endswith("bing.com") and parts.path.startswith("/aclick"):
        return True
    if host.endswith("duckduckgo.com") and parts.path.startswith("/y.js"):
        return True
    return False


def clean_url(url: str) -> Optional[str]:
    """Drop tracking parameters and #fragments; refuse anything not http(s)."""
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return None
    query = urlencode([(k, v) for k, v in parse_qsl(parts.query) if k.lower() not in TRACKING_PARAMS])
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme, parts.netloc.lower(), path, query, ""))


# -------------------------------------------------------------- providers
def make_ddgs_provider(engines: list[str], pause: float = 5,
                       sleep: Callable[[float], None] = time.sleep) -> Provider:
    """
    ddgs, trying each group of engines in turn when one comes back empty
    (a free search engine that is throttling us often answers with nothing).
    """
    def provider(query: str, region: str, max_results: int) -> list[dict]:
        from ddgs import DDGS
        from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

        blocked = None
        for i, engine in enumerate(engines):
            if i:
                sleep(pause)
            try:
                rows = DDGS(timeout=10).text(query, region=region, safesearch="moderate",
                                             max_results=max_results, backend=engine)
            except (RatelimitException, TimeoutException) as e:
                blocked = e
                continue
            except DDGSException as e:
                if "no results" not in str(e).lower():
                    blocked = e
                continue
            if rows:
                return [{"url": r.get("href", ""), "title": r.get("title", ""),
                         "snippet": r.get("body", "")} for r in rows]
        if blocked:
            raise SearchBlocked(str(blocked))
        return []
    return provider


# --------------------------------------------------------------- searcher
class Searcher:
    def __init__(self, settings: StudyDefaults,
                 providers: Optional[dict[str, Provider]] = None,
                 sleep: Callable[[float], None] = time.sleep,
                 log_file: Optional[Path] = None,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                 reuse_days: int = REUSE_DAYS):
        self.settings = settings
        self.now, self.reuse_days = now, reuse_days
        self.log_file = Path(log_file) if log_file else None
        self.providers = providers if providers is not None else {
            "ddgs": make_ddgs_provider(settings.research.ddgs_engines,
                                       settings.research.search_pause_seconds, sleep)}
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

    def _log(self, outcome: SearchOutcome) -> SearchOutcome:
        if self.log_file:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            with self.log_file.open("a", encoding="utf-8") as f:
                f.write(outcome.model_dump_json() + "\n")
        return outcome

    def _recent(self, query: str, country: Optional[str]) -> Optional[SearchOutcome]:
        """The latest successful saved search for the same question and country."""
        if not self.log_file or self.reuse_days <= 0:
            return None
        cutoff = self.now() - timedelta(days=self.reuse_days)
        best = None
        for o in load_searches(self.log_file):
            if o.query == query and o.country == country and o.results and not o.reused \
                    and o.searched_at >= cutoff:
                best = o
        return best

    def search(self, query: str, country: Optional[str] = None,
               max_results: Optional[int] = None) -> SearchOutcome:
        saved = self._recent(query, country)
        if saved:
            return saved.model_copy(update={
                "reused": True,
                "tried": [f"reused saved search from {saved.searched_at:%d %b %H:%M} UTC"]})
        return self._log(self._search(query, country, max_results))

    def _search(self, query: str, country: Optional[str] = None,
                max_results: Optional[int] = None) -> SearchOutcome:
        region = self.region_for(country)
        n = max_results or self.settings.research.search_results_per_query
        blocked = self.settings.blocked_sources
        outcome = SearchOutcome(query=query, country=country, region=region)

        for name in self.settings.research.search_fallback:
            provider = self.providers.get(name)
            if provider is None:
                outcome.tried.append(f"{name}: not set up yet")
                continue

            rows = None
            empty_retry_used = False
            attempt = 0
            while attempt <= len(RETRY_WAITS):
                self._polite_pause(name)
                try:
                    rows = provider(query, region, n)
                except SearchBlocked as e:
                    if attempt < len(RETRY_WAITS):
                        self.sleep(RETRY_WAITS[attempt])
                        attempt += 1
                        continue
                    outcome.tried.append(f"{name}: blocked ({e})")
                    break
                if not rows and not empty_retry_used:
                    # free search tools sometimes return nothing for a moment; ask once more
                    empty_retry_used = True
                    self.sleep(EMPTY_RETRY_WAIT)
                    continue
                break
            if rows is None:
                continue

            seen, kept = set(), []
            for row in rows:
                url = clean_url(row.get("url", ""))
                if not url or url in seen:
                    continue
                seen.add(url)
                if is_ad(url):
                    outcome.removed_ads += 1
                    continue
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


def load_searches(log_file: Path) -> list[SearchOutcome]:
    """Read back every saved search, oldest first."""
    if not Path(log_file).exists():
        return []
    return [SearchOutcome.model_validate_json(line)
            for line in Path(log_file).read_text(encoding="utf-8").splitlines() if line.strip()]