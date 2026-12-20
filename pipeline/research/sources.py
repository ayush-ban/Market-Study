"""
How much a source counts: official sources are ranked first and read first.

A source is official when its domain is on the country's trusted list in
study_defaults.yaml, or is a government domain (.gov, .gov.in, .nic.in, .go.jp…).
"""

from __future__ import annotations

from typing import Optional

from pipeline.config import StudyDefaults
from pipeline.research.search import SearchResult, host_of

GOVERNMENT_ENDINGS = (".gov", ".gov.in", ".nic.in", ".go.jp", ".gov.uk", ".gc.ca",
                      ".gov.au", ".europa.eu", ".mil")


def is_official(url: str, settings: StudyDefaults, country: Optional[str] = None) -> bool:
    host = host_of(url)
    if any(host == e.lstrip(".") or host.endswith(e) for e in GOVERNMENT_ENDINGS):
        return True
    lists = settings.trusted_sources
    domains = lists.get(country, []) if country else [d for v in lists.values() for d in v]
    return any(host == d or host.endswith("." + d) for d in domains)


def rank(results: list[SearchResult], settings: StudyDefaults,
         country: Optional[str] = None) -> list[SearchResult]:
    """Official sources first; otherwise keep the search engine's order."""
    return sorted(results, key=lambda r: (not is_official(r.url, settings, country), r.rank))