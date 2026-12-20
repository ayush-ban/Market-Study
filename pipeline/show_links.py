"""
Show every link a study has found and visited.

    python -m pipeline.show_links ip-camera-india
    python -m pipeline.show_links _live_test

For each search: the question, the tools tried, and every link returned, with
what happened when it was read (ok, blocked, not read yet…).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pipeline.config import ROOT
from pipeline.research.read import PageRecord
from pipeline.research.search import load_searches


def read_status(pages_file: Path) -> dict[str, PageRecord]:
    """Latest read attempt per link."""
    latest: dict[str, PageRecord] = {}
    if pages_file.exists():
        for line in pages_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = PageRecord.model_validate_json(line)
                latest[rec.url] = rec
    return latest


def main(argv: list[str] | None = None, studies_dir: Path = ROOT / "studies") -> int:
    p = argparse.ArgumentParser(prog="python -m pipeline.show_links")
    p.add_argument("study", help="study folder name, e.g. ip-camera-india")
    a = p.parse_args(argv)

    cache = studies_dir / a.study / "cache"
    searches = load_searches(cache / "searches.jsonl")
    pages = read_status(cache / "pages" / "pages.jsonl")
    if not searches and not pages:
        print(f"No searches or pages saved yet in {cache}")
        return 1

    shown = set()
    for i, s in enumerate(searches, 1):
        where = f" [{s.country}]" if s.country else ""
        print(f"\nSearch {i}: {s.query}{where}  ({s.searched_at:%d %b %Y %H:%M} UTC)")
        print(f"  tried: {', '.join(s.tried)}")
        for r in s.results:
            rec = pages.get(r.url)
            status = f"{rec.status} via {rec.method}" if rec else "not read"
            print(f"  {r.rank:>2}. [{status:<22}] {r.url}")
            print(f"      {r.title[:90]}")
            shown.add(r.url)

    others = [rec for url, rec in pages.items() if url not in shown]
    if others:
        print("\nPages read that did not come from a saved search:")
        for rec in others:
            print(f"  [{rec.status} via {rec.method}] {rec.url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())