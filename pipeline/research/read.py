"""
The Read stage: open each link and save the page's text.

    pages = read_pages(["https://www.bis.gov.in/...", ...], study_dir)
    for p in pages:
        print(p.status, p.method, p.url, p.text_file)

Every page that is read is saved as plain text (markdown) in
studies/<study>/cache/pages/, with one line per attempt in pages.jsonl
(link, final link, status, method, date). The Think stage reads these files,
and the rule 6 check confirms each quote is really in the saved text.

Methods are tried in order until one gives usable text:
    pdf              links that are PDFs: download, then PyMuPDF pulls the text
    crawl4ai         Crawl4AI without a browser: fast, fine for most pages
    crawl4ai_browser Crawl4AI with Chromium: for pages that build content with JavaScript
(Jina Reader, Tavily Extract, Exa contents, OCR and the Wayback Machine are
added later, from the same list in study_defaults.yaml.)

Politeness: robots.txt is respected (a page the site disallows is not read by
any method), and the same site is never hit more than once every few seconds.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Awaitable, Callable, Literal, Optional

from pydantic import BaseModel

from pipeline.research.search import host_of

os.environ.setdefault("CRAWL4AI_NO_CLOUD_NOTICE", "1")     # no advert banner in the output

USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/140.0 Safari/537.36 MarketStudyPipeline/1.0")
MIN_CHARS = 300                # less than this is treated as an empty shell page
SAME_SITE_GAP = 3.0            # seconds between requests to one site
MAX_AGE_DAYS = 7               # a page read more recently than this is reused

BLOCK_PHRASES = ("access denied", "verify you are human", "are you a robot", "captcha",
                 "enable javascript and cookies", "request blocked", "attention required",
                 "unusual traffic")

BLOCK_TITLES = ("client challenge", "just a moment", "attention required", "access denied",
                "security check", "are you a robot", "bot verification", "captcha")

Status = Literal["ok", "blocked", "not_allowed", "not_found", "timeout", "too_short", "error"]


@dataclass
class Fetched:
    """What one method got back from one link."""
    status_code: Optional[int] = None
    text: str = ""
    title: str = ""
    final_url: Optional[str] = None
    content_type: str = ""
    error: str = ""
    robots_disallowed: bool = False
    timed_out: bool = False


Fetcher = Callable[[str], Awaitable[Fetched]]


class PageRecord(BaseModel):
    url: str
    final_url: Optional[str] = None
    status: Status
    method: Optional[str] = None
    http_status: Optional[int] = None
    title: str = ""
    chars: int = 0
    text_file: Optional[str] = None       # relative to the study folder
    fetched_at: datetime
    tried: list[str] = []
    reused: bool = False

    def text(self, study_dir: Path) -> str:
        return (study_dir / self.text_file).read_text(encoding="utf-8") if self.text_file else ""


# ------------------------------------------------------------- judging
def judge(f: Fetched) -> Status:
    if f.robots_disallowed:
        return "not_allowed"
    if f.timed_out:
        return "timeout"
    if f.status_code in (404, 410):
        return "not_found"
    if f.status_code in (401, 403, 429, 451, 503):
        return "blocked"
    if any(t in f.title.lower() for t in BLOCK_TITLES):
        return "blocked"              # bot-check pages often answer 200 OK with no content
    if f.error and not f.text:
        return "error"
    if f.status_code and f.status_code >= 400:
        return "error"
    text = f.text.strip()
    if len(text) < MIN_CHARS:
        low = text.lower()
        return "blocked" if any(p in low for p in BLOCK_PHRASES) else "too_short"
    if len(text) < 3000 and sum(p in text.lower() for p in BLOCK_PHRASES) >= 2:
        return "blocked"
    return "ok"


def looks_like_pdf(url: str) -> bool:
    return bool(re.search(r"\.pdf($|[?#])", url, re.I))


def page_key(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


# ------------------------------------------------------------- fetchers
async def fetch_pdf(url: str) -> Fetched:
    import httpx
    import pymupdf

    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=45,
                                     headers={"User-Agent": USER_AGENT}) as client:
            r = await client.get(url)
    except httpx.TimeoutException:
        return Fetched(timed_out=True, error="timeout")
    except httpx.HTTPError as e:
        return Fetched(error=str(e))

    ctype = r.headers.get("content-type", "")
    if r.status_code >= 400:
        return Fetched(status_code=r.status_code, final_url=str(r.url), content_type=ctype)
    if "pdf" not in ctype and not r.content.startswith(b"%PDF"):
        return Fetched(status_code=r.status_code, final_url=str(r.url), content_type=ctype,
                       error="link is not a PDF")
    try:
        doc = pymupdf.open(stream=r.content, filetype="pdf")
        pages = [f"\n\n--- page {i + 1} ---\n\n{p.get_text()}" for i, p in enumerate(doc)]
        title = (doc.metadata or {}).get("title", "") or ""
    except Exception as e:  # damaged PDF
        return Fetched(status_code=r.status_code, error=f"could not open PDF: {e}")
    return Fetched(status_code=r.status_code, text="".join(pages).strip(), title=title,
                   final_url=str(r.url), content_type=ctype)


def _from_crawl_result(res) -> Fetched:
    err = (res.error_message or "")
    low = err.lower()
    md = res.markdown
    text = getattr(md, "raw_markdown", None) or (str(md) if md else "")
    return Fetched(
        status_code=res.status_code,
        text=text if res.success else "",
        title=(res.metadata or {}).get("title", "") or "",
        final_url=res.redirected_url or res.url,
        content_type=(res.response_headers or {}).get("content-type", ""),
        error="" if res.success else err,
        robots_disallowed="robots" in low,
        timed_out="timeout" in low or "timed out" in low,
    )


class CrawlFetchers:
    """Opens Crawl4AI once (with and without a browser) and reuses it for every link."""

    def __init__(self):
        self.http = None
        self.browser = None

    async def _http_crawler(self):
        if self.http is None:
            from crawl4ai import AsyncWebCrawler, HTTPCrawlerConfig
            from crawl4ai.async_crawler_strategy import AsyncHTTPCrawlerStrategy
            strategy = AsyncHTTPCrawlerStrategy(
                browser_config=HTTPCrawlerConfig(headers={"User-Agent": USER_AGENT}))
            self.http = AsyncWebCrawler(crawler_strategy=strategy)
            await self.http.start()
        return self.http

    async def _browser_crawler(self):
        if self.browser is None:
            from crawl4ai import AsyncWebCrawler, BrowserConfig
            self.browser = AsyncWebCrawler(config=BrowserConfig(
                headless=True, verbose=False, user_agent=USER_AGENT))
            await self.browser.start()
        return self.browser

    def _run_config(self, browser: bool):
        from crawl4ai import CacheMode, CrawlerRunConfig
        return CrawlerRunConfig(
            cache_mode=CacheMode.BYPASS, check_robots_txt=True, verbose=False,
            page_timeout=45000, excluded_tags=["nav", "footer", "script", "style"],
            **({"wait_until": "domcontentloaded", "delay_before_return_html": 2.0,
                "remove_consent_popups": True} if browser else {}),
        )

    async def crawl4ai(self, url: str) -> Fetched:
        try:
            res = await (await self._http_crawler()).arun(url, config=self._run_config(False))
        except Exception as e:
            return Fetched(error=str(e))
        return _from_crawl_result(res)

    async def crawl4ai_browser(self, url: str) -> Fetched:
        try:
            res = await (await self._browser_crawler()).arun(url, config=self._run_config(True))
        except Exception as e:
            return Fetched(error=str(e))
        return _from_crawl_result(res)

    async def close(self):
        for c in (self.http, self.browser):
            if c is not None:
                await c.close()


# -------------------------------------------------------------- reader
@dataclass
class Reader:
    study_dir: Path
    fetchers: dict[str, Fetcher]
    order: list[str] = field(default_factory=lambda: ["pdf", "crawl4ai", "crawl4ai_browser"])
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    clock: Callable[[], float] = time.monotonic
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)
    max_age_days: int = MAX_AGE_DAYS

    def __post_init__(self):
        self.pages_dir = self.study_dir / "cache" / "pages"
        self.pages_dir.mkdir(parents=True, exist_ok=True)
        self.index = self.pages_dir / "pages.jsonl"
        self._last_hit: dict[str, float] = {}

    # ------------------------------------------------------------ cache
    def _recent_ok(self, url: str) -> Optional[PageRecord]:
        if not self.index.exists():
            return None
        found = None
        for line in self.index.read_text(encoding="utf-8").splitlines():
            rec = PageRecord.model_validate_json(line)
            if rec.url == url and rec.status == "ok":
                found = rec
        if found and self.now() - found.fetched_at <= timedelta(days=self.max_age_days):
            if (self.study_dir / found.text_file).exists():
                return found
        return None

    def _log(self, rec: PageRecord):
        with self.index.open("a", encoding="utf-8") as f:
            f.write(rec.model_dump_json() + "\n")

    async def _polite(self, url: str):
        host = host_of(url)
        last = self._last_hit.get(host)
        if last is not None:
            wait = SAME_SITE_GAP - (self.clock() - last)
            if wait > 0:
                await self.sleep(wait)
        self._last_hit[host] = self.clock()

    # ------------------------------------------------------------- read
    async def read(self, url: str) -> PageRecord:
        cached = self._recent_ok(url)
        if cached:
            return cached.model_copy(update={"reused": True})

        methods = [m for m in self.order if m in self.fetchers]
        if not looks_like_pdf(url):
            methods = [m for m in methods if m != "pdf"]

        tried, last = [], None
        for name in methods:
            await self._polite(url)
            f = await self.fetchers[name](url)
            status = judge(f)

            # a link that turned out to be a PDF goes to the PDF reader
            if name != "pdf" and "pdf" in f.content_type.lower() and "pdf" in self.fetchers \
                    and "pdf" not in [t.split(":")[0] for t in tried]:
                tried.append(f"{name}: is a PDF")
                await self._polite(url)
                f, name = await self.fetchers["pdf"](url), "pdf"
                status = judge(f)

            tried.append(f"{name}: {status}" + (f" ({f.status_code})" if f.status_code else ""))
            last = (name, f, status)

            if status == "ok":
                key = page_key(url)
                path = self.pages_dir / f"{key}.md"
                path.write_text(f.text, encoding="utf-8")
                rec = PageRecord(url=url, final_url=f.final_url, status="ok", method=name,
                                 http_status=f.status_code, title=f.title.strip(),
                                 chars=len(f.text), text_file=str(path.relative_to(self.study_dir).as_posix()),
                                 fetched_at=self.now(), tried=tried)
                self._log(rec)
                return rec
            if status in ("not_allowed", "not_found"):
                break                         # the site said no, or the page is gone

        name, f, status = last if last else (None, Fetched(), "error")
        rec = PageRecord(url=url, final_url=f.final_url, status=status, method=name,
                         http_status=f.status_code, title=f.title.strip(),
                         fetched_at=self.now(), tried=tried or ["no method available"])
        self._log(rec)
        return rec

    async def read_many(self, urls: list[str]) -> list[PageRecord]:
        return [await self.read(u) for u in dict.fromkeys(urls)]   # in order, no repeats


def read_pages(urls: list[str], study_dir: Path) -> list[PageRecord]:
    """Read a list of links with the real fetchers (Crawl4AI + PDF)."""
    async def run():
        crawl = CrawlFetchers()
        try:
            reader = Reader(study_dir, fetchers={"pdf": fetch_pdf, "crawl4ai": crawl.crawl4ai,
                                                 "crawl4ai_browser": crawl.crawl4ai_browser})
            return await reader.read_many(urls)
        finally:
            await crawl.close()
    return asyncio.run(run())