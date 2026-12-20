"""
Step 0, Part B: research drafts of the open sub-steps.

    python -m pipeline.stages.step0_research ip-camera-india
    python -m pipeline.stages.step0_research ip-camera-india --only 0.2 0.3 --redo
    python -m pipeline.stages.step0_research ip-camera-india --no-review

For each sub-step in prompts/step0_tasks.yaml (0.1 first; its definition is
given to every later sub-step so they stay in scope):
    Search  the sub-step's searches, once per country (recent searches are reused)
    Read    the top results, official sources first
    Think   one Gemini "extract" call: every point must cite a page and an exact quote
Then the checks (framework rule: a failed check is retried with the reasons,
up to 2 times, then it comes to you):
    Python  quotes really on the page (rule 6); tier bands in order, no overlap
    Review  one Gemini "review" call over the whole draft, checking each point
            against its quote
    Retry   sub-steps with high-severity problems go back to Gemini with the
            reasons and the same pages (no new searching or reading)

Writes, in studies/<study>/step0/:
    drafts/<sub-step>.json   Gemini's latest answer, the pages it was given, retries
    definition.json          updated draft definition, with evidence for every point
    review.json              the problems still open after the retries
    summary.md               what was drafted, what is verified, what you must confirm

Finished sub-steps are kept, so if a daily Gemini limit stops the run,
running the same command again continues where it stopped.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal, Optional

import yaml
from pydantic import BaseModel, Field, ValidationError

from pipeline.checks.quotes import check_quote
from pipeline.config import ROOT, StudyDefaults
from pipeline.llm.gemini import QuotaExhausted
from pipeline.research.read import PageRecord
from pipeline.research.sources import is_official, rank
from pipeline.stages.step0_models import (
    SUB_STEPS, Evidence, FilledBy, MarketLevel, NameSpelling, ProductType, Segment,
    StudyDefinition, Tier,
)

PROMPTS_DIR = ROOT / "prompts"
PAGES_PER_SEARCH = 3          # top results read from each search
MAX_PAGES = 6                 # pages given to Gemini per sub-step
MAX_CHARS_PER_PAGE = 8000     # text sent per page (quotes are still checked on the full page)
MAX_RETRIES = 2               # framework rule: then it comes to you
EMPTY_SEARCH_WAIT = 60        # seconds before searching once more when nothing was found
SEGMENTS = Literal["federal", "commercial", "consumer"]
TIER_ORDER = ["entry", "mid", "premium"]
FIGURES = re.compile(
    r"(₹|\brs\.?\s?\d|us\$|\$\s?\d|\binr\s?\d|\d+(\.\d+)?\s?(bn|billion|mn|million|crore|lakh)\b"
    r"|\d+(\.\d+)?\s?%|\bcagr\b)", re.IGNORECASE)


def cut_text(text: str, limit: int = MAX_CHARS_PER_PAGE) -> str:
    """Shorten page text for Gemini at the end of a line, never mid-word, and say so."""
    if len(text) <= limit:
        return text
    cut = text.rfind("\n", 0, limit)
    if cut < limit // 2:
        cut = text.rfind(" ", 0, limit)
    return text[:cut].rstrip() + "\n(page text cut here)"


# ------------------------------------------------- shapes Gemini must answer in
class Cite(BaseModel):
    page: int = Field(description="page number from the list")
    quote: str = Field(description="exact sentence copied word for word from that page")


class CitedText(BaseModel):
    text: str
    sources: list[Cite]


class S01(BaseModel):
    description: CitedText
    counts: list[CitedText]
    does_not_count: list[CitedText]


class TypeDraft(BaseModel):
    name: str
    sub_types: list[str]
    segments: list[SEGMENTS] = Field(min_length=1, description="every segment that buys this type")
    sources: list[Cite]


class S02(BaseModel):
    types: list[TypeDraft]


class TierDraft(BaseModel):
    name: Literal["entry", "mid", "premium"]
    country: str
    currency: str = Field(description="3-letter code, e.g. INR")
    price_low: float
    price_high: float
    key_specs: str
    sources: list[Cite]


class S03(BaseModel):
    tiers: list[TierDraft]


class RegionDraft(BaseModel):
    name: str
    kind: Literal["state", "zone", "city"]


class PlaceDraft(BaseModel):
    country: str
    regions: list[RegionDraft]
    sources: list[Cite]


class S04(BaseModel):
    places: list[PlaceDraft]


class SegmentDraft(BaseModel):
    name: SEGMENTS
    includes: str
    sources: list[Cite]


class S05(BaseModel):
    segments: list[SegmentDraft]


class S08(BaseModel):
    in_scope: list[CitedText]
    out_of_scope: list[CitedText]


class NameDraft(BaseModel):
    kind: Literal["product", "brand"]
    standard: str = Field(description="the one spelling to use everywhere")
    variants: list[str] = Field(description="other spellings seen on the pages")
    sources: list[Cite]


class S09(BaseModel):
    names: list[NameDraft]


class S10(BaseModel):
    items: list[CitedText]


class LevelDraft(BaseModel):
    level: int = Field(ge=0, le=1)
    description: str
    sources: list[Cite]


class S11(BaseModel):
    levels: list[LevelDraft]


SCHEMAS: dict[str, type[BaseModel]] = {
    "0.1": S01, "0.2": S02, "0.3": S03, "0.4": S04, "0.5": S05,
    "0.8": S08, "0.9": S09, "0.10": S10, "0.11": S11,
}


class Issue(BaseModel):
    sub_step: str
    problem: str
    severity: Literal["high", "medium", "low"]
    found_by: Literal["python", "reviewer"] = "reviewer"


class Review(BaseModel):
    issues: list[Issue]


# ------------------------------------------------------------ python checks
def _by_currency(tiers: list[dict]) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for t in tiers:
        out.setdefault(t["currency"].upper(), {})[t["name"]] = t
    return out


def check_tiers(tiers: list[dict]) -> list[str]:
    """
    What Gemini must get right: each range runs low → high, and the tiers are in
    order (entry cheaper than mid, mid cheaper than premium). Overlaps and gaps
    between the source ranges are normal; Python sets the dividing prices.
    """
    problems = []
    for cur, tiers_ in _by_currency(tiers).items():
        present = [n for n in TIER_ORDER if n in tiers_]
        for n in present:
            if tiers_[n]["price_low"] >= tiers_[n]["price_high"]:
                problems.append(f"{n} range: the low price must be below the high price")
        for a, b in zip(present, present[1:]):
            mid_a = (tiers_[a]["price_low"] + tiers_[a]["price_high"]) / 2
            mid_b = (tiers_[b]["price_low"] + tiers_[b]["price_high"]) / 2
            if tiers_[a]["price_low"] >= tiers_[b]["price_low"] or mid_a >= mid_b:
                problems.append(f"{a} and {b} look swapped: {a} should be the cheaper tier ({cur})")
    return problems


def nice(x: float) -> float:
    """Round a dividing price to a figure people use."""
    step = 100 if x < 5000 else 500 if x < 50000 else 1000
    return round(x / step) * step


def tier_bands(tiers: list[dict]) -> dict[tuple[str, str], tuple[float, float]]:
    """
    Contiguous bands from the source ranges: one dividing price between each pair
    of tiers (the middle of where their ranges meet, overlap or leave a gap).
    Returns {(currency, tier): (low, high)}.
    """
    bands = {}
    for cur, tiers_ in _by_currency(tiers).items():
        present = [n for n in TIER_ORDER if n in tiers_]
        cuts = [nice((tiers_[a]["price_high"] + tiers_[b]["price_low"]) / 2)
                for a, b in zip(present, present[1:])]
        for i, n in enumerate(present):
            lo = tiers_[n]["price_low"] if i == 0 else cuts[i - 1]
            hi = tiers_[n]["price_high"] if i == len(present) - 1 else cuts[i]
            bands[(cur, n)] = (lo, hi)
    return bands


def researched_items(d: StudyDefinition, sub: str) -> list[Evidence]:
    return [e for e in d.evidence if e.sub_step == sub and e.note != "set by you at the gate"]


def python_issues(d: StudyDefinition, drafts: dict[str, dict]) -> list[Issue]:
    out = []
    for sub in drafts:
        if not researched_items(d, sub):
            out.append(Issue(sub_step=sub, severity="high", found_by="python",
                             problem="the answer has no items; give the items the pages support, "
                                     "each with a quote copied word for word"))
        if sub != "0.3":
            for item in dict.fromkeys(e.item for e in researched_items(d, sub)):
                if FIGURES.search(item):
                    out.append(Issue(sub_step=sub, severity="high", found_by="python",
                                     problem=f"'{item[:120]}' contains market figures (money, size, share "
                                             f"or growth); Step 0 defines the study, describe it without figures"))
        bad = [e for e in d.evidence if e.sub_step == sub and e.quote and not e.verified]
        for e in bad:
            out.append(Issue(sub_step=sub, severity="high", found_by="python",
                             problem=f"'{e.item}': {e.note}. Quote given: \"{e.quote[:150]}\". "
                                     f"Copy a sentence that is really on the page, word for word."))
    if "0.3" in drafts:
        for p in check_tiers(drafts["0.3"]["answer"]["tiers"]):
            out.append(Issue(sub_step="0.3", severity="high", found_by="python", problem=p))
    return out


# -------------------------------------------------------------- the runner
@dataclass
class Step0Research:
    study_dir: Path
    settings: StudyDefaults
    searcher: object                                   # Searcher
    read_fn: Callable[[list[str], Path], list[PageRecord]]
    gemini: object                                     # Gemini
    log: Callable[[str], None] = print
    sleep: Callable[[float], None] = time.sleep
    tasks: dict = field(default_factory=lambda: yaml.safe_load(
        (PROMPTS_DIR / "step0_tasks.yaml").read_text(encoding="utf-8")))
    system_template: str = field(default_factory=lambda:
        (PROMPTS_DIR / "step0_think.md").read_text(encoding="utf-8"))

    owner_notes: str = ""                              # your notes from a "revise" at the gate

    def __post_init__(self):
        self.step_dir = self.study_dir / "step0"
        self.drafts_dir = self.step_dir / "drafts"
        self.drafts_dir.mkdir(parents=True, exist_ok=True)
        self.definition = StudyDefinition.model_validate_json(
            (self.step_dir / "definition.json").read_text(encoding="utf-8"))
        if self.definition.status != "draft":
            raise ValueError(f"Step 0 is already {self.definition.status}; it can no longer be researched")
        self.countries = [c.name for c in self.definition.countries]
        self.fill = {"product": self.definition.product_name, "countries": ", ".join(self.countries)}
        self.system = self.system_template.format(**self.fill)

    # ------------------------------------------------------------- prompts
    def _context(self, drafts: dict) -> str:
        """0.1's definition, given to every later sub-step so it stays in scope."""
        if "0.1" not in drafts:
            return ""
        a = drafts["0.1"]["answer"]
        lines = [f"Product: {a['description']['text']}"]
        lines += [f"Counts: {x['text']}" for x in a["counts"]]
        lines += [f"Does NOT count (exclude from every answer): {x['text']}" for x in a["does_not_count"]]
        return "Study definition so far (0.1):\n" + "\n".join(lines) + "\n\n"

    def _prompt(self, sub: str, pages: list[dict], context: str, fix: str = "") -> str:
        task = self.tasks[sub]
        listing = []
        for p in pages:
            text = cut_text((self.study_dir / p["text_file"]).read_text(encoding="utf-8"))
            listing.append(f"[Page {p['n']}] {p['url']}\nTitle: {p.get('title', '')}\n---\n{text}\n")
        notes = (f"Notes from the study owner (follow these): {self.owner_notes}\n\n"
                 if self.owner_notes else "")
        return (context + notes + fix +
                f"Task ({sub} {task['title']}): {task['task'].format(country=self.countries[0], **self.fill)}\n\n"
                "Pages:\n\n" + "\n".join(listing))

    def _save(self, draft: dict):
        (self.drafts_dir / f"{draft['sub_step']}.json").write_text(
            json.dumps(draft, indent=2, ensure_ascii=False), encoding="utf-8")

    # --------------------------------------------------------- search + read
    def _find_urls(self, sub: str) -> list[str]:
        urls: list[str] = []
        for template in self.tasks[sub]["searches"]:
            for country in (self.countries if "{country}" in template else [self.countries[0]]):
                q = template.format(country=country, **self.fill)
                out = self.searcher.search(q, country=country)
                for r in rank(out.results, self.settings, country)[:PAGES_PER_SEARCH]:
                    if r.url not in urls:
                        urls.append(r.url)
        return urls

    def research(self, sub: str, context: str = "") -> Optional[dict]:
        urls = self._find_urls(sub)
        if not urls:
            self.log(f"  {sub}: searches found no links; trying once more in {EMPTY_SEARCH_WAIT} s")
            self.sleep(EMPTY_SEARCH_WAIT)
            urls = self._find_urls(sub)
        if not urls:
            self.log(f"  {sub}: searches found no links; left open")
            return None

        pages = [p for p in self.read_fn(urls, self.study_dir) if p.status == "ok"]
        if not pages:
            self.log(f"  {sub}: {len(urls)} links found but none could be read; left open")
            return None
        pages.sort(key=lambda p: not is_official(p.url, self.settings))
        listed = [{"n": n, "url": p.url, "title": p.title, "text_file": p.text_file,
                   "official": is_official(p.url, self.settings)}
                  for n, p in enumerate(pages[:MAX_PAGES], 1)]

        r = self.gemini.ask("extract", self._prompt(sub, listed, context), system=self.system,
                            schema=SCHEMAS[sub])
        draft = {"sub_step": sub, "model": r.model, "pages": listed,
                 "answer": json.loads(r.parsed.model_dump_json()), "retries": []}
        self._save(draft)
        return draft

    def _verified_count(self, draft: dict) -> int:
        d = self.apply({draft["sub_step"]: draft})
        return len({e.item for e in researched_items(d, draft["sub_step"]) if e.verified})

    def rethink(self, draft: dict, problems: list[Issue], context: str) -> dict:
        """Send a sub-step back to Gemini with the reasons; same pages, no new searching."""
        sub = draft["sub_step"]
        fix = ("Your previous answer for this task had these problems. Fix all of them; keep "
               "everything that was correct. Every quote must still be copied word for word.\n" +
               "\n".join(f"- {p.problem}" for p in problems) +
               f"\n\nYour previous answer:\n{json.dumps(draft['answer'], ensure_ascii=False)}\n\n")
        r = self.gemini.ask("extract", self._prompt(sub, draft["pages"], context, fix),
                            system=self.system, schema=SCHEMAS[sub])
        retries = draft.get("retries", []) + [[p.problem for p in problems]]
        new = dict(draft, model=r.model, answer=json.loads(r.parsed.model_dump_json()), retries=retries)
        # a retry may never make things worse: an answer that lost most of its checked
        # points (e.g. "fixed" its problems by deleting everything) is not kept
        before, after = self._verified_count(draft), self._verified_count(new)
        if before and after < (before + 1) // 2:
            self.log(f"  {sub}: retry lost checked points ({before} → {after}); kept the earlier answer")
            kept = dict(draft, retries=retries, rejected=draft.get("rejected", []) + [new["answer"]])
            self._save(kept)
            return kept
        self._save(new)
        return new

    # --------------------------------------------------------- evidence check
    def _evidence(self, sub: str, item: str, sources: list, pages: list[dict]) -> list[Evidence]:
        if not sources:
            return [Evidence(sub_step=sub, item=item, note="no source given: confirm at the gate")]
        out = []
        by_n = {p["n"]: p for p in pages}
        for c in sources:
            page = by_n.get(c["page"])
            if not page:
                out.append(Evidence(sub_step=sub, item=item, quote=c["quote"],
                                    note=f"cites page {c['page']}, which was not given"))
                continue
            text = (self.study_dir / page["text_file"]).read_text(encoding="utf-8")
            ok, why = check_quote(c["quote"], text, title=page.get("title", ""), short_ok=(sub == "0.9"))
            out.append(Evidence(sub_step=sub, item=item, url=page["url"], quote=c["quote"],
                                page_file=page["text_file"], official=page["official"], verified=ok,
                                note=why))
        return out

    # ------------------------------------------------- drafts → definition
    def apply(self, drafts: dict[str, dict]) -> StudyDefinition:
        d = self.definition.model_copy(deep=True)
        d.evidence = [e for e in d.evidence if e.sub_step not in drafts]
        ev: list[Evidence] = []

        def cite(sub, item, sources):
            ev.extend(self._evidence(sub, item, sources, drafts[sub]["pages"]))

        for sub, draft in drafts.items():
            a = draft["answer"]
            if sub == "0.1":
                d.product_description = a["description"]["text"]
                cite(sub, f"Description: {a['description']['text']}", a["description"]["sources"])
                d.counts = [x["text"] for x in a["counts"]]
                d.does_not_count = [x["text"] for x in a["does_not_count"]]
                for x in a["counts"]:
                    cite(sub, f"Counts: {x['text']}", x["sources"])
                for x in a["does_not_count"]:
                    cite(sub, f"Does not count: {x['text']}", x["sources"])
            elif sub == "0.2":
                d.product_types = [ProductType(segments=t["segments"], name=t["name"], sub_types=t["sub_types"])
                                   for t in a["types"]]
                for t in a["types"]:
                    subs = f" ({', '.join(t['sub_types'])})" if t["sub_types"] else ""
                    cite(sub, f"{t['name']}{subs}: {', '.join(t['segments'])}", t["sources"])
            elif sub == "0.3":
                valid = [t for t in a["tiers"] if t["price_low"] < t["price_high"]]
                for t in a["tiers"]:
                    if t not in valid:
                        ev.append(Evidence(sub_step=sub, item=f"{t['name']} tier", note="dropped: price range not valid"))
                bands = tier_bands(valid) if not check_tiers(valid) else {}
                tiers = []
                for t in valid:
                    cur = t["currency"].upper()
                    lo, hi = bands.get((cur, t["name"]), (t["price_low"], t["price_high"]))
                    try:
                        tiers.append(Tier(name=t["name"], currency=cur, price_low=lo, price_high=hi,
                                          key_specs=t["key_specs"]))
                    except ValidationError:
                        continue
                    seen = "" if (lo, hi) == (t["price_low"], t["price_high"]) else \
                        f" (sources show {t['price_low']:,.0f}–{t['price_high']:,.0f})"
                    cite(sub, f"{t['name'].capitalize()} ({t['country']}): {lo:,.0f}–{hi:,.0f} {cur}{seen}; "
                              f"{t['key_specs']}", t["sources"])
                d.tiers = tiers
                cuts = sorted({b[0] for (cur, n), b in bands.items() if n != "entry"})
                if cuts:
                    for c in d.countries:
                        note = (f"tier dividing prices {', '.join(f'{x:,.0f}' for x in cuts)} set by Python "
                                f"from the source ranges")
                        if note not in c.to_confirm:
                            c.to_confirm = [x for x in c.to_confirm if not x.startswith("tier dividing")] + [note]
            elif sub == "0.4":
                for place in a["places"]:
                    official = self.settings.find_country(place["country"]) or place["country"]
                    for c in d.countries:
                        if c.name == official:
                            c.regions = [r["name"] if r["kind"] == "state" else f"{r['name']} ({r['kind']})"
                                         for r in place["regions"]]
                            cite(sub, f"{c.name}, top regions: {', '.join(c.regions)}", place["sources"])
            elif sub == "0.5":
                d.segments = [Segment(name=s["name"], includes=s["includes"]) for s in a["segments"]]
                for s in a["segments"]:
                    cite(sub, f"{s['name'].capitalize()}: {s['includes']}", s["sources"])
            elif sub == "0.8":
                d.buyers_in_scope = [x["text"] for x in a["in_scope"]]
                d.buyers_out_of_scope = [x["text"] for x in a["out_of_scope"]]
                for x in a["in_scope"]:
                    cite(sub, f"In scope: {x['text']}", x["sources"])
                for x in a["out_of_scope"]:
                    cite(sub, f"Out of scope: {x['text']}", x["sources"])
            elif sub == "0.9":
                spellings = []
                for n in a["names"]:
                    seen = {n["standard"].strip().casefold()}
                    variants = []
                    for v in n["variants"]:
                        if v.strip() and v.strip().casefold() not in seen:
                            seen.add(v.strip().casefold())
                            variants.append(v.strip())
                    spellings.append(NameSpelling(kind=n["kind"], standard=n["standard"].strip(), variants=variants))
                    also = f" (also: {', '.join(variants)})" if variants else ""
                    cite(sub, f"{n['kind'].capitalize()}: {n['standard'].strip()}{also}", n["sources"])
                d.name_spellings = spellings
            elif sub == "0.10":
                d.out_of_scope = [x["text"] for x in a["items"]]
                for x in a["items"]:
                    cite(sub, x["text"], x["sources"])
            elif sub == "0.11":
                levels = [MarketLevel(level=l["level"], description=l["description"]) for l in a["levels"]]
                for l in a["levels"]:
                    cite(sub, f"Level {l['level']}: {l['description']}", l["sources"])
                for n, what in ((2, "our product types"), (3, "our SKUs")):
                    levels.append(MarketLevel(level=n, description=f"{what.capitalize()}: set by you at the gate"))
                    ev.append(Evidence(sub_step=sub, item=f"Level {n}: {what}", note="set by you at the gate"))
                d.market_levels = levels
            d.filled_by[sub] = FilledBy.RESEARCH

        d.evidence = d.evidence + ev
        return d

    # --------------------------------------------------------------- review
    def review(self, d: StudyDefinition) -> list[Issue]:
        body = d.model_dump(include={"product_name", "product_description", "counts", "does_not_count",
                                     "countries", "product_types", "tiers", "segments", "buyers_in_scope",
                                     "buyers_out_of_scope", "name_spellings", "out_of_scope", "market_levels"})
        checked = [f"- {e.sub_step} | {e.item} | quote: \"{e.quote}\"" for e in d.evidence if e.verified]
        unverified = [f"- {e.sub_step} | {e.item} ({e.note})" for e in d.to_confirm()]
        prompt = (
            "Review this draft study definition. List concrete problems only:\n"
            "1. A point whose quote does not actually support it: the quote is on the page, but "
            "the point misreads it, or the quote is about something else (check every line of the "
            "'points with checked quotes' list).\n"
            "2. Points outside the study's product or countries, or that 0.1 says do not count.\n"
            "3. Contradictions between sub-steps.\n"
            "4. Tiers whose price bands look implausible.\n"
            "5. Common types or segments that are missing or misplaced.\n"
            "6. Market sizes, growth rates or shares, which do not belong in Step 0.\n"
            "Use severity 'high' only for problems that make a point wrong or out of scope. "
            "Do not report points just for lacking a source; those are already marked for the human "
            "to confirm. Use sub_step numbers like '0.3'. If there are no problems, return an empty list.\n\n"
            f"Draft:\n{json.dumps(body, indent=1, ensure_ascii=False, default=str)}\n\n"
            "Points with checked quotes (item | quote):\n" + ("\n".join(checked) or "(none)") + "\n\n"
            "Points without a checked source:\n" + ("\n".join(unverified) or "(none)")
        )
        r = self.gemini.ask("review", prompt, system=self.system, schema=Review)
        return [i.model_copy(update={"found_by": "reviewer"}) for i in r.parsed.issues if i.sub_step in SCHEMAS]

    # ------------------------------------------------------------------ run
    def run(self, only: Optional[list[str]] = None, redo: bool = False, do_review: bool = True) -> StudyDefinition:
        subs = [s for s in SCHEMAS if (not only or s in only)]
        drafts: dict[str, dict] = {}
        for f in self.drafts_dir.glob("*.json"):           # everything drafted before
            if f.stem in SCHEMAS:
                drafts[f.stem] = json.loads(f.read_text(encoding="utf-8"))
        changed: set[str] = set()
        stopped = None

        # 1. research (0.1 first, so its definition reaches the rest)
        for sub in subs:
            if sub in drafts and not redo:
                self.log(f"  {sub} {SUB_STEPS[sub]}: already drafted (kept)")
                continue
            self.log(f"  {sub} {SUB_STEPS[sub]}: researching…")
            try:
                draft = self.research(sub, self._context(drafts) if sub != "0.1" else "")
            except QuotaExhausted as e:
                stopped = str(e)
                self.log(f"  stopped: {e}")
                break
            if draft:
                drafts[sub] = draft
                changed.add(sub)

        # 2. checks and retries
        d = self.apply(drafts)
        review_file = self.step_dir / "review.json"
        issues: list[Issue] = []
        if not stopped and drafts and (changed or not review_file.exists()):
            for round_ in range(MAX_RETRIES + 1):
                issues = python_issues(d, drafts)
                if do_review:
                    try:
                        issues += self.review(d)
                    except QuotaExhausted as e:
                        self.log(f"  review skipped: {e}")
                        do_review = False
                high: dict[str, list[Issue]] = {}
                for i in issues:
                    if i.severity == "high" and i.sub_step in drafts:
                        high.setdefault(i.sub_step, []).append(i)
                if not high or round_ == MAX_RETRIES:
                    break
                self.log(f"  check round {round_ + 1}: sending back {', '.join(sorted(high))} with the reasons")
                try:
                    for sub, probs in high.items():
                        drafts[sub] = self.rethink(drafts[sub], probs, self._context(drafts) if sub != "0.1" else "")
                        changed.add(sub)
                except QuotaExhausted as e:
                    stopped = str(e)
                    self.log(f"  stopped: {e}")
                    break
                d = self.apply(drafts)
            review_file.write_text(Review(issues=issues).model_dump_json(indent=2), encoding="utf-8")
        elif review_file.exists():
            issues = Review.model_validate_json(review_file.read_text(encoding="utf-8")).issues

        (self.step_dir / "definition.json").write_text(d.model_dump_json(indent=2), encoding="utf-8")
        retries = {s: len(dr.get("retries", [])) for s, dr in drafts.items() if dr.get("retries")}
        (self.step_dir / "summary.md").write_text(summary(d, issues, retries, stopped), encoding="utf-8")
        self.definition = d
        return d


# ------------------------------------------------------------ thin spots
def thin_spots(d: StudyDefinition) -> list[str]:
    """
    Weak spots Python can see for itself, for the step summary and the gate:
    zones instead of states, sub-steps with very few items, sub-steps resting on
    a single website, points without a checked source, no official source at all.
    """
    from pipeline.research.search import host_of
    out = []
    for c in d.countries:
        if not c.regions:
            out.append(f"0.4 {c.name}: no regions found")
        elif all("(" in r for r in c.regions):
            out.append(f"0.4 {c.name}: regions are broad zones only; no source gave demand by state")
    few = {"0.2": (d.product_types, 3, "product type"), "0.5": (d.segments, 3, "segment"),
           "0.8": (d.buyers_in_scope + d.buyers_out_of_scope, 2, "buyer filter"),
           "0.10": (d.out_of_scope, 2, "out-of-scope item")}
    for sub, (items, need, what) in few.items():
        if d.filled_by.get(sub) == FilledBy.RESEARCH and len(items) < need:
            out.append(f"{sub}: only {len(items)} {what}{'' if len(items) == 1 else 's'} found")
    for sub in SCHEMAS:
        urls = {host_of(e.url) for e in d.evidence if e.sub_step == sub and e.verified and e.url}
        n_items = len({e.item for e in d.evidence if e.sub_step == sub and e.verified})
        if len(urls) == 1 and n_items > 1:
            out.append(f"{sub} {SUB_STEPS[sub]}: every point comes from one website ({urls.pop()})")
    for e in d.to_confirm():
        if e.note != "set by you at the gate":
            out.append(f"{e.sub_step}: '{e.item}' has no checked source ({e.note})")
    researched = [e for e in d.evidence if e.verified]
    if researched and not any(e.official for e in researched):
        out.append("No official (government or standards body) source supports any Step 0 point")
    return out


# --------------------------------------------------------------- summary
def summary(d: StudyDefinition, issues: list[Issue], retries: dict[str, int], stopped: Optional[str]) -> str:
    L = [f"# Step 0 – Define the question: draft for {d.product_name} "
         f"({', '.join(c.name for c in d.countries)})", "",
         "Status: **draft, not yet approved**. Points marked ⚠ have no checked source and need "
         "your confirmation at the gate.", ""]
    if stopped:
        L += [f"> Research stopped early: {stopped}", ""]
    for sub, title in SUB_STEPS.items():
        if sub == "0.12":
            continue
        tried = f"  ·  sent back {retries[sub]}×" if retries.get(sub) else ""
        L.append(f"## {sub} {title}  ·  {d.filled_by[sub].value}{tried}")
        items = [e for e in d.evidence if e.sub_step == sub]
        seen = set()
        for e in items:
            if e.item in seen:
                continue
            seen.add(e.item)
            group = [x for x in items if x.item == e.item]
            ok = any(x.verified for x in group)
            src = next((x for x in group if x.verified), group[0])
            line = f"- {'✓' if ok else '⚠'} {e.item}"
            if src.url:
                line += f"  \n  _{'official · ' if src.official else ''}{src.url}_"
            if not ok and src.note:
                line += f"  \n  ({src.note})"
            L.append(line)
        if sub == "0.4":
            L += [f"- {c.name}: market = products **{c.in_place_means}** in the country (study default)"
                  for c in d.countries]
        elif sub == "0.6":
            L += [f"- {c.name}: {c.time_line}" for c in d.countries]
        elif sub == "0.7":
            co = d.company
            L.append(f"- {co.name}: {', '.join(co.roles)}; home {co.home_country}; plants "
                     f"{', '.join(p.location for p in co.plants)}")
        elif sub == "0.9":
            L += [f"- {c.name}: {c.currency}{' + US$' if c.usd_alongside else ''}; unit: {d.unit_of_count}"
                  for c in d.countries]
        if not items and d.filled_by[sub] == FilledBy.PENDING:
            L.append("- (not drafted yet)")
        L.append("")

    still_high = [i for i in issues if i.severity == "high"]
    L.append("## Checks")
    if not issues:
        L.append("- No problems found by the Python checks or the reviewer.")
    else:
        if still_high:
            L.append(f"**{len(still_high)} high-severity problem(s) remain after {MAX_RETRIES} retries; "
                     "they come to you:**")
        L += [f"- **{i.severity}** · {i.sub_step} · {i.found_by}: {i.problem}" for i in issues]
    L.append("")
    thin = thin_spots(d)
    if thin:
        L.append("## Thin spots")
        L += [f"- {t}" for t in thin]
        L.append("")
    todo = d.to_confirm()
    L += ["## To confirm at the gate",
          f"- {len({(e.sub_step, e.item) for e in todo})} points without a checked source (⚠ above)"]
    for c in d.countries:
        L += [f"- {c.name}: {t}" for t in c.to_confirm]
    L += ["", "Next: the step summary (0.12) and your approval."]
    return "\n".join(L)


# ------------------------------------------------------------------ command
def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python -m pipeline.stages.step0_research")
    p.add_argument("study", help="study folder name, e.g. ip-camera-india")
    p.add_argument("--only", nargs="+", help="only these sub-steps, e.g. 0.2 0.3")
    p.add_argument("--redo", action="store_true", help="research again even if already drafted")
    p.add_argument("--no-review", action="store_true", help="skip the reviewer call")
    a = p.parse_args(argv)

    from pipeline.config import load_defaults
    from pipeline.llm.gemini import Gemini, GeminiError
    from pipeline.research.read import read_pages
    from pipeline.research.search import Searcher

    study_dir = ROOT / "studies" / a.study
    if not (study_dir / "step0" / "definition.json").exists():
        print(f"No study '{a.study}'. Start it first with: python -m pipeline.new_study ...", file=sys.stderr)
        return 2
    try:
        gem = Gemini.from_settings()
    except GeminiError as e:
        print(e, file=sys.stderr)
        return 2

    runner = Step0Research(
        study_dir=study_dir, settings=load_defaults(),
        searcher=Searcher.from_settings(log_file=study_dir / "cache" / "searches.jsonl"),
        read_fn=read_pages, gemini=gem)
    print(f"Step 0 research for {a.study}")
    d = runner.run(only=a.only, redo=a.redo, do_review=not a.no_review)
    verified = sum(e.verified for e in d.evidence)
    print(f"\nDone. {verified} of {len(d.evidence)} sources verified.")
    print(f"Still open: {', '.join(d.open_sub_steps()) or 'none'}")
    print(f"Read the draft: {study_dir / 'step0' / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())