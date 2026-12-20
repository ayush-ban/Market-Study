"""
Tests for Step 0 Part B with fake search, reading and Gemini. Run with:  python -m pytest
"""

import json
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest

from pipeline.checks.quotes import normalise, quote_in_text
from pipeline.config import load_defaults
from pipeline.llm.gemini import QuotaExhausted, flat_schema
from pipeline.new_study import build_definition
from pipeline.research.read import PageRecord, page_key
from pipeline.research.search import SearchOutcome, SearchResult
from pipeline.research.sources import is_official, rank
from pipeline.checks.quotes import check_quote
from pipeline.stages.step0_research import S02, SCHEMAS, Step0Research, check_tiers, cut_text, nice, tier_bands

TODAY = date(2026, 12, 19)

PAGES = {
    "https://www.bis.gov.in/scheme-ii": (
        "Scheme II covers products under compulsory registration. "
        "IP cameras must be registered under IS 13252 (Part 1) before sale in India."),
    "https://blog.example.com/ip-camera-types": (
        "The most common IP camera types are bullet, dome and PTZ. "
        "Entry-level cameras cost ₹1,500 to ₹3,000 in India. "
        "Premium network cameras start at ₹3,000 and go up to ₹20,000."),
}
GOOD = {"page": 2, "quote": "The most common IP camera types are bullet, dome and PTZ."}
BIS = {"page": 1, "quote": "IP cameras must be registered under IS 13252 (Part 1) before sale in India."}
ENTRY = {"page": 2, "quote": "Entry-level cameras cost ₹1,500 to ₹3,000 in India."}
PREMIUM = {"page": 2, "quote": "Premium network cameras start at ₹3,000 and go up to ₹20,000."}


# ----------------------------------------------------------------- fakes
class FakeSearcher:
    def __init__(self, empty_first=0, always_empty=False):
        self.queries, self.empty_first, self.always_empty = [], empty_first, always_empty

    def search(self, q, country=None):
        self.queries.append((q, country))
        if self.always_empty or len(self.queries) <= self.empty_first:
            return SearchOutcome(query=q, country=country, region="in-en")
        res = [SearchResult(url=u, title="t", rank=i, provider="ddgs", query=q)
               for i, u in enumerate(reversed(list(PAGES)), 1)]      # blog ranked first by the engine
        return SearchOutcome(query=q, country=country, region="in-en", results=res, provider_used="ddgs")


def fake_read(urls, study_dir):
    out = []
    pages_dir = study_dir / "cache" / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    for u in urls:
        f = pages_dir / f"{page_key(u)}.md"
        f.write_text(PAGES[u], encoding="utf-8")
        out.append(PageRecord(url=u, status="ok", method="crawl4ai", title="t", chars=len(PAGES[u]),
                              text_file=f"cache/pages/{f.name}", fetched_at=datetime.now(timezone.utc)))
    return out


def unreadable(urls, study_dir):
    return [PageRecord(url=u, status="blocked", fetched_at=datetime.now(timezone.utc)) for u in urls]


def answer_for(schema, fixed=False, overrides=None):
    """Gemini's answer per sub-step. First answers contain mistakes; 'fixed' answers correct them."""
    t = lambda text, src: {"text": text, "sources": src}
    premium = ({"name": "premium", "country": "India", "currency": "INR", "price_low": 3000, "price_high": 20000,
                "key_specs": "8 MP", "sources": [PREMIUM]} if fixed else
               {"name": "premium", "country": "India", "currency": "INR", "price_low": 2500, "price_high": 20000,
                "key_specs": "8 MP", "sources": [PREMIUM]})                        # overlaps entry
    out_of_scope = ([t("NVRs and software", [GOOD])] if fixed else
                    [t("NVRs and software", [{"page": 9, "quote": "not a real page reference here"}])])
    data = {
        "0.1": {"description": t("A camera that sends video over a network", [GOOD]),
                "counts": [t("Bullet, dome and PTZ IP cameras", [GOOD])],
                "does_not_count": [t("Analog CCTV cameras", [])]},
        "0.2": {"types": [{"name": "Bullet", "sub_types": ["PoE", "Wi-Fi"],
                           "segments": ["commercial", "federal"], "sources": [GOOD]}]},
        "0.3": {"tiers": [{"name": "entry", "country": "India", "currency": "inr", "price_low": 1500,
                           "price_high": 3000, "key_specs": "2 MP", "sources": [ENTRY]}, premium]},
        "0.4": {"places": [{"country": "IN", "regions": [{"name": "Maharashtra", "kind": "state"},
                                                         {"name": "North", "kind": "zone"}], "sources": [BIS]}]},
        "0.5": {"segments": [{"name": "federal", "includes": "police, smart cities", "sources": []}]},
        "0.8": {"in_scope": [t("System integrators", [])], "out_of_scope": []},
        "0.9": {"names": [{"kind": "brand", "standard": "Matrix", "variants": ["Matrix", "matrix ", "Matrix Comsec"],
                           "sources": [GOOD]}]},
        "0.10": {"items": out_of_scope},
        "0.11": {"levels": [{"level": 0, "description": "All video surveillance cameras", "sources": []}]},
    }
    data.update(overrides or {})
    for sub, s in SCHEMAS.items():
        if s is schema:
            return s.model_validate(data[sub])
    raise KeyError(schema)


class FakeGemini:
    """Extract answers per sub-step; fixes its mistakes when sent back (unless never_fix).
    The reviewer reports one high problem on its first call, then none."""
    def __init__(self, stop_after=None, never_fix=False, reviewer_issues=True,
                 overrides=None, sent_back_overrides=None):
        self.calls, self.stop_after, self.never_fix = [], stop_after, never_fix
        self.reviews, self.reviewer_issues = 0, reviewer_issues
        self.overrides, self.sent_back_overrides = overrides or {}, sent_back_overrides or {}

    def ask(self, role, prompt, system=None, schema=None):
        if self.stop_after is not None and len(self.calls) >= self.stop_after:
            raise QuotaExhausted("All models for 'extract' used up. Limits reset at 21 Dec 13:30.")
        self.calls.append((role, prompt))
        if role == "review":
            self.reviews += 1
            issues = ([{"sub_step": "0.2", "problem": "Bullet listed under federal without support",
                        "severity": "high"}] if self.reviews == 1 and self.reviewer_issues else [])
            parsed = schema.model_validate({"issues": issues})
        else:
            sent_back = "Your previous answer" in prompt
            over = dict(self.overrides, **(self.sent_back_overrides if sent_back else {}))
            parsed = answer_for(schema, fixed=sent_back and not self.never_fix, overrides=over)
        return SimpleNamespace(parsed=parsed, model="fake-model", text="", tokens=0)


@pytest.fixture
def study(tmp_path):
    d = build_definition("IP camera", ["India"], {}, TODAY)
    folder = tmp_path / d.study_id
    (folder / "step0").mkdir(parents=True)
    (folder / "step0" / "definition.json").write_text(d.model_dump_json(), encoding="utf-8")
    return folder


def runner(study, gemini=None, searcher=None, read_fn=fake_read, logs=None, waits=None):
    return Step0Research(study_dir=study, settings=load_defaults(), searcher=searcher or FakeSearcher(),
                         read_fn=read_fn, gemini=gemini or FakeGemini(),
                         log=(logs.append if logs is not None else lambda m: None),
                         sleep=(waits.append if waits is not None else lambda s: None))


def prompts_for(g, text):
    return [p for role, p in g.calls if role == "extract" and text in p]


# ------------------------------------------------------------ small checks
def test_quote_check_ignores_formatting_only():
    page = "IP cameras **must be registered**\nunder IS 13252 (Part 1) – before sale."
    assert quote_in_text("IP cameras must be registered under IS 13252 (Part 1) - before sale.", page)
    assert not quote_in_text("IP cameras must be registered under IS 13252 (Part 2)", page)
    assert not quote_in_text("IP", page)
    assert normalise("₹1,500") == "rs 1,500"


def test_quote_survives_lost_space():
    page = "The India CCTV camera market size is projected atUS$2.4 Bn in 2026."
    assert quote_in_text("projected at US$2.4 Bn in 2026", page)
    assert not quote_in_text("projected at US$2.5 Bn in 2026", page)


def test_official_sources_ranked_first():
    s = load_defaults()
    assert is_official("https://www.crsbis.in/x", s, "India")
    assert is_official("https://cpcb.nic.in/x", s, "India")
    assert not is_official("https://standphillindia.in/x", s, "India")
    res = [SearchResult(url=u, rank=i, provider="ddgs", query="q") for i, u in
           enumerate(["https://consultant.in/a", "https://www.bis.gov.in/b"], 1)]
    assert rank(res, s, "India")[0].url == "https://www.bis.gov.in/b"


def test_nested_schema_is_flattened():
    flat = json.dumps(flat_schema(S02))
    assert "$ref" not in flat and "$defs" not in flat and '"quote"' in flat


T = lambda n, lo, hi: {"name": n, "currency": "INR", "price_low": lo, "price_high": hi}


def test_tier_check_only_order_and_direction():
    # overlaps and gaps between source ranges are normal: no problem
    assert check_tiers([T("entry", 796, 3500), T("mid", 2200, 10000), T("premium", 9000, 80000)]) == []
    assert check_tiers([T("entry", 1000, 2199), T("mid", 2200, 6000), T("premium", 9000, 50000)]) == []
    assert "swapped" in check_tiers([T("entry", 9000, 50000), T("premium", 1000, 3000)])[0]
    assert check_tiers([T("entry", 3000, 1000)]) == ["entry range: the low price must be below the high price"]


def test_python_sets_dividing_prices():
    bands = tier_bands([T("entry", 1000, 2500), T("mid", 2200, 6000), T("premium", 9000, 50000)])
    assert bands[("INR", "entry")] == (1000, 2400)        # middle of the 2,200–2,500 overlap
    assert bands[("INR", "mid")] == (2400, 7500)          # middle of the 6,000–9,000 gap
    assert bands[("INR", "premium")] == (7500, 50000)
    touching = tier_bands([T("entry", 1000, 2199), T("mid", 2200, 6000)])
    assert touching[("INR", "entry")] == (1000, 2200)
    assert nice(2349.5) == 2300 and nice(7499) == 7500 and nice(61234) == 61000


def test_short_brand_quotes_and_titles():
    page = "Top companies:\n- ANG India\n- Sparsh Cctv\n- Matrix Comsec"
    assert check_quote("ANG India", page, short_ok=True) == (True, "")
    assert check_quote("ANG India", page) == (False, "quote too short to check")
    assert check_quote("ANG", "MANGO INDIA", short_ok=True)[0] is False       # whole words only
    title = "IP Camera Shop Near Me | GeM Government IP Camera Supplier Pan-India"
    assert check_quote("GeM Government IP Camera Supplier Pan-India", "body text only", title=title)[0]
    assert check_quote("a sentence that is nowhere at all", page)[1] == "quote not found on the saved page"


def test_page_text_is_cut_at_a_line_end():
    text = "line one\n" + "word " * 3000
    cut = cut_text(text, limit=100)
    assert cut.endswith("(page text cut here)") and len(cut) < 140
    assert not cut.replace("\n(page text cut here)", "").endswith("wor")
    assert cut_text("short", limit=100) == "short"


# ------------------------------------------------------------------ the run
def test_full_run_with_retry(study):
    g = FakeGemini()
    d = runner(study, g).run()

    assert d.open_sub_steps() == ["0.12"]
    assert d.product_types[0].segments == ["commercial", "federal"]
    assert d.countries[0].in_place_means == "sold"
    assert d.countries[0].regions == ["Maharashtra", "North (zone)"]
    assert [l.level for l in d.market_levels] == [0, 2, 3]
    assert d.name_spellings[0].standard == "Matrix" and d.name_spellings[0].variants == ["Matrix Comsec"]  # repeats dropped

    # sent back once: 0.10 (python: page 9), 0.2 (reviewer); all fixed. 0.3's overlap is
    # not Gemini's to fix: Python sets the dividing price instead
    drafts = {s: json.loads((study / "step0" / "drafts" / f"{s}.json").read_text(encoding="utf-8"))
              for s in ("0.2", "0.3", "0.10", "0.1")}
    assert len(drafts["0.10"]["retries"]) == 1 and len(drafts["0.2"]["retries"]) == 1
    assert drafts["0.1"]["retries"] == [] and drafts["0.3"]["retries"] == []
    assert [(t.price_low, t.price_high) for t in d.tiers] == [(1500, 2800), (2800, 20000)]
    assert any("tier dividing prices 2,800" in x for x in d.countries[0].to_confirm)

    review = json.loads((study / "step0" / "review.json").read_text(encoding="utf-8"))
    assert review["issues"] == []
    text = (study / "step0" / "summary.md").read_text(encoding="utf-8")
    assert "sent back 1×" in text and "No problems found" in text
    assert "Premium (India): 2,800–20,000 INR (sources show 2,500–20,000)" in text
    assert "Brand: Matrix (also: Matrix Comsec)" in text


def test_retries_stop_after_two_and_come_to_you(study):
    g = FakeGemini(never_fix=True, reviewer_issues=False)
    runner(study, g).run()
    d10 = json.loads((study / "step0" / "drafts" / "0.10.json").read_text(encoding="utf-8"))
    assert len(d10["retries"]) == 2
    text = (study / "step0" / "summary.md").read_text(encoding="utf-8")
    assert "remain after 2 retries; they come to you" in text
    assert "0.10 · python" in text


def test_0_1_definition_reaches_later_sub_steps(study):
    g = FakeGemini()
    runner(study, g).run(do_review=False)
    types_prompt = prompts_for(g, "Task (0.2")[0]
    assert "Does NOT count (exclude from every answer): Analog CCTV cameras" in types_prompt
    assert "Study definition so far" not in prompts_for(g, "Task (0.1")[0]


def test_retry_uses_same_pages_without_searching(study):
    s = FakeSearcher()
    runner(study, searcher=s).run()                              # 3 sub-steps get sent back
    assert len(s.queries) == 17          # 2+2+3+2+2+2+2+1+1: the research pass only, none for retries


def test_official_page_is_given_first(study):
    g = FakeGemini()
    runner(study, g).run(only=["0.2"], do_review=False)
    prompt = prompts_for(g, "Task (0.2")[0]
    assert prompt.index("bis.gov.in") < prompt.index("blog.example.com")


def test_empty_searches_are_tried_once_more(study):
    logs, waits = [], []
    s = FakeSearcher(empty_first=2)                              # 0.1's two searches come back empty
    d = runner(study, searcher=s, logs=logs, waits=waits).run(only=["0.1"], do_review=False)
    assert 60 in waits and d.filled_by["0.1"].value == "research"
    assert any("trying once more" in m for m in logs)


def test_no_links_vs_unreadable_messages(study):
    logs = []
    runner(study, searcher=FakeSearcher(always_empty=True), logs=logs).run(only=["0.1"], do_review=False)
    assert any("searches found no links; left open" in m for m in logs)
    logs.clear()
    runner(study, read_fn=unreadable, logs=logs).run(only=["0.2"], do_review=False)
    assert any("links found but none could be read" in m for m in logs)


def test_drafted_sub_steps_are_kept_on_rerun(study):
    runner(study).run()
    g = FakeGemini()
    runner(study, g).run()
    assert g.calls == []                         # nothing researched, checked or reviewed again


def test_quota_stop_keeps_work_and_resumes(study):
    d = runner(study, FakeGemini(stop_after=3)).run()
    assert len(d.open_sub_steps()) > 1
    assert "stopped early" in (study / "step0" / "summary.md").read_text(encoding="utf-8")
    d2 = runner(study).run()
    assert d2.open_sub_steps() == ["0.12"]


def test_redo_researches_again(study):
    runner(study).run(do_review=False)
    g = FakeGemini()
    runner(study, g).run(only=["0.3"], redo=True, do_review=False)
    assert len(prompts_for(g, "Task (0.3")) >= 1
    assert all("Task (0.3" in p for _, p in g.calls)            # only 0.3 touched


def test_reviewer_sees_quotes(study):
    g = FakeGemini()
    runner(study, g).run(only=["0.2"])
    review_prompt = [p for role, p in g.calls if role == "review"][0]
    assert 'quote: "The most common IP camera types are bullet, dome and PTZ."' in review_prompt


# ------------------------------------------------------- the new safeguards
def test_retry_that_deletes_everything_is_not_kept(study):
    logs = []
    g = FakeGemini(never_fix=True, reviewer_issues=False,
                   overrides={"0.2": {"types": [
                       {"name": "Bullet", "sub_types": [], "segments": ["commercial"], "sources": [GOOD]},
                       {"name": "Dome", "sub_types": [], "segments": ["consumer"], "sources": [BIS]},
                       {"name": "PTZ", "sub_types": [], "segments": ["federal"],
                        "sources": [{"page": 2, "quote": "invented sentence that is not there"}]}]}},
                   sent_back_overrides={"0.2": {"types": []}})
    d = runner(study, g, logs=logs).run()
    assert [t.name for t in d.product_types] == ["Bullet", "Dome", "PTZ"]       # earlier answer kept
    assert any("kept the earlier answer" in m for m in logs)
    saved = json.loads((study / "step0" / "drafts" / "0.2.json").read_text(encoding="utf-8"))
    assert saved["rejected"] and saved["rejected"][0] == {"types": []}


def test_empty_sub_step_is_a_problem(study):
    g = FakeGemini(reviewer_issues=False, overrides={"0.8": {"in_scope": [], "out_of_scope": []}},
                   sent_back_overrides={"0.8": {"in_scope": [{"text": "System integrators", "sources": [GOOD]}],
                                                "out_of_scope": []}})
    d = runner(study, g).run()
    saved = json.loads((study / "step0" / "drafts" / "0.8.json").read_text(encoding="utf-8"))
    assert "no items" in saved["retries"][0][0]
    assert d.buyers_in_scope == ["System integrators"]


def test_market_figures_are_caught_by_python(study):
    g = FakeGemini(reviewer_issues=False,
                   overrides={"0.11": {"levels": [{"level": 0, "sources": [],
                              "description": "India CCTV market, US$2.4 Bn in 2026 growing at 19.1% CAGR"}]}},
                   sent_back_overrides={"0.11": {"levels": [{"level": 0, "sources": [],
                              "description": "All video surveillance cameras, analog and IP"}]}})
    d = runner(study, g).run()
    saved = json.loads((study / "step0" / "drafts" / "0.11.json").read_text(encoding="utf-8"))
    assert "market figures" in saved["retries"][0][0]
    assert d.market_levels[0].description == "All video surveillance cameras, analog and IP"


def test_tier_prices_are_not_counted_as_market_figures(study):
    d = runner(study, FakeGemini(reviewer_issues=False)).run()
    review = json.loads((study / "step0" / "review.json").read_text(encoding="utf-8"))
    assert not any("market figures" in i["problem"] for i in review["issues"])


def test_thin_spots(study):
    from pipeline.stages.step0_research import thin_spots
    d = runner(study).run()
    spots = "\n".join(thin_spots(d))
    assert "0.2: only 1 product type found" in spots
    assert "0.8: only 1 buyer filter found" in spots
    assert "every point comes from one website (blog.example.com)" in spots
    assert "regions are broad zones only" not in spots          # Maharashtra is a state
    text = (study / "step0" / "summary.md").read_text(encoding="utf-8")
    assert "## Thin spots" in text