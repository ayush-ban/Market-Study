"""
Step 0 gate: you approve, revise or reject the study definition.

    python -m pipeline.stages.step0_gate ip-camera-india

First run (after research is finished):
    writes the step summary (0.12, one Gemini "write" call), the two Word
    drafts, and studies/<study>/step0/gate.yaml for you to edit.

Then edit gate.yaml in VS Code: change any value, set
    decision: approve | revise | reject
and run the same command again.

    approve  your edits are applied and marked "set by you"; Levels 2–3 must be
             filled in; tier bands must meet without gaps. The definition is
             locked, the approval date becomes the exchange-rate date, and the
             final Word files are written.
    revise   list the sub-steps to redo in "revise" and say why in "notes".
             Those sub-steps are researched again with your notes; your edits
             to the other sub-steps stay in gate.yaml.
    reject   say why in "notes". The study stops here.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import yaml
from pydantic import BaseModel, ValidationError

from pipeline.config import ROOT
from pipeline.output.step0_docs import build_definition_doc, build_summary_doc
from pipeline.stages.step0_models import (
    SUB_STEPS, Evidence, FilledBy, MarketLevel, NameSpelling, ProductType, Segment, StepSummary,
    StudyDefinition, Tier,
)
from pipeline.stages.step0_research import TIER_ORDER, thin_spots

GATE_FILE = "gate.yaml"
DEF_DOC = "Step0_Study_definition.docx"
SUM_DOC = "Step0_Step_summary.docx"
PLACEHOLDER = "set by you at the gate"

# which gate.yaml entries belong to which sub-step
KEYS = {
    "0.1": ["product_description", "counts", "does_not_count"],
    "0.2": ["product_types"],
    "0.3": ["tiers"],
    "0.4": ["places"],
    "0.5": ["segments"],
    "0.8": ["buyers_in_scope", "buyers_out_of_scope"],
    "0.9": ["name_spellings"],
    "0.10": ["out_of_scope"],
    "0.11": ["market_levels"],
}

HEADER = """\
# Step 0 gate for {study}. Read step0/{sum_doc} and step0/summary.md first.
#
# 1. Change any value below (lists: one item per line starting with "- ").
# 2. Set decision to approve, revise or reject.
#      revise: list the sub-steps to redo, e.g. revise: ["0.4", "0.8"], and say why in notes
#      reject: say why in notes
# 3. Run:  python -m pipeline.stages.step0_gate {study}
#
# Tier bands: one price where one tier ends and the next begins (no gaps).
# Market levels 2 and 3 (our product types and SKUs) must be filled in to approve.

"""


# ----------------------------------------------------------- gate.yaml
def gate_data(d: StudyDefinition) -> dict:
    return {
        "decision": "pending",
        "notes": "",
        "revise": [],
        "product_description": d.product_description or "",
        "counts": list(d.counts),
        "does_not_count": list(d.does_not_count),
        "product_types": [{"name": t.name, "sub_types": list(t.sub_types), "segments": list(t.segments)}
                          for t in d.product_types],
        "tiers": [{"name": t.name, "currency": t.currency, "price_low": t.price_low,
                   "price_high": t.price_high, "key_specs": t.key_specs} for t in d.tiers],
        "places": {c.name: {"in_place_means": c.in_place_means, "regions": list(c.regions)} for c in d.countries},
        "segments": [{"name": s.name, "includes": s.includes} for s in d.segments],
        "buyers_in_scope": list(d.buyers_in_scope),
        "buyers_out_of_scope": list(d.buyers_out_of_scope),
        "name_spellings": [{"kind": n.kind, "standard": n.standard, "variants": list(n.variants)}
                           for n in d.name_spellings],
        "out_of_scope": list(d.out_of_scope),
        "market_levels": {f"level_{l.level}": l.description for l in sorted(d.market_levels, key=lambda l: l.level)},
    }


def write_gate(path: Path, study: str, data: dict):
    text = HEADER.format(study=study, sum_doc=SUM_DOC) + yaml.safe_dump(
        data, sort_keys=False, allow_unicode=True, width=110)
    path.write_text(text, encoding="utf-8")


def read_gate(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("gate.yaml is not readable as a list of settings")
    return data


# --------------------------------------------------------- applying edits
def changed_sub_steps(before: dict, after: dict) -> list[str]:
    return [sub for sub, keys in KEYS.items()
            if any(json.dumps(before.get(k), sort_keys=True, default=str) !=
                   json.dumps(after.get(k), sort_keys=True, default=str) for k in keys)]


def apply_edits(d: StudyDefinition, data: dict) -> tuple[StudyDefinition, list[str], list[str]]:
    """
    Your gate.yaml values → a new definition. Returns (definition, changed sub-steps, problems).
    Problems block approval; nothing is saved while there are any.
    """
    problems: list[str] = []
    before = gate_data(d)
    changed = changed_sub_steps(before, data)
    new = d.model_copy(deep=True)
    try:
        new.product_description = str(data["product_description"]).strip()
        new.counts = [str(x) for x in data["counts"] or []]
        new.does_not_count = [str(x) for x in data["does_not_count"] or []]
        new.product_types = [ProductType(**t) for t in data["product_types"] or []]
        new.tiers = [Tier(**t) for t in data["tiers"] or []]
        new.segments = [Segment(**s) for s in data["segments"] or []]
        new.buyers_in_scope = [str(x) for x in data["buyers_in_scope"] or []]
        new.buyers_out_of_scope = [str(x) for x in data["buyers_out_of_scope"] or []]
        new.name_spellings = [NameSpelling(**n) for n in data["name_spellings"] or []]
        new.out_of_scope = [str(x) for x in data["out_of_scope"] or []]
        levels = data["market_levels"] or {}
        new.market_levels = [MarketLevel(level=int(k.split("_")[1]), description=str(v).strip())
                             for k, v in sorted(levels.items())]
        for c in new.countries:
            place = (data["places"] or {}).get(c.name)
            if place is None:
                problems.append(f"places: {c.name} is missing")
                continue
            c.in_place_means = place["in_place_means"]
            c.regions = [str(r) for r in place.get("regions") or []]
    except (KeyError, TypeError, ValueError, ValidationError) as e:
        problems.append(f"gate.yaml could not be read as a study definition: {e}")
        return d, changed, problems

    # rules for approval
    for n in (2, 3):
        lvl = next((l for l in new.market_levels if l.level == n), None)
        if lvl is None or not lvl.description or PLACEHOLDER in lvl.description:
            problems.append(f"market_levels: fill in level_{n} ({'our product types' if n == 2 else 'our SKUs'})")
    if not new.product_types:
        problems.append("product_types: at least one type is needed")
    by_cur: dict[str, dict[str, Tier]] = {}
    for t in new.tiers:
        by_cur.setdefault(t.currency, {})[t.name] = t
    for cur, tiers in by_cur.items():
        present = [n for n in TIER_ORDER if n in tiers]
        for a, b in zip(present, present[1:]):
            if tiers[a].price_high != tiers[b].price_low:
                problems.append(f"tiers: {a} ends at {tiers[a].price_high:,.0f} {cur} but {b} starts at "
                                f"{tiers[b].price_low:,.0f} {cur}; they must meet at one price")
    for s in new.segments:
        if s.name not in ("federal", "commercial", "consumer"):
            problems.append(f"segments: '{s.name}' is not one of federal, commercial, consumer")

    for sub in changed:
        new.filled_by[sub] = FilledBy.YOU
        new.evidence.append(Evidence(sub_step=sub, item="Changed at the gate", note="set by you at the gate"))
    return new, changed, problems


# --------------------------------------------------------- 0.12 summary
def write_step_summary(d: StudyDefinition, gemini) -> StepSummary:
    body = d.model_dump(include={"product_name", "product_description", "counts", "does_not_count",
                                 "product_types", "segments", "buyers_in_scope",
                                 "buyers_out_of_scope", "name_spellings", "out_of_scope", "unit_of_count"})
    # numbers written as a reader expects them; only researched market levels (2–3 are yours)
    sym = {"INR": "₹", "USD": "US$", "JPY": "¥"}
    body["tiers"] = [f"{t.name}: {sym.get(t.currency, t.currency + ' ')}{t.price_low:,.0f}–"
                     f"{sym.get(t.currency, t.currency + ' ')}{t.price_high:,.0f} ({t.key_specs})" for t in d.tiers]
    body["market_levels"] = [f"Level {l.level}: {l.description}" for l in d.market_levels
                             if PLACEHOLDER not in l.description]
    # years written the way every output writes them (never the stored end-year number)
    body["countries"] = [{"name": c.name, "currency": c.currency, "market_means": f"products {c.in_place_means}",
                          "time": c.time_line, "regions": c.regions} for c in d.countries]
    weak = thin_spots(d)
    confirm = [f"{c.name}: {t}" for c in d.countries for t in c.to_confirm]
    if any(PLACEHOLDER in l.description for l in d.market_levels):
        confirm.append("Fill in market Level 2 (our product types) and Level 3 (our SKUs)")
    prompt = (
        "Write the Step 0 summary of a market study for a busy manager: plain English, short "
        "sentences, no jargon, no marketing words. Use only the facts given below; do not add "
        "market sizes or any number that is not in them. Write years exactly as given (e.g. "
        "'FY2025-26'). Keep it to about one page.\n"
        "- headline: one sentence saying what is being studied, where and for which years.\n"
        "- what_we_study: 3 to 5 sentences on what the product is and what the study covers; do not "
        "repeat the headline.\n"
        "- key_points: one line per part of the definition, in this order: product (with what does "
        "not count), types, tiers, place, segments, time, buyers, names, out of scope, market levels. "
        "Each line says only what that part says; never move an item from one part to another "
        "(e.g. buyers belong in the buyers line, not the segments line; 'does not count' belongs "
        "in the product line, not 'out of scope').\n"
        "- watch_points: one line for each item of the weak-spot list below, and nothing else.\n"
        "- for_you_to_decide: one line for each item of the to-confirm list below, and nothing else.\n\n"
        f"Company running the study: {d.company.name} ({', '.join(d.company.roles)}).\n\n"
        f"Definition:\n{json.dumps(body, indent=1, ensure_ascii=False, default=str)}\n\n"
        "Weak spots:\n" + ("\n".join(weak) or "(none)") + "\n\n"
        "To confirm:\n" + ("\n".join(confirm) or "(none)")
    )
    r = gemini.ask("write", prompt, schema=StepSummary)
    return r.parsed


# ------------------------------------------------------------------ command
def run_gate(study_dir: Path, gemini_factory: Callable[[], object],
             research_factory: Optional[Callable[[Path, str], object]] = None,
             log: Callable[[str], None] = print, today: Optional[date] = None,
             refresh: bool = False) -> int:
    step = study_dir / "step0"
    def_file, gate_file = step / "definition.json", step / GATE_FILE
    if not def_file.exists():
        log(f"No study at {study_dir}. Start it with: python -m pipeline.new_study ...")
        return 2
    d = StudyDefinition.model_validate_json(def_file.read_text(encoding="utf-8"))
    if d.status != "draft":
        log(f"Step 0 is already {d.status} ({d.decided_at:%d %b %Y}). Nothing to do.")
        return 0
    open_research = [s for s in d.open_sub_steps() if s != "0.12"]
    if open_research:
        log(f"Research is not finished: {', '.join(open_research)} still open. "
            f"Run: python -m pipeline.stages.step0_research {study_dir.name}")
        return 2

    def save(defn: StudyDefinition):
        def_file.write_text(defn.model_dump_json(indent=2), encoding="utf-8")

    # ---- --refresh: write the summary and the Word drafts again; gate.yaml and your edits stay
    if refresh:
        log("Writing the step summary (0.12) again…")
        d.step_summary = write_step_summary(d, gemini_factory())
        d.filled_by["0.12"] = FilledBy.PIPELINE
        save(d)
        build_definition_doc(d, step / DEF_DOC)
        build_summary_doc(d, step / SUM_DOC)
        if not gate_file.exists():
            write_gate(gate_file, study_dir.name, gate_data(d))
        log(f"Refreshed {step / SUM_DOC} and {step / DEF_DOC}. Your gate.yaml is unchanged.")
        return 0

    # ---- first run: summary, Word drafts, gate.yaml
    if not gate_file.exists():
        if d.step_summary is None:
            log("Writing the step summary (0.12)…")
            d.step_summary = write_step_summary(d, gemini_factory())
            d.filled_by["0.12"] = FilledBy.PIPELINE
            save(d)
        build_definition_doc(d, step / DEF_DOC)
        build_summary_doc(d, step / SUM_DOC)
        write_gate(gate_file, study_dir.name, gate_data(d))
        log(f"Ready for your decision. Read {step / SUM_DOC}")
        log(f"Then edit {gate_file} and run this command again.")
        return 0

    # ---- your decision
    data = read_gate(gate_file)
    decision = str(data.get("decision", "pending")).strip().lower()
    notes = str(data.get("notes") or "").strip()
    now = datetime.now(timezone.utc)

    if decision == "pending":
        log(f"No decision yet: set decision to approve, revise or reject in {gate_file}")
        return 0

    if decision == "reject":
        if not notes:
            log("To reject, say why in notes.")
            return 3
        d = StudyDefinition.model_validate(d.model_dump() | {
            "status": "rejected", "decided_at": now, "gate_notes": notes})
        save(d)
        log("Step 0 rejected. The study stops here.")
        return 0

    if decision == "revise":
        subs = [str(s) for s in data.get("revise") or []]
        unknown = [s for s in subs if s not in KEYS]
        if not subs or unknown or not notes:
            log("To revise, list the sub-steps to redo (e.g. revise: [\"0.4\"]) and say why in notes."
                + (f" Not research sub-steps: {', '.join(unknown)}" if unknown else ""))
            return 3
        if research_factory is None:
            log("Research is not available here.")
            return 2
        log(f"Researching {', '.join(subs)} again with your notes…")
        runner = research_factory(study_dir, notes)
        new_d = runner.run(only=subs, redo=True)
        new_d.step_summary, new_d.filled_by["0.12"] = None, FilledBy.PENDING
        save(new_d)
        # keep your edits to everything else; refresh only the revised sub-steps
        fresh = gate_data(new_d)
        for sub in subs:
            for k in KEYS[sub]:
                data[k] = fresh[k]
        data.update(decision="pending", revise=[], notes="")
        new_d.step_summary = write_step_summary(new_d, gemini_factory())
        new_d.filled_by["0.12"] = FilledBy.PIPELINE
        save(new_d)
        build_definition_doc(new_d, step / DEF_DOC)
        build_summary_doc(new_d, step / SUM_DOC)
        write_gate(gate_file, study_dir.name, data)
        log(f"Revised {', '.join(subs)}. Your other edits are kept in {gate_file}. Review and decide again.")
        return 0

    if decision != "approve":
        log(f"Unknown decision '{decision}': use approve, revise or reject.")
        return 3

    new_d, changed, problems = apply_edits(d, data)
    if problems:
        log("Not approved yet. Fix these in gate.yaml and run again:")
        for p in problems:
            log(f"  - {p}")
        return 3
    if changed:
        log(f"Your changes: {', '.join(f'{s} {SUB_STEPS[s]}' for s in changed)}. Updating the step summary…")
        new_d.step_summary = write_step_summary(new_d, gemini_factory())
    try:   # all approval fields set together, then the whole definition is checked again
        new_d = StudyDefinition.model_validate(new_d.model_dump() | {
            "status": "approved", "approved_at": now, "decided_at": now,
            "exchange_rate_date": today or now.astimezone().date(), "gate_notes": notes})
    except ValidationError as e:
        log(f"Not approved: {e}")
        return 3
    save(new_d)
    build_definition_doc(new_d, step / DEF_DOC)
    build_summary_doc(new_d, step / SUM_DOC)
    log(f"Step 0 approved and locked. Exchange-rate date: {new_d.exchange_rate_date:%d %b %Y}.")
    log(f"Final files: {step / DEF_DOC}, {step / SUM_DOC}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python -m pipeline.stages.step0_gate")
    p.add_argument("study", help="study folder name, e.g. ip-camera-india")
    p.add_argument("--refresh", action="store_true",
                   help="write the step summary and Word drafts again (gate.yaml is kept)")
    a = p.parse_args(argv)

    from pipeline.config import load_defaults
    from pipeline.llm.gemini import Gemini
    from pipeline.research.read import read_pages
    from pipeline.research.search import Searcher
    from pipeline.stages.step0_research import Step0Research

    study_dir = ROOT / "studies" / a.study

    def research_factory(sd: Path, notes: str):
        return Step0Research(study_dir=sd, settings=load_defaults(),
                             searcher=Searcher.from_settings(log_file=sd / "cache" / "searches.jsonl"),
                             read_fn=read_pages, gemini=Gemini.from_settings(), owner_notes=notes)

    return run_gate(study_dir, Gemini.from_settings, research_factory, refresh=a.refresh)


if __name__ == "__main__":
    sys.exit(main())