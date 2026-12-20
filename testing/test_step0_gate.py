"""Tests for the Step 0 gate, with fake Gemini and research. Run with:  python -m pytest"""

from datetime import date
from types import SimpleNamespace

import pytest
import yaml
from docx import Document

from pipeline.stages.step0_gate import GATE_FILE, DEF_DOC, SUM_DOC, run_gate
from pipeline.stages.step0_models import FilledBy, StepSummary, StudyDefinition
from test_step0_research import FakeGemini, runner, study  # noqa: F401  (study is a fixture)

TODAY = date(2026, 12, 21)


class GateGemini(FakeGemini):
    def ask(self, role, prompt, system=None, schema=None):
        if role == "write":
            self.calls.append((role, prompt))
            return SimpleNamespace(parsed=StepSummary(
                headline="A study of IP cameras sold in India.",
                what_we_study="We look at IP cameras sold in India from FY2025-26.",
                key_points=["Types: bullet", "Tiers: entry and premium"],
                watch_points=["Regions are zones only"],
                for_you_to_decide=["Confirm the tier dividing price"]), model="fake", text="", tokens=0)
        return super().ask(role, prompt, system, schema)


@pytest.fixture
def researched(study):
    runner(study, FakeGemini()).run()
    return study


def gate(study, g=None, research_factory=None, logs=None):
    g = g or GateGemini()
    out = [] if logs is None else logs
    code = run_gate(study, lambda: g, research_factory, log=out.append, today=TODAY)
    return code, out, g


def edit_gate(study, **changes):
    f = study / "step0" / GATE_FILE
    data = yaml.safe_load(f.read_text(encoding="utf-8"))
    for k, v in changes.items():
        if callable(v):
            v(data)
        else:
            data[k] = v
    f.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def definition(study) -> StudyDefinition:
    return StudyDefinition.model_validate_json((study / "step0" / "definition.json").read_text(encoding="utf-8"))


def docx_text(path) -> str:
    doc = Document(path)
    parts = [p.text for p in doc.paragraphs]
    parts += [c.text for t in doc.tables for row in t.rows for c in row.cells]
    return "\n".join(parts)


def fill_levels(data):
    data["market_levels"]["level_2"] = "Bullet and dome IP cameras, 2–4 MP"
    data["market_levels"]["level_3"] = "Our 6 SKUs"


# ---------------------------------------------------------------------------
def test_needs_finished_research(study):
    code, logs, _ = gate(study)
    assert code == 2 and "Research is not finished" in logs[0]


def test_first_run_prepares_everything(researched):
    code, logs, g = gate(researched)
    step = researched / "step0"
    assert code == 0 and (step / GATE_FILE).exists()
    assert (step / DEF_DOC).exists() and (step / SUM_DOC).exists()
    assert definition(researched).filled_by["0.12"] == FilledBy.PIPELINE
    assert [r for r, _ in g.calls] == ["write"]
    assert "DRAFT for approval" in docx_text(step / DEF_DOC)
    assert "A study of IP cameras sold in India." in docx_text(step / SUM_DOC)
    data = yaml.safe_load((step / GATE_FILE).read_text(encoding="utf-8"))
    assert data["decision"] == "pending" and data["places"]["India"]["in_place_means"] == "sold"


def test_pending_does_nothing(researched):
    gate(researched)
    code, logs, _ = gate(researched)
    assert code == 0 and "No decision yet" in logs[0]
    assert definition(researched).status == "draft"


def test_approve_needs_levels_2_and_3(researched):
    gate(researched)
    edit_gate(researched, decision="approve")
    code, logs, _ = gate(researched)
    assert code == 3 and any("level_2" in m for m in logs) and any("level_3" in m for m in logs)
    assert definition(researched).status == "draft"


def test_approve_needs_tiers_that_meet(researched):
    gate(researched)
    def gap(data):
        fill_levels(data)
        data["tiers"][1]["price_low"] = 9000
    edit_gate(researched, decision="approve", _=gap)
    code, logs, _ = gate(researched)
    assert code == 3 and any("must meet at one price" in m for m in logs)


def test_approve_with_your_edits(researched):
    gate(researched)
    def changes(data):
        fill_levels(data)
        data["places"]["India"]["regions"] = ["Maharashtra", "Delhi", "Karnataka"]
    edit_gate(researched, decision="approve", notes="Regions from our sales team.", _=changes)
    code, logs, g = gate(researched)
    assert code == 0, logs
    d = definition(researched)
    assert d.status == "approved" and d.exchange_rate_date == TODAY
    assert d.countries[0].regions == ["Maharashtra", "Delhi", "Karnataka"]
    assert d.filled_by["0.4"] == FilledBy.YOU and d.filled_by["0.11"] == FilledBy.YOU
    assert d.filled_by["0.2"] == FilledBy.RESEARCH                 # untouched stays research
    assert d.gate_notes == "Regions from our sales team."
    assert [r for r, _ in g.calls] == ["write"]                     # summary rewritten after your edits
    text = docx_text(researched / "step0" / DEF_DOC)
    assert "Approved 2" in text and "Maharashtra" in text and "DRAFT" not in text


def test_approved_study_is_locked(researched):
    gate(researched)
    edit_gate(researched, decision="approve", _=fill_levels)
    gate(researched)
    code, logs, _ = gate(researched)
    assert code == 0 and "already approved" in logs[0]
    with pytest.raises(ValueError, match="already approved"):
        runner(researched)


def test_reject_needs_a_reason(researched):
    gate(researched)
    edit_gate(researched, decision="reject")
    assert gate(researched)[0] == 3
    edit_gate(researched, notes="Market too small for us.")
    code, logs, _ = gate(researched)
    d = definition(researched)
    assert code == 0 and d.status == "rejected" and d.gate_notes == "Market too small for us."


def test_revise_redoes_sub_steps_with_your_notes_and_keeps_other_edits(researched):
    gate(researched)
    used = {}

    def research_factory(sd, notes):
        used["notes"] = notes
        g = FakeGemini(reviewer_issues=False)
        used["gemini"] = g
        r = runner(sd, g)
        r.owner_notes = notes
        return r

    def changes(data):
        data["out_of_scope"] = ["NVRs", "Installation services"]          # your edit elsewhere
    edit_gate(researched, decision="revise", revise=["0.4"],
              notes="Find state-level demand, not zones.", _=changes)
    code, logs, g = gate(researched, research_factory=research_factory)
    assert code == 0, logs
    assert used["notes"] == "Find state-level demand, not zones."
    prompt = [p for role, p in used["gemini"].calls if role == "extract"][0]
    assert "Notes from the study owner (follow these): Find state-level demand" in prompt
    data = yaml.safe_load((researched / "step0" / GATE_FILE).read_text(encoding="utf-8"))
    assert data["decision"] == "pending" and data["revise"] == [] and data["notes"] == ""
    assert data["out_of_scope"] == ["NVRs", "Installation services"]    # your edit kept
    assert definition(researched).status == "draft"


def test_revise_needs_sub_steps_and_notes(researched):
    gate(researched)
    edit_gate(researched, decision="revise", revise=["0.6"], notes="x")
    code, logs, _ = gate(researched, research_factory=lambda sd, n: None)
    assert code == 3 and "0.6" in logs[0]


def test_summary_prompt_uses_fiscal_labels_and_thin_spots(researched):
    _, _, g = gate(researched)
    prompt = g.calls[0][1]
    assert "base FY2025-26 (April 2025–March 2026), forecast FY2026-27 to FY2030-31" in prompt
    assert "forecast_years" not in prompt and "base_year" not in prompt
    assert "only 1 buyer filter found" in prompt
    assert "entry: ₹1,500–₹2,800 (2 MP)" in prompt and "1500.0" not in prompt
    assert "set by you at the gate" not in prompt.split("Weak spots:")[0]      # no placeholders in the definition
    assert "Fill in market Level 2 (our product types) and Level 3 (our SKUs)" in prompt


def test_refresh_rewrites_summary_and_keeps_your_edits(researched):
    gate(researched)
    edit_gate(researched, notes="my note", _=fill_levels)
    code, logs, g = run_gate_refresh(researched)
    assert code == 0 and [r for r, _ in g.calls] == ["write"]
    data = yaml.safe_load((researched / "step0" / GATE_FILE).read_text(encoding="utf-8"))
    assert data["notes"] == "my note" and data["market_levels"]["level_3"] == "Our 6 SKUs"


def run_gate_refresh(study):
    g = GateGemini()
    out = []
    return run_gate(study, lambda: g, None, log=out.append, today=TODAY, refresh=True), out, g