"""
Step 0 Word outputs (framework: "Outputs" column for Step 0).

    Step0_Study_definition.docx   the one-page study definition
    Step0_Step_summary.docx       the 1–2 page step summary (0.12)

Both are built from definition.json only, so they always match it. A draft
carries "DRAFT" in its title; the approved version carries the approval date.
"""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from pipeline.stages.step0_models import StudyDefinition

GREY = RGBColor(0x59, 0x59, 0x59)
LABEL_FILL = "EAF0F7"                 # light blue-grey behind the sub-step names
LABEL_W, TEXT_W = Cm(4.0), Cm(13.0)


def _shade(cell, hex_fill: str):
    pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    pr.append(shd)


def _doc() -> Document:
    doc = Document()
    for s in doc.sections:
        s.top_margin = s.bottom_margin = Cm(1.8)
        s.left_margin = s.right_margin = Cm(2.0)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(3)
    return doc


def _status_line(d: StudyDefinition) -> str:
    if d.status == "approved":
        return (f"Approved {d.approved_at.astimezone():%d %b %Y} · exchange-rate date {d.exchange_rate_date:%d %b %Y} · "
                f"framework v{d.framework_version}")
    return f"DRAFT for approval · framework v{d.framework_version}"


def _title(doc: Document, text: str, d: StudyDefinition):
    t = doc.add_heading(text, level=1)
    t.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p = doc.add_paragraph(_status_line(d))
    p.runs[0].font.color.rgb = GREY
    p.runs[0].font.size = Pt(10)


def _rows(d: StudyDefinition) -> list[tuple[str, str]]:
    """(label, text) for every sub-step, in plain words."""
    c_lines = []
    for c in d.countries:
        regions = ", ".join(c.regions) if c.regions else "not set"
        c_lines.append(f"{c.name}: products {c.in_place_means} in the country; top regions: {regions}")
    tiers = "; ".join(f"{t.name.capitalize()} {t.price_low:,.0f}–{t.price_high:,.0f} {t.currency} ({t.key_specs})"
                      for t in d.tiers) or "not set"
    types = "; ".join(f"{t.name} ({', '.join(t.segments)})" for t in d.product_types) or "not set"
    segs = "; ".join(f"{s.name.capitalize()}: {s.includes}" for s in d.segments) or "not set"
    times = "; ".join(f"{c.name}: {c.time_line}" for c in d.countries)
    money = "; ".join(f"{c.name}: {c.currency}{' with US$ alongside' if c.usd_alongside else ''}"
                      for c in d.countries)
    brands = ", ".join(n.standard for n in d.name_spellings if n.kind == "brand") or "not set"
    product_names = ", ".join(f"{n.standard}" + (f" (also {', '.join(n.variants)})" if n.variants else "")
                              for n in d.name_spellings if n.kind == "product")
    co = d.company
    return [
        ("0.1 The product", f"{d.product_description or d.product_name}. Counts: {', '.join(d.counts) or '–'}. "
                            f"Does not count: {', '.join(d.does_not_count) or '–'}."),
        ("0.2 Product types", types),
        ("0.3 Tiers (shelf price, excl. tax)", tiers),
        ("0.4 The place", " | ".join(c_lines)),
        ("0.5 Segments", segs),
        ("0.6 The time", times),
        ("0.7 Our company", f"{co.name}: {', '.join(co.roles)}; plants {', '.join(p.location for p in co.plants)}"),
        ("0.8 Buyer filters", f"In scope: {', '.join(d.buyers_in_scope) or '–'}. "
                              f"Out of scope: {', '.join(d.buyers_out_of_scope) or '–'}."),
        ("0.9 Names and units", f"{money}. Unit: {d.unit_of_count}. Product name: {product_names or d.product_name}. "
                                f"Brands: {brands}."),
        ("0.10 Out of scope", ", ".join(d.out_of_scope) or "–"),
        ("0.11 Market levels", "; ".join(f"Level {l.level}: {l.description}" for l in d.market_levels) or "not set"),
    ]


def build_definition_doc(d: StudyDefinition, path: Path) -> Path:
    doc = _doc()
    _title(doc, f"Study definition: {d.product_name} ({', '.join(c.name for c in d.countries)})", d)
    table = doc.add_table(rows=0, cols=2)
    table.style = "Table Grid"
    table.autofit = False
    for label, text in _rows(d):
        cells = table.add_row().cells
        cells[0].width, cells[1].width = LABEL_W, TEXT_W
        cells[0].paragraphs[0].add_run(label).bold = True
        cells[1].paragraphs[0].add_run(text)
        _shade(cells[0], LABEL_FILL)
        for cell in cells:
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(10)
    table.columns[0].width, table.columns[1].width = LABEL_W, TEXT_W
    verified = sum(e.verified for e in d.evidence)
    p = doc.add_paragraph(f"Sources: {verified} of {len(d.evidence)} points checked word for word against the "
                          f"saved page. Full list in step0/definition.json.")
    p.runs[0].font.size = Pt(9)
    p.runs[0].font.color.rgb = GREY
    if d.gate_notes:
        doc.add_paragraph(f"Notes at the gate: {d.gate_notes}").runs[0].font.size = Pt(10)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    return path


def build_summary_doc(d: StudyDefinition, path: Path) -> Path:
    s = d.step_summary
    if s is None:
        raise ValueError("no step summary (0.12) yet")
    doc = _doc()
    _title(doc, f"Step 0 summary: {d.product_name} ({', '.join(c.name for c in d.countries)})", d)
    doc.add_paragraph().add_run(s.headline).bold = True
    doc.add_paragraph(s.what_we_study)
    for heading, items in (("The definition in brief", s.key_points),
                           ("Weak spots to know about", s.watch_points),
                           ("For you to decide at the gate", s.for_you_to_decide)):
        if items:
            doc.add_heading(heading, level=2)
            for item in items:
                doc.add_paragraph(item, style="List Bullet")
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    return path