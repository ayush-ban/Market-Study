"""Tests for settings files and Step 0 Part A. Run with:  python -m pytest"""

import json
from datetime import date, datetime, timezone

import pytest
from pydantic import ValidationError

from pipeline.config import load_company, load_defaults
from pipeline.new_study import build_definition, main
from pipeline.stages.step0_models import FilledBy, Tier, last_full_period

TODAY = date(2026, 12, 19)


# ---- settings files ----------------------------------------------------

def test_real_settings_files_load():
    d = load_defaults()
    c = load_company()
    assert d.qa.gap_threshold_pct == 30
    assert d.price_basis.level == "shelf"
    assert c.name == "Rapidise"
    assert c.margins.odm_pct_on_full_cost == 13


def test_country_aliases():
    d = load_defaults()
    assert d.find_country("usa") == "United States"
    assert d.find_country(" India ") == "India"
    assert d.find_country("Vietnam") is None


def test_mistyped_setting_is_refused(tmp_path):
    bad = tmp_path / "bad.yaml"
    text = (load_defaults.__globals__["DEFAULTS_DIR"] / "study_defaults.yaml").read_text(encoding="utf-8")
    bad.write_text(text.replace("gap_threshold_pct: 30", 'gap_threshold_pct: "thirty"'), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_defaults(bad)


# ---- base year ---------------------------------------------------------

@pytest.mark.parametrize("today, fsm, expected", [
    (date(2026, 12, 19), None, (2025, "2025")),
    (date(2026, 1, 2), None, (2025, "2025")),
    (date(2026, 12, 19), 4, (2026, "FY2025-26")),
    (date(2026, 3, 31), 4, (2025, "FY2024-25")),     # March not finished yet
    (date(2026, 4, 1), 4, (2026, "FY2025-26")),
])
def test_last_full_period(today, fsm, expected):
    assert last_full_period(today, fsm) == expected


# ---- building the definition -------------------------------------------

def test_india_definition():
    d = build_definition("IP camera", ["India"], {}, TODAY)
    assert d.study_id == "ip-camera-india"
    india = d.countries[0]
    assert india.currency == "INR" and india.usd_alongside
    assert india.base_period == "FY2025-26"
    assert india.forecast_years == [2027, 2028, 2029, 2030, 2031]
    assert india.in_place_means == "sold"
    assert d.filled_by["0.6"] == FilledBy.DEFAULTS
    assert d.filled_by["0.7"] == FilledBy.COMPANY
    assert "0.2" in d.open_sub_steps()


def test_usa_has_no_usd_alongside_and_calendar_year():
    d = build_definition("Dashcam", ["USA"], {}, TODAY)
    us = d.countries[0]
    assert us.name == "United States" and not us.usd_alongside
    assert us.base_period == "2025" and us.year_type == "calendar"


def test_unknown_country_needs_currency():
    with pytest.raises(ValueError, match="give its currency"):
        build_definition("IP camera", ["Vietnam"], {}, TODAY)
    d = build_definition("IP camera", ["Vietnam"], {"vietnam": "VND"}, TODAY)
    assert d.countries[0].currency == "VND"
    assert any("not in defaults" in t for t in d.countries[0].to_confirm)


def test_same_country_twice_is_refused():
    with pytest.raises(ValidationError, match="listed twice"):
        build_definition("IP camera", ["India", "IN"], {}, TODAY)


def test_draft_cannot_be_approved_while_open():
    d = build_definition("IP camera", ["India"], {}, TODAY)
    with pytest.raises(ValidationError, match="still open"):
        d.status = "approved"


def test_tier_band_must_be_in_order():
    with pytest.raises(ValidationError):
        Tier(name="entry", currency="INR", price_low=3000, price_high=1500, key_specs="2 MP")


# ---- the command -------------------------------------------------------

def test_command_creates_study_folder(tmp_path, capsys):
    code = main(["--product", "IP camera", "--countries", "India"], studies_dir=tmp_path, today=TODAY)
    assert code == 0
    folder = tmp_path / "ip-camera-india"
    assert (folder / "intake.json").exists()
    saved = json.loads((folder / "step0" / "definition.json").read_text(encoding="utf-8"))
    assert saved["status"] == "draft"
    assert "FY2025-26" in capsys.readouterr().out


def test_command_does_not_overwrite_without_force(tmp_path):
    args = ["--product", "IP camera", "--countries", "India"]
    assert main(args, studies_dir=tmp_path, today=TODAY) == 0
    assert main(args, studies_dir=tmp_path, today=TODAY) == 3
    assert main(args + ["--force"], studies_dir=tmp_path, today=TODAY) == 0


def test_command_reports_bad_country(tmp_path, capsys):
    code = main(["--product", "IP camera", "--countries", "Atlantis"], studies_dir=tmp_path, today=TODAY)
    assert code == 2
    assert "give its currency" in capsys.readouterr().err


def test_years_are_written_the_same_way_everywhere():
    india = build_definition("IP camera", ["India"], {}, TODAY).countries[0]
    assert india.time_line == "base FY2025-26 (April 2025–March 2026), forecast FY2026-27 to FY2030-31"
    us = build_definition("Dashcam", ["USA"], {}, TODAY).countries[0]
    assert us.time_line == "base 2025, forecast 2026 to 2030"