"""Tests for the number record. Run with:  python -m pytest testing -q"""

from datetime import date

import pytest
from pydantic import ValidationError

from pipeline.store.models import (
    Confidence, Kind, NumberRecord, PriceLevel, Scope, Source, SourceType, UnitType,
)


def a_source(**kw):
    base = dict(
        url="https://example.gov.in/notification.pdf",
        title="Example notification",
        source_type=SourceType.OFFICIAL,
        published=date(2026, 3, 1),
        accessed=date(2026, 12, 19),
        quote="The market shipped 4.2 million units in FY2026.",
    )
    base.update(kw)
    return Source(**base)


def a_record(**kw):
    base = dict(
        study_id="ip-camera-india",
        step=5,
        sub_step="5.4",
        metric="units_sold",
        scope=Scope(country="India"),
        value=4_200_000,
        unit_type=UnitType.UNITS,
        year=2026,
        kind=Kind.ACTUAL,
        confidence=Confidence.MEDIUM,
        sources=[a_source()],
    )
    base.update(kw)
    return NumberRecord(**base)


# ---- good records -------------------------------------------------------

def test_actual_with_source_is_accepted():
    r = a_record()
    assert r.value == 4_200_000
    assert len(r.record_id) == 32


def test_estimate_with_calculation_is_accepted():
    r = a_record(kind=Kind.ESTIMATE, sources=[], calculation="installed base × replacement rate",
                 low=3_800_000, best=4_600_000)
    assert r.low < r.value < r.best


def test_shelf_price_is_accepted():
    r = a_record(step=3, sub_step="3.5", metric="shelf_price", value=2499,
                 unit_type=UnitType.MONEY, currency="INR", price_level=PriceLevel.SHELF,
                 excludes_tax_and_install=True)
    assert r.price_level == PriceLevel.SHELF


def test_not_found_with_tried_is_accepted():
    r = a_record(value=None, sources=[], not_found=True,
                 tried=["ddgs", "Tavily", "Crawl4AI browser", "Wayback Machine"])
    assert r.not_found


# ---- records that must be rejected -------------------------------------

@pytest.mark.parametrize("changes, message", [
    (dict(sources=[]), "needs at least one source"),
    (dict(kind=Kind.ESTIMATE, sources=[]), "needs its calculation"),
    (dict(value=None), "value is missing"),
    (dict(value=None, not_found=True), "must list what was tried"),
    (dict(unit_type=UnitType.MONEY), "needs a currency"),
    (dict(unit_type=UnitType.MONEY, currency="INR"), "needs a price level"),
    (dict(currency="INR"), "only for money figures"),
    (dict(unit_type=UnitType.PERCENT, value=140), "must be 0–100"),
    (dict(value=-5), "cannot be negative"),
    (dict(low=5_000_000), "low is above"),
    (dict(sub_step="4.2"), "does not belong to step 5"),
])
def test_bad_records_are_rejected(changes, message):
    with pytest.raises(ValidationError, match=message):
        a_record(**changes)


def test_source_without_quote_is_rejected():
    with pytest.raises(ValidationError):
        a_source(quote="")


def test_unknown_field_is_rejected():
    with pytest.raises(ValidationError):
        a_record(colour="blue")