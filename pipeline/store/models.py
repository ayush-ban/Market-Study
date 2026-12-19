"""
The central number store: what one number looks like.

Every number the pipeline finds or calculates is saved as one NumberRecord.
Excel files, Word reports, account briefs and decks all read from these
records, so a number can only ever have one value across all outputs.

The checks in this file are the "built-in safeguards" from the framework
workbook (v2.1): a record missing a required field is rejected the moment it
is created, before it can reach any file. The QA rules that need context
(source age, 30% gaps, totals vs market) live in pipeline/checks/.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from enum import StrEnum
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator


# --------------------------------------------------------------------------
# Fixed choices
# --------------------------------------------------------------------------

class Kind(StrEnum):
    """Was the number found in a source, or worked out by us?"""
    ACTUAL = "ACTUAL"          # read from a source as published
    ESTIMATE = "ESTIMATE"      # calculated or assumed by the pipeline


class UnitType(StrEnum):
    """What the number counts."""
    UNITS = "units"            # products (a multi-camera kit counts as one)
    MONEY = "money"            # a price or a value in a currency
    PERCENT = "percent"        # shares, margins, growth rates (0–100)
    RATIO = "ratio"            # multipliers, e.g. brand-to-shelf
    COUNT = "count"            # companies, outlets, installers, etc.


class PriceLevel(StrEnum):
    """Rule 4: every money figure states the level it is measured at."""
    SHELF = "shelf"            # end-buyer price: the study's price basis
    LIST = "list"              # MRP / list price
    DISTRIBUTOR = "distributor"
    DEALER = "dealer"
    BRAND = "brand"            # what the brand sells at (e.g. brand revenue)
    MAKER = "maker"            # what the ODM/EMS is paid
    EARN = "earn"              # what we can actually earn (Step 9.9 only)


class YearType(StrEnum):
    CALENDAR = "calendar"
    FISCAL = "fiscal"          # e.g. India April–March


class Confidence(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ConfirmationLabel(StrEnum):
    """Value-chain labels (Step 4 waterfalls), so estimates aren't read as facts."""
    CONFIRMED = "Confirmed"
    OBSERVED = "Observed"
    DERIVED = "Derived"
    PARTLY_CONFIRMED = "Partly confirmed"
    NOT_FOUND = "Not found"


class SourceType(StrEnum):
    OFFICIAL = "official"      # government / regulator
    REPORT = "report"          # market research, industry body
    COMPANY = "company"        # annual report, filing, company site
    MARKETPLACE = "marketplace"
    RETAILER = "retailer"
    NEWS = "news"
    TRADE = "trade"            # trade data, distributor/dealer calls
    DEEP_RESEARCH = "deep_research"  # Claude Deep Research answer saved by you
    OTHER = "other"


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------

class Source(BaseModel):
    """Where a number came from. Rule 2 (link), rule 6 (exact sentence)."""
    model_config = ConfigDict(extra="forbid")

    url: HttpUrl
    title: str = Field(min_length=1)
    publisher: Optional[str] = None
    source_type: SourceType
    published: Optional[date] = None   # unknown dates are flagged by the rule 2 check
    accessed: date
    quote: str = Field(
        min_length=1,
        description="The exact sentence or table row the number was read from, "
                    "copied word for word from the saved page text.",
    )
    page_file: Optional[str] = Field(
        default=None,
        description="Path of the saved page text in the study cache, so Python "
                    "can confirm the quote is really on the page.",
    )


class Scope(BaseModel):
    """What the number is about. Empty fields mean 'all' (e.g. no tier = all tiers)."""
    model_config = ConfigDict(extra="forbid")

    country: Optional[str] = None
    region: Optional[str] = None          # state / province (Step 0 regional breakdown)
    segment: Optional[str] = None         # federal / commercial / consumer, as set in Step 0
    product_type: Optional[str] = None
    sub_type: Optional[str] = None
    tier: Optional[str] = None            # entry / mid / premium, as set in Step 0
    channel: Optional[str] = None         # e.g. marketplace, dealer, government
    company: Optional[str] = None
    model: Optional[str] = None           # a specific product model
    market_level: Optional[int] = Field(default=None, ge=0, le=3)  # Step 0.11 levels


# --------------------------------------------------------------------------
# The record
# --------------------------------------------------------------------------

class NumberRecord(BaseModel):
    """One number, with everything needed to trust it and trace it."""
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    # identity
    record_id: str = Field(default_factory=lambda: uuid4().hex)
    study_id: str = Field(min_length=1)
    step: int = Field(ge=0, le=11)
    sub_step: str = Field(pattern=r"^\d{1,2}\.\d{1,2}$")     # e.g. "5.3"
    metric: str = Field(
        min_length=1,
        description="Short fixed name of what is measured, e.g. 'units_sold', "
                    "'shelf_price', 'market_value', 'dealer_margin'.",
    )
    scope: Scope = Field(default_factory=Scope)

    # the number (None only when not found)
    value: Optional[float] = None
    low: Optional[float] = None            # three cases: low / expected (value) / best
    best: Optional[float] = None

    # what the number means
    unit_type: UnitType
    currency: Optional[str] = Field(default=None, pattern=r"^[A-Z]{3}$")  # INR, USD…
    fx_date: Optional[date] = None         # exchange-rate date, if converted
    price_level: Optional[PriceLevel] = None
    excludes_tax_and_install: Optional[bool] = None
    year: int = Field(ge=1990, le=2100)
    year_type: YearType = YearType.CALENDAR

    # trust
    kind: Kind
    confidence: Confidence
    sources: list[Source] = Field(default_factory=list)
    calculation: Optional[str] = Field(
        default=None,
        description="Plain-language method for an ESTIMATE, e.g. "
                    "'installed base × replacement rate (5.3)'.",
    )
    inputs: list[str] = Field(
        default_factory=list,
        description="record_ids of the numbers this ESTIMATE was calculated from.",
    )
    confirmation: Optional[ConfirmationLabel] = None   # Step 4 value-chain figures

    # rule 5: missing numbers say "not found" and what was tried
    not_found: bool = False
    tried: list[str] = Field(default_factory=list)

    # housekeeping
    created_by: str = Field(
        default="pipeline",
        description="Which stage made it: e.g. 'think', 'python', 'deep_research', 'you'.",
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    notes: Optional[str] = None

    # ---------------------------------------------------------------- checks
    @model_validator(mode="after")
    def _check(self) -> "NumberRecord":
        problems: list[str] = []

        # Rule 5: a number is either there, or "not found" with what was tried.
        if self.not_found:
            if self.value is not None or self.low is not None or self.best is not None:
                problems.append("a 'not found' record cannot also carry a value")
            if not self.tried:
                problems.append("'not found' must list what was tried")
        elif self.value is None:
            problems.append("value is missing; if it could not be found, set not_found=True and list what was tried")

        # Three cases must be in order.
        if self.value is not None:
            if self.low is not None and self.low > self.value:
                problems.append("low is above the expected value")
            if self.best is not None and self.best < self.value:
                problems.append("best is below the expected value")

        # Rule 2 and 6: an ACTUAL must have a source with the exact sentence.
        if self.kind == Kind.ACTUAL and not self.not_found and not self.sources:
            problems.append("an ACTUAL number needs at least one source with its exact sentence")

        # An ESTIMATE must say how it was worked out.
        if self.kind == Kind.ESTIMATE and not self.not_found and not self.calculation:
            problems.append("an ESTIMATE needs its calculation written out")

        # Rule 4 and 9: money always states currency and price level.
        if self.unit_type == UnitType.MONEY:
            if not self.currency:
                problems.append("a money figure needs a currency")
            if not self.price_level:
                problems.append("a money figure needs a price level (rule 4)")
        else:
            if self.currency or self.price_level:
                problems.append("currency and price level are only for money figures")

        # Percentages are stored as 0–100.
        if self.unit_type == UnitType.PERCENT:
            for name in ("value", "low", "best"):
                v = getattr(self, name)
                if v is not None and not (0 <= v <= 100):
                    problems.append(f"{name} must be 0–100 for a percentage (got {v})")

        # Units, counts and money can't be negative.
        if self.unit_type in (UnitType.UNITS, UnitType.COUNT, UnitType.MONEY):
            for name in ("value", "low", "best"):
                v = getattr(self, name)
                if v is not None and v < 0:
                    problems.append(f"{name} cannot be negative")

        # Sub-step must belong to the step (5.3 belongs to step 5).
        if int(self.sub_step.split(".")[0]) != self.step:
            problems.append(f"sub_step {self.sub_step} does not belong to step {self.step}")

        if problems:
            raise ValueError("; ".join(problems))
        return self