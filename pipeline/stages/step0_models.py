"""
Step 0 – Define the question: what a study definition looks like.

The definition fixes exactly what is studied so nothing changes halfway; every
later step reads its scope from here. Part A fills what needs no research
(from you, the study defaults and the company profile). Part B (research)
fills the rest; the gate then needs every sub-step filled before approval.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from enum import StrEnum
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pipeline.config import CompanyProfile, StudyDefaults


class FilledBy(StrEnum):
    YOU = "you"
    DEFAULTS = "study_defaults"
    COMPANY = "company_profile"
    RESEARCH = "research"
    PIPELINE = "pipeline"        # written by the pipeline from the rest (0.12)
    PENDING = "pending"          # not filled yet


SUB_STEPS = {
    "0.1": "The product",
    "0.2": "Product types",
    "0.3": "Tiers",
    "0.4": "The place",
    "0.5": "Market segments",
    "0.6": "The time",
    "0.7": "Our company",
    "0.8": "Buyer filters",
    "0.9": "Fixed names and units",
    "0.10": "Out of scope",
    "0.11": "Market levels",
    "0.12": "Step summary",
}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# ----------------------------------------------------------------- parts
class CountrySetting(_Strict):
    """0.4 / 0.6 / 0.9 for one country."""
    name: str
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    usd_alongside: bool
    fiscal_start_month: Optional[int] = Field(default=None, ge=2, le=12)
    base_year: int                       # year the base period ends in
    base_period: str                     # e.g. "2025" or "FY2025-26"
    forecast_years: list[int]
    in_place_means: Optional[Literal["sold", "made", "used"]] = None   # research + your confirmation
    regions: list[str] = []              # top states/provinces: research + your confirmation
    to_confirm: list[str] = []           # things you must confirm at the gate

    @property
    def year_type(self) -> str:
        return "fiscal" if self.fiscal_start_month else "calendar"

    def period(self, year: int) -> str:
        """How a year is written in every output: '2025', or 'FY2025-26' for a fiscal year
        (stored as the year it ends in)."""
        return f"FY{year - 1}-{str(year)[-2:]}" if self.fiscal_start_month else str(year)

    @property
    def months(self) -> str:
        """e.g. 'April 2025–March 2026' for India's base year, '2025' for a calendar year."""
        if not self.fiscal_start_month:
            return str(self.base_year)
        names = ["January", "February", "March", "April", "May", "June", "July", "August",
                 "September", "October", "November", "December"]
        start = names[self.fiscal_start_month - 1]
        end = names[self.fiscal_start_month - 2]
        return f"{start} {self.base_year - 1}–{end} {self.base_year}"

    @property
    def time_line(self) -> str:
        """Base and forecast years in words, the same everywhere."""
        f = self.forecast_years
        base = f"base {self.base_period} ({self.months})" if self.fiscal_start_month else f"base {self.base_period}"
        return f"{base}, forecast {self.period(f[0])} to {self.period(f[-1])}"


class Segment(_Strict):                  # 0.5
    name: str
    includes: str


class ProductType(_Strict):              # 0.2
    segments: list[str] = Field(min_length=1)   # every segment that buys it
    name: str
    sub_types: list[str] = []


class Tier(_Strict):                     # 0.3
    name: Literal["entry", "mid", "premium"]
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    price_low: float = Field(ge=0)       # shelf price band
    price_high: float = Field(gt=0)
    key_specs: str

    @model_validator(mode="after")
    def _band(self):
        if self.price_low >= self.price_high:
            raise ValueError(f"tier {self.name}: price_low must be below price_high")
        return self


class MarketLevel(_Strict):              # 0.11
    level: int = Field(ge=0, le=3)
    description: str


class NameSpelling(_Strict):             # 0.9
    kind: Literal["product", "brand"]
    standard: str                        # the one spelling used everywhere in the study
    variants: list[str] = []             # other spellings seen, mapped to the standard


class StepSummary(_Strict):              # 0.12
    headline: str                        # one sentence: what this study is
    what_we_study: str                   # a short paragraph in plain words
    key_points: list[str]                # the definition in a few lines
    watch_points: list[str] = []         # weak spots a reader should know
    for_you_to_decide: list[str] = []    # what the gate must confirm


class Evidence(_Strict):
    """One drafted point and what supports it (rule 6)."""
    sub_step: str
    item: str                            # the point, in short
    url: Optional[str] = None
    quote: Optional[str] = None
    page_file: Optional[str] = None
    official: bool = False
    verified: bool = False               # True only when Python found the quote on the saved page
    note: str = ""                       # e.g. "no source: convention, confirm at the gate"


# ------------------------------------------------------------ definition
class StudyDefinition(_Strict):
    study_id: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    framework_version: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: Literal["draft", "approved", "rejected"] = "draft"
    approved_at: Optional[datetime] = None
    decided_at: Optional[datetime] = None      # when you approved or rejected
    gate_notes: str = ""                       # your notes at the gate
    exchange_rate_date: Optional[date] = None      # set when Step 0 is approved

    # 0.1
    product_name: str = Field(min_length=1)
    product_description: Optional[str] = None
    counts: list[str] = []
    does_not_count: list[str] = []
    # 0.4 / 0.6
    countries: list[CountrySetting] = Field(min_length=1)
    # 0.2 / 0.3 / 0.5 / 0.8 / 0.10 / 0.11
    product_types: list[ProductType] = []
    tiers: list[Tier] = []
    segments: list[Segment] = []
    buyers_in_scope: list[str] = []
    buyers_out_of_scope: list[str] = []
    out_of_scope: list[str] = []
    market_levels: list[MarketLevel] = []
    # 0.9
    unit_of_count: str
    cases: list[str]
    name_spellings: list[NameSpelling] = []
    # 0.7 and the settings in force, copied in so the study never changes
    # when the settings files are edited later
    company: CompanyProfile
    defaults: StudyDefaults

    # every drafted point with its sources; points without a verified quote
    # must be confirmed by you at the gate
    evidence: list[Evidence] = []
    step_summary: Optional[StepSummary] = None   # 0.12

    filled_by: dict[str, FilledBy] = Field(
        default_factory=lambda: {k: FilledBy.PENDING for k in SUB_STEPS}
    )

    @model_validator(mode="after")
    def _check(self):
        names = [c.name for c in self.countries]
        if len(names) != len(set(names)):
            raise ValueError("a country is listed twice")
        unknown = set(self.filled_by) - set(SUB_STEPS)
        if unknown:
            raise ValueError(f"unknown sub-steps in filled_by: {sorted(unknown)}")
        if self.status == "approved":
            if self.open_sub_steps():
                raise ValueError(f"cannot approve: still open {self.open_sub_steps()}")
            if not self.exchange_rate_date or not self.approved_at:
                raise ValueError("an approved study needs approved_at and exchange_rate_date")
        return self

    def to_confirm(self) -> list[Evidence]:
        """Drafted points with no verified source."""
        return [e for e in self.evidence if not e.verified]

    def open_sub_steps(self) -> list[str]:
        """Sub-steps not filled yet (0.12, the summary, is written last)."""
        return [k for k, v in self.filled_by.items() if v == FilledBy.PENDING]


# --------------------------------------------------------------- helpers
def last_full_period(today: date, fiscal_start_month: Optional[int]) -> tuple[int, str]:
    """
    Base year = last full year at study start.
    Calendar: 19 Dec 2026 → 2025.
    Fiscal starting April (India): 19 Dec 2026 → FY2025-26 (Apr 2025–Mar 2026),
    stored as 2026, the year it ends in.
    """
    if not fiscal_start_month:
        return today.year - 1, str(today.year - 1)
    end_year = today.year if today.month >= fiscal_start_month else today.year - 1
    return end_year, f"FY{end_year - 1}-{str(end_year)[-2:]}"