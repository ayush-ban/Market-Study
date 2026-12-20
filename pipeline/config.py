"""
Reads the two settings files in defaults/ and checks them.

If a setting is missing or mistyped (e.g. gap_threshold_pct: "thirty"), the
pipeline stops at once with a clear message instead of failing halfway
through a study.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parent.parent          # the Market-Study folder
DEFAULTS_DIR = ROOT / "defaults"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- defaults
class TimeDefaults(_Strict):
    base_year: Literal["last_full_year"]
    forecast_years: int = Field(ge=1, le=15)


class CountryDefaults(_Strict):
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    fiscal_start_month: Optional[int] = Field(default=None, ge=2, le=12)
    search_region: str = "wt-wt"          # wt-wt = no particular region
    aliases: list[str] = []


class CurrencyDefaults(_Strict):
    local_first: bool
    usd_alongside: bool
    exchange_rate_date: Literal["step0_approval"]


class PriceBasis(_Strict):
    level: Literal["shelf"]
    excludes_tax_and_install: bool
    note: str = ""


class SourceAge(_Strict):
    prices: int = Field(gt=0)
    reports: int = Field(gt=0)
    company_data: int = Field(gt=0)


class QADefaults(_Strict):
    gap_threshold_pct: float = Field(gt=0, le=100)
    company_totals_vs_market_pct: float = Field(gt=0, le=100)
    source_age_months: SourceAge
    retries_per_step: int = Field(ge=0, le=5)


class Margins(_Strict):
    odm_pct_on_full_cost: float = Field(ge=0, le=100)
    ems_pct_on_conversion: float = Field(ge=0, le=100)


class ResearchDefaults(_Strict):
    stages: list[str]
    search_fallback: list[str]
    search_results_per_query: int = Field(default=10, ge=1, le=50)
    search_pause_seconds: float = Field(default=5, ge=0)
    ddgs_engines: list[str] = ["auto"]
    search_last_resort: Optional[str] = None
    page_fallback: list[str]
    judgement_checks: str
    deep_research: str


class ModelLimits(_Strict):
    rpm: int = Field(gt=0)
    tpm: int = Field(gt=0)
    rpd: int = Field(gt=0)


class ModelRoles(_Strict):
    extract: list[str] = Field(min_length=1)
    review: list[str] = Field(min_length=1)
    plan: list[str] = Field(min_length=1)
    write: list[str] = Field(min_length=1)
    sort: list[str] = Field(min_length=1)


class ModelSettings(_Strict):
    roles: ModelRoles
    limits: dict[str, ModelLimits]

    @model_validator(mode="after")
    def _check(self):
        used = {m for chain in self.roles.model_dump().values() for m in chain}
        missing = used - set(self.limits)
        if missing:
            raise ValueError(f"models without limits: {sorted(missing)}")
        if set(self.roles.review) & set(self.roles.extract):
            raise ValueError("the reviewer must not use the extraction models")
        return self


class StudyDefaults(_Strict):
    framework_version: str
    time: TimeDefaults
    countries: dict[str, CountryDefaults]
    currency: CurrencyDefaults
    in_place_means: Literal["sold", "made", "used"] = "sold"
    unit_of_count: str
    cases: list[Literal["low", "expected", "best"]]
    number_order: Literal["units_first"]
    price_basis: PriceBasis
    qa: QADefaults
    trusted_sources: dict[str, list[str]] = {}
    blocked_sources: list[str]
    steps_in_parallel: int = Field(ge=1, le=12)
    top_accounts: int = Field(ge=1)
    margins: Margins
    research: ResearchDefaults
    models: ModelSettings

    def find_country(self, name: str) -> Optional[str]:
        """'USA', 'us', 'United States' → 'United States'. None if unknown."""
        wanted = name.strip().casefold()
        for official, c in self.countries.items():
            if wanted == official.casefold() or wanted in (a.casefold() for a in c.aliases):
                return official
        return None


# --------------------------------------------------------- company profile
class Place(_Strict):
    country: str
    location: str
    role: Optional[str] = None


class ProductApproval(_Strict):
    name: str
    covers: str
    status: Literal["granted", "in_progress", "planned"]
    expected_by: Optional[str] = None


class Certifications(_Strict):
    company: list[str]
    product_approvals: list[ProductApproval] = []
    support_offered: list[str] = []
    customer_audits: list[str] = []


class Capacity(_Strict):
    constraint: bool
    note: str = ""


class Industries(_Strict):
    status: Literal["set", "partly_set", "pending"]
    names: list[str] = []
    customers: list[str] = []


class CompanyMargins(Margins):
    status: Literal["set", "partly_set", "pending"]
    note: str = ""


class DeckPages(_Strict):
    status: Literal["set", "partly_set", "pending"]
    available: list[str] = []
    needed: list[str] = []


class CompanyProfile(_Strict):
    name: str
    tagline: str = ""
    website: str = ""
    home_country: str
    plants: list[Place]
    offices: list[Place] = []
    roles: list[Literal["ODM", "EMS", "OEM", "JDM"]]
    capabilities: dict[str, str]
    capacity: Capacity
    certifications: Certifications
    industries_served: Industries
    margins: CompanyMargins
    deck_pages: DeckPages
    source: str = ""


# ------------------------------------------------------------------ loading
def _read_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"settings file not found: {path}")
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} is empty or not a list of settings")
    return data


def load_defaults(path: Path | None = None) -> StudyDefaults:
    return StudyDefaults.model_validate(_read_yaml(path or DEFAULTS_DIR / "study_defaults.yaml"))


def load_company(path: Path | None = None) -> CompanyProfile:
    return CompanyProfile.model_validate(_read_yaml(path or DEFAULTS_DIR / "company_profile.yaml"))