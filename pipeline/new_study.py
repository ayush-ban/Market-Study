"""
Start a new study (Step 0, Part A).

    python -m pipeline.new_study --product "IP camera" --countries India
    python -m pipeline.new_study --product "Dashcam" --countries India "United States"
    python -m pipeline.new_study --product "IP camera" --countries Vietnam --currency Vietnam=VND

Creates studies/<study-id>/ with:
    intake.json              exactly what you typed, and when
    step0/definition.json    the draft study definition

Fills what needs no research: product name and countries (you); currency,
base year, forecast years, units, cases (study defaults); our company
(company profile). Everything else is left open for the research part.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date, datetime, timezone
from pathlib import Path

from pipeline.config import ROOT, load_company, load_defaults
from pipeline.stages.step0_models import (
    SUB_STEPS, CountrySetting, FilledBy, StudyDefinition, last_full_period,
)

STUDIES_DIR = ROOT / "studies"


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.casefold()).strip("-")


def parse_currencies(pairs: list[str]) -> dict[str, str]:
    out = {}
    for p in pairs:
        if "=" not in p:
            raise ValueError(f"--currency must look like Country=CUR, got '{p}'")
        country, cur = p.split("=", 1)
        out[country.strip().casefold()] = cur.strip().upper()
    return out


def build_definition(product: str, countries: list[str], currencies: dict[str, str],
                     today: date, study_id: str | None = None,
                     defaults_path: Path | None = None,
                     company_path: Path | None = None) -> StudyDefinition:
    defaults = load_defaults(defaults_path)
    company = load_company(company_path)

    settings: list[CountrySetting] = []
    for raw in countries:
        official = defaults.find_country(raw)
        to_confirm = ["regional breakdown (top states/provinces)",
                      f"'in the place' means '{defaults.in_place_means}' (study default)"]
        if official:
            cd = defaults.countries[official]
            name, currency, fsm = official, cd.currency, cd.fiscal_start_month
            if raw.strip().casefold() in currencies:
                currency = currencies[raw.strip().casefold()]
                to_confirm.append(f"currency {currency} given at start instead of default {cd.currency}")
        else:
            cur = currencies.get(raw.strip().casefold())
            if not cur:
                raise ValueError(
                    f"'{raw}' is not in study_defaults.yaml; give its currency, e.g. "
                    f"--currency \"{raw}=XXX\", or add it to the defaults file"
                )
            name, currency, fsm = raw.strip(), cur, None
            to_confirm.append("country not in defaults: confirm currency and calendar vs fiscal year")

        base_year, label = last_full_period(today, fsm)
        settings.append(CountrySetting(
            name=name,
            currency=currency,
            usd_alongside=defaults.currency.usd_alongside and currency != "USD",
            in_place_means=defaults.in_place_means,
            fiscal_start_month=fsm,
            base_year=base_year,
            base_period=label,
            forecast_years=list(range(base_year + 1, base_year + 1 + defaults.time.forecast_years)),
            to_confirm=to_confirm,
        ))

    filled = {k: FilledBy.PENDING for k in SUB_STEPS}
    filled["0.6"] = FilledBy.DEFAULTS
    filled["0.7"] = FilledBy.COMPANY
    # 0.1 (description, what counts) and 0.4 (regions, meaning of "in the place")
    # and 0.9 (name spellings) still need research, so they stay pending.

    return StudyDefinition(
        study_id=study_id or slug(f"{product} {' '.join(s.name for s in settings)}"),
        framework_version=defaults.framework_version,
        product_name=product.strip(),
        countries=settings,
        unit_of_count=defaults.unit_of_count,
        cases=list(defaults.cases),
        company=company,
        defaults=defaults,
        filled_by=filled,
    )


def main(argv: list[str] | None = None, studies_dir: Path = STUDIES_DIR,
         today: date | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m pipeline.new_study", description="Start a new market study (Step 0, Part A).")
    p.add_argument("--product", required=True, help='e.g. "IP camera"')
    p.add_argument("--countries", required=True, nargs="+", help='e.g. India "United States"')
    p.add_argument("--currency", nargs="*", default=[], help="for countries not in the defaults, e.g. Vietnam=VND")
    p.add_argument("--study-id", help="folder name; made from product + countries if left out")
    p.add_argument("--force", action="store_true", help="overwrite an existing draft (never an approved study)")
    a = p.parse_args(argv)

    try:
        d = build_definition(a.product, a.countries, parse_currencies(a.currency),
                             today or date.today(), a.study_id)
    except Exception as e:  # show a plain message, not a traceback
        print(f"Could not start the study: {e}", file=sys.stderr)
        return 2

    folder = studies_dir / d.study_id
    def_file = folder / "step0" / "definition.json"
    if def_file.exists():
        existing = json.loads(def_file.read_text(encoding="utf-8"))
        if existing.get("status") == "approved":
            print(f"{d.study_id} is already approved; it will not be overwritten.", file=sys.stderr)
            return 3
        if not a.force:
            print(f"{d.study_id} already exists. Use --force to start its draft again.", file=sys.stderr)
            return 3

    def_file.parent.mkdir(parents=True, exist_ok=True)
    (folder / "intake.json").write_text(json.dumps({
        "product": a.product, "countries": a.countries, "currency": a.currency,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    def_file.write_text(d.model_dump_json(indent=2), encoding="utf-8")

    # ---- report
    print(f"Study started: {d.study_id}")
    print(f"Folder: {folder}")
    for c in d.countries:
        usd = " (+ US$)" if c.usd_alongside else ""
        print(f"  {c.name}: {c.currency}{usd}, base {c.base_period}, forecast {c.forecast_years[0]}–{c.forecast_years[-1]}")
    print("Filled:", ", ".join(f"{k} {SUB_STEPS[k]}" for k, v in d.filled_by.items() if v != FilledBy.PENDING))
    print("Open (research next):", ", ".join(d.open_sub_steps()))
    return 0


if __name__ == "__main__":
    sys.exit(main())