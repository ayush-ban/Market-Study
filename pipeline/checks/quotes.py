"""
Rule 6: every statement is supported by its source.

The exact-sentence check: a quote counts only if it really appears in the
saved text of the page it claims to come from. Spacing, line breaks, curly
quotes, dashes and letter case are evened out first, so a correct quote is
not rejected for formatting; anything else must match word for word.

Pages sometimes lose or gain a space where the website had formatting
("projected atUS$2.4 Bn"), so the quote also counts if it matches with every
space removed. The letters, numbers and their order must still be identical.
"""

from __future__ import annotations

import re
import unicodedata

_REPLACE = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u00a0": " ", "\u20b9": "rs ",
}
_MARKDOWN = re.compile(r"[*_`#>|]+")


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    for a, b in _REPLACE.items():
        text = text.replace(a, b)
    text = _MARKDOWN.sub(" ", text)            # markdown marks around words
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)   # [link text](url) → link text
    return re.sub(r"\s+", " ", text).strip().casefold()


MIN_CHARS = 12          # a sentence-like quote
MIN_CHARS_SHORT = 3     # list items such as a brand name, matched as whole words


def check_quote(quote: str, page_text: str, title: str = "", short_ok: bool = False) -> tuple[bool, str]:
    """
    (True, "") when the quote is on the page (its text or its title).
    Otherwise (False, reason): "too short to check" or "not found on the saved page".
    short_ok allows short list items (e.g. brand names), which must match whole words.
    """
    q = normalise(quote)
    if len(q) < (MIN_CHARS_SHORT if short_ok else MIN_CHARS):
        return False, "quote too short to check"
    for source in (page_text, title):
        page = normalise(source or "")
        if not page:
            continue
        if len(q) < MIN_CHARS:                          # short item: whole words only
            if re.search(rf"(?<![\w]){re.escape(q)}(?![\w])", page):
                return True, ""
        elif q in page or q.replace(" ", "") in page.replace(" ", ""):
            return True, ""
    return False, "quote not found on the saved page"


def quote_in_text(quote: str, page_text: str, min_chars: int = MIN_CHARS) -> bool:
    """True when a sentence-like quote is on the page."""
    q = normalise(quote)
    if len(q) < min_chars:
        return False
    page = normalise(page_text)
    return q in page or q.replace(" ", "") in page.replace(" ", "")