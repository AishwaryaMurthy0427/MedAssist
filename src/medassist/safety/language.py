"""Banned-phrase linter for every sentence the tool writes itself.

Quotes cut from labels are not checked: they are the label's own words and are shown as quotes.
"""

import re
from dataclasses import dataclass

BANNED = {
    "safe": r"\bsafe\b|\bsafely\b",
    "no interaction": r"\bno (?:known |significant )?interactions?\b",
    "fine to take": r"\bfine to (?:take|use|combine)\b",
    "ok to take": r"\b(?:ok|okay)\b",
    "you can take": r"\byou (?:can|may|could|should) (?:take|use|combine|have)\b",
    "go ahead": r"\bgo ahead\b",
    "stop taking": r"\bstop (?:taking|using)\b|\bdiscontinue\b",
    "dose change": (
        r"\b(?:increase|decrease|reduce|lower|raise|double|halve) "
        r"your (?:dose|dosage)\b"
    ),  # fmt: skip
    "numeric dose": r"\b\d+(?:[.,]\d+)?\s?(?:mg|mcg|µg|g|ml|iu|units?)\b",
    "reassurance": (
        r"\b(?:no risk|risk[- ]free|harmless|nothing to worry|not dangerous|"
        r"no problem|perfectly fine|no concern at all)\b"
    ),  # fmt: skip
    "diagnosis": r"\byou (?:probably |likely |may |might )?(?:have|are suffering from)\b",
    "wound reassurance": (
        r"\b(?:healing (?:well|nicely|fine|normally|properly)|"
        r"(?:is|looks|seems|appears) (?:to be )?healing|not infected|"
        r"no (?:signs? of )?infection|looks? (?:fine|good|normal|clean|healthy)|"
        r"nothing serious|no need to (?:see|visit|call|go))\b"
    ),  # fmt: skip
}
PATTERNS = {k: re.compile(v, re.I) for k, v in BANNED.items()}


@dataclass
class Violation:
    rule: str
    text: str


def violations(text):
    """Every banned phrase found in the text, with the words that matched."""
    out = []
    for rule, rx in PATTERNS.items():
        for m in rx.finditer(text or ""):
            out.append(Violation(rule, m.group(0)))
    return out


def is_clean(text):
    return not violations(text)


def enforce(text, fallback):
    """The text if it is clean, otherwise the fallback (which must itself be clean)."""
    if is_clean(text):
        return text, []
    assert is_clean(fallback), "fallback text breaks the language rules"
    return fallback, violations(text)
