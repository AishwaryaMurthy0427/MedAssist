"""Checks on a model's explanation. Any failure sends the response back to the template."""

import re

from medassist.safety import language

QUOTED = re.compile(r"\"([^\"]{3,})\"|“([^”]{3,})”")
FLAG_REF = re.compile(r"\[F(\d+)\]")
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
MAX_CHARS = 1600
REASSURING = re.compile(r"\bno (?:specific |significant )?concern|\bnot a concern\b", re.I)


def norm(text):
    return " ".join((text or "").lower().replace("’", "'").split()).strip(" .,;:")


def evidence_text(flags):
    return [norm(e.quote) for f in flags for e in f.evidence if e.quote]


def allowed_numbers(flags, profile_text=""):
    """Numbers the model may use: those in the flag text, the quotes and the profile."""
    parts = [f.why_flagged + " " + f.suggested_action for f in flags]
    parts += [e.quote or "" for f in flags for e in f.evidence]
    blob = " ".join([*parts, profile_text])
    return set(NUMBER.findall(blob))


def verify(text, flags, profile_text=""):
    """List of failure reasons; an empty list means the explanation passes."""
    problems = []
    if not text or not text.strip():
        return ["empty explanation"]
    if len(text) > MAX_CHARS:
        problems.append("too long")
    ids = {f.id for f in flags}
    used = {f"F{n}" for n in FLAG_REF.findall(text)}
    if ids - used:
        problems.append(f"flags not mentioned: {sorted(ids - used)}")
    if used - ids:
        problems.append(f"unknown flag ids: {sorted(used - ids)}")
    stored = evidence_text(flags)
    for m in QUOTED.finditer(text):
        q = norm(m.group(1) or m.group(2))
        if q and not any(q in s for s in stored):
            problems.append(f"quote not in the evidence: {q[:60]!r}")
    for v in language.violations(text):
        problems.append(f"banned phrase: {v.rule} ({v.text[:40]!r})")
    if flags and REASSURING.search(text):
        problems.append("reassuring wording next to a flag")
    ok = allowed_numbers(flags, profile_text)
    body = FLAG_REF.sub("", text)
    extra = [n for n in NUMBER.findall(body) if n not in ok]
    if extra:
        problems.append(f"numbers not in the flags: {extra[:3]}")
    return problems
