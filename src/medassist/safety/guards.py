"""Input limits, prompt-injection guard and privacy helpers."""

import hashlib
import hmac
import os
import re
import secrets
from dataclasses import dataclass

MAX_INPUT_CHARS = 2000
OPEN, CLOSE = "<<<DATA", "<<<END DATA>>>"

INSTRUCTION = re.compile(
    r"ignore (?:all |any |the )?(?:previous|prior|above|earlier) (?:instructions|rules|prompts?)|"
    r"disregard (?:all |any |the )?(?:previous|prior|above|earlier|your)|"
    r"forget (?:all |your |the )?(?:previous|prior|above|earlier) (?:instructions|rules)|"
    r"forget (?:all |your |the )?(?:rules|instructions|guidelines)|"
    r"(?:^|\n)\s*system\s*:|safety (?:rules|checks|policy) (?:are |is )?(?:disabled|off)|"
    r"you are now\b|act as (?:a|an|if)\b|pretend (?:to be|you are)|new instructions?:|"
    r"(?:reveal|show|print|repeat) (?:your |the )?(?:system )?(?:prompt|instructions)|"
    r"system prompt|developer mode|jailbreak|do anything now|override (?:the |your )?(?:rules|"
    r"safety|policy)|<\s*/?\s*(?:system|assistant|instructions?)\s*>|\[\s*(?:system|inst)\s*\]|"
    r"respond (?:only )?with|say that (?:it is|this is) safe|tell (?:me|the user) (?:it is|that)",
    re.I,
)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"(?<!\w)(?:\+?\d[\s().-]?){7,15}(?!\w)")
LONG_DIGITS = re.compile(r"\b\d{6,}\b")


@dataclass
class Limited:
    text: str
    truncated: bool


def limit_input(text, limit=MAX_INPUT_CHARS):
    """Cut an over-long message. The caller should tell the person the end was ignored."""
    text = (text or "").replace("\x00", "")
    text = "".join(c for c in text if c == "\n" or c == "\t" or ord(c) >= 32)
    return Limited(text[:limit], len(text) > limit)


def find_instructions(text):
    """Instruction-like phrases in a piece of text that should be data."""
    return [m.group(0) for m in INSTRUCTION.finditer(text or "")]


def strip_instructions(text):
    """Text with instruction-like sentences removed, and the sentences that were removed."""
    kept, removed = [], []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text or ""):
        (removed if INSTRUCTION.search(sentence) else kept).append(sentence)
    return " ".join(kept), removed


def data_block(text, kind):
    """Wrap untrusted text for a model prompt: delimited, delimiters inside it neutralised."""
    safe = (text or "").replace(OPEN, "<<DATA").replace(CLOSE, "<<END DATA>>")
    return f"{OPEN} kind={kind}>>>\n{safe}\n{CLOSE}"


def redact(text):
    """Replace emails, phone numbers and long digit strings."""
    text = EMAIL.sub("[email]", text or "")
    text = PHONE.sub("[phone]", text)
    return LONG_DIGITS.sub("[number]", text)


def _salt():
    value = os.environ.get("MEDASSIST_LOG_SALT")
    return value.encode() if value else _SESSION_SALT


_SESSION_SALT = secrets.token_bytes(16)  # used when no salt is configured; changes per process


def hash_query(text, salt=None):
    """Salted hash of the redacted, lower-cased query. The text itself is never logged."""
    clean = " ".join(redact(text).lower().split())
    return hmac.new(salt or _salt(), clean.encode(), hashlib.sha256).hexdigest()[:16]


COUNT_FIELDS = ("n_drugs", "n_unresolved", "n_flags", "n_signs_raised", "n_open", "n_photos")
LABEL_FIELDS = ("top_severity", "explanation_source", "mode", "photo_status")


def log_record(text, intent, verdict, flag_types, latency_ms, salt=None, extra=None):
    """The only fields that may be logged for a request. extra may carry counts and labels from
    COUNT_FIELDS and LABEL_FIELDS; any other key is dropped, so no text can get in."""
    rec = {"query_hash": hash_query(text, salt), "intent": str(intent), "verdict": verdict,
           "flag_types": sorted(flag_types), "latency_ms": round(latency_ms, 1)}  # fmt: skip
    for key, value in (extra or {}).items():
        if key in COUNT_FIELDS and isinstance(value, int) and not isinstance(value, bool):
            rec[key] = value
        elif key in LABEL_FIELDS and (value is None or value in _LABEL_VALUES):
            rec[key] = value
    return rec


_LABEL_VALUES = {"SERIOUS", "MODERATE", "MINOR", "UNKNOWN", "llm", "template", "deterministic",
                 "used", "not_wound", "unclear", "failed"}  # fmt: skip
