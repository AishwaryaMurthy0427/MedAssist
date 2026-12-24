"""The warning-sign table (configs/injury_signs.yaml) and the saved pages it quotes.

The table is the only place where an advice level is set. A quote must appear word for word on
the newest saved copy of its page; tests/data and make injury-pages check this after a refresh.
"""

import json
import re
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path

import yaml

from medassist.injury.source import page_text

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs" / "injury_signs.yaml"
SNAPSHOTS = ROOT / "data" / "raw" / "injury"
LEVELS = ["SELF_CARE", "SEE_CLINICIAN", "URGENT", "EMERGENCY"]  # lowest first
ANSWERS = ("yes", "no", "not_sure")


@dataclass(frozen=True)
class Quote:
    source: str
    text: str
    heading: str | None = None  # the heading the sentence sits under on the page


@dataclass(frozen=True)
class Sign:
    id: str
    level: str
    ask: str
    quotes: tuple
    words: tuple  # compiled patterns: phrases in a message that count as "yes"
    photo: tuple  # visual cues that may point to this sign


@dataclass(frozen=True)
class Table:
    sources: dict
    headings: dict
    signs: tuple
    self_care: dict
    emergency_notes: dict
    bleeding_steps: dict

    def sign(self, sign_id):
        return next(s for s in self.signs if s.id == sign_id)

    @property
    def ids(self):
        return [s.id for s in self.signs]

    def all_quotes(self):
        """(source, text) for every sentence the check can show, headings included."""
        out = [("nhs", h) for h in self.headings.values()]
        for s in self.signs:
            out += [(q.source, q.text) for q in s.quotes]
        for part in (self.self_care, self.bleeding_steps):
            out.append((part["source"], part["heading"]))
            out += [(part["source"], x) for x in part["steps"]]
        out += [(self.emergency_notes["source"], x) for x in self.emergency_notes["lines"]]
        return out


def _sign(raw, headings):
    if raw["level"] not in LEVELS[1:]:
        raise ValueError(f"sign {raw['id']}: unknown level {raw['level']}")
    quotes = tuple(
        Quote(q["source"], q["text"], headings.get(q["heading"]) if q.get("heading") else None)
        for q in raw["quotes"]
    )
    words = tuple(re.compile(p, re.I) for p in raw.get("words") or [])
    return Sign(raw["id"], raw["level"], raw["ask"], quotes, words, tuple(raw.get("photo") or []))


@lru_cache(maxsize=2)
def load(path=CONFIG):
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    headings = raw["headings"]
    signs = tuple(_sign(s, headings) for s in raw["signs"])
    if len({s.id for s in signs}) != len(signs):
        raise ValueError("sign ids must be unique")
    for s in signs:
        for q in s.quotes:
            if q.source not in raw["sources"]:
                raise ValueError(f"sign {s.id}: unknown source {q.source}")
    return Table(raw["sources"], headings, signs, raw["self_care"], raw["emergency_notes"],
                 raw["bleeding_steps"])  # fmt: skip


def snapshots(root=SNAPSHOTS):
    """Day folders that have a manifest, oldest first."""
    return sorted(p for p in Path(root).glob("*") if (p / "MANIFEST.json").exists())


def newest_snapshot(root=SNAPSHOTS):
    """The newest day folder that has a manifest, or None."""
    days = snapshots(root)
    return days[-1] if days else None


@lru_cache(maxsize=4)
def source_dates(root=SNAPSHOTS):
    """{source key: {"copied": YYYY-MM-DD, "reviewed": YYYY-MM-DD or None}} shown with quotes.

    For each source the dates come from the newest saved copy of its page that still has every
    quote of that source word for word, so the copy date next to a quote is a day the quote was
    on the page. A newer copy that lacks a quote is passed over: the page has changed and the
    table needs updating (make injury-pages says so). With no such copy on this machine, the
    dates recorded in the table are used.
    """
    table = load()
    out = {key: {"copied": src.get("copied"), "reviewed": src.get("reviewed")}
           for key, src in table.sources.items()}  # fmt: skip
    todo = set(out)
    for folder in reversed(snapshots(root)):
        files = json.loads((folder / "MANIFEST.json").read_text(encoding="utf-8"))["files"]
        changed = {source for source, _ in missing_quotes(table, folder)}
        for key in sorted(todo - changed):
            info = files.get(table.sources[key]["file"])
            if info:
                out[key] = {"copied": info["retrieved_at"][:10], "reviewed": info["source_updated"]}
                todo.discard(key)
        if not todo:
            break
    return out


def missing_quotes(table, folder):
    """Quotes that are not word for word on the saved page, as (source, text)."""
    texts = {}
    for key, src in table.sources.items():
        path = Path(folder) / src["file"]
        texts[key] = page_text(path.read_text(encoding="utf-8")) if path.exists() else ""
    return [(s, t) for s, t in table.all_quotes() if t not in texts[s]]


def as_at(day):
    """The copy date in the DD/MM/YY form shown next to NHS text."""
    return date.fromisoformat(day).strftime("%d/%m/%y") if day else "unknown date"
