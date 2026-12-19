"""Label text for the interaction check: the sections that can name another drug."""

import re
from pathlib import Path

import pandas as pd

from medassist.kb.names import fold

ROOT = Path(__file__).resolve().parents[3]
BOXED, CONTRA, DDI = "BOXED_WARNING", "CONTRAINDICATIONS", "DRUG_INTERACTIONS"
SECTIONS = (BOXED, CONTRA, DDI)
SECTION_ORDER = {BOXED: 0, CONTRA: 1, DDI: 2}
CLASS_TAG = re.compile(r"\s*\[[^\]]*\]\s*$")


def newest_index(root=ROOT / "data" / "index"):
    found = sorted(Path(root).glob("*/chunks.parquet"), key=lambda p: p.stat().st_mtime)
    if not found:
        raise FileNotFoundError(f"no index under {root}; run `make index`")
    return found[-1]


def snapshot_ids(root=ROOT / "data" / "raw"):
    """Newest snapshot folder name per source, for example {"ddinter": "2026-12-14"}."""
    return {p.name: max(q.name for q in p.iterdir()) for p in Path(root).glob("*") if p.is_dir()}


class LabelText:
    """Chunks of the three sections, grouped by ingredient set."""

    COLUMNS = [
        "chunk_id",
        "set_id",
        "set_key",
        "section",
        "also",
        "text",
        "url",
        "effective_time",
        "source",
    ]

    def __init__(self, chunks, sections=SECTIONS):
        sections = tuple(sections)
        keep = chunks[chunks.section.isin(sections) | chunks.also.isin(sections)]
        self.by_set = {}
        seen = set()
        for r in keep.itertuples():
            section = r.section if r.section in sections else r.also
            if (r.set_id, section, r.text) in seen:
                continue
            seen.add((r.set_id, section, r.text))
            self.by_set.setdefault(r.set_key, []).append(
                {
                    "chunk_id": getattr(r, "chunk_id", None),
                    "set_id": r.set_id,
                    "section": section,
                    "text": r.text,
                    "url": r.url,
                    "effective_time": r.effective_time,
                    "source": r.source,
                }  # fmt: skip
            )
        self.indexed = set(chunks.set_key)  # sets with any label text, even without these sections

    @classmethod
    def load(cls, path=None, sections=SECTIONS):
        return cls(pd.read_parquet(path or newest_index(), columns=cls.COLUMNS), sections)

    def has_label(self, key):
        return key in self.indexed

    def chunks(self, key):
        return self.by_set.get(key, [])


def date_text(yyyymmdd):
    s = str(yyyymmdd)
    return f"{s[:4]}-{s[4:6]}-{s[6:8]}" if len(s) == 8 else s


def phrase_regex(phrase):
    """Case-insensitive pattern that tolerates plural, hyphen and space differences."""
    toks = [t for t in re.split(r"[\s\-]+", fold(phrase).rstrip("s")) if t]
    gap, parts, i = r"[\s\-]+", [], 0
    while i < len(toks):
        if toks[i : i + 2] == ["cytochrome", "p450"] and i + 2 < len(toks):
            x = re.escape(toks[i + 2])
            parts.append(rf"(?:cytochrome{gap}p450{gap}{x}|cyp[\s\-]?{x})")
            i += 3
        else:
            parts.append(re.escape(toks[i]))
            i += 1
    return r"(?<![a-z0-9])" + gap.join(parts) + r"s?(?![a-z0-9])"


def class_phrase(class_name):
    return CLASS_TAG.sub("", class_name).strip()


def sentence_around(text, start, end, reach=350):
    """The sentence (or line) holding text[start:end], cut to a bounded length."""
    left = max(text.rfind(". ", 0, start), text.rfind("\n", 0, start))
    left = left + 1 if left >= start - reach and left != -1 else max(0, start - reach // 2)
    cuts = [i for i in (text.find(". ", end), text.find("\n", end)) if i != -1]
    right = min(cuts) + 1 if cuts and min(cuts) <= end + reach else min(len(text), end + reach // 2)
    return text[left:right].strip()


CLASS_ALIASES = ROOT / "configs" / "class_aliases.csv"


def load_class_aliases(path=CLASS_ALIASES):
    """{folded FDA class phrase: [wording labels use]} from configs/class_aliases.csv."""
    out = {}
    if Path(path).exists():
        for r in pd.read_csv(path).itertuples():
            out.setdefault(fold(r.fda_class), []).append(r.label_wording)
    return out


class Terms:
    """Names that stand for an ingredient set in label text, and its FDA class phrases."""

    def __init__(self, aliases, classes, words, class_aliases=None):
        self.classes = classes
        self.class_aliases = load_class_aliases() if class_aliases is None else class_aliases
        self.words = words
        self.alias_of = {}
        single = aliases[~aliases.set_key.str.contains(r" \+ ", regex=True)]
        for r in single.itertuples():
            if r.kind == "brand_stem":
                continue
            n = len(r.alias_norm.split())
            ok = len(r.alias_norm) >= 4 and (
                (r.kind == "brand" and n == 1 and not words.common(r.alias_norm))
                or (r.kind in ("generic", "rxnorm", "seed") and n <= 4)
            )
            if ok:
                self.alias_of.setdefault(r.set_key, set()).add(r.alias_norm)
        self._names, self._classes = {}, {}

    def names(self, key):
        if key not in self._names:
            found = set()
            for part in key.split(" + "):
                found.add(part)
                found |= self.alias_of.get(part, set())
            found |= self.alias_of.get(key, set())
            found = {n for n in found if len(n) >= 3}
            self._names[key] = (
                re.compile("|".join(phrase_regex(n) for n in sorted(found, key=len, reverse=True)),
                           re.I) if found else None
            )  # fmt: skip
        return self._names[key]

    def class_patterns(self, key):
        """[(phrase, compiled regex)] for the FDA classes of an ingredient set."""
        if key not in self._classes:
            out, seen = [], set()
            for _, name in self.classes.classes_of(key):
                phrase = class_phrase(name)
                if phrase.lower() in seen or len(phrase) < 6:
                    continue
                seen.add(phrase.lower())
                wordings = [phrase, *self.class_aliases.get(fold(phrase), [])]
                rx = "|".join(phrase_regex(w) for w in wordings)
                out.append((phrase, re.compile(rx, re.I)))
            self._classes[key] = out
        return self._classes[key]
