"""Turn a drug or condition string into a Resolved or Unresolved object (knowledge-base data)."""

from pathlib import Path

import pandas as pd

from medassist.kb.conditions import ConditionIndex
from medassist.kb.ingredients import KB_DIR
from medassist.kb.match import NameIndex
from medassist.kb.names import fold, normalize
from medassist.kb.words import WordStats
from medassist.nlu.schemas import ConditionRef, ResolvedDrug, UnresolvedItem

FUNCTION_WORDS = set(
    """a an the and or but if so as at by for from in into of on onto to up with without is are was
    were be been being am do does did have has had can could may might must shall should will would
    i me my we our you your he him his she her they them their it its this that these those there
    here what which who whom how why when where not no yes any some all also just only very too then
    than about again still""".split()
)
MIN_SHORT = 4  # a condition word shorter than this counts only as an explicit abbreviation
GENERIC_CONDITIONS = {"disease", "diseases", "syndrome", "disorder", "disorders", "illness"}


class Normalizer:
    def __init__(self, drugs: NameIndex, conditions: ConditionIndex, words: WordStats,
                 scope=(), rxcui=None):  # fmt: skip
        self.drugs, self.conditions, self.words = drugs, conditions, words
        self.scope = {normalize(n) for n in scope}
        self.rxcui = rxcui or {}

    @classmethod
    def load(cls, folder=KB_DIR, scope_file=None):
        folder = Path(folder)
        root = Path(__file__).resolve().parents[3]
        scope = pd.read_csv(scope_file or root / "configs" / "scope_ingredients.csv").ingredient
        rx = pd.read_parquet(folder / "rxnorm_ingredients.parquet")
        return cls(
            NameIndex.load(folder), ConditionIndex.load(folder), WordStats.load(folder),
            scope, dict(zip(rx.ingredient, rx.rxcui.astype(str), strict=True)),
        )  # fmt: skip

    def looks_like_drug(self, phrase):
        """Is it worth treating this piece of free text as a drug name?

        Words that are common in label text ("night", "stop", "stomach") are brand names of
        some products too, so they are only accepted as exact names of in-scope ingredients.
        Rare words are accepted: a missed medicine is worse than a visible wrong reading.
        """
        found = self.drugs.strict_entries(phrase)
        if not found:
            return False
        if all(self.words.common(w) for w in fold(phrase).split()):
            return any(kind == "name" and key in self.scope for key, (_, kind) in found.items())
        return True

    def drug(self, text):
        m = self.drugs.resolve(text)
        if m.status == "resolved":
            codes = [self.rxcui[i] for i in m.ingredients if i in self.rxcui]
            return ResolvedDrug(
                input=text, ingredients=list(m.ingredients), set_key=m.set_key, rxcuis=codes,
                match=m.match, confidence=m.confidence, question=m.question, source=m.source,
            )  # fmt: skip
        return UnresolvedItem(input=text, kind="drug", candidates=list(m.candidates),
                              question=m.question)  # fmt: skip

    def allergen(self, text):
        out = self.drug(text)
        if isinstance(out, UnresolvedItem):
            out.kind = "allergy"
        return out

    def looks_like_condition(self, phrase):
        q = fold(phrase)
        if q in GENERIC_CONDITIONS:
            return False
        if " " not in q and (
            q in FUNCTION_WORDS or (len(q) < MIN_SHORT and q not in self.conditions.abbreviations)
        ):
            return False
        return bool(self.conditions.exact(phrase))

    def condition(self, text, status="current"):
        r = self.conditions.resolve(text)
        if r["status"] == "resolved":
            ui = r["uis"][0]
            return ConditionRef(input=text, ui=ui, name=self.conditions.name(ui), match=r["match"],
                                status=status)  # fmt: skip
        names = r["candidates"] or [self.conditions.name(u) for u in r["uis"]]
        if names:
            question = f"Which do you mean by '{text}': {', '.join(names)}?"
        else:
            question = f"I do not recognise '{text}' as a condition. Please use the usual name."
        return UnresolvedItem(input=text, kind="condition", candidates=names, question=question)

    def condition_is_under(self, ref, ancestor):
        """True when the condition is the named MeSH descriptor or sits below it."""
        return ref.name == ancestor or ancestor in self.conditions.broader(ref.ui)

    def organ_status(self, conditions):
        """(renal, hepatic) from current conditions that sit under the kidney or liver diseases."""
        current = [c for c in conditions if c.status == "current"]
        renal = any(self.condition_is_under(c, "Kidney Diseases") for c in current)
        hepatic = any(self.condition_is_under(c, "Liver Diseases") for c in current)
        return ("impaired" if renal else None), ("impaired" if hepatic else None)
