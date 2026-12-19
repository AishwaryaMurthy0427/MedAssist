"""Checks of the drugs against the patient profile: conditions, allergies, population."""

from pathlib import Path

import pandas as pd

from medassist.engine.allergy import AllergyEngine
from medassist.engine.ddc import ConditionTerms, DrugConditionEngine
from medassist.engine.flags import InteractionResult, renumber
from medassist.engine.labels import LabelText, Terms, snapshot_ids
from medassist.engine.population import PopulationEngine, kinds_for
from medassist.index.sections import (
    BOXED,
    CONTRA,
    DDI,
    GER,
    HEPATIC,
    LACT,
    OTHER,
    PED,
    PREG,
    RENAL,
    WARN,
)  # fmt: skip
from medassist.kb.classes import ClassIndex
from medassist.kb.conditions import ConditionIndex
from medassist.kb.ingredients import KB_DIR
from medassist.kb.words import WordStats

SECTIONS = (BOXED, CONTRA, WARN, DDI, PREG, LACT, PED, GER, RENAL, HEPATIC, OTHER)
NOT_CHECKED = ["dose", "timing of doses", "whether a condition is currently controlled"]


def key_of(drug):
    return drug if isinstance(drug, str) else drug.set_key


def name_of(drug):
    return drug if isinstance(drug, str) else (drug.input or drug.set_key)


def covered(flag, seen):
    """True when the flag only repeats label sentences that a condition flag already quotes."""
    strong = [e.quote for e in flag.evidence if e.section in (CONTRA, BOXED, WARN)]
    return bool(strong) and all(q in seen for q in strong) and flag.agreement == "label_strong"


class ProfileEngine:
    def __init__(self, labels, conditions, terms, classes, snapshots=None, broader=True):
        snap = snapshots or {}
        self.labels = labels
        cterms = ConditionTerms(conditions, synonyms=True, broader=broader)
        self.ddc = DrugConditionEngine(labels, cterms, snap)
        self.allergy = AllergyEngine(labels, terms, classes, snap)
        self.population = PopulationEngine(labels, snap)

    @classmethod
    def load(cls, folder=KB_DIR, index_chunks=None, broader=True):
        folder = Path(folder)
        classes = ClassIndex.load(folder)
        terms = Terms(pd.read_parquet(folder / "aliases.parquet"), classes, WordStats.load(folder))
        labels = LabelText.load(index_chunks, SECTIONS)
        return cls(labels, ConditionIndex.load(folder), terms, classes, snapshot_ids(), broader)

    def check(self, drugs, profile):
        """Flags for every drug against the profile, plus what could not be checked."""
        flags, gaps, no_label = [], [], []
        for drug in drugs:
            key, name = key_of(drug), name_of(drug)
            if not self.ddc.label_keys(key):
                no_label.append(name)
                continue
            drug_flags = []
            for ref in profile.conditions:
                f = self.ddc.check(key, name, ref)
                if f:
                    drug_flags.append(f)
            for allergen in profile.allergies:
                f = self.allergy.check(
                    key, name, allergen.set_key, allergen.input or allergen.set_key
                )
                if f:
                    drug_flags.append(f)
            seen = {e.quote for f in drug_flags for e in f.evidence}
            for kind in kinds_for(profile):
                f, gap = self.population.check(key, name, kind)
                if gap:
                    gaps.append(gap)
                if f and not covered(f, seen):
                    drug_flags.append(f)
            flags += drug_flags
        checked = []
        if profile.conditions:
            checked.append("drug-condition (label contraindications, boxed warning, warnings)")
        if profile.allergies:
            checked.append("allergy (ingredient, FDA class, label hypersensitivity text)")
        checked += [f"population: {k}" for k in kinds_for(profile)]
        return InteractionResult(flags=renumber(flags), checked=checked,
                                 not_checked=NOT_CHECKED + gaps, no_label=no_label)  # fmt: skip
