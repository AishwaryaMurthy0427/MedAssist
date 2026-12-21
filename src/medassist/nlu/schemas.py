"""Typed objects between the user's words and the checking code."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class Intent(StrEnum):
    CHECK_COMBINATION = "CHECK_COMBINATION"
    CHECK_DRUG_WITH_HISTORY = "CHECK_DRUG_WITH_HISTORY"
    CHECK_MED_LIST = "CHECK_MED_LIST"
    LABEL_QUESTION = "LABEL_QUESTION"
    UNSUPPORTED = "UNSUPPORTED"


class ResolvedDrug(BaseModel):
    input: str
    ingredients: list[str]
    set_key: str
    rxcuis: list[str] = Field(default_factory=list)
    match: Literal["exact", "alias", "normalized", "fuzzy"]
    confidence: float
    question: str | None = None  # set when the person has to confirm the reading
    source: Literal["french"] | None = None  # name read through the French medicine database


class ConditionRef(BaseModel):
    input: str
    ui: str
    name: str
    match: str
    status: Literal["current", "past"] = "current"


class UnresolvedItem(BaseModel):
    input: str
    kind: Literal["drug", "condition", "allergy"]
    candidates: list[str] = Field(default_factory=list)
    question: str


class ExcludedMention(BaseModel):
    """Something the person wrote that was left out of the profile, and why."""

    text: str
    kind: Literal["condition", "drug", "allergy", "pregnancy", "lactation", "age"]
    reason: Literal["negated", "family", "other_person", "uncertain", "planning", "past"]
    key: str | None = None  # condition ui or drug set_key, so a correction can remove it


class PatientProfile(BaseModel):
    age_group: Literal["pediatric", "adult", "geriatric"] | None = None
    sex: Literal["female", "male"] | None = None
    pregnancy: bool | None = None
    lactation: bool | None = None
    conditions: list[ConditionRef] = Field(default_factory=list)
    allergies: list[ResolvedDrug] = Field(default_factory=list)
    renal_status: Literal["impaired"] | None = None
    hepatic_status: Literal["impaired"] | None = None
    current_meds: list[ResolvedDrug] = Field(default_factory=list)

    def has_history(self):
        """True when there is anything besides medicines that a label check can use."""
        return bool(
            self.conditions or self.allergies or self.age_group or self.pregnancy
            or self.lactation or self.renal_status or self.hepatic_status
        )  # fmt: skip


class ParsedRequest(BaseModel):
    intent: Intent
    drugs_asked: list[ResolvedDrug] = Field(default_factory=list)
    profile_delta: PatientProfile = Field(default_factory=PatientProfile)
    unresolved: list[UnresolvedItem] = Field(default_factory=list)
    excluded: list[ExcludedMention] = Field(default_factory=list)
    clarifications: list[str] = Field(default_factory=list)
    query_terms: list[str] = Field(default_factory=list)
    declined: list[str] = Field(default_factory=list)  # reason codes of unsupported parts
    message: str | None = None  # fixed reply for the unsupported parts
    free_text: str
    parser: str = "rules"
