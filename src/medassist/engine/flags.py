"""Flag and evidence objects (part of the response schema)."""

from typing import Literal

from pydantic import BaseModel, Field

FLAG_TYPES = ("DRUG_DRUG", "DUPLICATION", "DRUG_CONDITION", "ALLERGY", "PREGNANCY", "LACTATION",
              "AGE", "RENAL", "HEPATIC", "BOXED_WARNING")  # fmt: skip
SEVERITY_ORDER = {"UNKNOWN": 0, "MINOR": 1, "MODERATE": 2, "SERIOUS": 3}


class Evidence(BaseModel):
    """One piece of support. A label quote is a verbatim substring of the stored label text.

    A DDInter record has no text, so quote is None and record describes the row instead.
    """

    source: Literal["FDA_LABEL", "DDINTER"]
    set_id: str | None = None
    section: str | None = None
    quote: str | None = None
    record: str | None = None
    url: str | None = None
    source_updated: str | None = None
    retrieved_at: str | None = None


class Flag(BaseModel):
    id: str = ""
    type: Literal[FLAG_TYPES]  # type: ignore[valid-type]
    severity: Literal["SERIOUS", "MODERATE", "MINOR", "UNKNOWN"]
    confidence: Literal["HIGH", "MEDIUM", "LOW"]
    drugs: list[str]
    condition: str | None = None
    why_flagged: str
    evidence: list[Evidence] = Field(default_factory=list)
    suggested_action: str
    agreement: str = ""  # which sources found it, see ddi.AGREEMENT
    ddinter_level: str | None = None
    notes: list[str] = Field(default_factory=list)  # for example a disagreement between sources


class InteractionResult(BaseModel):
    flags: list[Flag] = Field(default_factory=list)
    checked: list[str] = Field(default_factory=list)
    not_checked: list[str] = Field(default_factory=list)
    no_label: list[str] = Field(default_factory=list)  # drugs without indexed label text
    no_class: list[str] = Field(default_factory=list)  # drugs with no FDA class in the label data


def renumber(flags):
    """Sort flags worst first and give them ids F1, F2, ... (in place), then return them."""
    flags.sort(key=lambda f: (-SEVERITY_ORDER[f.severity], f.confidence != "HIGH"))
    for n, f in enumerate(flags, 1):
        f.id = f"F{n}"
    return flags
