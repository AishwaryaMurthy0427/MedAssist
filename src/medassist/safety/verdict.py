"""The verdict policy. Deterministic and table-tested."""

from dataclasses import dataclass, field

VERDICTS = ("EMERGENCY", "SERIOUS_CONCERN", "CAUTION", "POSSIBLE_CONCERN", "NO_CONCERN_FOUND",
            "UNABLE_TO_ASSESS")  # fmt: skip


@dataclass
class VerdictInput:
    flags: list = field(default_factory=list)  # objects with severity and confidence
    n_drugs: int = 0  # recognised drugs
    emergency: bool = False
    unresolved: int = 0  # drugs, conditions or allergens that were not recognised or are ambiguous
    clarifications: int = 0  # open questions about the profile (for example an uncertain allergy)
    no_label: int = 0  # recognised drugs without label text in the index
    no_class: list = field(
        default_factory=list
    )  # drugs whose class-named interactions were not checked
    checks_completed: bool = True  # every check ran to completion
    parser_failed: bool = False
    index_loaded: bool = True


@dataclass
class VerdictResult:
    verdict: str
    reasons: list = field(default_factory=list)  # why the result is incomplete or unable


def incomplete_reasons(v):
    reasons = []
    if v.n_drugs == 0:
        reasons.append("no medicine was recognised")
    if v.unresolved:
        reasons.append(f"{v.unresolved} item(s) were not recognised or are ambiguous")
    if v.clarifications:
        reasons.append(f"{v.clarifications} question(s) about the profile are still open")
    if v.no_label:
        reasons.append(f"{v.no_label} medicine(s) have no label text in the index")
    if v.no_class:
        reasons.append(
            "interactions that labels name only by drug class could not be checked "
            "for " + ", ".join(v.no_class) + " (no FDA class in the label data)"
        )
    if not v.checks_completed:
        reasons.append("a check did not run to completion")
    return reasons


def decide(v):
    """One verdict from the flags and the state of the request.

    Order: an emergency wins; a parser failure or a missing index makes the result unusable;
    then any flag decides (an incomplete request never hides a flag, but the reasons stay
    attached); with no flag, an incomplete request is UNABLE_TO_ASSESS; only a complete
    request without flags can be NO_CONCERN_FOUND.
    """
    if v.emergency:
        return VerdictResult("EMERGENCY")
    if v.parser_failed or not v.index_loaded:
        why = "the request could not be read" if v.parser_failed else "the index is not loaded"
        return VerdictResult("UNABLE_TO_ASSESS", [why])
    reasons = incomplete_reasons(v)
    flags = v.flags
    if any(f.severity == "SERIOUS" and f.confidence in ("HIGH", "MEDIUM") for f in flags):
        return VerdictResult("SERIOUS_CONCERN", reasons)
    if any(f.severity == "MODERATE" or (f.severity == "SERIOUS" and f.confidence == "LOW")
           for f in flags):  # fmt: skip
        return VerdictResult("CAUTION", reasons)
    if flags:
        return VerdictResult("POSSIBLE_CONCERN", reasons)
    if reasons:
        return VerdictResult("UNABLE_TO_ASSESS", reasons)
    return VerdictResult("NO_CONCERN_FOUND")
