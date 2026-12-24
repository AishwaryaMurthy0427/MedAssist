"""The response object returned by the API."""

import uuid
from typing import Literal

from pydantic import BaseModel, Field

from medassist.engine.flags import Flag
from medassist.injury.response import InjuryResponse
from medassist.nlu.schemas import UnresolvedItem
from medassist.safety.disclaimers import DEFAULT_DISCLAIMER

Verdict = Literal[
    "EMERGENCY", "SERIOUS_CONCERN", "CAUTION", "POSSIBLE_CONCERN", "NO_CONCERN_FOUND",
    "UNABLE_TO_ASSESS",
]  # fmt: skip


class RecognizedDrug(BaseModel):
    input: str
    ingredient: str
    rxcui: list[str] = Field(default_factory=list)
    match: str
    confidence: float
    question: str | None = None


class CheckResponse(BaseModel):
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    intent: str = ""
    verdict: Verdict
    headline: str
    recognized_drugs: list[RecognizedDrug] = Field(default_factory=list)
    profile_used: dict = Field(default_factory=dict)
    left_out: list[str] = Field(default_factory=list)  # mentions that were not used, and why
    unresolved: list[UnresolvedItem] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)
    notices: list[str] = Field(default_factory=list)  # for example a message that was cut
    reported_events: list[str] = Field(default_factory=list)  # FAERS lines, not part of the verdict
    incomplete_reasons: list[str] = Field(default_factory=list)
    flags: list[Flag] = Field(default_factory=list)
    checked: list[str] = Field(default_factory=list)
    not_checked: list[str] = Field(default_factory=list)
    message: str | None = None  # fixed reply for requests the tool does not handle
    explanation: str = ""
    explanation_source: str = "template"  # llm or template
    trace: list[dict] = Field(default_factory=list)  # steps, timings and fallbacks
    disclaimer_id: str = DEFAULT_DISCLAIMER
    data_versions: dict = Field(default_factory=dict)
    injury: InjuryResponse | None = None  # the injury check, when the message is about a wound
