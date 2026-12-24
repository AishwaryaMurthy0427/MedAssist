"""The response of the injury check, as returned by the API."""

import uuid
from typing import Literal

from pydantic import BaseModel, Field

Level = Literal["EMERGENCY", "URGENT", "SEE_CLINICIAN", "SELF_CARE", "UNABLE_TO_ASSESS"]
Answer = Literal["yes", "no", "not_sure"]


class InjuryQuote(BaseModel):
    source: str  # display name of the page
    heading: str | None = None  # the heading the sentence sits under on the page
    text: str  # word for word from the saved copy of the page
    url: str
    copied: str | None = None  # day the page was copied (YYYY-MM-DD)


class SignState(BaseModel):
    id: str
    question: str
    level: str  # the level this sign leads to when the answer is yes or not sure
    answer: Answer | None = None
    answered_from: Literal["answer", "message"] | None = None
    message_words: str | None = None  # the words of the message that counted as yes
    photo_note: str | None = None
    quotes: list[InjuryQuote] = Field(default_factory=list)


class PhotoSummary(BaseModel):
    status: Literal["used", "not_wound", "unclear", "failed"]
    cues: list[str] = Field(default_factory=list)  # what the photo check pointed to
    note: str
    model: str | None = None


class SourceNote(BaseModel):
    name: str
    url: str
    attribution: str
    licence: str
    licence_url: str | None = None
    copied: str | None = None
    reviewed: str | None = None  # review or update date printed on the page


class InjuryResponse(BaseModel):
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    level: Level
    headline: str
    advice: list[str] = Field(default_factory=list)  # the tool's own sentences
    reasons: list[str] = Field(default_factory=list)  # ids of the signs that set the level
    emergency_categories: list[str] = Field(default_factory=list)  # from the message triage
    signs: list[SignState] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)  # ids of unanswered signs
    first_aid_heading: str | None = None
    first_aid: list[InjuryQuote] = Field(default_factory=list)
    emergency_notes: list[InjuryQuote] = Field(default_factory=list)
    photo: PhotoSummary | None = None
    notices: list[str] = Field(default_factory=list)
    not_checked: list[str] = Field(default_factory=list)
    crisis_line: str = ""
    sources: list[SourceNote] = Field(default_factory=list)
    disclaimer: str = ""
    data_versions: dict = Field(default_factory=dict)
