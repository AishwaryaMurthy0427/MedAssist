"""Request and response bodies of the API. The check result is the CheckResponse of section 6.2."""

from typing import Literal

from pydantic import BaseModel, Field

from medassist.safety.response import CheckResponse


class ProfileInput(BaseModel):
    """A profile typed by name; every name is resolved by the same code as free text."""

    conditions: list[str] = Field(default_factory=list, max_length=30)
    allergies: list[str] = Field(default_factory=list, max_length=30)
    current_meds: list[str] = Field(default_factory=list, max_length=30)
    age_group: Literal["pediatric", "adult", "geriatric"] | None = None
    sex: Literal["female", "male"] | None = None
    pregnancy: bool | None = None
    lactation: bool | None = None
    renal_status: Literal["impaired"] | None = None
    hepatic_status: Literal["impaired"] | None = None


class CheckRequest(BaseModel):
    message: str = Field(max_length=4000)
    profile: ProfileInput | None = None


class AskRequest(BaseModel):
    message: str = Field(max_length=4000)
    session_id: str | None = None


class AskResponse(BaseModel):
    session_id: str
    needs_clarification: bool
    questions: list[str]
    response: CheckResponse


class FeedbackRequest(BaseModel):
    request_id: str = Field(max_length=64)
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=500)
