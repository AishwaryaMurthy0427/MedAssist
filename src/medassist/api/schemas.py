"""Request and response bodies of the API. The check result is a CheckResponse."""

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


class InjuryRequest(BaseModel):
    """A wound description, answers to the warning-sign questions and an optional photo."""

    message: str = Field(default="", max_length=4000)
    answers: dict[str, Literal["yes", "no", "not_sure"]] = Field(default_factory=dict)
    photo_base64: str | None = Field(default=None, max_length=11_200_000)  # about 8 MB of bytes


class FeedbackRequest(BaseModel):
    request_id: str = Field(max_length=64)
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=500)


class TriageRequest(BaseModel):
    """What is known when a report arrives. All fields are optional."""

    age_years: float | None = Field(None, ge=0, le=125)
    weight_kg: float | None = Field(None, ge=0, le=500)
    n_suspect: int | None = Field(None, ge=0, le=100)
    n_concomitant: int | None = Field(None, ge=0, le=200)
    sex: str | None = Field(None, max_length=10)
    reporter_type: str | None = Field(None, max_length=10)
    report_type: str | None = Field(None, max_length=10)
    country_group: str | None = Field(None, max_length=10)
    ps_ingredient: str | None = Field(None, max_length=200)
    ps_route: str | None = Field(None, max_length=60)
    ps_indication: str | None = Field(None, max_length=200)
