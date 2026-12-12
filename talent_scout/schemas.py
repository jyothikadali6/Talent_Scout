"""Pydantic models used for every structured LLM interaction and the final brief."""

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


class ClarifyQuestion(BaseModel):
    """One targeted clarifying question and which request field it resolves."""

    question: str = Field(description="A single, specific question for the user")
    field: Literal["role", "location", "seniority", "work_mode", "currency"] = Field(
        description="Which request field the answer updates"
    )


class ClarifyDecision(BaseModel):
    """Decides whether the Step 2 pause happens, and with which questions."""

    needs_clarification: bool
    reason: str = Field(description="One line: why clarification is or is not needed")
    questions: list[ClarifyQuestion] = Field(default_factory=list)

    @field_validator("questions")
    @classmethod
    def cap_questions(cls, v: list[ClarifyQuestion]) -> list[ClarifyQuestion]:
        return v[:3]


class SearchPlan(BaseModel):
    """Search plan drafted before any fetching happens."""

    role_focus: str = Field(description="The specific role being scouted")
    title_variants: list[str] = Field(description="3-6 title variants to search for")
    locations: list[str] = Field(description="Location strings to search, most specific first")
    country: str = Field(description="Adzuna country code: us, gb, in, ...")
    days_back: int = Field(ge=1, le=90)
    target_postings: int = Field(ge=10, le=200)
    notes: str = ""

    @field_validator("title_variants")
    @classmethod
    def at_least_two_titles(cls, v: list[str]) -> list[str]:
        if len(v) < 2:
            raise ValueError("plan needs at least two title variants")
        return v


class PostingSkills(BaseModel):
    posting_id: str
    skills: list[str] = Field(default_factory=list)


class BatchSkills(BaseModel):
    """Skills extracted for one batch of postings, keyed by posting id."""

    postings: list[PostingSkills]


class Insight(BaseModel):
    text: str
    confidence: Literal["High", "Medium", "Low"]
    postings_behind: int = Field(
        ge=0, description="How many real postings support this insight"
    )


class Recommendation(BaseModel):
    job_title: str
    salary_band: str = Field(description="e.g. 'USD 95k - 130k per year'")
    top_skills: list[str]
    rationale: str = ""


class RunNotes(BaseModel):
    questions_asked: list[str] = Field(default_factory=list)
    answers_given: list[str] = Field(default_factory=list)
    postings_analysed: int = 0
    assumptions: list[str] = Field(default_factory=list)


class Brief(BaseModel):
    """The final market brief. Produced via structured output, never free text."""

    summary: str = Field(description="2-3 sentences on this market")
    insights: list[Insight]
    recommendations: Recommendation
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str
    run_notes: RunNotes

    @field_validator("insights")
    @classmethod
    def non_empty(cls, v: list[Insight]) -> list[Insight]:
        if not v:
            raise ValueError("brief must contain at least one insight")
        return v


class SalaryStats(BaseModel):
    disclosed: int
    share_disclosed: float
    median: Optional[float] = None
    p25: Optional[float] = None
    p75: Optional[float] = None
    currency: str = "USD"
