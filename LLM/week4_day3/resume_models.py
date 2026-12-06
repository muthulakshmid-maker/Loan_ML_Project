from pydantic import BaseModel, Field


class ResumeData(BaseModel):
    candidate_name: str | None = None

    skills: list[str] = Field(min_length=1)

    years_of_experience: float | None = Field(default=None, ge=0, le=50)

    education: list[str] = Field(default_factory=list)

    strengths: list[str] = Field(default_factory=list)

    gaps: list[str] = Field(default_factory=list)
