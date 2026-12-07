import json
import logging
import uuid
from pathlib import Path

import pymupdf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field, ValidationError

app = FastAPI(title="AI Resume Analyzer - GPT Workflow")

MAX_FILE_SIZE = 2 * 1024 * 1024
MAX_RESUME_CHARS = 40000


def get_gpt_response(prompt: str) -> str:
    """
    Placeholder for the GPT response.
    Tests will replace this function with a mock.
    """
    raise NotImplementedError("GPT response must be supplied or mocked.")


def get_valid_gpt_result(prompt: str, max_retries: int = 2):
    for attempt in range(max_retries):
        response_text = get_gpt_response(prompt)

        try:
            data = json.loads(response_text)
            result = ResumeResult.model_validate(data)
            return result.model_dump()

        except (json.JSONDecodeError, ValidationError):
            logging.warning(
                "Invalid GPT response. Attempt %s",
                attempt + 1,
            )

    raise HTTPException(
        status_code=502,
        detail="GPT returned invalid JSON after retry.",
    )


class ResumeResult(BaseModel):
    candidate_name: str | None = None
    score: int = Field(ge=0, le=100)
    matched_skills: list[str]
    missing_skills: list[str]
    reasoning: str


def extract_resume_text(filename: str, content: bytes) -> str:
    extension = Path(filename).suffix.lower()

    if extension == ".txt":
        return content.decode("utf-8", errors="replace")

    if extension == ".pdf":
        try:
            with pymupdf.open(stream=content, filetype="pdf") as doc:
                return "\n".join(page.get_text() for page in doc)
        except Exception:
            raise HTTPException(
                status_code=400,
                detail="Could not read the PDF file.",
            )

    raise HTTPException(
        status_code=400,
        detail="Upload only a TXT or PDF resume.",
    )


@app.get("/")
def home():
    return {
        "message": "AI Resume Analyzer",
        "instructions": "Use POST /analyze to prepare a GPT prompt.",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/analyze")
async def analyze_resume(
    job_description: str = Form(...),
    resume_text: str | None = Form(None),
    resume_file: UploadFile | None = File(None),
):
    request_id = str(uuid.uuid4())

    if resume_file and resume_file.filename:
        content = await resume_file.read()

        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Resume file must be smaller than 2 MB.",
            )

        resume_text = extract_resume_text(
            resume_file.filename,
            content,
        )

    if not resume_text or not resume_text.strip():
        raise HTTPException(
            status_code=400,
            detail="Please provide resume text or upload a resume file.",
        )

    if len(resume_text) > MAX_RESUME_CHARS:
        raise HTTPException(
            status_code=413,
            detail="Resume text is too long. Please use a shorter resume.",
        )

    if not job_description.strip():
        raise HTTPException(
            status_code=400,
            detail="Job description cannot be empty.",
        )

    prompt = f"""
You are an accurate and fair AI Resume Analyzer.

TASK:
Compare the candidate's resume with the job description.

JOB DESCRIPTION:
{job_description}

RESUME:
{resume_text}

INSTRUCTIONS:
1. Extract only skills explicitly supported by the resume.
2. Do not invent skills, qualifications, or experience.
3. Match skills based on meaning, not just exact keywords.
4. List required job skills found in the resume under matched_skills.
5. List important required job skills not found under missing_skills.
6. Calculate a score from 0 to 100 based on relevant skills and experience.
7. Do not use a candidate's name, age, gender, photo, or personal background
   to determine the score.
8. Do not assume that missing information means the candidate lacks a skill.
9. Keep reasoning short, clear, and evidence-based.

OUTPUT:
Return ONLY valid JSON in this exact structure:
{{
    "candidate_name": "Candidate name or null",
    "score": 0,
    "matched_skills": [],
    "missing_skills": [],
    "reasoning": "Brief explanation of the score"
}}
"""

    logging.info("Prepared GPT prompt for request %s", request_id)

    return {
        "request_id": request_id,
        "message": "Prompt prepared. Copy it into ChatGPT and paste the JSON response into /validate.",
        "gpt_prompt": prompt,
        "next_step": "/validate",
    }


@app.post("/validate")
def validate_gpt_result(
    gpt_response: str = Form(...),
):
    try:
        data = json.loads(gpt_response)
        result = ResumeResult.model_validate(data)
    except (json.JSONDecodeError, ValidationError):
        raise HTTPException(
            status_code=400,
            detail="GPT response is not valid JSON or does not match the required format.",
        )

    return result.model_dump()
