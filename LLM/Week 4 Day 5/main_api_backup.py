import logging
import asyncio
import json
import os
from pathlib import Path

import pymupdf
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")

if not API_KEY:
    raise RuntimeError("OPENAI_API_KEY is missing from .env")

client = OpenAI(api_key=API_KEY, timeout=30.0)

app = FastAPI(
    title="AI Resume Analyzer",
    description="Resume analysis API using GPT",
    version="1.0.0",
)


class ResumeResult(BaseModel):
    candidate_name: str | None = None
    score: int = Field(ge=0, le=100)
    matched_skills: list[str]
    missing_skills: list[str]
    reasoning: str


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/analyze")
async def analyze_resume(
    job_description: str = Form(...),
    resume_text: str | None = Form(None),
    resume_file: UploadFile | None = File(None),
):
    if not job_description.strip():
        raise HTTPException(
            status_code=400,
            detail="Job description is required.",
        )

    if not resume_text and not resume_file:
        raise HTTPException(
            status_code=400,
            detail="Please provide a resume file or resume text.",
        )

    if resume_file:
        allowed_extensions = {".txt", ".pdf"}
        extension = Path(resume_file.filename or "").suffix.lower()

        if extension not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail="Only TXT and PDF files are allowed.",
            )

        content = await resume_file.read()

        if len(content) > 2 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Resume file exceeds the 2 MB limit.",
            )

        if extension == ".txt":
            resume_text = content.decode("utf-8", errors="replace")

        elif extension == ".pdf":
            try:
                with pymupdf.open(stream=content, filetype="pdf") as document:
                    resume_text = "\n".join(page.get_text() for page in document)
            except Exception:
                raise HTTPException(
                    status_code=400,
                    detail="Could not read the PDF file.",
                )

    resume_text = (resume_text or "").strip()

    if not resume_text:
        raise HTTPException(
            status_code=400,
            detail="No readable text found in the resume.",
        )

    # Approximate input limit: 10,000 tokens.
    # This simple character check is an estimate, not exact tokenization.
    if len(resume_text) > 40000:
        raise HTTPException(
            status_code=413,
            detail="Resume exceeds the allowed text limit.",
        )

    instructions = """
You are an AI Resume Matching Assistant.

Compare the resume with the job description.

Return JSON with these fields:
candidate_name: string or null
score: integer from 0 to 100
matched_skills: list of skills
missing_skills: list of required skills not found
reasoning: short explanation

Use only evidence in the resume.
Do not invent experience or skills.
Evaluate skills and job requirements fairly.
"""

    prompt = f"""
JOB DESCRIPTION:
{job_description}

RESUME:
{resume_text}
"""

    try:
        response = await asyncio.to_thread(
            client.responses.create,
            model=MODEL,
            instructions=instructions,
            input=prompt,
            text={"format": {"type": "json_object"}},
        )

        result_data = json.loads(response.output_text)
        result = ResumeResult.model_validate(result_data)

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=502,
            detail="GPT returned invalid JSON.",
        )

    except ValidationError:
        raise HTTPException(
            status_code=502,
            detail="GPT returned an invalid result structure.",
        )

    except Exception:
        logging.exception("GPT analysis failed")
    raise HTTPException(
        status_code=503, detail="GPT analysis is temporarily unavailable."
    )

    input_tokens = response.usage.input_tokens
    output_tokens = response.usage.output_tokens

    # Estimated standard API cost for gpt-6-luna:
    # $0.05 per 1M input tokens
    # $0.25 per 1M output tokens
    estimated_cost = (input_tokens * 0.05 + output_tokens * 0.25) / 1_000_000

    return {
        **result.model_dump(),
        "token_usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
        "estimated_cost_usd": round(estimated_cost, 8),
    }
