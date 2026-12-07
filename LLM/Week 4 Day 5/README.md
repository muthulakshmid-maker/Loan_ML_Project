# AI Resume Analyzer — FastAPI and ChatGPT

## Project Overview

This project compares a candidate's resume with a job description using ChatGPT and FastAPI.

The application prepares a GPT prompt, accepts the analysis returned by ChatGPT, and validates the structured result using Pydantic.

## Features

- FastAPI application with Swagger documentation
- `GET /health` health check
- `POST /analyze` prepares a resume analysis prompt
- Supports TXT and PDF resumes
- Validates resume file type and size
- `POST /validate` validates GPT's JSON response
- Checks that the score is between 0 and 100
- Returns clear error messages for invalid input

## Technologies Used

- Python
- FastAPI
- Uvicorn
- PyMuPDF
- Pydantic
- ChatGPT

## How to Run

Activate the virtual environment:

```powershell
.\.venv313\Scripts\Activate.ps1
```

Start the server:

```powershell
python -m uvicorn main:app --reload
```

Open Swagger documentation:

http://127.0.0.1:8000/docs

## Workflow

1. Submit a resume and job description to `POST /analyze`.
2. Copy the generated prompt into ChatGPT.
3. Ask ChatGPT to return the requested JSON.
4. Paste the JSON into `POST /validate`.
5. FastAPI validates and returns the result.

## Note

This version uses ChatGPT manually and does not call the OpenAI API. Therefore, GPT analysis is not automated inside the FastAPI application, and API token usage and cost are not available from this workflow.






# AI Resume Analyzer

## 1. Project Overview

The AI Resume Analyzer is a Python-based application built using FastAPI and GPT-assisted resume analysis.

It compares candidate resume information with a job description and prepares structured results containing matched skills, missing skills, a score, and reasoning.

## 2. Features

- Upload TXT and PDF resumes.
- Extract text from resumes.
- Prepare a GPT prompt for resume analysis.
- Validate GPT responses using Pydantic.
- Identify matched and missing skills.
- Calculate a candidate matching score.
- Handle invalid JSON and file errors.
- Provide API documentation through FastAPI Swagger UI.

## 3. Technology Stack

- Python
- FastAPI
- Pydantic
- PyMuPDF
- Pytest
- GPT through a manual ChatGPT workflow

## 4. Project Architecture

1. User submits resume and job description.
2. FastAPI receives the input.
3. Resume text is extracted.
4. The application prepares a GPT prompt.
5. The user submits the prompt to ChatGPT.
6. GPT returns structured JSON.
7. The application validates the JSON using Pydantic.

## 5. Installation

Clone the repository and open the project folder.

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install fastapi uvicorn python-multipart pymupdf pydantic pytest httpx pytest-cov
```

## 6. Run the Application

```powershell
uvicorn main:app --reload
```

Open the following address:

http://127.0.0.1:8000/docs

## 7. API Endpoints

- `GET /` — Application information.
- `GET /health` — Health check.
- `POST /analyze` — Prepare a GPT prompt using resume and job description.
- `POST /validate` — Validate the GPT JSON response.

## 8. Example Request

```bash
curl -X POST "http://127.0.0.1:8000/analyze" \
  -F "job_description=Python developer with SQL skills" \
  -F "resume_text=Candidate has Python, SQL and Git skills."
```

## 9. Testing

Run tests:

```powershell
python -m pytest test_main.py -v
```

Run coverage:

```powershell
python -m pytest --cov=main --cov-report=term-missing
```

## 10. Limitations

- GPT analysis is currently a manual ChatGPT workflow; the application does not call a live GPT API.
- Results depend on the quality and completeness of the resume.
- PDF text extraction may not work for scanned documents.
- Scores are estimates and should not be treated as final hiring decisions.

## 11. Fairness and Human Review

AI systems can overlook skills, misunderstand experience, or produce biased recommendations. The analyzer should focus on job-related evidence and avoid personal characteristics. Human reviewers must verify extracted information and make final hiring decisions.

## 12. Future Improvements

- Automated GPT integration.
- OCR support for scanned resumes.
- More comprehensive evaluation datasets.
- Improved scoring consistency.
- Better reporting and monitoring.





## Evaluation

The project was evaluated using a golden set of 8 resumes.

| Metric | Result |
|---|---:|
| Average Precision | 95.83% |
| Average Recall | 93.75% |
| Average F1 Score | 94.64% |

The evaluation showed that most expected skills were identified correctly. However, one candidate had an extra predicted skill and some expected skills were missed.

## Testing

Run the automated tests:

```bash
python -m pytest
```

Run the golden set evaluation:

```bash
python evaluate_golden_set.py
```

Generate golden-set skill scores:

```bash
python generate_scores.py
```

## Limitations

This project uses a manual GPT workflow. The application prepares prompts for GPT, but it does not automatically call the GPT model through an API.

Golden-set scores are calculated by comparing predicted skills with expected skills. They are not independent GPT-generated scores.

## Human Review

AI results should support, not replace, human decision-making. A reviewer should verify the resume, matched skills, missing skills, and score before making a hiring decision.