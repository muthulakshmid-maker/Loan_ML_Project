import json
from unittest.mock import patch
from fastapi.testclient import TestClient
from main import app
import pytest
from fastapi import HTTPException


client = TestClient(app)


def test_home_page():
    response = client.get("/")

    assert response.status_code == 200


def test_health_check():
    response = client.get("/health")

    assert response.status_code == 200


def test_analyze_success():
    response = client.post(
        "/analyze",
        data={
            "job_description": "Python developer with SQL skills",
            "resume_text": "Candidate has Python, SQL and Git skills.",
        },
    )

    assert response.status_code == 200
    assert response.json()


def test_analyze_empty_file():
    response = client.post(
        "/analyze",
        data={
            "job_description": "Python developer",
        },
        files={
            "resume_file": (
                "empty.txt",
                b"",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400


def test_analyze_wrong_file_type():
    response = client.post(
        "/analyze",
        data={
            "job_description": "Python developer",
        },
        files={
            "resume_file": (
                "resume.docx",
                b"Sample resume content",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )

    assert response.status_code == 400


def test_validate_success():
    gpt_response = json.dumps(
        {
            "candidate_name": "Arun Kumar",
            "score": 75,
            "matched_skills": ["Python", "SQL", "Git"],
            "missing_skills": ["Django", "REST API"],
            "reasoning": "The candidate has Python, SQL and Git skills.",
        }
    )

    response = client.post(
        "/validate",
        data={"gpt_response": gpt_response},
    )

    assert response.status_code == 200
    assert response.json()["candidate_name"] == "Arun Kumar"
    assert response.json()["score"] == 75


def test_validate_invalid_json():
    response = client.post(
        "/validate",
        data={"gpt_response": "This is not valid JSON"},
    )

    assert response.status_code == 400
    assert "valid JSON" in response.json()["detail"]


def test_invalid_json_then_success():
    invalid_response = "This is not JSON"

    valid_response = json.dumps(
        {
            "candidate_name": "Arun Kumar",
            "score": 75,
            "matched_skills": ["Python", "SQL", "Git"],
            "missing_skills": ["Django", "REST API"],
            "reasoning": "Python, SQL and Git match the job.",
        }
    )

    with patch(
        "main.get_gpt_response",
        side_effect=[invalid_response, valid_response],
    ) as mock_gpt:
        from main import get_valid_gpt_result

        result = get_valid_gpt_result("Test prompt")

    assert result["candidate_name"] == "Arun Kumar"
    assert result["score"] == 75
    assert mock_gpt.call_count == 2


def test_valid_gpt_response_first_attempt():
    valid_response = json.dumps(
        {
            "candidate_name": "Arun Kumar",
            "score": 75,
            "matched_skills": ["Python", "SQL", "Git"],
            "missing_skills": ["Django", "REST API"],
            "reasoning": "Python, SQL and Git match the job.",
        }
    )

    with patch(
        "main.get_gpt_response",
        return_value=valid_response,
    ) as mock_gpt:
        from main import get_valid_gpt_result

        result = get_valid_gpt_result("Test prompt")

    assert result["candidate_name"] == "Arun Kumar"
    assert result["score"] == 75
    assert mock_gpt.call_count == 1


def test_invalid_gpt_response_after_retries():
    with patch(
        "main.get_gpt_response",
        side_effect=["Invalid JSON", "Still invalid"],
    ) as mock_gpt:
        from main import get_valid_gpt_result

        with pytest.raises(HTTPException) as exc_info:
            get_valid_gpt_result("Test prompt")

    assert exc_info.value.status_code == 502
    assert mock_gpt.call_count == 2


def test_improved_prompt_includes_fairness_rules():
    response = client.post(
        "/analyze",
        data={
            "job_description": "Python developer with SQL skills",
            "resume_text": "Arun has Python and SQL experience.",
        },
    )

    assert response.status_code == 200

    prompt = response.json()["gpt_prompt"]

    assert "Do not invent skills" in prompt
    assert "Do not use a candidate's name" in prompt
    assert "evidence-based" in prompt
    assert "Return ONLY valid JSON" in prompt
