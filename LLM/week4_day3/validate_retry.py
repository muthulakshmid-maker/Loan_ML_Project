import json
import csv
from pathlib import Path

from pydantic import ValidationError
from resume_models import ResumeData


PROJECT_FOLDER = Path(__file__).parent
LOG_FILE = PROJECT_FOLDER / "validation_attempts.csv"

MAX_ATTEMPTS = 3


def log_attempt(attempt, status, error_message, token_usage):
    file_exists = LOG_FILE.exists()

    with LOG_FILE.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow(["attempt", "status", "error_message", "token_usage"])

        writer.writerow([attempt, status, error_message, token_usage])


def validate_with_retry():
    previous_error = ""

    for attempt in range(1, MAX_ATTEMPTS + 1):
        print(f"\nAttempt {attempt} of {MAX_ATTEMPTS}")

        if previous_error:
            print("\nCorrection prompt:")
            print("Correct the resume JSON using this validation error:")
            print(previous_error)

        print("\nPaste the ChatGPT resume JSON.")
        print("Type END on a separate line when finished.")

        lines = []

        while True:
            line = input()

            if line.strip() == "END":
                break

            lines.append(line)

        resume_json = "\n".join(lines)

        try:
            resume = ResumeData.model_validate_json(resume_json)

            print("\nValidation successful!")
            print(resume.model_dump_json(indent=2))

            log_attempt(
                attempt, "SUCCESS", "", "Not available - manual ChatGPT workflow"
            )

            return {"success": True, "data": resume.model_dump()}

        except ValidationError as error:
            previous_error = str(error)

            print("\nValidation error:")
            print(previous_error)

            log_attempt(
                attempt,
                "FAILED",
                previous_error,
                "Not available - manual ChatGPT workflow",
            )

    return {"success": False, "error": "Resume validation failed after 3 attempts."}


if __name__ == "__main__":
    result = validate_with_retry()

    print("\nFinal Result:")
    print(json.dumps(result, indent=2))
