import json
import re
from pathlib import Path

PROJECT_FOLDER = Path(__file__).parent

RESUME_FILE = PROJECT_FOLDER / "resume_data.json"
JOB_FILE = PROJECT_FOLDER / "job_descriptions.json"
PROMPT_FILE = PROJECT_FOLDER / "matching_prompt.txt"

OUTPUT_FOLDER = PROJECT_FOLDER / "matching_prompts"
OUTPUT_FOLDER.mkdir(exist_ok=True)

with RESUME_FILE.open("r", encoding="utf-8") as file:
    resumes = json.load(file)

with JOB_FILE.open("r", encoding="utf-8") as file:
    jobs = json.load(file)

with PROMPT_FILE.open("r", encoding="utf-8") as file:
    template = file.read()


def safe_filename(name):
    name = re.sub(r"[^a-zA-Z0-9_-]", "_", name)
    return name.lower()


total = 0

for resume_index, resume in enumerate(resumes, start=1):
    candidate_name = resume.get("candidate_name", f"candidate_{resume_index}")

    for job in jobs:
        job_title = job["job_title"]

        prompt = template.replace("{resume_data}", json.dumps(resume, indent=2))

        prompt = prompt.replace("{job_description}", json.dumps(job, indent=2))

        filename = f"candidate_{resume_index}_{safe_filename(job_title)}.txt"

        output_path = OUTPUT_FOLDER / filename

        with output_path.open("w", encoding="utf-8") as file:
            file.write(prompt)

        total += 1

print("Matching prompts created successfully!")
print("Total resumes:", len(resumes))
print("Total jobs:", len(jobs))
print("Total prompts:", total)
print("Output folder:", OUTPUT_FOLDER)
