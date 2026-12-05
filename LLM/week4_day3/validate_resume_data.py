import json
from pathlib import Path

PROJECT_FOLDER = Path(__file__).parent

schema_path = PROJECT_FOLDER / "resume_schema.json"
data_path = PROJECT_FOLDER / "resume_data.json"

with data_path.open("r", encoding="utf-8") as file:
    resume_data = json.load(file)
