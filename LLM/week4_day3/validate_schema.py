import json
from pathlib import Path

schema_path = Path("resume_schema.json")

with schema_path.open("r", encoding="utf-8") as file:
    schema = json.load(file)

print("JSON syntax is valid!")
print("Required fields:")
for field in schema["required"]:
    print("-", field)
