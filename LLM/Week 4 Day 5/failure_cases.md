# FastAPI Resume Analyzer — Failure Case Testing

| Failure case | Status code | Message |
|---|---:|---|
| Unsupported resume file type | 400 | Upload only a TXT or PDF resume. |
| Resume missing | 400 | Please provide resume text or upload a resume file. |
| Invalid GPT JSON response | 400 | GPT response is not valid JSON or does not match the required format. |
| Score greater than 100 | 400 | GPT response is not valid JSON or does not match the required format. |
| Resume file larger than 2 MB | 413 | Resume file must be smaller than 2 MB. |

## Testing note

These cases test file validation, required input validation, JSON parsing, score validation, and file size limits.

Update the status codes and messages if the actual Swagger responses differ from the expected results.