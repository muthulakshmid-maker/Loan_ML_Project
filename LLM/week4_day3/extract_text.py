from pathlib import Path

import pymupdf

RESUME_FOLDER = Path(__file__).parent / "resumes"

for pdf_path in sorted(RESUME_FOLDER.glob("*.pdf")):
    print(f"\nProcessing: {pdf_path.name}")

    try:
        with pymupdf.open(pdf_path) as doc:
            text_parts = []

            for page in doc:
                text_parts.append(page.get_text("text"))

            text = "\n".join(text_parts).strip()

        if text:
            print(text)
        else:
            print("No text found. This may be a scanned or empty PDF.")

    except Exception as e:
        print(f"Error reading PDF: {e}")
