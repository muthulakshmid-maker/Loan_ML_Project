from pathlib import Path
import re
import pymupdf
import tiktoken


def read_resume(path):
    """
    Read a resume from a PDF or TXT file.
    Return cleaned text.
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Resume file not found: {path}")

    suffix = path.suffix.lower()

    # Read PDF files
    if suffix == ".pdf":
        text_parts = []

        with pymupdf.open(path) as document:
            for page in document:
                text_parts.append(page.get_text())

        text = "\n".join(text_parts)

        if not text.strip():
            raise ValueError("No text found (scanned or empty PDF)")

    # Read plain text files
    elif suffix == ".txt":
        text = path.read_text(encoding="utf-8", errors="replace")

    else:
        raise ValueError(f"Unsupported file format: {suffix}")

    # Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove page-number lines such as:
    # Page 1, Page 2, 1, 2
    cleaned_lines = []

    for line in text.splitlines():
        line = line.strip()

        if not line:
            continue

        if re.fullmatch(r"(page\s*)?\d+(\s*of\s*\d+)?", line, flags=re.IGNORECASE):
            continue

        # Remove common standalone resume headers
        if line.lower() in {"resume", "curriculum vitae", "cv"}:
            continue

        cleaned_lines.append(line)

    # Remove extra spaces inside lines
    cleaned_lines = [re.sub(r"\s+", " ", line) for line in cleaned_lines]

    text = "\n".join(cleaned_lines).strip()

    if not text:
        raise ValueError("Resume is empty after cleaning")

    return text


def count_tokens(text):
    """
    Count tokens using the cl100k_base tokenizer.
    """

    encoding = tiktoken.get_encoding("cl100k_base")

    return len(encoding.encode(text))


def process_resumes():
    """
    Read all resumes and report character
    and token counts.
    """

    resume_dir = Path("resumes")

    for path in sorted(resume_dir.iterdir()):
        if path.suffix.lower() not in {".pdf", ".txt"}:
            continue

        try:
            text = read_resume(path)

            characters = len(text)
            tokens = count_tokens(text)

            print(f"{path.name}: {characters} characters, {tokens} tokens")

        except Exception as error:
            print(f"{path.name}: Error - {error}")


if __name__ == "__main__":
    process_resumes()
