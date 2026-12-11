from __future__ import annotations

import io

MAX_CHARS = 20_000


class UnsupportedFile(ValueError):
    pass


def extract_text(filename: str, data: bytes) -> str:
    name = (filename or "").lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        try:
            reader = PdfReader(io.BytesIO(data))
            text = "\n".join((page.extract_text() or "") for page in reader.pages[:6])
        except Exception as e:  # noqa: BLE001 - pypdf raises many types on corrupt files
            raise UnsupportedFile("Could not read this PDF. Try pasting the text instead.") from e
    elif name.endswith(".docx"):
        from docx import Document

        try:
            doc = Document(io.BytesIO(data))
            text = "\n".join(p.text for p in doc.paragraphs)
        except Exception as e:  # noqa: BLE001
            raise UnsupportedFile("Could not read this DOCX. Try pasting the text instead.") from e
    elif name.endswith((".txt", ".md")) or "." not in name:
        text = data.decode("utf-8", errors="ignore")
    else:
        raise UnsupportedFile("Supported files: PDF, DOCX, TXT. Or paste the text.")
    text = text.replace("\x00", "").strip()
    if len(text) < 30:
        raise UnsupportedFile("Very little text found. If this is a scanned PDF, paste the text instead.")
    return text[:MAX_CHARS]
