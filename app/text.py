from io import BytesIO
from pathlib import PurePosixPath

from pypdf import PdfReader

SUPPORTED = {".txt", ".md", ".pdf"}


def extract_text(filename: str, data: bytes, max_chars: int) -> str:
    """Return plain text from an uploaded file, raising ValueError on bad input."""
    suffix = PurePosixPath(filename).suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"unsupported file type, expected one of {sorted(SUPPORTED)}")
    if suffix == ".pdf":
        try:
            parts, total = [], 0
            for page in PdfReader(BytesIO(data)).pages:
                parts.append(page.extract_text() or "")
                total += len(parts[-1])
                if total > max_chars:
                    break
            text = "\n".join(parts)
        except Exception as exc:  # pypdf raises many types on malformed files
            raise ValueError("could not read PDF") from exc
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("file is not valid UTF-8") from exc
    text = text.replace("\x00", "").strip()
    if not text:
        raise ValueError("no text found in file")
    if len(text) > max_chars:
        raise ValueError(f"text is longer than {max_chars} characters")
    return text


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph and word borders."""
    overlap = min(overlap, size // 2)
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            for separator in ("\n\n", "\n", ". ", " "):
                cut = text.rfind(separator, start + size // 2 + 1, end)
                if cut != -1:
                    end = cut + len(separator)
                    break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks
