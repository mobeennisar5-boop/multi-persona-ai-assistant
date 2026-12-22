"""
document_processor.py
Phase 2 - FR-2.1, FR-2.2, FR-2.3

Handles:
- Reading PDF, TXT, DOCX files
- Extracting text from each
- Splitting text into chunks (1000 chars, 150 char overlap)
- Tagging each chunk with its source filename
"""

from pypdf import PdfReader
from docx import Document
import io

# File types we support (FR-2.1)
SUPPORTED_TYPES = ["pdf", "txt", "docx"]

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def get_file_extension(filename):
    """Return the file extension in lowercase, without the dot."""
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


def extract_text_from_pdf(file_bytes):
    """Extract all text from a PDF file (bytes)."""
    reader = PdfReader(io.BytesIO(file_bytes))
    text_parts = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text_parts.append(page_text)
    return "\n".join(text_parts)


def extract_text_from_docx(file_bytes):
    """Extract all text from a DOCX file (bytes)."""
    doc = Document(io.BytesIO(file_bytes))
    text_parts = [para.text for para in doc.paragraphs if para.text.strip() != ""]
    return "\n".join(text_parts)


def extract_text_from_txt(file_bytes):
    """Extract text from a TXT file (bytes)."""
    return file_bytes.decode("utf-8", errors="ignore")


def extract_text(filename, file_bytes):
    """
    Pick the right extractor based on file extension.
    Returns the extracted text, or raises ValueError if the file
    is corrupted / cannot be parsed.
    """
    ext = get_file_extension(filename)

    try:
        if ext == "pdf":
            return extract_text_from_pdf(file_bytes)
        elif ext == "docx":
            return extract_text_from_docx(file_bytes)
        elif ext == "txt":
            return extract_text_from_txt(file_bytes)
        else:
            raise ValueError(f"Unsupported file type: .{ext}")
    except Exception as e:
        # FR-2.1 / Section 8: reject this specific file with a clear message,
        # do not crash, other documents stay usable.
        raise ValueError(f"Could not read '{filename}': {e}")


def chunk_text(text):
    """
    Split text into chunks of CHUNK_SIZE characters with CHUNK_OVERLAP
    characters of overlap between chunks (FR-2.3).

    Tries to break on a paragraph or sentence boundary near the target
    size, instead of cutting mid-word.
    """
    text = text.strip()
    if text == "":
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + CHUNK_SIZE

        if end >= text_length:
            # Last chunk - just take the rest
            chunk = text[start:text_length]
            chunks.append(chunk.strip())
            break

        # Try to find a good breaking point near 'end', searching backwards.
        # Prefer paragraph break, then sentence end, then a space.
        search_window_start = max(start, end - 200)  # look back up to 200 chars
        search_area = text[search_window_start:end]

        break_point = -1

        # 1. Try paragraph break (double newline)
        idx = search_area.rfind("\n\n")
        if idx != -1:
            break_point = search_window_start + idx + 2

        # 2. Try sentence end (. ! ?)
        if break_point == -1:
            for punct in [". ", "! ", "? "]:
                idx = search_area.rfind(punct)
                if idx != -1:
                    candidate = search_window_start + idx + len(punct)
                    if candidate > break_point:
                        break_point = candidate

        # 3. Try a plain space (avoid cutting mid-word)
        if break_point == -1:
            idx = search_area.rfind(" ")
            if idx != -1:
                break_point = search_window_start + idx + 1

        # 4. Fallback: just cut at 'end' (shouldn't normally happen)
        if break_point == -1 or break_point <= start:
            break_point = end

        chunk = text[start:break_point].strip()
        if chunk:
            chunks.append(chunk)

        # Move start forward, stepping back by the overlap amount
        next_start = break_point - CHUNK_OVERLAP
        if next_start <= start:
            next_start = break_point  # safety: always move forward
        start = next_start

    return chunks


def process_file(filename, file_bytes):
    """
    Full pipeline for one file:
    1. Extract text
    2. Split into chunks
    3. Tag each chunk with the source filename (FR-2.2)

    Returns a list of dicts: [{"text": ..., "source": filename}, ...]
    Raises ValueError if the file type is unsupported or the file is corrupted.
    """
    ext = get_file_extension(filename)
    if ext not in SUPPORTED_TYPES:
        raise ValueError(
            f"Unsupported file type '.{ext}'. Supported types: PDF, TXT, DOCX"
        )

    text = extract_text(filename, file_bytes)

    if not text or text.strip() == "":
        raise ValueError(f"'{filename}' has no readable text (empty or scanned image PDF?).")

    chunks = chunk_text(text)

    return [{"text": chunk, "source": filename} for chunk in chunks]
