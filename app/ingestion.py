from pathlib import Path
import hashlib
import io
import re
import uuid

import fitz
import pandas as pd
from docx import Document as DocxDocument

from app.config import CHUNK_SIZE, CHUNK_OVERLAP

SUPPORTED = {".pdf", ".docx", ".txt", ".csv"}

def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def extract_text(filename: str, content: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        with fitz.open(stream=content, filetype="pdf") as pdf:
            return "\n".join(page.get_text("text") for page in pdf)
    if suffix == ".docx":
        doc = DocxDocument(io.BytesIO(content))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                paragraphs.append(" | ".join(cell.text for cell in row.cells))
        return "\n".join(paragraphs)
    if suffix == ".txt":
        return content.decode("utf-8-sig", errors="replace")
    if suffix == ".csv":
        df = pd.read_csv(io.BytesIO(content)).fillna("")
        return df.to_csv(index=False)
    raise ValueError(f"Unsupported file type: {suffix}")

def extract_text_with_locations(filename: str, content: bytes):
    """Extract text while retaining PDF page or DOCX heading locations."""
    suffix = Path(filename).suffix.lower()
    blocks = []
    if suffix == ".pdf":
        with fitz.open(stream=content, filetype="pdf") as pdf:
            for page_number, page in enumerate(pdf, start=1):
                value = clean_text(page.get_text("text"))
                if value:
                    blocks.append((value, {"page_number": page_number}))
    elif suffix == ".docx":
        document = DocxDocument(io.BytesIO(content))
        section = ""
        for paragraph in document.paragraphs:
            value = clean_text(paragraph.text)
            if not value:
                continue
            if paragraph.style and paragraph.style.name.lower().startswith("heading"):
                section = value
            blocks.append((value, {"section": section} if section else {}))
        for table in document.tables:
            for row in table.rows:
                value = clean_text(" | ".join(cell.text for cell in row.cells))
                if value:
                    blocks.append((value, {"section": section} if section else {}))
    else:
        return clean_text(extract_text(filename, content)), []

    text_parts, locations, cursor = [], [], 0
    for value, location in blocks:
        if text_parts:
            text_parts.append("\n")
            cursor += 1
        start = cursor
        text_parts.append(value)
        cursor += len(value)
        if location:
            locations.append({"start": start, "end": cursor, **location})
    return "".join(text_parts), locations


def make_chunk_spans(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Chunk settings must satisfy size > overlap >= 0")
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        # Prefer a nearby paragraph/sentence boundary without creating tiny chunks.
        if end < len(text):
            boundary = max(text.rfind("\n", start + size // 2, end),
                           text.rfind(". ", start + size // 2, end))
            if boundary > start:
                end = boundary + 1
        raw_part = text[start:end]
        part = raw_part.strip()
        if part:
            left_trim = len(raw_part) - len(raw_part.lstrip())
            right_trim = len(raw_part) - len(raw_part.rstrip())
            chunks.append((part, start + left_trim, end - right_trim))
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def make_chunks(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    return [chunk for chunk, _, _ in make_chunk_spans(text, size, overlap)]

def prepare_document(filename: str, content: bytes, domain: str):
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError("Only PDF, DOCX, TXT and CSV files are supported")
    text, locations = extract_text_with_locations(filename, content)
    text = clean_text(text)
    if not text:
        raise ValueError("No extractable text found in document")
    digest = hashlib.sha256(content).hexdigest()
    document_id = digest[:16]
    chunks = make_chunk_spans(text)
    records = []
    for i, (chunk, start, end) in enumerate(chunks):
        metadata = {
            "document_id": document_id,
            "filename": Path(filename).name,
            "domain": domain,
            "chunk_index": i,
            "file_type": suffix.lstrip("."),
            "content_hash": digest,
        }
        location = next((item for item in locations if item["start"] <= start < item["end"]), None)
        if location:
            for field in ("page_number", "section"):
                if field in location:
                    metadata[field] = location[field]
        records.append({
            "id": f"{document_id}-{i}-{uuid.uuid4().hex[:6]}",
            "text": chunk,
            "metadata": metadata,
        })
    return document_id, records
