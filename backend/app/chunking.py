"""
Parses raw files into text, then splits that text into overlapping chunks.

Why overlap matters: if a sentence explaining something important gets cut
exactly at a chunk boundary, a hard split would destroy that context. A
150-character overlap (configurable) means each chunk keeps a "memory" of
the tail of the previous one, so retrieval doesn't lose meaning at the edges.

Why these chunk sizes: 800 characters (~150-200 tokens) is a sweet spot for
company-knowledge RAG — small enough that a retrieved chunk is precise
(good for citations), large enough that it still contains a complete idea.
"""
from pypdf import PdfReader
from docx import Document as DocxDocument
from dataclasses import dataclass
from typing import List
import io
import re


@dataclass
class Chunk:
    text: str
    source_document: str
    page: int | None
    chunk_index: int


def _extract_pdf(file_bytes: bytes) -> List[tuple[str, int]]:
    """Returns list of (page_text, page_number)."""
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((text, i + 1))
    return pages


def _extract_docx(file_bytes: bytes) -> List[tuple[str, int]]:
    doc = DocxDocument(io.BytesIO(file_bytes))
    full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    return [(full_text, None)]


def _extract_txt(file_bytes: bytes) -> List[tuple[str, int]]:
    return [(file_bytes.decode("utf-8", errors="ignore"), None)]


def extract_text(filename: str, file_bytes: bytes) -> List[tuple[str, int]]:
    """Dispatches to the right parser based on file extension."""
    ext = filename.lower().split(".")[-1]
    if ext == "pdf":
        return _extract_pdf(file_bytes)
    elif ext == "docx":
        return _extract_docx(file_bytes)
    elif ext in ("txt", "md"):
        return _extract_txt(file_bytes)
    else:
        raise ValueError(f"Unsupported file type: .{ext}")


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """
    Sentence-aware sliding window splitter.
    Splits on sentence boundaries first, then packs sentences into chunks
    up to chunk_size, carrying the overlap forward — this avoids cutting
    a sentence in half, which naive character-slicing would do.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks, current, current_len = [], [], 0

    for sentence in sentences:
        if current_len + len(sentence) > chunk_size and current:
            chunks.append(" ".join(current))
            # carry overlap: keep trailing sentences that fit in chunk_overlap
            overlap_sentences, overlap_len = [], 0
            for s in reversed(current):
                if overlap_len + len(s) > chunk_overlap:
                    break
                overlap_sentences.insert(0, s)
                overlap_len += len(s)
            current, current_len = overlap_sentences, overlap_len

        current.append(sentence)
        current_len += len(sentence)

    if current:
        chunks.append(" ".join(current))
    return [c for c in chunks if c.strip()]


def chunk_document(filename: str, file_bytes: bytes, chunk_size: int, chunk_overlap: int) -> List[Chunk]:
    pages = extract_text(filename, file_bytes)
    chunks = []
    idx = 0
    for page_text, page_num in pages:
        for piece in split_text(page_text, chunk_size, chunk_overlap):
            chunks.append(Chunk(text=piece, source_document=filename, page=page_num, chunk_index=idx))
            idx += 1
    return chunks
