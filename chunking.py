# ──────────────────────────────────────────────────────────────────────────────
# chunking.py  –  Hierarchical (parent → child) chunking strategy
# ──────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    CHILD_CHUNK_OVERLAP,
    CHILD_CHUNK_SIZE,
    PARENT_CHUNK_OVERLAP,
    PARENT_CHUNK_SIZE,
)


def extract_text_from_file(file_bytes: bytes, filename: str) -> str:
    """Extract plain text from uploaded .txt, .md, .pdf, or .docx files."""
    suffix = Path(filename).suffix.lower()

    if suffix in {".txt", ".md"}:
        return file_bytes.decode("utf-8", errors="replace")

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(file_bytes))
            return "\n\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            raise ValueError(f"Could not read PDF '{filename}': {exc}") from exc

    if suffix == ".docx":
        try:
            import docx
            doc = docx.Document(io.BytesIO(file_bytes))
            return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except Exception as exc:
            raise ValueError(f"Could not read DOCX '{filename}': {exc}") from exc

    raise ValueError(f"Unsupported file type '{suffix}'. Supported: .txt, .md, .pdf, .docx")


def _stable_id(text: str, prefix: str = "") -> str:
    return f"{prefix}{hashlib.md5(text.encode()).hexdigest()[:12]}"


def hierarchical_chunk(
    raw_text: str,
    source_name: str,
    extra_meta: Optional[Dict[str, str]] = None,
) -> Tuple[List[Document], List[Document]]:
    """Split raw text into parent chunks (context) and child chunks (search)."""
    base_meta = dict(extra_meta or {})

    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=PARENT_CHUNK_SIZE,
        chunk_overlap=PARENT_CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHILD_CHUNK_SIZE,
        chunk_overlap=CHILD_CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    parents: List[Document] = []
    children: List[Document] = []

    for p_idx, p_text in enumerate(parent_splitter.split_text(raw_text)):
        parent_id = _stable_id(f"{source_name}:{p_idx}:{p_text}", prefix="P-")
        p_meta = {
            **base_meta,
            "source": source_name,
            "chunk_id": parent_id,
            "level": "parent",
            "parent_index": p_idx,
        }
        parents.append(Document(page_content=p_text, metadata=p_meta))

        for c_idx, c_text in enumerate(child_splitter.split_text(p_text)):
            child_id = _stable_id(f"{parent_id}:{c_idx}:{c_text}", prefix="C-")
            c_meta = {
                **base_meta,
                "source": source_name,
                "chunk_id": child_id,
                "parent_id": parent_id,
                "level": "child",
                "parent_index": p_idx,
                "child_index": c_idx,
            }
            children.append(Document(page_content=c_text, metadata=c_meta))

    return parents, children


def process_uploaded_file(file_bytes: bytes, filename: str) -> Tuple[List[Document], List[Document]]:
    raw_text = extract_text_from_file(file_bytes, filename)
    if not raw_text.strip():
        raise ValueError(f"No readable text found in '{filename}'.")
    return hierarchical_chunk(raw_text, source_name=filename)


def process_pmc_article(full_text: str, pmc_meta: Dict[str, str]) -> Tuple[List[Document], List[Document]]:
    label = f"{pmc_meta['pmcid']} — {pmc_meta['title']}"
    return hierarchical_chunk(full_text, source_name=label, extra_meta=pmc_meta)