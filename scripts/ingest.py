#!/usr/bin/env python3
"""Ingest the corpus PDFs into pgvector + a BM25-ready chunk store.

Pipeline:
  1. Parse each PDF, recovering the article/section label AND the page number
     each article starts on (a citation without an article number is useless in
     a compliance setting, so structure is preserved, not discarded).
  2. Chunk with a *structure-aware* splitter: chunks never cross an article
     boundary. Long articles are split on sentence boundaries, not fixed token
     windows that would cut mid-clause.
  3. Fit the local embedder on the chunks, embed them, and store one row per
     chunk in Postgres (source_document, section_or_article, page_number,
     embedding, ...). The same chunks feed the in-process BM25 index at query
     time, so both halves of hybrid retrieval see identical text.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass

import pdfplumber

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from uae_copilot import db  # noqa: E402
from uae_copilot.config import get_settings  # noqa: E402
from uae_copilot.embeddings import LocalTfidfEmbedder  # noqa: E402

# Article / Section heading, e.g. "Article 29 — Annual Leave", "Section 3 Rate".
_HEADING = re.compile(r"^(Article|Section)\s*\(?(\d+[A-Za-z]?)\)?\s*[—\-–:.]?\s*(.*)$")

# Crisp, citable document names (fall back to the PDF's title line otherwise).
_SHORT_NAMES = {
    "fta_vat_guide.pdf": "FTA VAT Guide",
    "fta_corporate_tax_guide.pdf": "FTA Corporate Tax Guide",
    "mohre_labour_law_guide.pdf": "MOHRE Labour Law Guide",
}

MAX_CHARS = 900  # split articles longer than this on sentence boundaries


@dataclass
class ParsedSection:
    source_document: str
    section_or_article: str
    page_number: int
    body: str


def _document_name(filename: str, title_line: str) -> str:
    return _SHORT_NAMES.get(os.path.basename(filename), title_line.strip() or filename)


def parse_pdf(path: str) -> list[ParsedSection]:
    """Parse one PDF into article-level sections with page numbers."""
    sections: list[ParsedSection] = []
    current: ParsedSection | None = None
    title_line = ""

    with pdfplumber.open(path) as pdf:
        for page_index, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            for raw in text.split("\n"):
                line = raw.strip()
                if not line:
                    continue
                if page_index == 1 and not title_line and not _HEADING.match(line):
                    title_line = line  # first non-heading line = document title
                match = _HEADING.match(line)
                if match:
                    label, number, heading_title = match.group(1), match.group(2), match.group(3).strip()
                    section_label = f"{label} {number}"
                    if heading_title:
                        section_label += f" — {heading_title}"
                    current = ParsedSection(
                        source_document=_document_name(path, title_line),
                        section_or_article=section_label,
                        page_number=page_index,
                        body="",
                    )
                    sections.append(current)
                elif current is not None:
                    current.body = (current.body + " " + line).strip()

    return [s for s in sections if s.body]


def _split_body(body: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Split a section body on sentence boundaries without crossing sections."""
    if len(body) <= max_chars:
        return [body]
    sentences = re.split(r"(?<=[.;])\s+", body)
    chunks: list[str] = []
    buf = ""
    for sentence in sentences:
        if buf and len(buf) + len(sentence) + 1 > max_chars:
            chunks.append(buf.strip())
            buf = sentence
        else:
            buf = f"{buf} {sentence}".strip()
    if buf:
        chunks.append(buf.strip())
    return chunks


def build_chunks(sections: list[ParsedSection]) -> list[dict]:
    """Turn parsed sections into chunk rows, respecting section boundaries."""
    rows: list[dict] = []
    for sec in sections:
        for piece in _split_body(sec.body):
            rows.append(
                {
                    "source_document": sec.source_document,
                    "section_or_article": sec.section_or_article,
                    "page_number": sec.page_number,
                    "chunk_index": len(rows),
                    # Prefix the section label so the embedding & BM25 both see it.
                    "content": f"{sec.section_or_article}. {piece}",
                    "tokens": len(piece.split()),
                }
            )
    return rows


def main() -> None:
    settings = get_settings()
    corpus_dir = settings.corpus_dir
    pdfs = sorted(
        os.path.join(corpus_dir, f)
        for f in os.listdir(corpus_dir)
        if f.endswith(".pdf")
    )
    if not pdfs:
        raise SystemExit(
            f"No PDFs in {corpus_dir}. Run `python scripts/build_corpus.py` first."
        )

    print(f"Parsing {len(pdfs)} PDF(s) from {corpus_dir} ...")
    all_rows: list[dict] = []
    for path in pdfs:
        sections = parse_pdf(path)
        rows = build_chunks(sections)
        # Reindex chunk_index globally.
        for r in rows:
            r["chunk_index"] = len(all_rows)
            all_rows.append(r)
        print(f"  {os.path.basename(path):<32} {len(sections)} sections -> {len(rows)} chunks")

    print(f"Fitting local embedder on {len(all_rows)} chunks ...")
    embedder = LocalTfidfEmbedder(dim=settings.embedding_dim)
    contents = [r["content"] for r in all_rows]
    embedder.fit(contents)
    embeddings = embedder.embed_documents(contents)
    embedder.save(settings.embedding_model_path)
    print(f"  embedding dimension: {embedder.dimension}  (saved to {settings.embedding_model_path})")

    print("Writing chunks to Postgres (pgvector) ...")
    db.init_schema(dim=embedder.dimension)          # ensures query_log exists
    db.recreate_chunks(dim=embedder.dimension)      # chunk table at the right dim
    db.insert_chunks(all_rows, embeddings)
    print(f"  stored {db.count_chunks()} chunks.")
    print("Ingestion complete.")


if __name__ == "__main__":
    main()
