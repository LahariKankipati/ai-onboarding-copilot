"""
chunker.py — 3-level hierarchical chunker.

WHY NOT LangChain's RecursiveCharacterTextSplitter?
It ignores document structure — it just blindly splits on character count.
Our chunker preserves the document hierarchy which dramatically improves retrieval:

  Level 1 — Section summary   → answers broad "what does Supabase auth do?" queries
  Level 2 — Paragraph chunks  → answers specific "how do I add RLS?" queries
  Level 3 — Code blocks        → answers "show me the code for X" queries

In interviews, this is the answer to "how did you handle chunking?"

Usage:
    python -m ingestion.chunker
"""

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional
from uuid import uuid4

from loguru import logger
from tqdm import tqdm

from ingestion.scraper import DocPage


# ─── Data model ───────────────────────────────────────────────────────────────

@dataclass
class Chunk:
    """
    A single chunk ready for embedding and indexing.

    The metadata fields (url, section, level, title) are stored in Qdrant
    alongside the vector — used for filtering, display, and citation.
    """
    id: str
    text: str               # what gets embedded
    level: str              # "section" | "paragraph" | "code"
    url: str                # source page URL — used for citations
    title: str              # page title
    section: str            # top-level section
    subsection: str         # sub-section
    breadcrumb: List[str]   # navigation path
    char_count: int = 0
    word_count: int = 0
    chunk_index: int = 0    # position within the parent page

    def __post_init__(self):
        self.char_count = len(self.text)
        self.word_count = len(self.text.split())

    def to_qdrant_payload(self) -> dict:
        """Return metadata dict for Qdrant payload (everything except the text vector)."""
        return {k: v for k, v in asdict(self).items() if k != "text"}


# ─── Chunker ──────────────────────────────────────────────────────────────────

class HierarchicalChunker:
    """
    3-level hierarchical chunker.

    Configuration:
        section_summary_words: how many words to use for the section summary chunk
        paragraph_size_words:  target size for paragraph chunks
        paragraph_overlap_words: overlap between consecutive paragraph chunks
                                 (overlap ensures context isn't lost at boundaries)
        min_chunk_words:       drop chunks shorter than this (usually stray sentences)
    """

    def __init__(
        self,
        section_summary_words: int = 150,
        paragraph_size_words: int = 200,
        paragraph_overlap_words: int = 40,
        min_chunk_words: int = 15,
    ):
        self.section_summary_words = section_summary_words
        self.paragraph_size_words = paragraph_size_words
        self.paragraph_overlap_words = paragraph_overlap_words
        self.min_chunk_words = min_chunk_words

    def chunk_page(self, page: DocPage) -> List[Chunk]:
        """
        Chunk a single DocPage into 3 levels of granularity.
        Returns a list of Chunk objects ready for embedding.
        """
        chunks = []
        idx = 0

        # ── Level 1: Section summary ──────────────────────────────────────────
        # A condensed overview of the page — answers broad queries
        # about what a feature does without getting into details.
        summary_text = self._build_section_summary(page)
        if summary_text:
            chunks.append(Chunk(
                id=str(uuid4()),
                text=summary_text,
                level="section",
                url=page.url,
                title=page.title,
                section=page.section,
                subsection=page.subsection,
                breadcrumb=page.breadcrumb,
                chunk_index=idx,
            ))
            idx += 1

        # ── Level 2: Paragraph chunks ─────────────────────────────────────────
        # The main retrieval layer — specific enough to answer targeted questions,
        # large enough to have sufficient context.
        para_chunks = self._split_into_paragraphs(page)
        for text in para_chunks:
            if len(text.split()) < self.min_chunk_words:
                continue
            chunks.append(Chunk(
                id=str(uuid4()),
                text=text,
                level="paragraph",
                url=page.url,
                title=page.title,
                section=page.section,
                subsection=page.subsection,
                breadcrumb=page.breadcrumb,
                chunk_index=idx,
            ))
            idx += 1

        # ── Level 3: Code blocks ──────────────────────────────────────────────
        # NEVER split code blocks — a function split in half is worse than useless.
        # Code blocks are kept intact and given prefixed context so the embedding
        # knows what the code is for.
        for code_text in page.code_blocks:
            if len(code_text.strip()) < 20:
                continue
            # Prefix with context so the embedding understands what this code does
            contextualized = (
                f"Code example from {page.title} ({page.section}):\n\n{code_text}"
            )
            chunks.append(Chunk(
                id=str(uuid4()),
                text=contextualized,
                level="code",
                url=page.url,
                title=page.title,
                section=page.section,
                subsection=page.subsection,
                breadcrumb=page.breadcrumb,
                chunk_index=idx,
            ))
            idx += 1

        return chunks

    def chunk_all(self, pages: List[DocPage]) -> List[Chunk]:
        """Chunk all pages and return flat list of all chunks."""
        all_chunks = []
        for page in tqdm(pages, desc="Chunking pages"):
            all_chunks.extend(self.chunk_page(page))
        logger.info(f"Created {len(all_chunks)} chunks from {len(pages)} pages")
        self._log_chunk_stats(all_chunks)
        return all_chunks

    def _build_section_summary(self, page: DocPage) -> Optional[str]:
        """
        Build a section summary chunk.

        Format: "[Section > Subsection] Title\n\nFirst N words of content"

        The breadcrumb prefix is critical — it means a query like
        "how does Supabase handle authentication?" will match this chunk
        even if the word "authentication" isn't in the first paragraph.
        """
        words = page.content.split()
        if not words:
            return None

        # Take first N words as the summary
        summary_words = words[:self.section_summary_words]
        summary = " ".join(summary_words)
        if len(words) > self.section_summary_words:
            summary += "..."

        # Prefix with breadcrumb for better semantic matching
        breadcrumb_str = " > ".join(page.breadcrumb) if page.breadcrumb else page.section
        return f"[{breadcrumb_str}] {page.title}\n\n{summary}"

    def _split_into_paragraphs(self, page: DocPage) -> List[str]:
        """
        Split page content into overlapping paragraph chunks.

        Uses a sliding window over words (not characters) for more
        consistent chunk sizes. Overlap prevents context loss at boundaries.

        Example with size=5, overlap=2:
            "a b c d e f g h" → ["a b c d e", "d e f g h"]
        """
        words = page.content.split()
        if not words:
            return []

        chunks = []
        step = self.paragraph_size_words - self.paragraph_overlap_words
        start = 0

        while start < len(words):
            end = min(start + self.paragraph_size_words, len(words))
            chunk_words = words[start:end]
            chunk_text = " ".join(chunk_words)

            # Prefix each paragraph with page context — helps retrieval
            # when the paragraph alone doesn't have enough identifying info
            prefixed = f"{page.title} — {chunk_text}"
            chunks.append(prefixed)

            if end >= len(words):
                break
            start += step

        return chunks

    def _log_chunk_stats(self, chunks: List[Chunk]) -> None:
        """Log breakdown of chunks by level."""
        by_level = {}
        for c in chunks:
            by_level[c.level] = by_level.get(c.level, 0) + 1

        avg_words = sum(c.word_count for c in chunks) / len(chunks) if chunks else 0
        logger.info(f"Chunk breakdown:")
        for level, count in sorted(by_level.items()):
            logger.info(f"  {level:<12} {count:>5} chunks")
        logger.info(f"  avg words per chunk: {avg_words:.0f}")


# ─── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    from pathlib import Path
    import json

    cache_file = Path("./data/raw_pages/all_pages.json")
    if not cache_file.exists():
        print("No cached pages found. Run ingestion/scraper.py first.")
        raise SystemExit(1)

    with open(cache_file) as f:
        raw = json.load(f)
    pages = [DocPage(**p) for p in raw]

    chunker = HierarchicalChunker()
    chunks = chunker.chunk_all(pages)

    # Save chunks to disk for inspection
    out_file = Path("./data/chunks.json")
    out_file.parent.mkdir(exist_ok=True)
    with open(out_file, "w") as f:
        json.dump([asdict(c) for c in chunks], f, indent=2)

    print(f"\nSaved {len(chunks)} chunks to {out_file}")
    print("Next step: run ingestion/embedder.py to embed and index chunks")
