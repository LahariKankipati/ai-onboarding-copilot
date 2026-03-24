"""
retriever.py — Hybrid retrieval pipeline.

Pipeline:
    1. Dense search   → Qdrant cosine similarity (semantic meaning)
    2. BM25 search    → keyword matching (exact terms)
    3. RRF merge      → Reciprocal Rank Fusion combines both lists
    4. Reranker       → CrossEncoder re-scores top-N for precision

Why hybrid beats dense-only:
    Dense: "how do I restrict user access?" → finds RLS concept ✓
    BM25:  "ALTER TABLE ENABLE ROW LEVEL SECURITY" → finds exact SQL ✓
    Alone each misses cases. Together they cover both.

Why rerank:
    Retrieval is recall-focused (cast wide net).
    Reranking is precision-focused (pick the best from the net).
    Two-stage = fast + accurate.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from sentence_transformers import SentenceTransformer, CrossEncoder

load_dotenv()


# ─── Data model ───────────────────────────────────────────────────────────────

@dataclass
class RetrievedChunk:
    """A chunk returned from retrieval, ready to pass to the generator."""
    id: str
    text: str
    score: float          # final score after reranking
    url: str              # for citations
    title: str
    section: str
    level: str            # "section" | "paragraph" | "code"
    breadcrumb: List[str]

    def to_context_string(self) -> str:
        """Format chunk for inclusion in LLM prompt context."""
        bc = " > ".join(self.breadcrumb) if self.breadcrumb else self.section
        return f"[Source: {self.title} | {bc}]\n{self.text}\nURL: {self.url}"

    def to_citation(self) -> dict:
        """Format chunk as a citation for the response."""
        return {
            "title": self.title,
            "url": self.url,
            "section": self.section,
        }


# ─── Retriever ────────────────────────────────────────────────────────────────

class HybridRetriever:
    """
    Hybrid retriever: dense (Qdrant) + sparse (BM25) + reranker (CrossEncoder).

    Usage:
        retriever = HybridRetriever()
        retriever.build_bm25_index()   # call once after embedder runs
        chunks = retriever.retrieve("how do I set up RLS?", k=3)
    """

    # How many candidates to fetch before reranking
    DENSE_CANDIDATES = 12
    BM25_CANDIDATES = 12
    FINAL_TOP_K = 3

    def __init__(self):
        # Qdrant client
        self.qdrant = QdrantClient(
            url=os.getenv("QDRANT_URL"),
            api_key=os.getenv("QDRANT_API_KEY"),
        )
        self.collection = os.getenv("QDRANT_COLLECTION", "copilot-docs")

        # Embedding model (same as used in embedder.py)
        embedding_mode = os.getenv("EMBEDDING_MODE", "local")
        if embedding_mode == "openai":
            from openai import OpenAI
            self._oai = OpenAI()
            self._embed_fn = self._embed_openai
            self.vector_size = 1536
        else:
            self._model = SentenceTransformer("all-MiniLM-L6-v2")
            self._embed_fn = self._embed_local
            self.vector_size = 384

        # CrossEncoder reranker
        # ms-marco-MiniLM-L-6-v2 is the standard choice:
        # fast (6 layers), good quality, well-tested on retrieval tasks
        logger.info("Loading CrossEncoder reranker...")
        self._reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        logger.success("Retriever ready")

        # BM25 index — built lazily from chunks cache
        self._bm25 = None
        self._bm25_chunks: List[dict] = []

    # ── Public API ─────────────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        k: int = FINAL_TOP_K,
        section_filter: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """
        Main retrieval method. Returns top-k chunks for a query.

        Args:
            query:          User's question
            k:              Number of chunks to return
            section_filter: Optionally restrict to a section e.g. "Auth"
        """
        # Step 1: Dense retrieval from Qdrant
        dense_results = self._dense_search(query, section_filter)

        # Step 2: BM25 sparse retrieval (if index built)
        sparse_results = self._bm25_search(query) if self._bm25 else []

        # Step 3: Merge with Reciprocal Rank Fusion
        merged = self._rrf_merge(dense_results, sparse_results)

        # Step 4: Rerank with CrossEncoder (most expensive, applied last)
        reranked = self._rerank(query, merged, final_k=k)

        return reranked

    def build_bm25_index(self, chunks_file: str = "./data/chunks.json") -> None:
        """
        Build BM25 index from the chunks JSON file.
        Call this once after ingestion completes.
        BM25 runs locally — no API calls, instant.
        """
        chunks_path = Path(chunks_file)
        if not chunks_path.exists():
            logger.warning(f"Chunks file not found: {chunks_file} — BM25 disabled")
            return

        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            logger.warning("rank_bm25 not installed — BM25 disabled. Run: pip install rank-bm25")
            return

        logger.info(f"Building BM25 index from {chunks_file}...")
        with open(chunks_path) as f:
            self._bm25_chunks = json.load(f)

        # Tokenize: lowercase and split on whitespace
        # BM25Okapi expects a list of tokenized documents
        tokenized = [c["text"].lower().split() for c in self._bm25_chunks]
        self._bm25 = BM25Okapi(tokenized)
        logger.success(f"BM25 index built: {len(self._bm25_chunks)} documents")

    # ── Dense retrieval ────────────────────────────────────────────────────────

    def _dense_search(
        self,
        query: str,
        section_filter: Optional[str] = None,
    ) -> List[dict]:
        """Search Qdrant using semantic embeddings."""
        query_vector = self._embed_fn(query)

        # Optional: restrict to a specific section
        qdrant_filter = None
        if section_filter:
            qdrant_filter = Filter(
                must=[FieldCondition(
                    key="section",
                    match=MatchValue(value=section_filter)
                )]
            )

        results = self.qdrant.search(
            collection_name=self.collection,
            query_vector=query_vector,
            limit=self.DENSE_CANDIDATES,
            with_payload=True,
            query_filter=qdrant_filter,
        )

        return [
            {
                "id": str(hit.id),
                "text": hit.payload.get("text", ""),
                "score": hit.score,
                "source": "dense",
                **{k: hit.payload.get(k, "") for k in
                   ["url", "title", "section", "level", "breadcrumb"]},
            }
            for hit in results
        ]

    # ── BM25 sparse retrieval ──────────────────────────────────────────────────

    def _bm25_search(self, query: str) -> List[dict]:
        """Search using BM25 keyword matching."""
        if not self._bm25:
            return []

        tokens = query.lower().split()
        scores = self._bm25.get_scores(tokens)

        # Get top-N indices by score
        import numpy as np
        top_indices = np.argsort(scores)[::-1][:self.BM25_CANDIDATES]

        results = []
        for idx in top_indices:
            if scores[idx] <= 0:
                continue
            chunk = self._bm25_chunks[idx]
            results.append({
                "id": chunk.get("id", str(idx)),
                "text": chunk.get("text", ""),
                "score": float(scores[idx]),
                "source": "bm25",
                "url": chunk.get("url", ""),
                "title": chunk.get("title", ""),
                "section": chunk.get("section", ""),
                "level": chunk.get("level", ""),
                "breadcrumb": chunk.get("breadcrumb", []),
            })

        return results

    # ── Reciprocal Rank Fusion ─────────────────────────────────────────────────

    def _rrf_merge(
        self,
        dense: List[dict],
        sparse: List[dict],
        k: int = 60,
    ) -> List[dict]:
        """
        Reciprocal Rank Fusion merges two ranked lists.

        RRF score = sum(1 / (rank + k)) across all lists.
        k=60 is the standard constant from the original RRF paper.

        Why RRF over score combination:
        - Scores from dense and BM25 are not comparable (different scales)
        - RRF only uses rank position — scale-invariant
        - Simple, effective, no tuning needed
        """
        rrf_scores: dict = {}
        all_chunks: dict = {}

        for rank, chunk in enumerate(dense):
            cid = chunk["id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0) + 1 / (rank + k)
            all_chunks[cid] = chunk

        for rank, chunk in enumerate(sparse):
            cid = chunk["id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0) + 1 / (rank + k)
            if cid not in all_chunks:
                all_chunks[cid] = chunk

        # Sort by RRF score descending
        sorted_ids = sorted(rrf_scores, key=lambda x: -rrf_scores[x])

        merged = []
        for cid in sorted_ids:
            chunk = all_chunks[cid].copy()
            chunk["rrf_score"] = rrf_scores[cid]
            merged.append(chunk)

        return merged

    # ── CrossEncoder reranking ─────────────────────────────────────────────────

    def _rerank(
        self,
        query: str,
        candidates: List[dict],
        final_k: int = FINAL_TOP_K,
    ) -> List[RetrievedChunk]:
        """
        CrossEncoder reranking: score each (query, chunk) pair jointly.

        CrossEncoder reads query AND chunk together (not independently),
        so it understands relevance in context — much more accurate than
        dot product similarity, but slower (runs inference per pair).

        We only rerank the top merged candidates (~20), not thousands —
        this keeps it fast while getting the precision boost.
        """
        if not candidates:
            return []

        # Build (query, text) pairs for CrossEncoder
        pairs = [(query, c["text"]) for c in candidates]
        scores = self._reranker.predict(pairs)

        # Attach reranker scores and sort
        for chunk, score in zip(candidates, scores):
            chunk["reranker_score"] = float(score)

        candidates.sort(key=lambda x: -x["reranker_score"])

        return [
            RetrievedChunk(
                id=c["id"],
                text=c["text"],
                score=c["reranker_score"],
                url=c.get("url", ""),
                title=c.get("title", ""),
                section=c.get("section", ""),
                level=c.get("level", ""),
                breadcrumb=c.get("breadcrumb", []),
            )
            for c in candidates[:final_k]
        ]

    # ── Embedding helpers ──────────────────────────────────────────────────────

    def _embed_local(self, text: str) -> List[float]:
        return self._model.encode(
            [text], normalize_embeddings=True
        )[0].tolist()

    def _embed_openai(self, text: str) -> List[float]:
        resp = self._oai.embeddings.create(
            model="text-embedding-3-small",
            input=[text],
        )
        return resp.data[0].embedding
