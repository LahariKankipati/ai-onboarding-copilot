"""
embedder.py — embeds all chunks and upserts them to Qdrant.

Two embedding modes (set EMBEDDING_MODE in .env):
    "local"  — uses all-MiniLM-L6-v2 via sentence-transformers (FREE, runs on CPU)
    "openai" — uses text-embedding-3-small (~$0.02 per million tokens)

Local is fine for development. Switch to openai for production quality.

Usage:
    python -m ingestion.embedder
"""

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
    PayloadSchemaType,
)
from tqdm import tqdm

from ingestion.chunker import Chunk

load_dotenv()


# ─── Embedding backends ────────────────────────────────────────────────────────

class LocalEmbedder:
    """
    Free embedder using sentence-transformers MiniLM.
    Vector size: 384. Runs entirely on CPU — no API cost.
    Quality is slightly below OpenAI but more than good enough for this project.
    """
    MODEL_NAME = "all-MiniLM-L6-v2"
    VECTOR_SIZE = 384

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading local embedding model: {self.MODEL_NAME}")
        self.model = SentenceTransformer(self.MODEL_NAME)
        logger.success("Local embedder ready")

    def embed(self, texts: List[str], batch_size: int = 64) -> List[List[float]]:
        """Embed a list of texts in batches. Returns list of float vectors."""
        all_vectors = []
        for i in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
            batch = texts[i:i + batch_size]
            vectors = self.model.encode(
                batch,
                normalize_embeddings=True,   # cosine similarity works better normalised
                show_progress_bar=False,
            )
            all_vectors.extend(vectors.tolist())
        return all_vectors

    @property
    def vector_size(self) -> int:
        return self.VECTOR_SIZE


class OpenAIEmbedder:
    """
    OpenAI text-embedding-3-small embedder.
    Vector size: 1536. Higher quality, costs ~$0.02 per 1M tokens.
    """
    MODEL_NAME = "text-embedding-3-small"
    VECTOR_SIZE = 1536

    def __init__(self):
        from openai import OpenAI
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        logger.info("OpenAI embedder ready")

    def embed(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        """Embed texts in batches using OpenAI API."""
        all_vectors = []
        for i in tqdm(range(0, len(texts), batch_size), desc="Embedding (OpenAI)"):
            batch = texts[i:i + batch_size]
            resp = self.client.embeddings.create(
                model=self.MODEL_NAME,
                input=batch,
            )
            vectors = [r.embedding for r in resp.data]
            all_vectors.extend(vectors)
        return all_vectors

    @property
    def vector_size(self) -> int:
        return self.VECTOR_SIZE


def get_embedder():
    """Factory — returns the right embedder based on EMBEDDING_MODE env var."""
    mode = os.getenv("EMBEDDING_MODE", "local").lower()
    if mode == "openai":
        return OpenAIEmbedder()
    return LocalEmbedder()


# ─── Qdrant indexer ────────────────────────────────────────────────────────────

class QdrantIndexer:
    """
    Manages the Qdrant collection and upsertion of chunk vectors.

    Qdrant stores:
        - The vector (embedding of chunk.text)
        - The payload (all other Chunk fields — url, title, section, etc.)

    The payload is what we display to the user (citations, links).
    The vector is what we search against.
    """

    def __init__(self, vector_size: int):
        self.client = QdrantClient(
            url=os.getenv("QDRANT_URL"),
            api_key=os.getenv("QDRANT_API_KEY"),
        )
        self.collection = os.getenv("QDRANT_COLLECTION", "copilot-docs")
        self.vector_size = vector_size

    def setup_collection(self, recreate: bool = False) -> None:
        """
        Create the Qdrant collection if it doesn't exist.
        Set recreate=True to wipe and start fresh.
        """
        existing = [c.name for c in self.client.get_collections().collections]

        if self.collection in existing:
            if recreate:
                logger.warning(f"Deleting existing collection '{self.collection}'")
                self.client.delete_collection(self.collection)
            else:
                logger.info(f"Collection '{self.collection}' already exists — skipping creation")
                return

        logger.info(f"Creating collection '{self.collection}' (vector_size={self.vector_size})")
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(
                size=self.vector_size,
                distance=Distance.COSINE,   # cosine similarity for semantic search
            ),
        )

        # Create payload indexes for fast filtering
        # This lets us filter by section/level without scanning all vectors
        for field_name in ["section", "level", "url"]:
            self.client.create_payload_index(
                collection_name=self.collection,
                field_name=field_name,
                field_schema=PayloadSchemaType.KEYWORD,
            )

        logger.success(f"Collection '{self.collection}' created with payload indexes")

    def upsert_chunks(
        self,
        chunks: List[Chunk],
        vectors: List[List[float]],
        batch_size: int = 100,
    ) -> None:
        """Upsert chunk vectors + payloads to Qdrant in batches."""
        assert len(chunks) == len(vectors), "Chunks and vectors must have same length"

        points = [
            PointStruct(
                id=c.id,
                vector=v,
                payload=c.to_qdrant_payload(),
            )
            for c, v in zip(chunks, vectors)
        ]

        total_upserted = 0
        for i in tqdm(range(0, len(points), batch_size), desc="Indexing to Qdrant"):
            batch = points[i:i + batch_size]
            self.client.upsert(collection_name=self.collection, points=batch)
            total_upserted += len(batch)

        logger.success(f"Upserted {total_upserted} chunks to Qdrant collection '{self.collection}'")

    def get_stats(self) -> dict:
        """Return collection stats for verification."""
        info = self.client.get_collection(self.collection)
        return {
            "collection": self.collection,
            "total_vectors": info.vectors_count,
            "indexed_vectors": info.indexed_vectors_count,
            "vector_size": self.vector_size,
        }


# ─── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    chunks_file = Path("./data/chunks.json")
    if not chunks_file.exists():
        print("No chunks found. Run ingestion/chunker.py first.")
        raise SystemExit(1)

    with open(chunks_file) as f:
        raw = json.load(f)
    chunks = [Chunk(**c) for c in raw]
    logger.info(f"Loaded {len(chunks)} chunks")

    # Step 1: Get embedder
    embedder = get_embedder()

    # Step 2: Embed all chunk texts
    texts = [c.text for c in chunks]
    vectors = embedder.embed(texts)

    # Step 3: Set up Qdrant collection
    indexer = QdrantIndexer(vector_size=embedder.vector_size)
    indexer.setup_collection(recreate=False)   # set True to wipe and reindex

    # Step 4: Upsert everything
    indexer.upsert_chunks(chunks, vectors)

    # Step 5: Verify
    stats = indexer.get_stats()
    print(f"\n{'─'*50}")
    print(f"Qdrant collection stats:")
    for k, v in stats.items():
        print(f"  {k:<25} {v}")
    print(f"{'─'*50}")
    print(f"\nIndexing complete. Next step: run tests/test_retrieval.py")
