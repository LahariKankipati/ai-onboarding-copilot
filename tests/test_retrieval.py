"""
test_retrieval.py — sanity-check your retrieval pipeline before building on top.

Run this after ingestion/embedder.py completes.
Every test prints what was retrieved so you can manually judge relevance.

Usage:
    python -m tests.test_retrieval
"""

import os
from dotenv import load_dotenv
from loguru import logger

load_dotenv()

# 10 test queries spanning all Supabase sections
# Format: (query, expected_section_keyword)
TEST_QUERIES = [
    ("How do I set up Row Level Security?",         "auth"),
    ("Create a new table in Supabase",              "database"),
    ("Upload a file to Supabase storage",           "storage"),
    ("Subscribe to realtime database changes",      "realtime"),
    ("Deploy an edge function",                     "functions"),
    ("How does Supabase authentication work?",      "auth"),
    ("Connect to Supabase with Python",             "reference"),
    ("Set up a foreign key relationship",           "database"),
    ("Configure email templates for auth",          "auth"),
    ("How do I migrate my database schema?",        "database"),
]


def run_retrieval_tests():
    """Run all test queries and print results for manual review."""
    from qdrant_client import QdrantClient
    from sentence_transformers import SentenceTransformer

    client = QdrantClient(
        url=os.getenv("QDRANT_URL"),
        api_key=os.getenv("QDRANT_API_KEY"),
    )
    collection = os.getenv("QDRANT_COLLECTION", "copilot-docs")

    embedding_mode = os.getenv("EMBEDDING_MODE", "local")
    if embedding_mode == "local":
        model = SentenceTransformer("all-MiniLM-L6-v2")
        def embed(text): return model.encode([text], normalize_embeddings=True)[0].tolist()
    else:
        from openai import OpenAI
        oai = OpenAI()
        def embed(text): return oai.embeddings.create(
            model="text-embedding-3-small", input=[text]
        ).data[0].embedding

    print(f"\n{'═'*60}")
    print(f"RETRIEVAL TEST SUITE — {len(TEST_QUERIES)} queries")
    print(f"Collection: {collection}")
    print(f"{'═'*60}\n")

    passes = 0
    for i, (query, expected_keyword) in enumerate(TEST_QUERIES, 1):
        print(f"[{i:02d}] Query: '{query}'")
        print(f"      Expected section contains: '{expected_keyword}'")

        vector = embed(query)
        results = client.search(
            collection_name=collection,
            query_vector=vector,
            limit=3,
            with_payload=True,
        )

        found_relevant = False
        for rank, hit in enumerate(results, 1):
            p = hit.payload
            score = hit.score
            section = p.get("section", "").lower()
            title = p.get("title", "")
            url = p.get("url", "")
            level = p.get("level", "")

            is_relevant = expected_keyword.lower() in section or expected_keyword.lower() in url
            marker = "✓" if is_relevant else " "
            if is_relevant:
                found_relevant = True

            print(f"      [{marker}] Rank {rank} (score={score:.3f}) [{level}] {title}")
            print(f"            {url}")

        result_str = "PASS ✓" if found_relevant else "FAIL ✗"
        if found_relevant:
            passes += 1
        print(f"      → {result_str}\n")

    print(f"{'─'*60}")
    print(f"Results: {passes}/{len(TEST_QUERIES)} queries returned relevant results")

    if passes < 8:
        print("\n⚠  Less than 80% hit rate.")
        print("   Check: did all chunks upsert? Is the collection name correct?")
        print("   Try: python -m ingestion.embedder (with recreate=True)")
    else:
        print("\n✓  Retrieval is working. Move to Week 2: RAG core.")
    print(f"{'─'*60}\n")


if __name__ == "__main__":
    run_retrieval_tests()
