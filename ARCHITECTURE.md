# Architecture

## System overview

The AI SaaS Onboarding Copilot is a behavior-aware RAG system that answers questions from product documentation and proactively surfaces tips based on user behavior — without waiting for users to ask.

```
┌─────────────────────────────────────────────────────────┐
│                    Browser (any SaaS page)               │
│                                                         │
│   <script src="copilot.js" data-api="...">             │
│        ↓ page_view / time_on_page / feature_click       │
│        ↑ streaming answer / proactive tip               │
└────────────────────┬────────────────────────────────────┘
                     │ HTTP / SSE
┌────────────────────▼────────────────────────────────────┐
│                  FastAPI Backend                         │
│                                                         │
│  POST /chat      → retrieval → generation → SSE         │
│  POST /event     → user state update → Redis            │
│  GET  /trigger   → trigger engine → tip or null         │
│  POST /feedback  → log rating                           │
│  GET  /health    → deployment check                     │
└──────┬──────────────────────────┬───────────────────────┘
       │                          │
┌──────▼──────┐          ┌────────▼────────┐
│   Qdrant    │          │     Redis       │
│ (vectors)   │          │ (user state)    │
│             │          │                 │
│ 5,510 chunks│          │ session TTL 24h │
│ dense + BM25│          │ UserState per   │
│ + reranker  │          │ session_id      │
└─────────────┘          └─────────────────┘
```

## Ingestion pipeline (runs once)

```
Supabase docs site
    ↓ scraper.py          — sitemap.xml → BeautifulSoup → DocPage objects
    ↓ chunker.py          — 3-level hierarchical chunking (section/paragraph/code)
    ↓ embedder.py         — all-MiniLM-L6-v2 → 384-dim vectors → Qdrant
```

### Why 3-level hierarchical chunking
LangChain's default `RecursiveCharacterTextSplitter` ignores document structure and
splits on character count. Our chunker produces:

| Level | Size | Purpose |
|-------|------|---------|
| Section summary | ~150 words | Broad "what is X" queries |
| Paragraph chunks | ~200 words, 40-word overlap | Specific how-to queries |
| Code blocks | Variable, kept intact | "Show me the code" queries |

Three retrieval surfaces instead of one → better Recall@3 across query types.

## Retrieval pipeline (runs on every query)

```
User query
    ↓ QueryRewriter       — resolves pronouns using conversation history
    ↓ Dense search        — Qdrant cosine similarity (semantic meaning)
    ↓ BM25 search         — keyword matching (exact terms)
    ↓ RRF merge           — Reciprocal Rank Fusion (rank-based, scale-invariant)
    ↓ CrossEncoder        — ms-marco-MiniLM-L-6-v2 reranker (optional)
    → Top 3 chunks
```

### Ablation findings
Domain-specific ablation on 50-question eval suite (Supabase documentation):

| Variant | Recall@3 | Faithfulness |
|---------|----------|--------------|
| Dense only | **97.8%** | 86.4% |
| Dense + BM25 + RRF + CrossEncoder | 77.8% | 59.5% |

The CrossEncoder (trained on MS MARCO web search) reduced Recall@3 by 20% on
domain-specific documentation. General-purpose rerankers must be validated per domain.

## Generation pipeline

```
Top 3 chunks + query
    ↓ System prompt       — grounded: "answer ONLY from context"
    ↓ Persona injection   — tone adapts to new/exploring/stuck/activated
    ↓ Groq llama-3.1-8b   — streaming, 0.1 temperature
    ↓ Citation parser     — extract source URLs from response
    → Answer + citations
```

### Grounding contract
The system prompt explicitly instructs: *"If the answer is NOT in the context,
say: I don't have specific information on that."* This achieves 100% abstain
accuracy on out-of-scope queries.

## Behavior engine

```
Widget (browser)
    → POST /event every 15s (time_on_page)
    → POST /event on navigation (page_view)
    → POST /event on clicks (feature_click)
    → GET /trigger every 15s (poll for tips)

Backend
    → UserState.infer_stage() → new | exploring | stuck | activated
    → TriggerEngine.evaluate() → highest-priority tip or null
```

### Stage inference heuristics

| Stage | Condition |
|-------|-----------|
| new | < 3 pages, < 2 questions |
| exploring | 3+ pages, active, no stuck signal |
| stuck | current page dwell > 45s, no feature interaction |
| activated | clicked a core feature (table_editor, auth_setup, etc.) |

### Trigger rules (10 rules, priority order)
1. `stuck_on_auth` — auth page > 50s, auth not set up
2. `stuck_on_rls` — RLS page > 45s, no questions asked
3. `stuck_on_database` — database page > 60s, no SQL editor
4. `stuck_on_storage` — storage page > 50s, no upload
5. `first_table_created` — table_editor clicked, no RLS yet
6. `many_pages_no_questions` — 5+ pages, 0 questions
7. `auth_then_database` — visited both, no foreign key
8. `realtime_interest` — realtime section, no subscription
9. `new_user_first_tip` — 2nd page, no questions yet
10. `long_session_check_in` — 15+ min session, < 3 questions

Each rule has a cooldown (10–30 min) and stage restriction to prevent spam.

## Evaluation results

Evaluated on 50 handwritten questions (45 in-scope, 5 out-of-scope):

| Metric | Score | Definition |
|--------|-------|------------|
| Recall@3 | 97.8% | Correct source in top-3 chunks |
| Faithfulness | 86.4% | Claims supported by context (LLM judge) |
| Deflection rate | 97.8% | In-scope questions answered |
| Abstain accuracy | 100% | Out-of-scope questions declined |

## Widget embed

Any SaaS product adds one line:
```html
<script src="copilot.js" data-api="https://your-api.railway.app"></script>
```

The widget (vanilla JS, zero dependencies) automatically:
- Injects floating chat button (bottom-right)
- Tracks page navigation and dwell time
- Polls `/trigger` every 15s for proactive tips
- Streams token-by-token from `/chat` via SSE
- Shows citations as clickable chips
- Sends thumbs up/down feedback to `/feedback`

## Tech stack

| Layer | Technology | Why |
|-------|-----------|-----|
| Scraping | BeautifulSoup + requests | Sitemap-based, no JS rendering needed |
| Chunking | Custom 3-level | Preserves document structure |
| Embeddings | all-MiniLM-L6-v2 | Free, runs on CPU, 384-dim |
| Vector store | Qdrant Cloud | Free 1GB tier, payload filtering |
| Sparse search | rank-bm25 | Catches exact keyword matches |
| Generation | Groq llama-3.1-8b-instant | Free tier, fast, OpenAI-compatible |
| User state | Redis (in-memory fallback) | 24h TTL per session |
| Backend | FastAPI + uvicorn | Async, SSE streaming, auto-docs |
| Widget | Vanilla JS | Zero dependencies, drop-in embed |
| Deployment | Railway (backend) | Free tier, one-click deploy |
