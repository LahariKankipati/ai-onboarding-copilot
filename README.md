# AI SaaS Onboarding Copilot

> A behavior-aware RAG system that answers questions from product docs and
> proactively surfaces tips based on what users are doing — before they get stuck.

**Demo:** [Loom walkthrough](#) · **Deploy:** Railway · **Embed:** one `<script>` tag

---

## What makes this different from a chatbot

| Feature | Basic chatbot | This system |
|---------|--------------|-------------|
| Knowledge source | LLM training data (hallucinations) | Grounded in real docs only |
| Retrieval | None | Hybrid dense+BM25, 97.8% Recall@3 |
| Proactive | Never — only reacts | Fires tips based on behavior signals |
| User awareness | None | Tracks stage: new/exploring/stuck/activated |
| Deployment | API wrapper | Drop-in script tag, any SaaS page |
| Evaluation | None | 50-question suite, 4 metrics, baseline comparison |

---

## Evaluation results

| Metric | Score | What it measures |
|--------|-------|-----------------|
| **Recall@3** | **97.8%** | Right source in top-3 chunks |
| **Faithfulness** | **86.4%** | Claims supported by context |
| **Deflection rate** | **97.8%** | In-scope questions answered |
| **Abstain accuracy** | **100%** | Out-of-scope correctly declined |

**Ablation finding:** CrossEncoder reranker (MS MARCO) reduced Recall@3 by 20%
on domain-specific docs — dense retrieval outperformed hybrid+reranker,
demonstrating that retrieval components must be validated per domain.

---

## Setup

```bash
git clone https://github.com/yourusername/ai-onboarding-copilot
cd ai-onboarding-copilot
chmod +x setup.sh && ./setup.sh
# Fill in .env: QDRANT_URL, QDRANT_API_KEY, GROQ_API_KEY
source .venv/bin/activate
python -m ingestion.scraper && python -m ingestion.chunker && python -m ingestion.embedder
uvicorn backend.main:app --reload --port 8001
open widget/demo.html
```

---

## Project structure

```
copilot/
├── ingestion/         scraper, chunker, embedder
├── backend/           retriever, generator, memory, user_state, triggers, main
├── widget/            copilot.js (drop-in embed), demo.html
├── evaluation/        eval_dataset, metrics, run_eval
├── tests/             test_retrieval, test_triggers
├── ARCHITECTURE.md
├── RESULTS.md
├── Dockerfile
└── docker-compose.yml
```

---

## Embed on any page

```html
<script src="copilot.js" data-api="https://your-api.railway.app"></script>
```

---

## Running tests

```bash
python -m tests.test_retrieval
python -m tests.test_triggers
python -m evaluation.run_eval --quick
python -m evaluation.run_eval
```

---

## Tech stack

Qdrant · all-MiniLM-L6-v2 · rank-bm25 · Groq llama-3.1-8b ·
FastAPI · Redis · Vanilla JS · Railway

---

## Why this matters

Improves SaaS activation and reduces user drop-off by proactively guiding users in real time — solving a key limitation of traditional reactive onboarding systems.

---

*Built by Lahari Kankipati*
