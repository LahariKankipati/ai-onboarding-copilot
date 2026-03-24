"""
main.py — FastAPI app. Wires all backend pieces into 5 REST endpoints.

Endpoints:
    POST /chat              — main Q&A with streaming SSE
    POST /event             — widget reports user behavior
    GET  /trigger/{id}      — widget polls for proactive tips
    POST /feedback          — thumbs up/down on responses
    GET  /health            — deployment health check

Run locally:
    uvicorn backend.main:app --reload --port 8000

The widget talks to this server. In Week 4 we'll build the widget.
"""

import uuid
import time
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from loguru import logger
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from starlette.requests import Request

load_dotenv()

# ── App setup ──────────────────────────────────────────────────────────────────

limiter = Limiter(key_func=get_remote_address)
app = FastAPI(
    title="AI Onboarding Copilot",
    description="Proactive onboarding assistant powered by RAG",
    version="1.0.0",
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Allow all origins in development — tighten in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Lazy-loaded components ─────────────────────────────────────────────────────
# We load these once on first request, not at import time.
# This keeps startup fast and avoids model loading delays.

_retriever = None
_generator = None
_rewriter = None

def get_retriever():
    global _retriever
    if _retriever is None:
        from backend.retriever import HybridRetriever
        _retriever = HybridRetriever()
        _retriever.build_bm25_index("./data/chunks.json")
        logger.info("Retriever initialized")
    return _retriever

def get_generator():
    global _generator
    if _generator is None:
        from backend.generator import Generator
        _generator = Generator()
        logger.info("Generator initialized")
    return _generator

def get_rewriter():
    global _rewriter
    if _rewriter is None:
        from backend.memory import QueryRewriter
        _rewriter = QueryRewriter()
    return _rewriter

# ── Request / Response models ─────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    stream: bool = True             # stream tokens by default

class ChatResponse(BaseModel):
    answer: str
    citations: list
    session_id: str
    abstained: bool = False

class EventRequest(BaseModel):
    session_id: str
    event_type: str                 # "page_view" | "feature_click" | "time_on_page"
    value: str                      # url, feature name, or seconds as string

class FeedbackRequest(BaseModel):
    session_id: str
    message: str
    answer: str
    rating: int                     # 1 (thumbs up) or -1 (thumbs down)

class TipDismissRequest(BaseModel):
    session_id: str
    tip_id: str

# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """Health check — used by Railway/Render deployment."""
    return {"status": "ok", "version": "1.0.0"}


@app.post("/chat")
@limiter.limit("20/minute")
async def chat(request: Request, body: ChatRequest):
    """
    Main Q&A endpoint.

    Flow:
        1. Get or create session
        2. Rewrite query if needed (resolve pronouns)
        3. Retrieve relevant chunks
        4. Generate grounded answer
        5. Update user state
        6. Return answer (streamed or full)
    """
    from backend.user_state import state_store
    from backend.memory import SessionManager

    # Session management
    session_id = body.session_id or str(uuid.uuid4())
    state = state_store.get_or_create(session_id)

    # Memory (conversation history)
    sessions = SessionManager()
    memory = sessions.get_or_create(session_id)

    # Step 1: Rewrite query
    rewriter = get_rewriter()
    rewritten_query = rewriter.rewrite(body.message, memory)

    # Step 2: Retrieve
    retriever = get_retriever()
    chunks = retriever.retrieve(query=rewritten_query, k=3)

    # Step 3: Get persona from user state
    persona = state.get_persona()

    # Step 4: Generate (streaming or full)
    generator = get_generator()

    if body.stream:
        # Streaming response — tokens appear in real time in the widget
        async def stream_response():
            full_text = ""
            history = memory.get_history_for_api()

            for token in generator.generate_stream(
                query=rewritten_query,
                chunks=chunks,
                persona=persona,
                conversation_history=history,
            ):
                full_text += token
                # SSE format: "data: <token>\n\n"
                yield f"data: {token}\n\n"

            # After streaming, update memory and state
            memory.add_user(body.message)
            memory.add_assistant(full_text)
            state.add_question(body.message)
            state_store.save(state)

            # Send citations as final SSE event
            citations_data = [c.to_citation() for c in chunks]
            import json
            yield f"data: [CITATIONS]{json.dumps(citations_data)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            stream_response(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Session-Id": session_id,
            }
        )

    else:
        # Full response — waits for complete answer
        history = memory.get_history_for_api()
        answer = generator.generate(
            query=rewritten_query,
            chunks=chunks,
            persona=persona,
            conversation_history=history,
        )

        # Update memory and state
        memory.add_user(body.message)
        memory.add_assistant(answer.text)
        state.add_question(body.message)
        state_store.save(state)

        return ChatResponse(
            answer=answer.text,
            citations=answer.citations,
            session_id=session_id,
            abstained=answer.abstained,
        )


@app.post("/event")
async def track_event(body: EventRequest):
    """
    Widget reports user behavior events.

    The widget calls this endpoint when:
        - User navigates to a new page
        - User clicks a feature
        - User has spent N seconds on a page (sent every 15s)

    This is what feeds the trigger engine.
    """
    from backend.user_state import state_store

    state = state_store.get_or_create(body.session_id)

    if body.event_type == "page_view":
        state.add_page_view(body.value)
        logger.debug(f"Page view: {body.value[:50]} [{body.session_id[:8]}]")

    elif body.event_type == "feature_click":
        state.add_feature_click(body.value)
        logger.debug(f"Feature click: {body.value} [{body.session_id[:8]}]")

    elif body.event_type == "time_on_page":
        try:
            seconds = float(body.value)
            page = state.get_current_page()
            if page:
                state.add_time_on_page(page, seconds)
        except ValueError:
            pass

    elif body.event_type == "milestone":
        state.add_milestone(body.value)
        logger.info(f"Milestone: {body.value} [{body.session_id[:8]}]")

    state_store.save(state)
    return {"status": "ok", "stage": state.infer_stage()}


@app.get("/trigger/{session_id}")
async def get_trigger(session_id: str):
    """
    Widget polls this every 15 seconds to check for proactive tips.

    Returns a tip if one should be shown, or {"tip": null} if not.
    The widget shows the tip as a non-blocking slide-up banner.
    """
    from backend.user_state import state_store
    from backend.triggers import trigger_engine

    state = state_store.get_or_create(session_id)
    tip = trigger_engine.evaluate(state)

    if tip:
        return {
            "tip": {
                "id": tip.id,
                "message": tip.message,
                "action_label": tip.action_label,
                "action_query": tip.action_query,
            }
        }
    return {"tip": None}


@app.post("/trigger/dismiss")
async def dismiss_tip(body: TipDismissRequest):
    """User dismissed a tip — record it so it doesn't re-fire immediately."""
    from backend.triggers import trigger_engine
    trigger_engine.mark_dismissed(body.session_id, body.tip_id)
    return {"status": "ok"}


@app.post("/feedback")
async def submit_feedback(body: FeedbackRequest):
    """
    Thumbs up/down feedback from the widget.

    In production: store in DB for eval dataset and fine-tuning.
    For now: just log it.
    """
    rating_label = "thumbs_up" if body.rating == 1 else "thumbs_down"
    logger.info(
        f"Feedback [{rating_label}] session={body.session_id[:8]} "
        f"q={body.message[:50]!r}"
    )
    # TODO Week 5: store in SQLite for evaluation dataset
    return {"status": "ok"}


@app.get("/stats")
async def get_stats():
    """Debug endpoint — shows active sessions and trigger stats."""
    from backend.user_state import state_store
    from backend.triggers import trigger_engine
    return {
        "active_sessions": state_store.count(),
        "triggers": trigger_engine.get_stats(),
    }
