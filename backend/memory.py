"""
memory.py — Conversation memory with query rewriting.

Two problems this solves:

1. CONTEXT WINDOW MANAGEMENT
   LLMs have token limits. We can't send the entire conversation history
   every turn. Solution: sliding window — keep last N turns, summarize older ones.

2. PRONOUN/REFERENCE RESOLUTION
   User: "How do I enable RLS?"
   Bot:  "You run ALTER TABLE ... ENABLE ROW LEVEL SECURITY"
   User: "How do I add a policy to that?"

   "that" refers to RLS — but the retriever doesn't know that.
   Query rewriting resolves references before retrieval.
   Rewritten: "How do I add a policy to Row Level Security in Supabase?"
   Now retrieval finds the right chunks.
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional

from dotenv import load_dotenv
from loguru import logger

load_dotenv()


# ─── Data model ────────────────────────────────────────────────────────────────

@dataclass
class Turn:
    """One exchange in the conversation."""
    role: str       # "user" or "assistant"
    content: str

    def to_api_format(self) -> dict:
        return {"role": self.role, "content": self.content}


@dataclass
class ConversationMemory:
    """
    Sliding window conversation memory.

    Keeps the last `window_size` turns fully in context.
    Older turns are summarized into a single "conversation so far" message.

    Example with window_size=6:
        Turns 1-4 → summarized as: "User asked about RLS setup. Bot explained..."
        Turns 5-10 → kept in full
    """
    window_size: int = 6
    turns: List[Turn] = field(default_factory=list)
    summary: Optional[str] = None       # summary of turns before the window

    def add_user(self, content: str) -> None:
        self.turns.append(Turn(role="user", content=content))
        self._maybe_summarize()

    def add_assistant(self, content: str) -> None:
        self.turns.append(Turn(role="assistant", content=content))

    def get_history_for_api(self) -> List[dict]:
        """
        Return conversation history formatted for OpenAI API.
        Includes summary (if any) + recent turns.
        """
        messages = []

        # Prepend summary of older turns if it exists
        if self.summary:
            messages.append({
                "role": "system",
                "content": f"Earlier in this conversation: {self.summary}"
            })

        # Add recent turns
        window = self.turns[-self.window_size:] if len(self.turns) > self.window_size else self.turns
        messages.extend([t.to_api_format() for t in window])

        return messages

    def get_recent_context(self, n: int = 3) -> str:
        """
        Get last N exchanges as plain text.
        Used for query rewriting — gives the rewriter enough context
        to resolve references without the full conversation.
        """
        recent = self.turns[-(n * 2):]  # n exchanges = n*2 turns
        parts = []
        for turn in recent:
            prefix = "User" if turn.role == "user" else "Assistant"
            # Truncate long assistant responses for context efficiency
            content = turn.content[:300] + "..." if len(turn.content) > 300 else turn.content
            parts.append(f"{prefix}: {content}")
        return "\n".join(parts)

    def is_empty(self) -> bool:
        return len(self.turns) == 0

    def clear(self) -> None:
        self.turns = []
        self.summary = None

    def _maybe_summarize(self) -> None:
        """
        If turns exceed window_size, summarize the oldest ones.
        Runs locally — no API call, just truncates for now.
        In production you'd call GPT to summarize.
        """
        if len(self.turns) > self.window_size + 4:
            # Keep the last window_size turns
            to_summarize = self.turns[:-self.window_size]
            self.turns = self.turns[-self.window_size:]

            # Build a simple text summary (no API call needed for this)
            topics = []
            for turn in to_summarize:
                if turn.role == "user" and len(turn.content) > 10:
                    # Take first 60 chars of each user question
                    topics.append(turn.content[:60].rstrip() + ("..." if len(turn.content) > 60 else ""))

            if topics:
                summary_text = "User previously asked about: " + "; ".join(topics[:5])
                self.summary = (self.summary + " | " + summary_text) if self.summary else summary_text


# ─── Query rewriter ─────────────────────────────────────────────────────────────

class QueryRewriter:
    """
    Rewrites ambiguous queries using conversation context.

    Example:
        Context:  User asked about RLS. Bot explained ALTER TABLE syntax.
        Query:    "how do I add a policy to that?"
        Rewritten: "How do I add a Row Level Security policy to a Supabase table?"

    Uses a cheap, fast LLM call with a very focused prompt.
    Falls back to original query if rewriting fails.
    """

    # Prompt engineered for minimal, precise rewriting
    REWRITE_PROMPT = """You are a query rewriting assistant for a documentation chatbot.

Given:
1. Recent conversation context
2. A new user query

Rewrite the query to be self-contained — resolve any pronouns ("it", "that", "this"),
references to previous topics, and vague terms using the conversation context.

Rules:
- If the query is already self-contained, return it unchanged.
- Make it specific enough for a search engine to find the right docs.
- Keep it as a question, similar length to original.
- Only return the rewritten query — no explanation, no quotes.

Recent conversation:
{context}

User's new query: {query}

Rewritten query:"""

    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if api_key:
            from groq import Groq
            self.client = Groq(api_key=api_key)
            self.model = "llama-3.1-8b-instant"
            self.enabled = True
        else:
            logger.warning("GROQ_API_KEY not set — query rewriting disabled")
            self.enabled = False

    def rewrite(self, query: str, memory: ConversationMemory) -> str:
        """
        Rewrite query using conversation context.
        Returns original query if rewriting is disabled or fails.
        """
        # Skip rewriting if first turn (no context to use)
        if not self.enabled or memory.is_empty():
            return query

        # Skip rewriting for long, detailed queries (already self-contained)
        if len(query.split()) > 15:
            return query

        # Skip if query has no pronouns or references (likely self-contained)
        reference_words = {"it", "that", "this", "they", "them", "there",
                          "the same", "above", "mentioned", "previous"}
        query_lower = query.lower()
        has_reference = any(word in query_lower for word in reference_words)

        if not has_reference:
            return query

        # Get recent context for the rewriter
        context = memory.get_recent_context(n=3)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{
                    "role": "user",
                    "content": self.REWRITE_PROMPT.format(
                        context=context,
                        query=query
                    )
                }],
                temperature=0.0,    # deterministic rewriting
                max_tokens=100,     # rewritten query should be short
            )
            rewritten = response.choices[0].message.content.strip()

            # Safety check: rewritten query shouldn't be wildly longer
            if rewritten and len(rewritten) < len(query) * 3:
                if rewritten != query:
                    logger.debug(f"Rewritten: '{query}' → '{rewritten}'")
                return rewritten

        except Exception as e:
            logger.warning(f"Query rewriting failed: {e}")

        return query  # fallback to original


# ─── Session manager ──────────────────────────────────────────────────────────

class SessionManager:
    """
    In-memory session store for development.
    In production, this would use Redis (see backend/user_state.py).

    Stores ConversationMemory per session_id.
    """

    def __init__(self):
        self._sessions: dict = {}

    def get_or_create(self, session_id: str) -> ConversationMemory:
        if session_id not in self._sessions:
            self._sessions[session_id] = ConversationMemory(window_size=6)
            logger.debug(f"New session: {session_id}")
        return self._sessions[session_id]

    def get(self, session_id: str) -> Optional[ConversationMemory]:
        return self._sessions.get(session_id)

    def clear(self, session_id: str) -> None:
        if session_id in self._sessions:
            del self._sessions[session_id]

    def count(self) -> int:
        return len(self._sessions)
