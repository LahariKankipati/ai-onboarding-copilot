"""
user_state.py — Tracks what each user is doing in real time.

The core insight: most users don't ask for help when they're stuck.
They just... stay stuck. They stare at a page for 2 minutes, then leave.

This module watches their behavior passively and infers their state:
    new        → first visit, less than 3 pages seen
    exploring  → browsing around, hasn't committed to anything yet
    stuck      → on the same page too long without taking action
    activated  → has actually used a core feature (the "aha moment")

The state is used for two things:
    1. Adapting the tone of responses (already wired in generator.py)
    2. Firing proactive tips BEFORE the user has to ask (triggers.py)

Storage: Redis with 24h TTL per session.
For local dev without Redis: falls back to in-memory dict (no persistence).
"""

import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional

from dotenv import load_dotenv
from loguru import logger

load_dotenv()


# ─── Event model ──────────────────────────────────────────────────────────────

@dataclass
class UserEvent:
    """
    A single event from the user's browser.
    The widget sends these via POST /event every time something happens.
    """
    event_type: str     # "page_view" | "feature_click" | "time_on_page" | "question_asked"
    value: str          # page url, feature name, seconds, or question text
    timestamp: float = field(default_factory=time.time)
    session_id: str = ""


# ─── User state model ─────────────────────────────────────────────────────────

@dataclass
class UserState:
    """
    Everything we know about a user's current session.

    Stored per session_id in Redis (or in-memory for dev).
    Updated on every event the widget sends.
    """
    session_id: str

    # Behavior tracking
    pages_visited: List[str] = field(default_factory=list)
    features_clicked: List[str] = field(default_factory=list)
    time_on_page: Dict[str, float] = field(default_factory=dict)  # url → seconds
    questions_asked: List[str] = field(default_factory=list)

    # Milestone tracking (things they've accomplished)
    milestones: List[str] = field(default_factory=list)

    # Session metadata
    created_at: float = field(default_factory=time.time)
    last_active_at: float = field(default_factory=time.time)

    # Derived state — computed from behavior, not stored
    # (recomputed on each access via infer_stage())
    _cached_stage: str = "new"

    def infer_stage(self) -> str:
        """
        Infer the user's onboarding stage from their behavior.

        Stages in order of progression:
            new        → just arrived, very little activity
            exploring  → has looked around but not committed
            stuck      → dwell time signal — been on a page too long
            activated  → has used a core feature (reached "aha moment")

        The stuck check takes priority over exploring because a stuck
        user needs intervention more urgently than exploration guidance.
        """
        total_pages = len(self.pages_visited)
        total_questions = len(self.questions_asked)

        # Activated: has used a key feature or reached aha moment
        activation_features = {
            "table_editor", "auth_setup", "storage_upload",
            "realtime_subscribe", "edge_function", "first_query",
            "sql_editor", "api_docs",
        }
        if any(f in self.features_clicked for f in activation_features):
            return "activated"
        if "first_success" in self.milestones:
            return "activated"

        # Stuck: spent too long on a page without progressing
        if self.is_stuck():
            return "stuck"

        # New: barely any activity
        if total_pages < 3 and total_questions < 2:
            return "new"

        # Exploring: in between
        return "exploring"

    def is_stuck(self) -> bool:
        """
        Detect if user is stuck on their current page.

        Heuristic: if they've been on the same page for >45 seconds
        without clicking a feature or moving to the next page.
        45s is empirically derived — less and you get false positives
        from users who are just reading carefully.
        """
        if not self.pages_visited:
            return False

        current_page = self.pages_visited[-1]
        time_spent = self.time_on_page.get(current_page, 0)

        # Must have been there a meaningful amount of time
        if time_spent < 45:
            return False

        # Check if they've done anything recently (feature click = not stuck)
        recent_features = self.features_clicked[-3:] if self.features_clicked else []
        page_keywords = current_page.lower().split("/")

        # If they clicked a feature related to this page, not stuck
        for feat in recent_features:
            if any(kw in feat for kw in page_keywords):
                return False

        return True

    def get_current_page(self) -> Optional[str]:
        """Return the last page the user visited."""
        return self.pages_visited[-1] if self.pages_visited else None

    def get_current_section(self) -> Optional[str]:
        """
        Infer which Supabase section the user is currently in.
        Returns the section name from the URL path.
        e.g. "https://supabase.com/docs/guides/auth/rls" → "auth"
        """
        page = self.get_current_page()
        if not page:
            return None

        # Common Supabase doc sections
        section_keywords = [
            "auth", "database", "storage", "realtime",
            "functions", "getting-started", "self-hosting",
            "reference", "ai", "platform",
        ]
        page_lower = page.lower()
        for section in section_keywords:
            if f"/{section}" in page_lower or f"/{section}/" in page_lower:
                return section
        return "general"

    def detect_expertise_level(self) -> str:
        """
        Detect if a user is more technical than their stage suggests.
        Used for jargon-based persona upgrade.

        Looks at the questions they've asked for technical terms.
        """
        technical_terms = {
            "rls", "jwt", "row level security", "foreign key", "trigger",
            "webhook", "edge function", "postgrest", "realtime", "cdc",
            "replication", "pgvector", "supabase-js", "supabase-py",
            "api key", "service role", "anon key", "bucket", "policy",
        }
        all_questions = " ".join(self.questions_asked).lower()
        tech_count = sum(1 for term in technical_terms if term in all_questions)

        if tech_count >= 3:
            return "technical"
        elif tech_count >= 1:
            return "semi-technical"
        return "beginner"

    def add_page_view(self, url: str) -> None:
        """Record a page view — avoid duplicates of consecutive same-page views."""
        if not self.pages_visited or self.pages_visited[-1] != url:
            self.pages_visited.append(url)
        self.last_active_at = time.time()

    def add_time_on_page(self, url: str, seconds: float) -> None:
        """Accumulate time spent on a page (widget sends this periodically)."""
        current = self.time_on_page.get(url, 0)
        self.time_on_page[url] = current + seconds
        self.last_active_at = time.time()

    def add_feature_click(self, feature: str) -> None:
        """Record a feature interaction."""
        self.features_clicked.append(feature)
        self.last_active_at = time.time()

    def add_question(self, question: str) -> None:
        """Record a question asked to the copilot."""
        self.questions_asked.append(question[:200])  # cap length
        self.last_active_at = time.time()

    def add_milestone(self, milestone: str) -> None:
        """Record an achievement milestone."""
        if milestone not in self.milestones:
            self.milestones.append(milestone)

    def to_dict(self) -> dict:
        """Serialize to dict for Redis storage (drop private fields)."""
        d = asdict(self)
        d.pop("_cached_stage", None)
        return d

    def get_persona(self) -> str:
        """
        Get the persona key for the generator.
        Upgrades based on detected expertise.
        """
        stage = self.infer_stage()

        # Expertise override: technical users get activated-style responses
        # even if they're new to Supabase
        if self.detect_expertise_level() == "technical" and stage == "new":
            return "exploring"

        return stage

    def summary_for_prompt(self) -> str:
        """
        Short context string injected into the LLM system prompt.
        Tells the model what this user has done so far.
        """
        stage = self.infer_stage()
        section = self.get_current_section() or "general"
        pages = len(self.pages_visited)
        questions = len(self.questions_asked)

        parts = [f"User stage: {stage}"]
        if pages > 0:
            parts.append(f"pages visited: {pages}")
        if section != "general":
            parts.append(f"currently in: {section} section")
        if questions > 0:
            parts.append(f"questions asked this session: {questions}")
        if self.milestones:
            parts.append(f"completed: {', '.join(self.milestones[:3])}")

        return " | ".join(parts)


# ─── State storage ─────────────────────────────────────────────────────────────

class StateStore:
    """
    Stores UserState per session.

    Uses Redis if REDIS_URL is set in .env.
    Falls back to in-memory dict for local development.

    Redis setup (optional for local dev):
        Option A: brew install redis && brew services start redis
        Option B: use Upstash free tier → https://upstash.com
        Option C: skip Redis, use in-memory (state lost on restart — fine for dev)
    """

    SESSION_TTL = 86400  # 24 hours in seconds

    def __init__(self):
        redis_url = os.getenv("REDIS_URL")
        self._redis = None
        self._memory: Dict[str, dict] = {}

        if redis_url:
            try:
                import redis as redis_lib
                self._redis = redis_lib.from_url(redis_url, decode_responses=True)
                self._redis.ping()
                logger.info("StateStore: using Redis")
            except Exception as e:
                logger.warning(f"Redis unavailable ({e}) — using in-memory store")
                self._redis = None
        else:
            logger.info("StateStore: REDIS_URL not set — using in-memory store (dev mode)")

    def get(self, session_id: str) -> Optional[UserState]:
        """Retrieve a UserState by session_id."""
        if self._redis:
            raw = self._redis.get(f"session:{session_id}")
            if raw:
                data = json.loads(raw)
                state = UserState(**{k: v for k, v in data.items()
                                     if k in UserState.__dataclass_fields__})
                return state
        else:
            data = self._memory.get(session_id)
            if data:
                return UserState(**{k: v for k, v in data.items()
                                    if k in UserState.__dataclass_fields__})
        return None

    def get_or_create(self, session_id: str) -> UserState:
        """Get existing state or create a new one."""
        state = self.get(session_id)
        if not state:
            state = UserState(session_id=session_id)
            self.save(state)
            logger.debug(f"New session created: {session_id}")
        return state

    def save(self, state: UserState) -> None:
        """Persist a UserState."""
        data = state.to_dict()
        if self._redis:
            self._redis.setex(
                f"session:{state.session_id}",
                self.SESSION_TTL,
                json.dumps(data),
            )
        else:
            self._memory[state.session_id] = data

    def delete(self, session_id: str) -> None:
        """Delete a session."""
        if self._redis:
            self._redis.delete(f"session:{session_id}")
        else:
            self._memory.pop(session_id, None)

    def count(self) -> int:
        """Number of active sessions."""
        if self._redis:
            return len(self._redis.keys("session:*"))
        return len(self._memory)


# ─── Global store instance ────────────────────────────────────────────────────
# Single instance shared across the app
state_store = StateStore()
