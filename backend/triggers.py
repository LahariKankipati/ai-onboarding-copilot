"""
triggers.py — Proactive tip engine.

This is what makes the copilot feel like a copilot rather than a chatbot.

Instead of waiting for users to ask questions, this module watches their
behavior and fires contextual tips at exactly the right moment:

    - User on auth page for 45s → "Setting up auth can be tricky. Want a guide?"
    - User just created their first table → "Nice! Next step: add Row Level Security"
    - User visited 5 pages but asked nothing → "Need help finding something?"
    - User on storage page but hasn't uploaded → "Want to see a quick upload example?"

Design principles:
    1. Never interrupt — tips are suggestions, not popups
    2. Cooldowns — same tip won't fire again for N minutes
    3. Priority queue — only one tip at a time, highest priority wins
    4. Stage-aware — tips adapt to where the user is in their journey
"""

import time
from dataclasses import dataclass, field
from typing import List, Optional, Callable

from loguru import logger

from backend.user_state import UserState


# ─── Tip model ────────────────────────────────────────────────────────────────

@dataclass
class Tip:
    """A proactive tip to show the user."""
    id: str                     # unique identifier for cooldown tracking
    message: str                # what to show the user
    action_label: str           # button text e.g. "Show me how"
    action_query: str           # query to fire when button clicked
    priority: int               # 1 (highest) to 10 (lowest)
    section: Optional[str] = None  # which section this tip belongs to


# ─── Trigger rules ────────────────────────────────────────────────────────────

@dataclass
class TriggerRule:
    """
    A single rule that fires a tip when its condition is met.

    condition: function(UserState) → bool
    tip:       the Tip to show if condition is True
    cooldown_minutes: how long before this rule can fire again
    """
    id: str
    condition: Callable[[UserState], bool]
    tip: Tip
    cooldown_minutes: float = 10.0
    stages: List[str] = field(default_factory=lambda: ["new", "exploring", "stuck"])

    def should_fire(self, state: UserState, last_fired: dict) -> bool:
        """Check if this rule should fire for this user right now."""
        # Check stage — don't show beginner tips to activated users
        current_stage = state.infer_stage()
        if self.stages and current_stage not in self.stages:
            return False

        # Check cooldown — don't repeat too soon
        last_time = last_fired.get(self.id, 0)
        elapsed_minutes = (time.time() - last_time) / 60
        if elapsed_minutes < self.cooldown_minutes:
            return False

        # Check condition
        try:
            return self.condition(state)
        except Exception as e:
            logger.warning(f"Trigger rule {self.id} condition error: {e}")
            return False


# ─── Rule definitions ─────────────────────────────────────────────────────────

def build_trigger_rules() -> List[TriggerRule]:
    """
    Define all proactive trigger rules.

    Rules are evaluated in priority order. When multiple fire,
    only the highest-priority tip is shown.

    Priority 1-3: urgent / user is stuck
    Priority 4-6: helpful nudges at the right moment
    Priority 7-9: general guidance
    """
    return [

        # ── High priority: user is clearly stuck ──────────────────────────────

        TriggerRule(
            id="stuck_on_auth",
            condition=lambda s: (
                s.get_current_section() == "auth"
                and s.time_on_page.get(s.get_current_page() or "", 0) > 50
                and "auth_setup" not in s.features_clicked
            ),
            tip=Tip(
                id="stuck_on_auth",
                message="Setting up auth can be tricky the first time. Want me to walk you through the quickest path?",
                action_label="Walk me through it",
                action_query="What is the quickest way to set up Supabase authentication from scratch?",
                priority=1,
                section="auth",
            ),
            cooldown_minutes=15,
            stages=["new", "exploring", "stuck"],
        ),

        TriggerRule(
            id="stuck_on_rls",
            condition=lambda s: (
                "row-level-security" in (s.get_current_page() or "")
                and s.time_on_page.get(s.get_current_page() or "", 0) > 45
                and len(s.questions_asked) == 0
            ),
            tip=Tip(
                id="stuck_on_rls",
                message="Row Level Security confuses a lot of people at first. Want a simple explanation with examples?",
                action_label="Explain RLS simply",
                action_query="Can you explain Row Level Security in simple terms with a practical example?",
                priority=1,
                section="auth",
            ),
            cooldown_minutes=20,
            stages=["new", "exploring", "stuck"],
        ),

        TriggerRule(
            id="stuck_on_database",
            condition=lambda s: (
                s.get_current_section() == "database"
                and s.time_on_page.get(s.get_current_page() or "", 0) > 60
                and "sql_editor" not in s.features_clicked
            ),
            tip=Tip(
                id="stuck_on_database",
                message="The quickest way to understand Supabase's database is to create your first table. Want a step-by-step?",
                action_label="Create my first table",
                action_query="How do I create my first table in Supabase step by step?",
                priority=2,
                section="database",
            ),
            cooldown_minutes=15,
            stages=["new", "exploring", "stuck"],
        ),

        TriggerRule(
            id="stuck_on_storage",
            condition=lambda s: (
                s.get_current_section() == "storage"
                and s.time_on_page.get(s.get_current_page() or "", 0) > 50
                and "storage_upload" not in s.features_clicked
            ),
            tip=Tip(
                id="stuck_on_storage",
                message="Storage is easier than it looks. Want to see a complete upload example in 5 lines of code?",
                action_label="Show me the code",
                action_query="How do I upload a file to Supabase Storage with a code example?",
                priority=2,
                section="storage",
            ),
            cooldown_minutes=15,
            stages=["new", "exploring", "stuck"],
        ),

        # ── Medium priority: helpful nudges ───────────────────────────────────

        TriggerRule(
            id="first_table_created",
            condition=lambda s: (
                "table_editor" in s.features_clicked
                and "first_table" not in s.milestones
                and len(s.pages_visited) > 2
            ),
            tip=Tip(
                id="first_table_created",
                message="You just created your first table — nice! The next step most people miss is enabling Row Level Security to protect your data.",
                action_label="Why do I need RLS?",
                action_query="Why should I enable Row Level Security on my Supabase tables and how do I do it?",
                priority=4,
                section="database",
            ),
            cooldown_minutes=30,
            stages=["new", "exploring"],
        ),

        TriggerRule(
            id="many_pages_no_questions",
            condition=lambda s: (
                len(s.pages_visited) >= 5
                and len(s.questions_asked) == 0
                and s.infer_stage() == "exploring"
            ),
            tip=Tip(
                id="many_pages_no_questions",
                message="You've been exploring for a bit — are you looking for something specific? I can point you in the right direction.",
                action_label="Help me find it",
                action_query="I'm new to Supabase — what should I set up first?",
                priority=5,
            ),
            cooldown_minutes=20,
            stages=["new", "exploring"],
        ),

        TriggerRule(
            id="auth_then_database",
            condition=lambda s: (
                "auth" in " ".join(s.pages_visited[-5:]).lower()
                and "database" in " ".join(s.pages_visited[-5:]).lower()
                and "foreign_key" not in s.features_clicked
            ),
            tip=Tip(
                id="auth_then_database",
                message="You're looking at both auth and database — that's the right combo. Want to see how to link user IDs to your data with a foreign key?",
                action_label="Show me how",
                action_query="How do I link authenticated users to rows in my Supabase database using foreign keys?",
                priority=5,
            ),
            cooldown_minutes=25,
            stages=["exploring", "stuck"],
        ),

        TriggerRule(
            id="realtime_interest",
            condition=lambda s: (
                s.get_current_section() == "realtime"
                and len(s.pages_visited) >= 2
                and "realtime_subscribe" not in s.features_clicked
            ),
            tip=Tip(
                id="realtime_interest",
                message="Realtime is one of Supabase's best features. Want to see a working subscription example — it's only 3 lines of code.",
                action_label="Show me the 3 lines",
                action_query="What is the simplest Supabase realtime subscription code example?",
                priority=5,
                section="realtime",
            ),
            cooldown_minutes=20,
            stages=["exploring", "new"],
        ),

        # ── Lower priority: general guidance ──────────────────────────────────

        TriggerRule(
            id="new_user_first_tip",
            condition=lambda s: (
                len(s.pages_visited) == 2
                and len(s.questions_asked) == 0
                and s.infer_stage() == "new"
            ),
            tip=Tip(
                id="new_user_first_tip",
                message="Welcome! I'm your Supabase guide. You can ask me anything — how to set up auth, create tables, upload files, or anything else.",
                action_label="What should I set up first?",
                action_query="I'm completely new to Supabase. What should I set up first?",
                priority=8,
            ),
            cooldown_minutes=60,
            stages=["new"],
        ),

        TriggerRule(
            id="long_session_check_in",
            condition=lambda s: (
                (time.time() - s.created_at) > 900  # 15 minutes in session
                and s.infer_stage() != "activated"
                and len(s.questions_asked) < 3
            ),
            tip=Tip(
                id="long_session_check_in",
                message="You've been here a while — making good progress? If you're still getting set up, I'm here to help.",
                action_label="Help me get set up",
                action_query="What are the most important things to set up when starting a new Supabase project?",
                priority=9,
            ),
            cooldown_minutes=30,
            stages=["new", "exploring"],
        ),

    ]


# ─── Trigger engine ───────────────────────────────────────────────────────────

class TriggerEngine:
    """
    Evaluates all trigger rules against the current user state
    and returns the highest-priority tip that should be shown.

    Usage:
        engine = TriggerEngine()
        tip = engine.evaluate(user_state, session_id)
        if tip:
            # show tip to user
    """

    def __init__(self):
        self.rules = build_trigger_rules()
        # Track when each rule last fired, per session
        # In production this would be in Redis alongside the user state
        self._last_fired: dict = {}  # {session_id: {rule_id: timestamp}}
        logger.info(f"TriggerEngine: {len(self.rules)} rules loaded")

    def evaluate(self, state: UserState) -> Optional[Tip]:
        """
        Evaluate all rules and return the highest-priority tip to show.
        Returns None if no tip should be shown right now.
        """
        session_last_fired = self._last_fired.get(state.session_id, {})

        # Collect all rules that want to fire
        candidates: List[tuple] = []  # (priority, rule, tip)
        for rule in self.rules:
            if rule.should_fire(state, session_last_fired):
                candidates.append((rule.tip.priority, rule, rule.tip))

        if not candidates:
            return None

        # Sort by priority (lower number = higher priority)
        candidates.sort(key=lambda x: x[0])
        _, winning_rule, winning_tip = candidates[0]

        # Record that this rule fired
        if state.session_id not in self._last_fired:
            self._last_fired[state.session_id] = {}
        self._last_fired[state.session_id][winning_rule.id] = time.time()

        logger.info(
            f"Tip fired: {winning_rule.id} for session {state.session_id[:8]} "
            f"(stage={state.infer_stage()}, priority={winning_tip.priority})"
        )

        return winning_tip

    def mark_dismissed(self, session_id: str, tip_id: str) -> None:
        """
        User dismissed a tip — extend its cooldown so it doesn't
        immediately re-fire.
        """
        if session_id not in self._last_fired:
            self._last_fired[session_id] = {}
        # Set fired time to now — respects normal cooldown
        self._last_fired[session_id][tip_id] = time.time()
        logger.debug(f"Tip {tip_id} dismissed by {session_id[:8]}")

    def get_stats(self) -> dict:
        """Return stats for debugging."""
        return {
            "total_rules": len(self.rules),
            "active_sessions": len(self._last_fired),
            "rules": [r.id for r in self.rules],
        }


# ─── Global engine instance ───────────────────────────────────────────────────
trigger_engine = TriggerEngine()
