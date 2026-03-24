"""
test_unit.py — Unit tests for the AI Onboarding Copilot.

Run:
    pytest tests/test_unit.py -v
    pytest tests/test_unit.py -v --cov=backend --cov-report=term-missing
"""

import pytest
import time


# ── Chunker tests ──────────────────────────────────────────────────────────────

class TestChunker:
    """Tests for the 3-level hierarchical chunker."""

    def setup_method(self):
        from ingestion.chunker import HierarchicalChunker
        from ingestion.scraper import DocPage
        self.chunker = HierarchicalChunker()
        self.sample_page = DocPage(
            url="https://supabase.com/docs/guides/auth/row-level-security",
            title="Row Level Security",
            section="Auth",
            subsection="Row Level Security",
            content=" ".join(["word"] * 500),  # 500-word content
            code_blocks=["```sql\nALTER TABLE profiles ENABLE ROW LEVEL SECURITY;\n```"],
            breadcrumb=["Guides", "Auth", "Row Level Security"],
        )

    def test_produces_section_chunk(self):
        chunks = self.chunker.chunk_page(self.sample_page)
        section_chunks = [c for c in chunks if c.level == "section"]
        assert len(section_chunks) == 1, "Should produce exactly 1 section summary"

    def test_produces_paragraph_chunks(self):
        chunks = self.chunker.chunk_page(self.sample_page)
        para_chunks = [c for c in chunks if c.level == "paragraph"]
        assert len(para_chunks) >= 2, "500 words should produce at least 2 paragraph chunks"

    def test_produces_code_chunk(self):
        chunks = self.chunker.chunk_page(self.sample_page)
        code_chunks = [c for c in chunks if c.level == "code"]
        assert len(code_chunks) == 1, "Should produce exactly 1 code chunk"

    def test_section_chunk_has_breadcrumb_prefix(self):
        chunks = self.chunker.chunk_page(self.sample_page)
        section = next(c for c in chunks if c.level == "section")
        assert "Guides" in section.text or "Auth" in section.text, \
            "Section chunk should be prefixed with breadcrumb"

    def test_code_block_kept_intact(self):
        chunks = self.chunker.chunk_page(self.sample_page)
        code = next(c for c in chunks if c.level == "code")
        assert "ALTER TABLE" in code.text, "Code block should be kept intact"
        assert "ENABLE ROW LEVEL SECURITY" in code.text

    def test_chunk_has_required_fields(self):
        chunks = self.chunker.chunk_page(self.sample_page)
        for chunk in chunks:
            assert chunk.id, "Chunk must have an id"
            assert chunk.text, "Chunk must have text"
            assert chunk.level in ("section", "paragraph", "code")
            assert chunk.url == self.sample_page.url
            assert chunk.title == self.sample_page.title

    def test_min_word_filter(self):
        from ingestion.scraper import DocPage
        thin_page = DocPage(
            url="https://supabase.com/docs/thin",
            title="Thin Page",
            section="Test",
            subsection="Test",
            content="too short",  # under min_chunk_words
            code_blocks=[],
            breadcrumb=[],
        )
        chunks = self.chunker.chunk_page(thin_page)
        # Should only produce section chunk (which may also be skipped if too short)
        para_chunks = [c for c in chunks if c.level == "paragraph"]
        assert len(para_chunks) == 0, "Should not produce paragraph chunks for thin content"

    def test_empty_page_produces_no_chunks(self):
        from ingestion.scraper import DocPage
        empty_page = DocPage(
            url="https://supabase.com/docs/empty",
            title="Empty",
            section="Test",
            subsection="Test",
            content="",
            code_blocks=[],
            breadcrumb=[],
        )
        chunks = self.chunker.chunk_page(empty_page)
        assert len(chunks) == 0, "Empty page should produce no chunks"


# ── User state tests ───────────────────────────────────────────────────────────

class TestUserState:
    """Tests for user state tracking and stage inference."""

    def setup_method(self):
        from backend.user_state import UserState
        self.UserState = UserState

    def test_default_stage_is_new(self):
        state = self.UserState(session_id="test")
        assert state.infer_stage() == "new"

    def test_stage_transitions_to_exploring(self):
        state = self.UserState(session_id="test")
        for i in range(4):
            state.add_page_view(f"https://supabase.com/docs/page-{i}")
        state.add_question("how do I do X?")
        state.add_question("how do I do Y?")
        assert state.infer_stage() == "exploring"

    def test_stage_transitions_to_stuck(self):
        state = self.UserState(session_id="test")
        url = "https://supabase.com/docs/guides/auth/rls"
        state.add_page_view(url)
        state.add_time_on_page(url, 90)
        assert state.infer_stage() == "stuck"

    def test_stage_transitions_to_activated(self):
        state = self.UserState(session_id="test")
        state.add_feature_click("table_editor")
        assert state.infer_stage() == "activated"

    def test_activated_overrides_stuck(self):
        state = self.UserState(session_id="test")
        url = "https://supabase.com/docs/guides/auth/rls"
        state.add_page_view(url)
        state.add_time_on_page(url, 90)
        state.add_feature_click("table_editor")
        assert state.infer_stage() == "activated", "Activated should override stuck"

    def test_is_stuck_requires_45s(self):
        state = self.UserState(session_id="test")
        url = "https://supabase.com/docs/guides/auth"
        state.add_page_view(url)
        state.add_time_on_page(url, 30)
        assert not state.is_stuck(), "Should not be stuck at 30s"
        state.add_time_on_page(url, 20)
        assert state.is_stuck(), "Should be stuck at 50s"

    def test_get_current_section_auth(self):
        state = self.UserState(session_id="test")
        state.add_page_view("https://supabase.com/docs/guides/auth/overview")
        assert state.get_current_section() == "auth"

    def test_get_current_section_storage(self):
        state = self.UserState(session_id="test")
        state.add_page_view("https://supabase.com/docs/guides/storage/uploads")
        assert state.get_current_section() == "storage"

    def test_technical_jargon_upgrades_persona(self):
        state = self.UserState(session_id="test")
        state.add_question("how do I configure RLS with JWT claims?")
        state.add_question("what is the service role key used for?")
        state.add_question("how do I use pgvector?")
        assert state.detect_expertise_level() in ("technical", "semi-technical")

    def test_persona_new_user(self):
        state = self.UserState(session_id="test")
        assert state.get_persona() == "new"

    def test_summary_for_prompt_format(self):
        state = self.UserState(session_id="test")
        state.add_page_view("https://supabase.com/docs/guides/auth")
        state.add_question("how do I set up auth?")
        summary = state.summary_for_prompt()
        assert "stage:" in summary
        assert "auth" in summary


# ── Trigger engine tests ───────────────────────────────────────────────────────

class TestTriggerEngine:
    """Tests for the proactive trigger rule engine."""

    def setup_method(self):
        from backend.triggers import TriggerEngine
        from backend.user_state import UserState
        self.engine = TriggerEngine()
        self.UserState = UserState

    def test_new_user_tip_fires_on_second_page(self):
        state = self.UserState(session_id="trig-1")
        state.add_page_view("https://supabase.com/docs/getting-started")
        state.add_page_view("https://supabase.com/docs/database")
        tip = self.engine.evaluate(state)
        assert tip is not None, "Should fire a tip for new user on 2nd page"
        assert tip.id == "new_user_first_tip"

    def test_no_tip_for_single_page(self):
        state = self.UserState(session_id="trig-2")
        state.add_page_view("https://supabase.com/docs/getting-started")
        tip = self.engine.evaluate(state)
        # new_user_first_tip requires 2 pages
        if tip:
            assert tip.id != "new_user_first_tip"

    def test_cooldown_prevents_repeat(self):
        state = self.UserState(session_id="trig-3")
        state.add_page_view("https://supabase.com/docs/getting-started")
        state.add_page_view("https://supabase.com/docs/database")
        tip1 = self.engine.evaluate(state)
        tip2 = self.engine.evaluate(state)
        if tip1 and tip2:
            assert tip1.id != tip2.id, "Same tip should not fire twice consecutively"

    def test_tip_has_required_fields(self):
        state = self.UserState(session_id="trig-4")
        state.add_page_view("https://supabase.com/docs/getting-started")
        state.add_page_view("https://supabase.com/docs/database")
        tip = self.engine.evaluate(state)
        if tip:
            assert tip.id
            assert tip.message
            assert tip.action_label
            assert tip.action_query

    def test_activated_user_no_beginner_tip(self):
        state = self.UserState(session_id="trig-5")
        state.add_feature_click("table_editor")
        state.add_page_view("https://supabase.com/docs/getting-started")
        state.add_page_view("https://supabase.com/docs/database")
        tip = self.engine.evaluate(state)
        if tip:
            assert tip.id != "new_user_first_tip", \
                "Activated user should not get new user tip"


# ── Memory tests ───────────────────────────────────────────────────────────────

class TestMemory:
    """Tests for conversation memory and query rewriting."""

    def test_memory_stores_turns(self):
        from backend.memory import ConversationMemory
        mem = ConversationMemory()
        mem.add_user("how do I enable RLS?")
        mem.add_assistant("Run ALTER TABLE ... ENABLE ROW LEVEL SECURITY")
        assert len(mem.turns) == 2

    def test_memory_window_limit(self):
        from backend.memory import ConversationMemory
        mem = ConversationMemory(window_size=4)
        for i in range(10):
            mem.add_user(f"question {i}")
            mem.add_assistant(f"answer {i}")
        history = mem.get_history_for_api()
        # Should not have more than window_size + summary turns
        assert len([t for t in history if t["role"] != "system"]) <= 6

    def test_empty_memory_returns_empty_history(self):
        from backend.memory import ConversationMemory
        mem = ConversationMemory()
        assert mem.get_history_for_api() == []
        assert mem.is_empty()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
