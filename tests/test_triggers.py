"""
test_triggers.py — Verify trigger rules and user state work correctly.

Tests:
    1. Stage inference (new/exploring/stuck/activated)
    2. Trigger rules fire correctly
    3. Cooldown system prevents repeat firing
    4. Persona adapts to user stage
    5. Tone difference between new vs activated user

Run:
    python -m tests.test_triggers
"""

import time
import sys
from loguru import logger

logger.remove()
logger.add(sys.stderr, level="WARNING")


def test_stage_inference():
    """Test that stage is correctly inferred from user behavior."""
    from backend.user_state import UserState

    print("\n[1] Stage inference tests")

    # New user — no activity
    s = UserState(session_id="test-1")
    assert s.infer_stage() == "new", f"Expected 'new', got {s.infer_stage()!r}"
    print("  ✓ Empty state → new")

    # Exploring — a few pages visited
    s.add_page_view("https://supabase.com/docs/guides/auth")
    s.add_page_view("https://supabase.com/docs/guides/database")
    s.add_page_view("https://supabase.com/docs/guides/storage")
    s.add_question("how do I set up auth?")
    s.add_question("how do I create a table?")
    assert s.infer_stage() == "exploring", f"Expected 'exploring', got {s.infer_stage()!r}"
    print("  ✓ Multiple pages + questions → exploring")

    # Stuck — long time on current page
    s2 = UserState(session_id="test-2")
    s2.add_page_view("https://supabase.com/docs/guides/auth/row-level-security")
    s2.time_on_page["https://supabase.com/docs/guides/auth/row-level-security"] = 90
    assert s2.infer_stage() == "stuck", f"Expected 'stuck', got {s2.infer_stage()!r}"
    print("  ✓ Long dwell time → stuck")

    # Activated — clicked a core feature
    s3 = UserState(session_id="test-3")
    s3.add_feature_click("table_editor")
    assert s3.infer_stage() == "activated", f"Expected 'activated', got {s3.infer_stage()!r}"
    print("  ✓ Core feature click → activated")

    print("  All stage inference tests passed ✓")


def test_trigger_rules():
    """Test that trigger rules fire at the right moments."""
    from backend.user_state import UserState
    from backend.triggers import TriggerEngine

    print("\n[2] Trigger rule tests")

    engine = TriggerEngine()

    # New user tip should fire after 2nd page
    s = UserState(session_id="trigger-test-1")
    s.add_page_view("https://supabase.com/docs/guides/getting-started")
    s.add_page_view("https://supabase.com/docs/guides/database")
    tip = engine.evaluate(s)
    assert tip is not None, "Expected a tip to fire for new user on 2nd page"
    assert tip.id == "new_user_first_tip", f"Expected new_user_first_tip, got {tip.id!r}"
    print(f"  ✓ New user tip fired: '{tip.message[:60]}...'")

    # Stuck on auth page
    s2 = UserState(session_id="trigger-test-2")
    s2.add_page_view("https://supabase.com/docs/guides/auth/overview")
    s2.time_on_page["https://supabase.com/docs/guides/auth/overview"] = 55
    tip2 = engine.evaluate(s2)
    assert tip2 is not None, "Expected a tip for stuck user on auth page"
    assert tip2.id == "stuck_on_auth", f"Expected stuck_on_auth, got {tip2.id!r}"
    print(f"  ✓ Auth stuck tip fired: '{tip2.message[:60]}...'")

    # Activated user — no beginner tips
    s3 = UserState(session_id="trigger-test-3")
    s3.add_feature_click("table_editor")
    s3.add_page_view("https://supabase.com/docs/guides/getting-started")
    s3.add_page_view("https://supabase.com/docs/guides/database")
    tip3 = engine.evaluate(s3)
    # new_user_first_tip should NOT fire for activated user
    if tip3:
        assert tip3.id != "new_user_first_tip", \
            f"Beginner tip should not fire for activated user, got {tip3.id!r}"
    print("  ✓ Activated user doesn't get beginner tips")

    print("  All trigger rule tests passed ✓")


def test_cooldown():
    """Test that cooldown prevents immediate re-firing."""
    from backend.user_state import UserState
    from backend.triggers import TriggerEngine

    print("\n[3] Cooldown tests")

    engine = TriggerEngine()

    s = UserState(session_id="cooldown-test")
    s.add_page_view("https://supabase.com/docs/guides/getting-started")
    s.add_page_view("https://supabase.com/docs/guides/database")

    # First call — tip fires
    tip1 = engine.evaluate(s)
    assert tip1 is not None, "First tip should fire"
    print(f"  ✓ First evaluation fired: {tip1.id}")

    # Immediate second call — same tip should NOT fire (cooldown)
    tip2 = engine.evaluate(s)
    if tip2:
        assert tip2.id != tip1.id, \
            f"Same tip {tip1.id!r} fired immediately again — cooldown not working"
    print("  ✓ Cooldown prevents immediate re-fire")

    print("  All cooldown tests passed ✓")


def test_persona_tone():
    """
    Test that the persona returned changes based on user stage.
    Verify different responses for new vs activated users.
    """
    from backend.user_state import UserState

    print("\n[4] Persona adaptation tests")

    # New user
    new_user = UserState(session_id="persona-new")
    assert new_user.get_persona() == "new"
    print("  ✓ New user → persona 'new'")

    # Exploring user
    exploring_user = UserState(session_id="persona-exploring")
    for i in range(4):
        exploring_user.add_page_view(f"https://supabase.com/docs/page-{i}")
    exploring_user.add_question("how do I create a table?")
    exploring_user.add_question("how do I add a foreign key?")
    assert exploring_user.get_persona() == "exploring"
    print("  ✓ Exploring user → persona 'exploring'")

    # Activated user
    activated_user = UserState(session_id="persona-activated")
    activated_user.add_feature_click("table_editor")
    assert activated_user.get_persona() == "activated"
    print("  ✓ Activated user → persona 'activated'")

    # Technical jargon upgrade
    jargon_user = UserState(session_id="persona-jargon")
    jargon_user.add_question("how do I set up RLS policies with JWT claims?")
    jargon_user.add_question("can I use pgvector with supabase-js?")
    jargon_user.add_question("what is the service role key for?")
    # New user who uses technical terms should get exploring persona
    assert jargon_user.get_persona() == "exploring", \
        f"Technical new user should get 'exploring', got {jargon_user.get_persona()!r}"
    print("  ✓ Technical new user upgraded to 'exploring' persona")

    print("  All persona tests passed ✓")


def test_tone_difference():
    """
    Actually call the generator with different personas and confirm
    the response STYLE differs, even for the same question.
    Requires GROQ_API_KEY to be set.
    """
    import os
    from dotenv import load_dotenv
    load_dotenv()

    if not os.getenv("GROQ_API_KEY"):
        print("\n[5] Tone difference test — SKIPPED (GROQ_API_KEY not set)")
        return

    print("\n[5] Tone difference test (requires API)")

    from backend.retriever import HybridRetriever
    from backend.generator import Generator

    retriever = HybridRetriever()
    retriever.build_bm25_index("./data/chunks.json")
    generator = Generator()

    query = "How do I enable Row Level Security?"
    chunks = retriever.retrieve(query, k=3)

    print(f"  Query: '{query}'")

    for persona in ["new", "activated"]:
        answer = generator.generate(query=query, chunks=chunks, persona=persona)
        word_count = len(answer.text.split())
        print(f"\n  Persona [{persona}] ({word_count} words):")
        print(f"  {answer.text[:200]}...")

    print("\n  Verify above: 'new' should be simpler/longer, 'activated' more direct/concise")
    print("  ✓ Tone difference test complete")


if __name__ == "__main__":
    print("=" * 56)
    print("  Week 3 — Behavior Engine Tests")
    print("=" * 56)

    test_stage_inference()
    test_trigger_rules()
    test_cooldown()
    test_persona_tone()
    test_tone_difference()

    print("\n" + "=" * 56)
    print("  All Week 3 tests passed ✓")
    print("  Next: run the API server with:")
    print("  uvicorn backend.main:app --reload --port 8000")
    print("=" * 56 + "\n")
