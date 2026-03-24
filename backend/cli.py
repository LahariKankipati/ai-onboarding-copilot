"""
cli.py — Interactive CLI to test the full RAG pipeline end-to-end.

This is your Week 2 deliverable — a working chatbot in the terminal
that answers Supabase questions with citations.

Run:
    python -m backend.cli

Commands:
    /quit       — exit
    /clear      — clear conversation history
    /section X  — filter to a specific section (e.g. /section auth)
    /debug      — toggle showing retrieved chunks
    /help       — show commands
"""

import sys
import os
import uuid
from typing import Optional

from dotenv import load_dotenv
from loguru import logger

load_dotenv()

# Configure loguru — only show warnings+ in CLI mode (cleaner output)
logger.remove()
logger.add(sys.stderr, level="WARNING")


def print_banner():
    print("\n" + "━" * 56)
    print("  AI SaaS Onboarding Copilot — Week 2 CLI")
    print("  Powered by: Qdrant + MiniLM + GPT-4o-mini")
    print("━" * 56)
    print("  Ask anything about Supabase.")
    print("  Type /help for commands, /quit to exit.")
    print("━" * 56 + "\n")


def print_help():
    print("\n  Commands:")
    print("  /quit            — exit the CLI")
    print("  /clear           — clear conversation history")
    print("  /section <name>  — restrict to section (e.g. /section auth)")
    print("  /section off     — remove section filter")
    print("  /debug           — toggle showing retrieved chunks")
    print("  /help            — show this message\n")


def print_chunks(chunks):
    """Show retrieved chunks for debugging."""
    print(f"\n  [{len(chunks)} chunks retrieved]")
    for i, c in enumerate(chunks, 1):
        print(f"  {i}. [{c.level}] {c.title} (score={c.score:.3f})")
        print(f"     {c.url}")
        print(f"     {c.text[:120].strip()}...")
    print()


def run_cli():
    print_banner()

    # Check OpenAI key before starting
    if not os.getenv("OPENAI_API_KEY"):
        print("  ERROR: OPENAI_API_KEY not set in .env")
        print("  Get one at: https://platform.openai.com/api-keys")
        print("  Add to .env: OPENAI_API_KEY=sk-...\n")
        sys.exit(1)

    # Initialize components
    print("  Loading retriever...")
    from backend.retriever import HybridRetriever
    retriever = HybridRetriever()
    retriever.build_bm25_index("./data/chunks.json")

    print("  Loading generator...")
    from backend.generator import Generator
    generator = Generator()

    from backend.memory import QueryRewriter, SessionManager
    rewriter = QueryRewriter()
    sessions = SessionManager()

    session_id = str(uuid.uuid4())[:8]
    memory = sessions.get_or_create(session_id)

    print(f"  Ready. Session: {session_id}\n")

    # State
    section_filter: Optional[str] = None
    debug_mode = False

    # ── REPL loop ────────────────────────────────────────────────────────────

    while True:
        try:
            user_input = input("  You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n  Goodbye!\n")
            break

        if not user_input:
            continue

        # ── Commands ──────────────────────────────────────────────────────────

        if user_input.startswith("/"):
            cmd = user_input.lower()

            if cmd in ("/quit", "/exit", "/q"):
                print("\n  Goodbye!\n")
                break

            elif cmd == "/clear":
                memory.clear()
                print("  Conversation cleared.\n")

            elif cmd.startswith("/section "):
                arg = user_input[9:].strip()
                if arg.lower() == "off":
                    section_filter = None
                    print("  Section filter removed.\n")
                else:
                    section_filter = arg.title()
                    print(f"  Section filter set to: {section_filter}\n")

            elif cmd == "/debug":
                debug_mode = not debug_mode
                print(f"  Debug mode: {'ON' if debug_mode else 'OFF'}\n")

            elif cmd == "/help":
                print_help()

            else:
                print(f"  Unknown command: {user_input}. Type /help.\n")

            continue

        # ── Process question ──────────────────────────────────────────────────

        # Step 1: Rewrite query if needed
        rewritten = rewriter.rewrite(user_input, memory)
        if rewritten != user_input:
            print(f"  [Rewritten: {rewritten}]")

        # Step 2: Retrieve
        chunks = retriever.retrieve(
            query=rewritten,
            k=3,
            section_filter=section_filter,
        )

        if debug_mode:
            print_chunks(chunks)

        if not chunks:
            print("\n  Copilot: I couldn't find relevant docs for that question.")
            print("           Try rephrasing or check supabase.com/docs\n")
            continue

        # Step 3: Generate
        history = memory.get_history_for_api()

        # Infer persona from memory (simple heuristic for CLI)
        turn_count = len(memory.turns)
        if turn_count == 0:
            persona = "new"
        elif turn_count < 6:
            persona = "exploring"
        else:
            persona = "activated"

        answer = generator.generate(
            query=rewritten,
            chunks=chunks,
            persona=persona,
            conversation_history=history,
        )

        # Step 4: Display
        print(f"\n  Copilot: {answer.text}\n")

        if answer.citations and not answer.abstained:
            seen = set()
            print("  Sources:")
            for c in answer.citations:
                url = c.get("url", "")
                if url not in seen:
                    print(f"    • {c.get('title', 'Docs')} — {url}")
                    seen.add(url)
            print()

        # Step 5: Update memory
        memory.add_user(user_input)
        memory.add_assistant(answer.text)

        # Show confidence hint if low
        if answer.abstained:
            print("  [Note: I wasn't confident enough to answer from docs]\n")


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_cli()
