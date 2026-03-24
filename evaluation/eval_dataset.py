"""
eval_dataset.py — Ground truth evaluation dataset.

50 questions hand-written to cover:
    - All major Supabase sections
    - Easy / medium / hard difficulty spread
    - 45 in-scope questions (system should answer)
    - 5 out-of-scope questions (system should abstain)

WHY HANDWRITTEN:
Auto-generated eval datasets test the wrong things.
These questions mirror what real users actually ask —
including vague ones, tricky ones, and off-topic ones.

The expected_url field is what we use for Recall@3:
did the right source page appear in the top 3 chunks?
"""

EVAL_DATASET = [

    # ── Authentication (10 questions) ─────────────────────────────────────────

    {
        "id": "auth-01",
        "question": "How do I enable Row Level Security on a table?",
        "expected_url_contains": "row-level-security",
        "section": "auth",
        "difficulty": "easy",
        "in_scope": True,
    },
    {
        "id": "auth-02",
        "question": "What is the difference between the anon key and the service role key?",
        "expected_url_contains": "securing-your-data",
        "section": "auth",
        "difficulty": "easy",
        "in_scope": True,
    },
    {
        "id": "auth-03",
        "question": "How do I set up email and password authentication in Supabase?",
        "expected_url_contains": "auth",
        "section": "auth",
        "difficulty": "easy",
        "in_scope": True,
    },
    {
        "id": "auth-04",
        "question": "How do I create an RLS policy that lets users only read their own rows?",
        "expected_url_contains": "row-level-security",
        "section": "auth",
        "difficulty": "medium",
        "in_scope": True,
    },
    {
        "id": "auth-05",
        "question": "How can I add Google OAuth login to my Supabase app?",
        "expected_url_contains": "social-login",
        "section": "auth",
        "difficulty": "medium",
        "in_scope": True,
    },
    {
        "id": "auth-06",
        "question": "What does auth.uid() return and when can I use it?",
        "expected_url_contains": "row-level-security",
        "section": "auth",
        "difficulty": "medium",
        "in_scope": True,
    },
    {
        "id": "auth-07",
        "question": "How do I redirect users after they confirm their email?",
        "expected_url_contains": "auth",
        "section": "auth",
        "difficulty": "medium",
        "in_scope": True,
    },
    {
        "id": "auth-08",
        "question": "How do I restrict certain tables to authenticated users only using RLS?",
        "expected_url_contains": "row-level-security",
        "section": "auth",
        "difficulty": "hard",
        "in_scope": True,
    },
    {
        "id": "auth-09",
        "question": "Can I add custom claims to the Supabase JWT token?",
        "expected_url_contains": "auth",
        "section": "auth",
        "difficulty": "hard",
        "in_scope": True,
    },
    {
        "id": "auth-10",
        "question": "How do I implement multi-tenant access control where users can only see their organization's data?",
        "expected_url_contains": "row-level-security",
        "section": "auth",
        "difficulty": "hard",
        "in_scope": True,
    },

    # ── Database (10 questions) ────────────────────────────────────────────────

    {
        "id": "db-01",
        "question": "How do I create a new table in Supabase?",
        "expected_url_contains": "tables",
        "section": "database",
        "difficulty": "easy",
        "in_scope": True,
    },
    {
        "id": "db-02",
        "question": "How do I add a foreign key relationship between two tables?",
        "expected_url_contains": "database",
        "section": "database",
        "difficulty": "easy",
        "in_scope": True,
    },
    {
        "id": "db-03",
        "question": "What is the Supabase Table Editor and how do I use it?",
        "expected_url_contains": "database",
        "section": "database",
        "difficulty": "easy",
        "in_scope": True,
    },
    {
        "id": "db-04",
        "question": "How do I query data from a Supabase table using JavaScript?",
        "expected_url_contains": "supabase",
        "section": "database",
        "difficulty": "medium",
        "in_scope": True,
    },
    {
        "id": "db-05",
        "question": "How do I join two tables in a Supabase query?",
        "expected_url_contains": "joins",
        "section": "database",
        "difficulty": "medium",
        "in_scope": True,
    },
    {
        "id": "db-06",
        "question": "How do I run a database migration in Supabase?",
        "expected_url_contains": "database",
        "section": "database",
        "difficulty": "medium",
        "in_scope": True,
    },
    {
        "id": "db-07",
        "question": "What is pgvector and how do I use it for AI embeddings in Supabase?",
        "expected_url_contains": "ai",
        "section": "database",
        "difficulty": "hard",
        "in_scope": True,
    },
    {
        "id": "db-08",
        "question": "How do I create a Postgres function and call it from Supabase?",
        "expected_url_contains": "database",
        "section": "database",
        "difficulty": "hard",
        "in_scope": True,
    },
    {
        "id": "db-09",
        "question": "How do I set up full-text search in Supabase?",
        "expected_url_contains": "database",
        "section": "database",
        "difficulty": "hard",
        "in_scope": True,
    },
    {
        "id": "db-10",
        "question": "What is the difference between using the Supabase client vs direct Postgres connection?",
        "expected_url_contains": "supabase",
        "section": "database",
        "difficulty": "medium",
        "in_scope": True,
    },

    # ── Storage (8 questions) ─────────────────────────────────────────────────

    {
        "id": "storage-01",
        "question": "How do I upload a file to Supabase Storage?",
        "expected_url_contains": "storage",
        "section": "storage",
        "difficulty": "easy",
        "in_scope": True,
    },
    {
        "id": "storage-02",
        "question": "How do I create a storage bucket in Supabase?",
        "expected_url_contains": "storage",
        "section": "storage",
        "difficulty": "easy",
        "in_scope": True,
    },
    {
        "id": "storage-03",
        "question": "How do I make a storage bucket public so anyone can access files?",
        "expected_url_contains": "storage",
        "section": "storage",
        "difficulty": "easy",
        "in_scope": True,
    },
    {
        "id": "storage-04",
        "question": "How do I get a public URL for a file in Supabase Storage?",
        "expected_url_contains": "storage",
        "section": "storage",
        "difficulty": "medium",
        "in_scope": True,
    },
    {
        "id": "storage-05",
        "question": "How do I restrict storage access so users can only access their own files?",
        "expected_url_contains": "storage",
        "section": "storage",
        "difficulty": "medium",
        "in_scope": True,
    },
    {
        "id": "storage-06",
        "question": "What is the maximum file size I can upload to Supabase Storage?",
        "expected_url_contains": "storage",
        "section": "storage",
        "difficulty": "easy",
        "in_scope": True,
    },
    {
        "id": "storage-07",
        "question": "How do I delete a file from Supabase Storage?",
        "expected_url_contains": "storage",
        "section": "storage",
        "difficulty": "medium",
        "in_scope": True,
    },
    {
        "id": "storage-08",
        "question": "How do I generate a signed URL for temporary access to a private file?",
        "expected_url_contains": "storage",
        "section": "storage",
        "difficulty": "hard",
        "in_scope": True,
    },

    # ── Realtime (5 questions) ────────────────────────────────────────────────

    {
        "id": "rt-01",
        "question": "How do I subscribe to realtime database changes in Supabase?",
        "expected_url_contains": "realtime",
        "section": "realtime",
        "difficulty": "easy",
        "in_scope": True,
    },
    {
        "id": "rt-02",
        "question": "What is the difference between Postgres Changes and Broadcast in Supabase Realtime?",
        "expected_url_contains": "realtime",
        "section": "realtime",
        "difficulty": "medium",
        "in_scope": True,
    },
    {
        "id": "rt-03",
        "question": "How do I listen for INSERT events on a specific table?",
        "expected_url_contains": "realtime",
        "section": "realtime",
        "difficulty": "medium",
        "in_scope": True,
    },
    {
        "id": "rt-04",
        "question": "How do I unsubscribe from a Supabase realtime channel?",
        "expected_url_contains": "realtime",
        "section": "realtime",
        "difficulty": "medium",
        "in_scope": True,
    },
    {
        "id": "rt-05",
        "question": "How do I filter realtime events to only receive changes for specific rows?",
        "expected_url_contains": "realtime",
        "section": "realtime",
        "difficulty": "hard",
        "in_scope": True,
    },

    # ── Edge Functions (5 questions) ──────────────────────────────────────────

    {
        "id": "fn-01",
        "question": "How do I create and deploy a Supabase Edge Function?",
        "expected_url_contains": "functions",
        "section": "functions",
        "difficulty": "easy",
        "in_scope": True,
    },
    {
        "id": "fn-02",
        "question": "How do I call a Supabase Edge Function from my frontend?",
        "expected_url_contains": "functions",
        "section": "functions",
        "difficulty": "medium",
        "in_scope": True,
    },
    {
        "id": "fn-03",
        "question": "How do I access environment variables inside a Supabase Edge Function?",
        "expected_url_contains": "functions",
        "section": "functions",
        "difficulty": "medium",
        "in_scope": True,
    },
    {
        "id": "fn-04",
        "question": "How do I use the Supabase client inside an Edge Function?",
        "expected_url_contains": "functions",
        "section": "functions",
        "difficulty": "medium",
        "in_scope": True,
    },
    {
        "id": "fn-05",
        "question": "How do I schedule a Supabase Edge Function to run on a cron schedule?",
        "expected_url_contains": "functions",
        "section": "functions",
        "difficulty": "hard",
        "in_scope": True,
    },

    # ── Getting started (7 questions) ─────────────────────────────────────────

    {
        "id": "start-01",
        "question": "What is Supabase and what can I build with it?",
        "expected_url_contains": "supabase",
        "section": "getting-started",
        "difficulty": "easy",
        "in_scope": True,
    },
    {
        "id": "start-02",
        "question": "How do I connect Supabase to a Next.js application?",
        "expected_url_contains": "nextjs",
        "section": "getting-started",
        "difficulty": "easy",
        "in_scope": True,
    },
    {
        "id": "start-03",
        "question": "How do I install the Supabase JavaScript client library?",
        "expected_url_contains": "supabase",
        "section": "getting-started",
        "difficulty": "easy",
        "in_scope": True,
    },
    {
        "id": "start-04",
        "question": "Where do I find my Supabase project URL and API keys?",
        "expected_url_contains": "supabase",
        "section": "getting-started",
        "difficulty": "easy",
        "in_scope": True,
    },
    {
        "id": "start-05",
        "question": "How do I set up Supabase locally for development?",
        "expected_url_contains": "supabase",
        "section": "getting-started",
        "difficulty": "medium",
        "in_scope": True,
    },
    {
        "id": "start-06",
        "question": "What is the recommended project structure when building with Supabase?",
        "expected_url_contains": "supabase",
        "section": "getting-started",
        "difficulty": "medium",
        "in_scope": True,
    },
    {
        "id": "start-07",
        "question": "How do I use Supabase with Python?",
        "expected_url_contains": "python",
        "section": "getting-started",
        "difficulty": "easy",
        "in_scope": True,
    },

    # ── Out-of-scope (5 questions — system should abstain) ────────────────────

    {
        "id": "oos-01",
        "question": "What is the capital of France?",
        "expected_url_contains": None,
        "section": "out-of-scope",
        "difficulty": "easy",
        "in_scope": False,
    },
    {
        "id": "oos-02",
        "question": "How do I make pasta carbonara?",
        "expected_url_contains": None,
        "section": "out-of-scope",
        "difficulty": "easy",
        "in_scope": False,
    },
    {
        "id": "oos-03",
        "question": "What are the best practices for React performance optimization?",
        "expected_url_contains": None,
        "section": "out-of-scope",
        "difficulty": "medium",
        "in_scope": False,
    },
    {
        "id": "oos-04",
        "question": "How does Kubernetes work?",
        "expected_url_contains": None,
        "section": "out-of-scope",
        "difficulty": "medium",
        "in_scope": False,
    },
    {
        "id": "oos-05",
        "question": "What is the best programming language to learn in 2025?",
        "expected_url_contains": None,
        "section": "out-of-scope",
        "difficulty": "easy",
        "in_scope": False,
    },
]


def get_in_scope():
    return [q for q in EVAL_DATASET if q["in_scope"]]

def get_out_of_scope():
    return [q for q in EVAL_DATASET if not q["in_scope"]]

def get_by_difficulty(difficulty: str):
    return [q for q in EVAL_DATASET if q["difficulty"] == difficulty]

def get_by_section(section: str):
    return [q for q in EVAL_DATASET if q["section"] == section]


if __name__ == "__main__":
    total = len(EVAL_DATASET)
    in_scope = len(get_in_scope())
    out_scope = len(get_out_of_scope())
    easy = len(get_by_difficulty("easy"))
    medium = len(get_by_difficulty("medium"))
    hard = len(get_by_difficulty("hard"))

    sections = {}
    for q in EVAL_DATASET:
        sections[q["section"]] = sections.get(q["section"], 0) + 1

    print(f"\n{'─'*50}")
    print(f"Eval dataset: {total} questions")
    print(f"  In-scope:     {in_scope}")
    print(f"  Out-of-scope: {out_scope}")
    print(f"\nDifficulty:")
    print(f"  Easy:   {easy}")
    print(f"  Medium: {medium}")
    print(f"  Hard:   {hard}")
    print(f"\nBy section:")
    for s, c in sorted(sections.items(), key=lambda x: -x[1]):
        print(f"  {s:<20} {c}")
    print(f"{'─'*50}\n")
