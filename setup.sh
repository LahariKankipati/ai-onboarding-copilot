#!/bin/bash
# ─────────────────────────────────────────────────────────
# setup.sh — Day 1 setup. Run this exactly once.
# ─────────────────────────────────────────────────────────
set -e  # exit on any error

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  AI SaaS Onboarding Copilot — Day 1 Setup"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# ── 1. Check Python version ───────────────────────────────
echo "→ Checking Python version..."
python_version=$(python3 --version 2>&1 | cut -d' ' -f2 | cut -d'.' -f1,2)
echo "  Found Python $python_version"
if [[ "$python_version" < "3.10" ]]; then
  echo "✗ Python 3.10+ required. Install from https://python.org"
  exit 1
fi
echo "  ✓ Python version OK"
echo ""

# ── 2. Create virtual environment ─────────────────────────
echo "→ Creating virtual environment..."
if [ -d ".venv" ]; then
  echo "  .venv already exists — skipping"
else
  python3 -m venv .venv
  echo "  ✓ Created .venv"
fi
echo ""

# ── 3. Activate and install dependencies ──────────────────
echo "→ Installing dependencies..."
source .venv/bin/activate
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet
echo "  ✓ All packages installed"
echo ""

# ── 4. Create data directories ────────────────────────────
echo "→ Creating data directories..."
mkdir -p data/raw_pages data/chunks
echo "  ✓ ./data/raw_pages  — scraped page cache"
echo "  ✓ ./data/chunks     — chunked output"
echo ""

# ── 5. Copy .env.example → .env ───────────────────────────
echo "→ Setting up environment config..."
if [ -f ".env" ]; then
  echo "  .env already exists — skipping"
else
  cp .env.example .env
  echo "  ✓ Created .env from .env.example"
fi
echo ""

# ── 6. Print next steps ───────────────────────────────────
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Setup complete ✓"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "  NEXT STEPS:"
echo ""
echo "  1. Open .env and fill in your keys:"
echo "     - OPENAI_API_KEY   → https://platform.openai.com/api-keys"
echo "     - QDRANT_URL       → https://cloud.qdrant.io (free tier)"
echo "     - QDRANT_API_KEY   → same dashboard"
echo ""
echo "  2. Activate your venv:"
echo "     source .venv/bin/activate"
echo ""
echo "  3. Run the scraper (Day 3-4):"
echo "     python -m ingestion.scraper"
echo ""
echo "  4. Run the chunker (Day 5-6):"
echo "     python -m ingestion.chunker"
echo ""
echo "  5. Embed and index (Day 6-7):"
echo "     python -m ingestion.embedder"
echo ""
echo "  6. Test retrieval:"
echo "     python -m tests.test_retrieval"
echo ""
