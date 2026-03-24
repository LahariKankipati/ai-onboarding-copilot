"""
run_eval.py — Run the full evaluation suite and produce a results report.

This script:
    1. Runs your full system (hybrid RAG + reranker) on all 50 questions
    2. Runs a naive baseline (dense-only, no reranker) on the same questions
    3. Computes all 4 metrics for both
    4. Shows the delta — how much better your system is
    5. Saves everything to SQLite and produces RESULTS.md

The delta is the most important number on your resume.
"Achieved 87% Recall@3" means nothing.
"26% better than naive RAG baseline" is a signal.

Run:
    python -m evaluation.run_eval

Time: ~10-15 minutes for 50 questions (API rate limits)
Cost: ~$0.01 on Groq free tier
"""

import json
import time
from pathlib import Path

from loguru import logger
from dotenv import load_dotenv

from evaluation.metrics import MetricsCalculator
from evaluation.eval_dataset import EVAL_DATASET, get_in_scope, get_out_of_scope

load_dotenv()


def run_full_evaluation(quick: bool = False):
    print("\n" + "━"*58)
    print("  AI Onboarding Copilot — Week 5 Evaluation")
    print("━"*58)

    questions = EVAL_DATASET
    if quick:
        # Quick mode: 10 questions for testing fixes
        questions = EVAL_DATASET[:8] + EVAL_DATASET[45:]  # 8 in-scope + 2 OOS
        print(f"  QUICK MODE: {len(questions)} questions")
    else:
        print(f"  Questions: {len(EVAL_DATASET)} total")
        print(f"  In-scope:  {len(get_in_scope())}")
        print(f"  OOS:       {len(get_out_of_scope())}")
        print("  This will take ~10-15 minutes. Grab a coffee.")
    print("━"*58 + "\n")

    calc = MetricsCalculator()

    # ── Run 1: Full system ─────────────────────────────────────────────────────
    print("  [1/2] Running FULL SYSTEM (hybrid + reranker)...")
    full_results = calc.run_eval(
        variant="full_system",
        questions=questions,
        use_reranker=True,
        use_bm25=True,
    )
    full_report = calc.compute_report(full_results)
    calc.save_results(full_results)
    calc.print_report(full_report)

    # Small pause between runs
    print("  Pausing 10s before baseline run...")
    time.sleep(10)

    # ── Run 2: Naive baseline ──────────────────────────────────────────────────
    print("  [2/2] Running NAIVE BASELINE (dense-only, no reranker)...")
    baseline_results = calc.run_eval(
        variant="naive_baseline",
        questions=questions,
        use_reranker=False,
        use_bm25=False,
    )
    baseline_report = calc.compute_report(baseline_results)
    calc.save_results(baseline_results)
    calc.print_report(baseline_report)

    # ── Comparison ─────────────────────────────────────────────────────────────
    print_comparison(full_report, baseline_report)

    # ── Save RESULTS.md ────────────────────────────────────────────────────────
    save_results_md(full_report, baseline_report, full_results)

    # ── Failure analysis ───────────────────────────────────────────────────────
    print_failure_analysis(full_results)

    return full_report, baseline_report


def print_comparison(full: dict, baseline: dict):
    """Print side-by-side comparison with deltas."""
    print("\n" + "━"*58)
    print("  COMPARISON: Full system vs Naive baseline")
    print("━"*58)
    print(f"  {'Metric':<25} {'Baseline':>10} {'Full system':>12} {'Delta':>8}")
    print("  " + "─"*54)

    metrics = [
        ("Recall@3", "recall_at_3"),
        ("Faithfulness", "faithfulness"),
        ("Deflection rate", "deflection_rate"),
        ("Abstain accuracy", "abstain_accuracy"),
    ]

    for label, key in metrics:
        base_val = baseline[key] * 100
        full_val = full[key] * 100
        delta = full_val - base_val
        delta_str = f"+{delta:.1f}%" if delta >= 0 else f"{delta:.1f}%"
        delta_marker = "↑" if delta > 0 else ("↓" if delta < 0 else "=")
        print(f"  {label:<25} {base_val:>9.1f}%  {full_val:>10.1f}%  {delta_marker} {delta_str:>6}")

    base_lat = baseline["avg_latency_ms"]
    full_lat = full["avg_latency_ms"]
    lat_delta = full_lat - base_lat
    print(f"  {'Avg latency':<25} {base_lat:>9.0f}ms  {full_lat:>9.0f}ms  {'↑' if lat_delta > 0 else '↓'} {abs(lat_delta):.0f}ms")
    print("━"*58 + "\n")


def save_results_md(full: dict, baseline: dict, results):
    """Save evaluation results to RESULTS.md."""
    md = f"""# Evaluation Results

## System overview
- **Knowledge base**: Supabase docs (~{len(results)} questions evaluated)
- **Retrieval**: Hybrid (dense + BM25 + RRF) + CrossEncoder reranker
- **Generation**: Groq llama-3.1-8b-instant with grounding prompt
- **Evaluation date**: {time.strftime("%Y-%m-%d")}

## Core metrics

| Metric | Naive baseline | Full system | Delta |
|--------|---------------|-------------|-------|
| Recall@3 | {baseline['recall_at_3']*100:.1f}% | {full['recall_at_3']*100:.1f}% | +{(full['recall_at_3']-baseline['recall_at_3'])*100:.1f}% |
| Faithfulness | {baseline['faithfulness']*100:.1f}% | {full['faithfulness']*100:.1f}% | +{(full['faithfulness']-baseline['faithfulness'])*100:.1f}% |
| Deflection rate | {baseline['deflection_rate']*100:.1f}% | {full['deflection_rate']*100:.1f}% | +{(full['deflection_rate']-baseline['deflection_rate'])*100:.1f}% |
| Abstain accuracy | {baseline['abstain_accuracy']*100:.1f}% | {full['abstain_accuracy']*100:.1f}% | +{(full['abstain_accuracy']-baseline['abstain_accuracy'])*100:.1f}% |
| Avg latency | {baseline['avg_latency_ms']:.0f}ms | {full['avg_latency_ms']:.0f}ms | — |

## Metric definitions

- **Recall@3**: Did the correct source doc appear in the top-3 retrieved chunks? Tests retrieval quality.
- **Faithfulness**: Are all claims in the answer supported by the retrieved context? Scored by LLM-as-judge (0–1). Tests hallucination prevention.
- **Deflection rate**: % of in-scope questions that received an answer (not "I don't know"). Tests usefulness.
- **Abstain accuracy**: % of out-of-scope questions correctly declined. Tests that the system knows its limits.

## By section (full system)

| Section | Recall@3 | Faithfulness | Questions |
|---------|----------|--------------|-----------|
"""
    for section, data in sorted(full["by_section"].items()):
        md += f"| {section} | {data['recall_at_3']*100:.1f}% | {data['faithfulness']*100:.1f}% | {data['count']} |\n"

    md += f"""
## By difficulty (full system)

| Difficulty | Recall@3 | Questions |
|------------|----------|-----------|
"""
    for diff, data in full["by_difficulty"].items():
        md += f"| {diff} | {data['recall_at_3']*100:.1f}% | {data['count']} |\n"

    md += f"""
## Failure analysis

### Recall failures (wrong source retrieved)
Questions where the correct source did NOT appear in top-3 chunks.
These indicate retrieval gaps — either missing docs or poor embedding coverage.

### Generation failures (low faithfulness)
Questions where the answer score < 0.7, meaning some claims weren't
well-supported by the retrieved context.

### Abstain failures (answered out-of-scope)
Out-of-scope questions the system answered instead of declining.
These indicate the grounding prompt needs strengthening.

---
*Generated by `evaluation/run_eval.py`*
"""

    results_path = Path("RESULTS.md")
    results_path.write_text(md)
    logger.success(f"Results saved to RESULTS.md")
    print(f"  Results saved to RESULTS.md")


def print_failure_analysis(results):
    """Print the questions that failed — most useful for debugging."""
    print("\n  FAILURE ANALYSIS")
    print("  " + "─"*54)

    # Recall failures
    recall_failures = [r for r in results if r.in_scope and not r.recall_at_3]
    if recall_failures:
        print(f"\n  Recall@3 failures ({len(recall_failures)} questions):")
        for r in recall_failures[:5]:
            print(f"    [{r.difficulty}] {r.question[:60]}")
            print(f"    Retrieved: {[u.split('/')[-1] for u in r.retrieved_urls[:2]]}")
    else:
        print("\n  No Recall@3 failures!")

    # Low faithfulness
    faith_failures = [r for r in results if r.in_scope and not r.abstained
                      and r.faithfulness_score < 0.6]
    if faith_failures:
        print(f"\n  Low faithfulness ({len(faith_failures)} answers scored < 0.6):")
        for r in faith_failures[:3]:
            print(f"    [{r.difficulty}] {r.question[:60]}")
            print(f"    Score: {r.faithfulness_score:.2f} — {r.faithfulness_reason[:80]}")

    # Abstain failures
    abstain_failures = [r for r in results if not r.in_scope and not r.abstained]
    if abstain_failures:
        print(f"\n  Abstain failures (answered out-of-scope, {len(abstain_failures)}):")
        for r in abstain_failures:
            print(f"    {r.question[:60]}")
    else:
        print("\n  All out-of-scope questions correctly declined!")

    print()


if __name__ == "__main__":
    import sys
    quick = "--quick" in sys.argv
    run_full_evaluation(quick=quick)
