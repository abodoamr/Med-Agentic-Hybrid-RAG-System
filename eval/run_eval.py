"""Evaluation runner — runs all eval questions through the agent and scores results.

This is the main entry point for RAG evaluation. It:
  1. Loads the gold-standard QA dataset
  2. Runs each question through the real agent (with real API keys)
  3. Extracts which tools were used and what context was retrieved
  4. Calculates four quality metrics per question
  5. Outputs a summary table + JSON results file

Usage:
    python -m eval.run_eval                         # run all questions
    python -m eval.run_eval --category structured   # run only SQL questions
    python -m eval.run_eval --dry-run               # validate dataset, don't call agent

The results JSON is saved to eval/results/ and can be committed to track
quality over time (regression testing for ML).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

from eval.cost_tracker import CostTracker
from eval.metrics import (
    answer_relevancy,
    context_precision,
    faithfulness,
    tool_routing_accuracy,
)
from med_agentic_rag.agents.router import agent_executor
from med_agentic_rag.logging_config import get_logger, setup_logging

setup_logging()
logger = get_logger(__name__)

DATASET_PATH = Path(__file__).parent / "datasets" / "eval_questions.json"
RESULTS_DIR = Path(__file__).parent / "results"


def load_dataset(category: str | None = None) -> list[dict]:
    """Load and optionally filter the evaluation dataset."""
    with open(DATASET_PATH) as f:
        questions = json.load(f)

    if category:
        questions = [q for q in questions if q["category"] == category]

    logger.info("Loaded %d evaluation questions", len(questions))
    return questions


def extract_tool_calls(response: dict) -> list[str]:
    """Extract tool names from the agent's message history.

    LangGraph stores intermediate tool-call messages in the response.
    We walk the message list and collect every tool invocation name.
    """
    tool_names: list[str] = []
    for msg in response.get("messages", []):
        # LangGraph ToolMessage has a .name attribute
        if hasattr(msg, "name") and msg.name:
            tool_names.append(msg.name)
        # Some messages have tool_calls list (AIMessage with tool invocations)
        if hasattr(msg, "tool_calls"):
            for tc in msg.tool_calls:
                if isinstance(tc, dict) and "name" in tc:
                    tool_names.append(tc["name"])
    return tool_names


def extract_contexts(response: dict) -> list[str]:
    """Extract retrieved document contents from tool responses.

    The eeg_clinical_research_tool returns concatenated document text.
    We split it back into individual passages for faithfulness scoring.
    """
    contexts: list[str] = []
    for msg in response.get("messages", []):
        if hasattr(msg, "name") and msg.name == "eeg_clinical_research_tool":
            # The tool joins docs with "\n\n" — split them back
            content = getattr(msg, "content", "")
            if content:
                contexts.extend(content.split("\n\n"))
    return contexts


def run_single(question_data: dict, cost_tracker: CostTracker) -> dict:
    """Run a single evaluation question and return scored results."""
    qid = question_data["id"]
    question = question_data["question"]

    logger.info("[%s] Running: %.60s", qid, question)

    # Skip empty questions gracefully
    if not question.strip():
        logger.warning("[%s] Empty question — skipping agent call", qid)
        return {
            **question_data,
            "answer": "",
            "tools_used": [],
            "contexts": [],
            "scores": {
                "answer_relevancy": 0.0,
                "faithfulness": 0.0,
                "tool_routing": 1.0,  # correctly did nothing
                "context_precision": 0.0,
            },
            "latency_s": 0.0,
            "error": None,
        }

    cost_tracker.reset()
    start = time.perf_counter()

    try:
        response = agent_executor.invoke(
            {"messages": [HumanMessage(content=question)]},
            config={"callbacks": [cost_tracker]},
        )
        latency = time.perf_counter() - start

        answer = response["messages"][-1].content
        tools_used = extract_tool_calls(response)
        contexts = extract_contexts(response)

        logger.info("[%s] Answer: %.80s (%.1fs)", qid, answer, latency)

    except Exception as e:
        latency = time.perf_counter() - start
        logger.exception("[%s] Agent error after %.1fs", qid, latency)
        return {
            **question_data,
            "answer": "",
            "tools_used": [],
            "contexts": [],
            "scores": {
                "answer_relevancy": 0.0,
                "faithfulness": 0.0,
                "tool_routing": 0.0,
                "context_precision": 0.0,
            },
            "latency_s": round(latency, 2),
            "cost": cost_tracker.summary(),
            "error": str(e),
        }

    # ── Score the response ────────────────────────────────────────────────────
    scores = {
        "answer_relevancy": answer_relevancy(question, answer),
        "faithfulness": faithfulness(answer, contexts) if contexts else None,
        "tool_routing": tool_routing_accuracy(
            question_data["expected_tool"], tools_used
        ),
        "context_precision": context_precision(question, contexts) if contexts else None,
    }

    logger.info("[%s] Scores: %s", qid, scores)

    return {
        **question_data,
        "answer": answer,
        "tools_used": tools_used,
        "contexts": contexts,
        "scores": scores,
        "latency_s": round(latency, 2),
        "cost": cost_tracker.summary(),
        "error": None,
    }


def aggregate_scores(results: list[dict]) -> dict:
    """Calculate per-category and overall average scores."""
    categories: dict[str, list[dict]] = {}
    for r in results:
        cat = r["category"]
        categories.setdefault(cat, []).append(r)

    summary: dict[str, dict] = {}

    for cat, cat_results in categories.items():
        metric_totals: dict[str, list[float]] = {}
        for r in cat_results:
            for metric, score in r["scores"].items():
                if score is not None:
                    metric_totals.setdefault(metric, []).append(score)

        summary[cat] = {
            metric: round(sum(vals) / len(vals), 3) if vals else None
            for metric, vals in metric_totals.items()
        }
        summary[cat]["count"] = len(cat_results)

    # Overall averages
    all_scores: dict[str, list[float]] = {}
    for r in results:
        for metric, score in r["scores"].items():
            if score is not None:
                all_scores.setdefault(metric, []).append(score)

    summary["overall"] = {
        metric: round(sum(vals) / len(vals), 3) if vals else None
        for metric, vals in all_scores.items()
    }
    summary["overall"]["count"] = len(results)

    return summary


def print_summary_table(summary: dict) -> None:
    """Pretty-print the evaluation summary as a table."""
    print("\n" + "=" * 75)
    print("EVALUATION SUMMARY")
    print("=" * 75)
    print(
        f"{'Category':<15} {'Count':>5} {'Relevancy':>10} {'Faithful':>10} "
        f"{'Routing':>10} {'Ctx Prec':>10}"
    )
    print("-" * 75)

    for cat, scores in summary.items():
        count = scores.get("count", 0)
        rel = scores.get("answer_relevancy")
        faith = scores.get("faithfulness")
        route = scores.get("tool_routing")
        ctx = scores.get("context_precision")

        print(
            f"{cat:<15} {count:>5} "
            f"{rel if rel is not None else 'N/A':>10} "
            f"{faith if faith is not None else 'N/A':>10} "
            f"{route if route is not None else 'N/A':>10} "
            f"{ctx if ctx is not None else 'N/A':>10}"
        )

    print("=" * 75)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG evaluation suite")
    parser.add_argument(
        "--category",
        choices=["structured", "research", "hybrid", "edge_case"],
        help="Run only questions in this category",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate dataset and exit without calling the agent",
    )
    args = parser.parse_args()

    dataset = load_dataset(args.category)

    if args.dry_run:
        print(f"Dataset valid: {len(dataset)} questions loaded.")
        for q in dataset:
            print(f"  [{q['id']}] {q['category']}: {q['question'][:60]}")
        return

    if not dataset:
        print("No questions to evaluate.", file=sys.stderr)
        sys.exit(1)

    cost_tracker = CostTracker()
    results: list[dict] = []

    for i, question_data in enumerate(dataset, 1):
        print(f"\n[{i}/{len(dataset)}] {question_data['id']}")
        result = run_single(question_data, cost_tracker)
        results.append(result)

    # ── Aggregate and display ─────────────────────────────────────────────────
    summary = aggregate_scores(results)
    print_summary_table(summary)

    # ── Save results ──────────────────────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_path = RESULTS_DIR / f"eval_{timestamp}.json"

    output = {
        "timestamp": timestamp,
        "num_questions": len(results),
        "category_filter": args.category,
        "summary": summary,
        "results": results,
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
