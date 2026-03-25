"""RAG evaluation metrics — LLM-as-judge + deterministic checks.

Four metrics measure different quality dimensions:

  answer_relevancy   — Does the answer address the question?     (LLM-as-judge)
  faithfulness       — Is the answer grounded in retrieved docs? (LLM-as-judge)
  tool_routing       — Did the agent pick the correct tool?      (deterministic)
  context_precision  — Are the retrieved docs actually relevant? (LLM-as-judge)

Why LLM-as-judge?
  Traditional metrics (BLEU, ROUGE) compare surface-level text overlap.
  They fail on semantically equivalent paraphrases — "50 patients" vs
  "there are fifty registered patients" scores poorly on BLEU despite being
  correct. LLM-as-judge understands meaning, making it far more reliable
  for open-ended RAG evaluation.

Usage:
    from eval.metrics import answer_relevancy, faithfulness

    score = answer_relevancy(question, answer, llm)
"""

from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from med_agentic_rag.config import settings

# ── Shared evaluator LLM ─────────────────────────────────────────────────────
# temperature=0 → deterministic scoring (same input always gives same score).
# Using the same model as the agent, but a separate instance so eval costs
# are tracked independently.

_EVAL_LLM: ChatOpenAI | None = None


def _get_eval_llm() -> ChatOpenAI:
    """Lazy-initialize the evaluator LLM (avoids import-time API calls)."""
    global _EVAL_LLM  # noqa: PLW0603
    if _EVAL_LLM is None:
        _EVAL_LLM = ChatOpenAI(
            openai_api_key=settings.openai_api_key,
            openai_api_base=settings.openai_api_base,
            model_name=settings.llm_model,
            temperature=0,
        )
    return _EVAL_LLM


def _llm_score(prompt: str) -> float:
    """Send a scoring prompt to the evaluator LLM and parse the 0-1 score."""
    llm = _get_eval_llm()
    response = llm.invoke([HumanMessage(content=prompt)])
    text = response.content.strip()

    # Extract the first decimal number from the response
    match = re.search(r"(\d+(?:\.\d+)?)", text)
    if match:
        score = float(match.group(1))
        return min(max(score, 0.0), 1.0)  # clamp to [0, 1]
    return 0.0


# ── Metric 1: Answer Relevancy ───────────────────────────────────────────────


def answer_relevancy(question: str, answer: str) -> float:
    """Score how well the answer addresses the question (0.0–1.0).

    Uses LLM-as-judge: the evaluator reads the question and answer, then
    assigns a score. This catches semantic relevance that keyword matching
    would miss.
    """
    prompt = f"""You are an evaluation judge. Score how well the ANSWER addresses the QUESTION.

QUESTION: {question}

ANSWER: {answer}

Scoring rubric:
- 1.0: The answer directly and completely addresses the question.
- 0.7: The answer addresses the question but is missing some details.
- 0.4: The answer is partially relevant but misses the main point.
- 0.1: The answer is mostly irrelevant to the question.
- 0.0: The answer is completely unrelated or empty.

Respond with ONLY a decimal number between 0.0 and 1.0. Nothing else."""
    return _llm_score(prompt)


# ── Metric 2: Faithfulness ────────────────────────────────────────────────────


def faithfulness(answer: str, contexts: list[str]) -> float:
    """Score whether the answer is grounded in the retrieved documents (0.0–1.0).

    A high faithfulness score means the agent isn't hallucinating — every claim
    in the answer can be traced back to a retrieved document.

    Why this matters in healthcare:
      A hallucinated medication dosage or diagnosis could be dangerous.
      Faithfulness ensures the agent only says what the data supports.
    """
    if not contexts:
        return 0.0

    joined_contexts = "\n---\n".join(contexts)
    prompt = f"""You are an evaluation judge. Score whether the ANSWER is grounded in (supported by) the CONTEXT documents.

CONTEXT:
{joined_contexts}

ANSWER: {answer}

Scoring rubric:
- 1.0: Every claim in the answer is directly supported by the context.
- 0.7: Most claims are supported, with minor unsupported additions.
- 0.4: Some claims are supported, but significant parts are not in the context.
- 0.1: The answer mostly contains information not found in the context.
- 0.0: The answer is entirely unsupported by the context (hallucination).

Respond with ONLY a decimal number between 0.0 and 1.0. Nothing else."""
    return _llm_score(prompt)


# ── Metric 3: Tool Routing Accuracy ──────────────────────────────────────────


def tool_routing_accuracy(
    expected_tool: str,
    actual_tools_used: list[str],
) -> float:
    """Check if the agent selected the correct tool(s) — deterministic (0 or 1).

    This is a hard metric: either the agent routed to the right tool or it didn't.
    No LLM needed — we compare the expected tool against what was actually called.

    Args:
        expected_tool: One of "sql", "eeg_clinical_research_tool", "both", "none".
        actual_tools_used: List of tool names the agent actually invoked.
    """
    if not actual_tools_used and expected_tool == "none":
        return 1.0

    sql_keywords = {"sql_db_query", "sql_db_schema", "sql_db_list_tables", "sql_db_query_checker"}
    research_keywords = {"eeg_clinical_research_tool"}

    used_sql = bool(set(actual_tools_used) & sql_keywords)
    used_research = bool(set(actual_tools_used) & research_keywords)

    if expected_tool == "sql":
        return 1.0 if used_sql else 0.0
    if expected_tool == "eeg_clinical_research_tool":
        return 1.0 if used_research else 0.0
    if expected_tool == "both":
        return 1.0 if (used_sql and used_research) else 0.0
    if expected_tool == "none":
        return 1.0 if not actual_tools_used else 0.0

    return 0.0


# ── Metric 4: Context Precision ──────────────────────────────────────────────


def context_precision(question: str, contexts: list[str]) -> float:
    """Score whether the retrieved documents are relevant to the question (0.0–1.0).

    High context precision = the retriever is pulling the right documents.
    Low precision = the retriever is returning noise, which degrades answer quality
    even if the LLM is good.
    """
    if not contexts:
        return 0.0

    joined_contexts = "\n---\n".join(contexts)
    prompt = f"""You are an evaluation judge. Score how relevant the retrieved CONTEXT documents are to the QUESTION.

QUESTION: {question}

RETRIEVED CONTEXT:
{joined_contexts}

Scoring rubric:
- 1.0: All retrieved documents are highly relevant to the question.
- 0.7: Most documents are relevant, one or two are tangential.
- 0.4: About half the documents are relevant.
- 0.1: Most documents are irrelevant to the question.
- 0.0: None of the documents are relevant.

Respond with ONLY a decimal number between 0.0 and 1.0. Nothing else."""
    return _llm_score(prompt)
