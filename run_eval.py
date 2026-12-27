"""Run the NovaCloud retrieval and grounded-answer evaluation."""

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.chunker import Chunk, chunk_documents, load_documents
from src.generator import ABSTENTION_TEXT, AnswerGenerator
from src.gemini_service import GeminiService
from src.retrievers import BM25Retriever, HybridRetriever, VectorRetriever

ROOT = Path(__file__).resolve().parent
EVAL_PATH = ROOT / "data" / "eval_questions.json"
OUTPUT_DIR = ROOT / "outputs"


def _evaluate_question(
    case: dict[str, Any],
    retriever: Any,
    generator: AnswerGenerator,
    top_k: int = 3,
) -> dict[str, Any]:
    started = time.perf_counter()
    retrieved: list[Chunk] = retriever.retrieve(case["question"], top_k=top_k)
    response = generator.answer(case["question"], retrieved)
    latency = time.perf_counter() - started

    expected_doc = case["expected_doc"]
    ranked_docs = [chunk.doc_id for chunk in retrieved]
    reciprocal_rank = next(
        (1 / (rank + 1) for rank, doc_id in enumerate(ranked_docs) if doc_id == expected_doc),
        0.0,
    ) if expected_doc else 0.0
    hit = bool(expected_doc and expected_doc in ranked_docs)

    if expected_doc:
        expected_citation_count = sum(c.doc_id == expected_doc for c in response.citations)
        citation_accuracy = float(expected_citation_count > 0)
    else:
        citation_accuracy = float(not response.citations)
    abstained = not response.grounded or response.answer.strip() == ABSTENTION_TEXT

    return {
        "id": case["id"],
        "question": case["question"],
        "expected_doc": expected_doc,
        "expected_answer_points": case["expected_answer_points"],
        "retrieved": [chunk.to_dict() for chunk in retrieved],
        "response": response.model_dump(),
        "retrieval": {
            "hit_at_3": int(hit),
            "recall_at_3": float(hit),
            "reciprocal_rank": reciprocal_rank,
        },
        "citation_accuracy": citation_accuracy,
        "abstention_correct": int(abstained == (expected_doc is None)),
        "latency_seconds": round(latency, 3),
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    count = len(rows)
    if not count:
        return {}
    return {
        "hit_at_3": sum(row["retrieval"]["hit_at_3"] for row in rows) / count,
        "recall_at_3": sum(row["retrieval"]["recall_at_3"] for row in rows) / count,
        "mrr": sum(row["retrieval"]["reciprocal_rank"] for row in rows) / count,
        "citation_accuracy": sum(row["citation_accuracy"] for row in rows) / count,
        "abstention_accuracy": sum(row["abstention_correct"] for row in rows) / count,
        "avg_latency_seconds": sum(row["latency_seconds"] for row in rows) / count,
    }


def _markdown_report(results: dict[str, Any]) -> str:
    lines = [
        "# NovaCloud RAG Evaluation",
        "",
        f"- Questions: {results['question_count']}",
        f"- Retrieved context: top {results['top_k']} chunks",
        "- Hit@3 / Recall@3: fraction of questions whose expected document appears in the top three chunks (one relevant document per answerable question; unanswerable cases score 0).",
        "- MRR: mean reciprocal rank of the first chunk from the expected document; unanswerable cases score 0.",
        "- Citation Accuracy: answerable cases count as correct when at least one citation names the expected document; unanswerable cases count as correct when no citation is returned.",
        "- Abstention Accuracy: fraction of cases where the generator abstained exactly for the unanswerable questions.",
        "- Avg Latency: retrieval plus answer-generation wall time per question, including API spacing.",
        "",
        "| Retriever | Hit@3 | Recall@3 | MRR | Citation Accuracy | Abstention Accuracy | Avg Latency (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in results["metrics"].items():
        lines.append(
            f"| {name} | {metrics['hit_at_3']:.3f} | {metrics['recall_at_3']:.3f} | "
            f"{metrics['mrr']:.3f} | {metrics['citation_accuracy']:.3f} | "
            f"{metrics['abstention_accuracy']:.3f} | {metrics['avg_latency_seconds']:.2f} |"
        )
    lines.extend(["", "Detailed per-question answers, citations, and rankings are in `results.json`.", ""])
    return "\n".join(lines)


def run_evaluation() -> dict[str, Any]:
    load_dotenv(ROOT / ".env")
    gemini = GeminiService()
    documents = load_documents(ROOT / "data" / "docs")
    chunks = chunk_documents(documents)
    with EVAL_PATH.open(encoding="utf-8") as file:
        questions = json.load(file)

    bm25 = BM25Retriever(chunks)
    vector = VectorRetriever(chunks, gemini)
    retrievers: dict[str, Callable[..., list[Chunk]] | Any] = {
        "bm25": bm25,
        "vector": vector,
        "hybrid": HybridRetriever(bm25, vector),
    }
    generator = AnswerGenerator(gemini)

    all_results: dict[str, list[dict[str, Any]]] = {}
    metrics: dict[str, dict[str, float]] = {}
    for name, retriever in retrievers.items():
        print(f"Evaluating {name}...")
        rows = []
        for index, case in enumerate(questions, start=1):
            rows.append(_evaluate_question(case, retriever, generator))
            print(f"  {index}/{len(questions)} questions complete")
        all_results[name] = rows
        metrics[name] = _summarize(rows)

    payload = {
        "question_count": len(questions),
        "top_k": 3,
        "metrics": metrics,
        "results": all_results,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (OUTPUT_DIR / "eval_report.md").write_text(_markdown_report(payload), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate NovaCloud RAG retrievers")
    parser.add_argument("--run", action="store_true", help="Run all retrievers and save a report")
    args = parser.parse_args()
    if not args.run:
        parser.error("pass --run to start the evaluation")
    results = run_evaluation()
    print("\nEvaluation complete. Metrics:")
    for name, metrics in results["metrics"].items():
        print(
            f"{name}: Hit@3={metrics['hit_at_3']:.3f}, MRR={metrics['mrr']:.3f}, "
            f"Citation={metrics['citation_accuracy']:.3f}, "
            f"Abstention={metrics['abstention_accuracy']:.3f}, "
            f"Avg latency={metrics['avg_latency_seconds']:.2f}s"
        )
    print(f"Detailed results: {OUTPUT_DIR / 'results.json'}")
    print(f"Markdown report: {OUTPUT_DIR / 'eval_report.md'}")


if __name__ == "__main__":
    main()