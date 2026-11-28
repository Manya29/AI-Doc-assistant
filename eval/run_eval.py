"""Measure the assistant on a fixed question set.

    python -m eval.run_eval                  # retrieval + full answers
    python -m eval.run_eval --retrieval-only # fast: only checks the search step

Metrics
- retrieval hit rate: the right page is in the top-k chunks (answerable questions)
- MRR: how high the first right page ranks (1.0 = always first)
- answer accuracy: the answer contains an expected phrase and was not refused
- refusal accuracy: unanswerable questions get "I don't know"
- false refusals: answerable questions wrongly refused
"""

import argparse
import json
import time
from pathlib import Path

from docai.assistant import DocAssistant
from docai.config import settings

HERE = Path(__file__).parent


def first_hit_rank(pages: list[int], expected: list[int]) -> int | None:
    for rank, page in enumerate(pages, start=1):
        if page in expected:
            return rank
    return None


def first_source_rank(sources: list[str], expected: list[str]) -> int | None:
    return next((rank for rank, name in enumerate(sources, start=1) if name in expected), None)


def answer_matches(answer: str, expected_any: list[str]) -> bool:
    text = answer.lower()
    return any(phrase.lower() in text for phrase in expected_any)


def summarize(rows: list[dict], retrieval_only: bool) -> dict:
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    ranks = [r["hit_rank"] for r in answerable]
    summary = {
        "questions": len(rows),
        "retrieval_hit_rate": sum(r is not None for r in ranks) / len(answerable) if answerable else 0.0,
        "mrr": sum(1 / r for r in ranks if r) / len(answerable) if answerable else 0.0,
    }
    if not retrieval_only:
        summary["answer_accuracy"] = sum(r["correct"] for r in answerable) / len(answerable) if answerable else 0.0
        summary["refusal_accuracy"] = sum(r["refused"] for r in unanswerable) / len(unanswerable) if unanswerable else 0.0
        summary["false_refusals"] = sum(r["refused"] for r in answerable)
        # Median, not mean: one slow outlier (e.g. the laptop sleeping) shouldn't hide typical speed.
        times = sorted(r["latency_ms"] for r in rows)
        summary["median_latency_s"] = times[len(times) // 2] / 1000 if times else 0.0
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the evaluation set.")
    parser.add_argument("--questions", default=str(HERE / "questions.json"))
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--only", help="comma-separated question ids, e.g. q04,q20")
    args = parser.parse_args()

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    if args.only:
        wanted = set(args.only.split(","))
        questions = [q for q in questions if q["id"] in wanted]
    assistant = DocAssistant()
    rows = []
    for q in questions:
        if args.retrieval_only:
            sources = assistant.retrieve(q["question"])
            answer, refused, latency = "", False, 0
        else:
            result = assistant.ask(q["question"])
            sources, answer, refused, latency = result.sources, result.answer, result.refused, result.latency_ms
        pages = [s.page for s in sources]
        rank = None
        if q["answerable"]:
            rank = (first_source_rank([s.source for s in sources], q["expected_sources"])
                    if "expected_sources" in q else first_hit_rank(pages, q.get("expected_pages", [])))
        row = {
            "id": q["id"], "question": q["question"], "answerable": q["answerable"],
            "retrieved_pages": pages, "top_score": sources[0].score if sources else 0.0,
            "hit_rank": rank, "retrieved_sources": [s.source for s in sources],
            "answer": answer, "refused": refused, "latency_ms": latency,
        }
        row["correct"] = (q["answerable"] and not refused and answer_matches(answer, q["expected_any"])) \
            if not args.retrieval_only else None
        rows.append(row)

        if q["answerable"]:
            mark = f"hit@{row['hit_rank']}" if row["hit_rank"] else "MISS"
            if not args.retrieval_only:
                mark += "  ok" if row["correct"] else ("  REFUSED" if refused else "  WRONG")
        else:
            mark = "n/a" if args.retrieval_only else ("refused ok" if refused else "ANSWERED (should refuse)")
        print(f"{q['id']}  top={row['top_score']:.2f}  {mark:<28} {q['question']}")

    summary = summarize(rows, args.retrieval_only)
    summary.update({"chunk_size": settings.chunk_size, "top_k": settings.top_k,
                    "min_score": settings.min_score, "llm": settings.llm_model})
    print("\nSUMMARY")
    for key, value in summary.items():
        print(f"  {key:<20} {value:.2f}" if isinstance(value, float) else f"  {key:<20} {value}")

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"eval-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print(f"\nDetails saved to {out}")


if __name__ == "__main__":
    main()
