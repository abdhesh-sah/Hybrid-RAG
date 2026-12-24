"""Run the evaluation against a running server and print a markdown summary.

Usage (server running on :8000, samples ingested):
    python eval/run_eval.py                # full pipeline (retrieval + generation)
    python eval/run_eval.py --retrieval    # retrieval only, no LLM call
"""
import argparse
import json
import statistics
from pathlib import Path

import httpx

HERE = Path(__file__).parent


def hit(items, q):
    """True if any item (chunk or citation) matches the expected file and page."""
    return any(i["filename"] == q["expected_file"] and i["page"] == q["expected_page"] for i in items)


def markdown_cell(value):
    return str(value).replace("|", r"\|").replace("\n", " ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--retrieval", action="store_true", help="skip generation")
    ap.add_argument("--questions", default=str(HERE / "questions.json"))
    args = ap.parse_args()

    questions = json.loads(Path(args.questions).read_text())
    rows, latencies = [], []
    with httpx.Client(timeout=180.0) as client:
        for q in questions:
            try:
                r = client.post(f"{args.url}/query",
                                json={"question": q["question"], "top_k": 3, "generate": not args.retrieval})
                r.raise_for_status()
                d = r.json()
            except (httpx.HTTPError, ValueError) as e:
                rows.append((q, False, f"request error: {type(e).__name__}: {e}", None, None))
                continue

            latencies.append(d["timings_ms"]["total"])
            if q["type"] == "out_of_scope":
                ok = d["abstained"] if not args.retrieval else not d["retrieved_chunks"]
                rows.append((q, ok, "abstained" if ok else "answered anyway", None, None))
            else:
                retrieved = hit(d["retrieved_chunks"], q)
                top1 = bool(d["retrieved_chunks"]) and hit(d["retrieved_chunks"][:1], q)
                cited = hit(d["citations"], q)
                ok = retrieved if args.retrieval else (retrieved and cited)
                note = f"in top-3: {retrieved}, rank 1: {top1}" + ("" if args.retrieval else f", cited: {cited}")
                rows.append((q, ok, note, retrieved, None if args.retrieval else cited))

    print("| # | Type | Question | Pass | Detail |")
    print("|---|------|----------|------|--------|")
    for q, ok, note, _, _ in rows:
        print(f"| {q['id']} | {q['type']} | {markdown_cell(q['question'])} | "
              f"{'yes' if ok else 'NO'} | {markdown_cell(note)} |")

    print("\n| Group | Passed |")
    print("|-------|--------|")
    for t in ("exact", "conceptual", "out_of_scope"):
        grp = [ok for q, ok, _, _, _ in rows if q["type"] == t]
        print(f"| {t} | {sum(grp)}/{len(grp)} |")
    in_scope_rows = [row for row in rows if row[0]["type"] != "out_of_scope"]
    retrieval_hits = [row[3] for row in in_scope_rows if row[3] is not None]
    citation_hits = [row[4] for row in in_scope_rows if row[4] is not None]
    print(f"\nRetrieval accuracy (in-scope top-3): {sum(retrieval_hits)}/{len(retrieval_hits)}")
    if args.retrieval:
        print("Citation accuracy: N/A (retrieval-only mode)")
    else:
        print(f"Citation accuracy (in-scope expected citation): {sum(citation_hits)}/{len(citation_hits)}")
    if args.retrieval:
        print("\nOut-of-scope retrieval abstention: "
              f"{sum(ok for q, ok, _, _, _ in rows if q['type'] == 'out_of_scope')}/"
              f"{sum(q['type'] == 'out_of_scope' for q, _, _, _, _ in rows)}")
    else:
        print("\nOut-of-scope generation abstention: "
              f"{sum(ok for q, ok, _, _, _ in rows if q['type'] == 'out_of_scope')}/"
              f"{sum(q['type'] == 'out_of_scope' for q, _, _, _, _ in rows)}")
    if args.retrieval:
        print("\nNote: in --retrieval mode an out-of-scope query only passes if nothing is retrieved. "
              "The real abstention check needs generation (run without --retrieval).")
    print(f"\nTotal: {sum(ok for _, ok, _, _, _ in rows)}/{len(rows)}")
    if latencies:
        sorted_latencies = sorted(latencies)
        p95_index = max(0, min(len(latencies) - 1, int(len(latencies) * 0.95) - 1))
        print(f"Mean latency: {statistics.mean(latencies):.0f} ms, "
              f"p95: {sorted_latencies[p95_index]} ms "
              f"({'retrieval only' if args.retrieval else 'retrieval + generation'})")
    else:
        print("Mean latency: N/A, p95: N/A (no successful requests)")


if __name__ == "__main__":
    main()
