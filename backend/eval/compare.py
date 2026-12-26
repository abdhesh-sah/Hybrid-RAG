"""Compare BM25, dense and hybrid retrieval against a running server (samples ingested)."""
import argparse
import json
from pathlib import Path

import httpx

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8000")
args = ap.parse_args()
questions = json.loads((Path(__file__).parent / "questions.json").read_text(encoding="utf-8"))

with httpx.Client(base_url=args.url, timeout=180) as client:
    modes = ["bm25"]
    if client.get("/health").raise_for_status().json()["dense_enabled"]:
        modes += ["dense", "hybrid"]
    else:
        print("Dense search is off, so only BM25 is measured.\n")
    print("| Mode | Top-1 | Top-3 | Out-of-scope rejected |\n|---|---|---|---|")
    for mode in modes:
        top1 = top3 = rejected = inside = outside = 0
        for q in questions:
            r = client.post("/query", json={"question": q["question"], "mode": mode, "generate": False})
            chunks = r.raise_for_status().json()["retrieved_chunks"]
            if q["type"] == "out_of_scope":
                outside += 1
                rejected += not chunks
            else:
                inside += 1
                hits = [(c["filename"], c["page"]) == (q["expected_file"], q["expected_page"]) for c in chunks]
                top1 += any(hits[:1])
                top3 += any(hits)
        print(f"| {mode} | {top1}/{inside} | {top3}/{inside} | {rejected}/{outside} |")
