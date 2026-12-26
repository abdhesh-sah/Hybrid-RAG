"""Print the best dense score per question, to help choose MIN_DENSE_SCORE."""
import json
from pathlib import Path

import httpx

qs = json.loads((Path(__file__).parent / "questions.json").read_text(encoding="utf-8"))
for q in qs:
    r = httpx.post("http://127.0.0.1:8000/query", timeout=180,
                   json={"question": q["question"], "mode": "dense", "generate": False})
    chunks = r.raise_for_status().json()["retrieved_chunks"]
    print(q["type"], max((c["dense_score"] for c in chunks), default=None), q["question"])
