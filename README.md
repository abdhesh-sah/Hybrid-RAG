# Hybrid RAG

Question answering over your own PDF, TXT and MD files. Each question is searched two ways, by keywords (BM25) and by meaning (local embeddings from Ollama, default `qwen3-embedding:0.6b`). The two ranked lists are merged with Reciprocal Rank Fusion (RRF), and only the top passages go to the LLM, which must cite them or say the answer is not in the documents.

```
hybrid-rag/
├── backend/
│   ├── app/
│   │   ├── main.py        FastAPI routes + serves the frontend
│   │   ├── ingest.py      PDF/TXT -> per-page chunks -> data/chunks.jsonl
│   │   ├── retriever.py   BM25 + dense + RRF, out-of-scope gate
│   │   └── generator.py   grounded prompt, citation check, error handling
│   ├── data/              generated index and uploaded documents (local only)
│   ├── eval/              questions.json + run_eval.py
│   ├── samples/           PDF generator + sample FAQ for testing
│   ├── requirements.txt
│   └── .env.example     copy to .env for local settings
└── frontend/index.html    upload, ask, answer, source passages
```

## Run it

Python 3.10 or newer is required.

```bash
cd backend
# 1. Install Ollama from https://ollama.com, then pull the local models
ollama pull qwen3-embedding:0.6b
ollama pull qwen3.5:4b            # Ollama runs as a background service on :11434

# 2. Python side
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Optional: copy .env.example to .env and adjust the local Ollama settings
cp .env.example .env   # PowerShell: Copy-Item .env.example .env

# Optional CLI check of the samples
python -m app.ingest samples/optical_fiber_lectures.pdf samples/optics_lab_faq.txt   # optional CLI check
uvicorn app.main:app --reload --port 8000
```

Open http://127.0.0.1:8000 for the UI or http://127.0.0.1:8000/docs for the API.
`GET /health` shows which embedder is active and, if Ollama is down or the model is missing, the exact fix. In that case search falls back to keywords only.
`MIN_DENSE_SCORE` is a heuristic, not a confidence score; validate it on a separate held-out query set before relying on the out-of-scope gate.

Set `LLM_BACKEND=extractive` in `backend/.env` to answer with the best matching passage instead of using Ollama.

## API

| Route | Purpose |
|-------|---------|
| `POST /ingest` | multipart upload of PDF/TXT/MD files, rebuilds the indexes, returns chunk counts |
| `POST /query` | `{"question": "...", "top_k": 3, "generate": true}` returns `answer`, `citations`, `retrieved_chunks`, `timings_ms` |
| `GET /documents` | indexed files with page and chunk counts |
| `DELETE /documents/{filename}` | remove a file from the index |
| `GET /health` | chunk count, active embedder, whether the dense branch is loaded |

```bash
curl -F files=@samples/optical_fiber_lectures.pdf localhost:8000/ingest
curl -X POST localhost:8000/query -H 'content-type: application/json' \
     -d '{"question": "What does alarm E-4012 mean?"}'
```

## Design decisions

- **Chunks never cross pages.** Otherwise `[file, p. X]` is wrong for chunks that straddle a page break. About 450 characters per chunk with 60 overlap.
- **Local embeddings via Ollama.** The default is `qwen3-embedding:0.6b`; queries receive its recommended instruction automatically. Models with "nomic" in the name use `search_document:` and `search_query:` prefixes. Switch models or backends in `.env`; `EMBED_BACKEND=sentence-transformers` runs the model in-process instead (`pip install sentence-transformers`).
- **Embeddings are stored separately** (`embeddings.npy`, cached by text hash and model, so changing model re-embeds everything), so `chunks.jsonl` stays human-readable and unchanged chunks are never re-embedded.
- **NumPy instead of FAISS.** A dot product over a normalised matrix is exact and fast up to tens of thousands of chunks. Swap in FAISS only if you outgrow that.
- **Re-uploading a file replaces its chunks** instead of duplicating them, which would skew BM25.
- **Scanned PDFs are reported**, not silently indexed as empty.
- **Out-of-scope gate:** a question is rejected when no passage contains at least `MIN_KEYWORD_COVERAGE` (0.25) of its words and the best cosine score is below `MIN_DENSE_SCORE`. Both are heuristics.
- **Citations are matched, not fact-checked:** a `[file, p. X]` pair is returned only if that page was retrieved. This does not prove the passage supports the claim.
- **Fallbacks:** if the embedding model cannot load or stops responding, search falls back to BM25 only and the UI says so. LLM failures (Ollama down, missing model, timeout) return a readable message instead of a crash.

## Calibrating the out-of-scope gate

`MIN_DENSE_SCORE` depends on the embedding model and documents; the default (0.25) is a heuristic, not a calibrated threshold. To tune it: ask a few out-of-scope questions with `"generate": false`, note the highest `dense_score` returned for each, and set `MIN_DENSE_SCORE` just above them. Then confirm in-scope questions still pass with `python eval/run_eval.py --retrieval`.

## Evaluation

`eval/questions.json` holds 16 queries against the two files in `samples/`: 6 exact-term, 5 paraphrased, 5 out-of-scope. The lecture PDF (by Prof. Ram Krishna Maharjan, IOE) is not committed to Git; place it at `samples/optical_fiber_lectures.pdf`. The lab FAQ is made-up test data.

```bash
python eval/compare.py               # BM25 vs dense vs hybrid
python eval/run_eval.py              # full pipeline
python eval/run_eval.py --retrieval  # retrieval only
```

Measured with BM25 only (no embedding model):

| Mode | Top-1 | Top-3 | Out-of-scope rejected |
|------|-------|-------|-----------------------|
| BM25 | 8/11 | 10/11 | 5/5 |

Dense and hybrid are not measured yet. Run `compare.py` with Ollama up and add the rows.

This is a smoke test on a tiny corpus, not a benchmark. `eval/questions_ai_notes.json` holds questions for lecture notes that are not included in the repo.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Security and limits

The API has no authentication, so run it on localhost only. It rejects cross-origin browser requests and unknown host names (`ALLOWED_HOSTS`). If Ollama fails during indexing, search stays keyword-only until the next upload, delete or restart. Keyword search handles Latin and Devanagari text but does no stemming.
