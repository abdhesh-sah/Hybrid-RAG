"""FastAPI app: /ingest, /query, document management, and the static frontend."""
import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from fastapi import FastAPI, File, HTTPException, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field, field_validator  # noqa: E402

from . import ingest  # noqa: E402
from .generator import generate  # noqa: E402
from .retriever import HybridRetriever  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent / "frontend"

retriever = HybridRetriever()
index_lock = threading.Lock()  # one ingest/rebuild at a time


@asynccontextmanager
async def lifespan(app: FastAPI):
    info = retriever.rebuild()
    log.info("Index ready: %s", info)
    yield


app = FastAPI(title="Hybrid RAG", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    top_k: int = Field(3, ge=1, le=10)
    generate: bool = True  # set false to inspect retrieval only (used by the eval script)

    @field_validator("question")
    @classmethod
    def strip_question(cls, question: str) -> str:
        question = question.strip()
        if len(question) < 2:
            raise ValueError("Question is empty.")
        return question


def _safe_name(name: str) -> str:
    return Path(name or "").name.strip()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "chunks": len(retriever.chunks),
        "dense_enabled": retriever.dense_enabled,
        "embedder": retriever.label,
        "dense_error": retriever.dense_error,
    }


@app.get("/documents")
def documents():
    return {"documents": ingest.list_documents(), "dense_enabled": retriever.dense_enabled}


@app.post("/ingest")
def ingest_files(files: List[UploadFile] = File(...)):
    results, errors = [], []
    with index_lock:
        ingest.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        for f in files:
            name = _safe_name(f.filename or "")
            if Path(name).suffix.lower() not in ingest.SUPPORTED:
                errors.append({"filename": name or "(unnamed)", "error": "Unsupported type. Use PDF, TXT or MD."})
                continue
            data = f.file.read(MAX_UPLOAD_BYTES + 1)
            if len(data) > MAX_UPLOAD_BYTES:
                errors.append({"filename": name, "error": "File is larger than 20 MB."})
                continue
            dest = ingest.UPLOAD_DIR / name
            dest.write_bytes(data)
            try:
                records = ingest.ingest_file(dest)
            except Exception as e:
                dest.unlink(missing_ok=True)
                log.warning("Ingest failed for %s: %s", name, e)
                errors.append({"filename": name, "error": "Could not read this file. Is it a valid PDF or text file?"})
                continue
            if not records:
                dest.unlink(missing_ok=True)
                errors.append({
                    "filename": name,
                    "error": "No text found. Scanned PDFs need OCR before they can be indexed.",
                })
                continue
            ingest.save_chunks(records, name)
            results.append({"filename": name, "chunks": len(records)})
        info = retriever.rebuild() if results else {"chunks": len(retriever.chunks), "dense": retriever.dense_enabled}
    return {"indexed": results, "errors": errors, "total_chunks": info["chunks"], "dense_enabled": info["dense"]}


@app.delete("/documents/{filename}")
def delete_document(filename: str):
    name = _safe_name(filename)
    with index_lock:
        if name not in {d["filename"] for d in ingest.list_documents()}:
            raise HTTPException(404, "Document not found.")
        ingest.delete_file(name)
        (ingest.UPLOAD_DIR / name).unlink(missing_ok=True)
        info = retriever.rebuild()
    return {"deleted": name, "total_chunks": info["chunks"]}


@app.post("/query")
def query(req: QueryRequest):
    question = req.question.strip()
    if len(question) < 2:
        raise HTTPException(422, "Question is empty.")
    t0 = time.perf_counter()
    chunks = retriever.search(question, top_k=req.top_k)
    t1 = time.perf_counter()
    if req.generate:
        try:
            gen = generate(question, chunks)
        except Exception as e:
            log.warning("Generation failed for '%s': %s", question, e)
            fallback_text = chunks[0]["text"] if chunks else "Not found in the provided documents."
            gen = {
                "answer": fallback_text,
                "citations": [],
                "abstained": not chunks,
                "mode": "extractive",
                "error": str(e),
            }
    else:
        gen = {"answer": "", "citations": [], "abstained": not chunks, "mode": "retrieval_only", "error": None}
    t2 = time.perf_counter()
    return {
        **gen,
        "retrieved_chunks": chunks,
        "timings_ms": {
            "retrieval": round((t1 - t0) * 1000),
            "generation": round((t2 - t1) * 1000),
            "total": round((t2 - t0) * 1000),
        },
        "dense_enabled": retriever.dense_enabled,
    }


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")