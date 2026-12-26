"""Hybrid retrieval: BM25 (keywords) + dense vectors (meaning), fused with Reciprocal Rank Fusion."""
import hashlib
import json
import logging
import os
import re
import threading

import numpy as np
from rank_bm25 import BM25Okapi

from . import ingest

log = logging.getLogger("retriever")

RRF_K = 60
CANDIDATES = 20  # how many results each branch contributes to the fusion

STOPWORDS = set("""a an and are as at be by can do does for from how i if in is it its of on or
so that the their there this to was we what when where which who why will with you your should
would could about into than then them they these those not no""".split())

# Latin letters, digits and Devanagari (excluding the danda punctuation marks)
_WORD = r"[a-z0-9\u0900-\u0963\u0966-\u097f]+"
_TOKEN_RE = re.compile(rf"{_WORD}(?:[-_.]{_WORD})*")


def tokenize(text: str):
    """Lowercase tokens. Codes like 'e-4012' are kept whole and also split into parts."""
    out = []
    for tok in _TOKEN_RE.findall(text.lower()):
        parts = re.split(r"[-_.]", tok)
        for t in ([tok] + parts) if len(parts) > 1 else [tok]:
            if len(t) > 1 and t not in STOPWORDS:
                out.append(t)
    return out


def _sha(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class OllamaEmbedder:
    """Local embeddings via Ollama's /api/embed endpoint."""

    def __init__(self, model: str, host: str):
        self.model = model
        self.host = host.rstrip("/")

    def _post(self, texts):
        import httpx
        r = httpx.post(f"{self.host}/api/embed", json={"model": self.model, "input": texts}, timeout=120)
        if r.status_code == 404:
            raise RuntimeError(f"Model '{self.model}' not found in Ollama. Run: ollama pull {self.model}")
        r.raise_for_status()
        return r.json()["embeddings"]

    def encode(self, texts, batch_size=16):
        out = []
        for i in range(0, len(texts), batch_size):
            out.extend(self._post(texts[i:i + batch_size]))
        mat = np.asarray(out, dtype="float32")
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return mat / np.clip(norms, 1e-12, None)


class SentenceTransformerEmbedder:
    """In-process embeddings via sentence-transformers (optional dependency)."""

    def __init__(self, model: str):
        from importlib import import_module
        SentenceTransformer = import_module("sentence_transformers").SentenceTransformer
        self.model = model
        self._m = SentenceTransformer(model, trust_remote_code=True)

    def encode(self, texts, batch_size=32):
        return self._m.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                              show_progress_bar=False).astype("float32")


class HybridRetriever:
    def __init__(self):
        self.backend = os.getenv("EMBED_BACKEND", "ollama").lower()  # "ollama" or "sentence-transformers"
        self.model_name = os.getenv("EMBED_MODEL", "qwen3-embedding:0.6b")
        self.ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        # nomic models are trained with task prefixes; other models need none
        name = self.model_name.lower()
        doc_default, query_default = "", ""
        if "nomic" in name:
            doc_default, query_default = "search_document: ", "search_query: "
        elif "qwen3-embedding" in name:  # instruction on queries only, nothing on documents
            query_default = ("Instruct: Given a question, retrieve passages from the documents "
                             "that answer it\nQuery: ")
        self.doc_prefix = os.getenv("EMBED_DOC_PREFIX", doc_default)
        self.query_prefix = os.getenv("EMBED_QUERY_PREFIX", query_default)
        self.min_dense = float(os.getenv("MIN_DENSE_SCORE", "0.25"))
        self.min_coverage = float(os.getenv("MIN_KEYWORD_COVERAGE", "0.25"))
        self.label = f"{self.backend}:{self.model_name}"
        self._lock = threading.RLock()
        self._rebuild_lock = threading.Lock()
        self._embedder = None
        self._model_failed = False
        self.chunks = []
        self.doc_tokens = []
        self.doc_token_sets = []
        self.bm25 = None
        self.emb = None
        self.dense_error = None

    # ---------- index building ----------
    def _get_model(self):
        with self._lock:
            if self._embedder is not None or self._model_failed:
                return self._embedder

        try:
            if self.backend == "ollama":
                emb = OllamaEmbedder(self.model_name, self.ollama_host)
                emb.encode([self.doc_prefix + "ping"])  # probe: server up and model pulled
            elif self.backend in ("sentence-transformers", "st"):
                emb = SentenceTransformerEmbedder(self.model_name)
            else:
                raise ValueError(f"Unknown EMBED_BACKEND '{self.backend}'")
        except Exception as e:  # server down, model missing, offline. Fall back to keyword-only.
            msg = str(e)
            if self.backend == "ollama" and type(e).__name__ in ("ConnectError", "ConnectTimeout"):
                msg = (f"Cannot reach Ollama at {self.ollama_host}. Start it with `ollama serve`, "
                       f"then `ollama pull {self.model_name}`.")
            with self._lock:
                self._model_failed = True
                self.dense_error = f"{type(e).__name__}: {msg}"
            log.warning("Embedding backend unavailable, using BM25 only: %s", self.dense_error)
            return None

        with self._lock:
            self._embedder = emb
            self._model_failed = False
            self.dense_error = None
            return self._embedder

    def _embed_all(self, chunks):
        """Embed chunks, reusing cached vectors for unchanged text. Cache lives beside chunks.jsonl."""
        if not chunks:
            return None
        model = self._get_model()
        if model is None:
            return None
        emb_path = ingest.DATA_DIR / "embeddings.npy"
        meta_path = ingest.DATA_DIR / "embeddings_meta.json"
        hashes = [_sha(self.doc_prefix + c["text"]) for c in chunks]

        cache = {}
        if emb_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text())
                if meta.get("model") == self.label:
                    cache = dict(zip(meta["hashes"], np.load(emb_path)))
            except Exception:
                cache = {}

        missing = [i for i, h in enumerate(hashes) if h not in cache]
        if missing:
            try:
                vecs = model.encode([self.doc_prefix + chunks[i]["text"] for i in missing])
            except Exception as e:
                self._dense_failed(e)
                return None
            for i, v in zip(missing, vecs):
                cache[hashes[i]] = v

        mat = np.vstack([cache[h] for h in hashes]).astype("float32")
        emb_tmp = emb_path.with_name(emb_path.name + ".tmp")
        meta_tmp = meta_path.with_name(meta_path.name + ".tmp")
        with emb_tmp.open("wb") as f:
            np.save(f, mat)
        emb_tmp.replace(emb_path)
        meta_tmp.write_text(json.dumps({"model": self.label, "hashes": hashes}), encoding="utf-8")
        meta_tmp.replace(meta_path)
        return mat

    def _dense_failed(self, e: Exception):
        self.dense_error = f"{type(e).__name__}: {e}"
        log.warning("Embedding failed, using BM25 only: %s", self.dense_error)

    def rebuild(self):
        with self._rebuild_lock:
            with self._lock:
                self._model_failed = False
                self.dense_error = None

            chunks = ingest.load_chunks()
            doc_tokens = [tokenize(c["text"]) for c in chunks]
            doc_token_sets = [set(t) for t in doc_tokens]
            bm25 = BM25Okapi(doc_tokens) if any(doc_tokens) else None
            emb = self._embed_all(chunks)

            with self._lock:
                self.chunks = chunks
                self.doc_tokens = doc_tokens
                self.doc_token_sets = doc_token_sets
                self.bm25 = bm25
                self.emb = emb
                return {"chunks": len(chunks), "dense": self.dense_enabled}

    @property
    def dense_enabled(self):
        return self.emb is not None and self.dense_error is None

    # ---------- search ----------
    def search(self, query: str, top_k: int = 5, mode: str = "hybrid"):
        with self._lock:
            chunks, bm25, emb = self.chunks, self.bm25, self.emb
            token_sets = self.doc_token_sets
            embedder = self._embedder
        if not chunks:
            return []

        # BM25 branch: only documents sharing at least one query term are candidates
        q_tokens = tokenize(query)
        bm25_rank, coverage = {}, 0.0
        if mode != "dense" and bm25 is not None and q_tokens:
            scores = bm25.get_scores(q_tokens)
            qset = set(q_tokens)
            matched = [i for i in range(len(chunks)) if token_sets[i] & qset]
            matched.sort(key=lambda i: scores[i], reverse=True)
            for r, i in enumerate(matched[:CANDIDATES], start=1):
                bm25_rank[i] = r
            # share of the question's words found in the best single passage
            coverage = max((len(token_sets[i] & qset) / len(qset) for i in matched), default=0.0)

        # Dense branch: cosine similarity (vectors are normalised, so a dot product)
        dense_rank, dense_score = {}, {}
        best_dense = None
        if mode != "bm25" and emb is not None and embedder is not None:
            try:
                q = embedder.encode([self.query_prefix + query])[0]
                sims = emb @ q
            except Exception as e:  # e.g. Ollama stopped after startup
                self._dense_failed(e)
            else:
                self.dense_error = None
                order = np.argsort(-sims)[:CANDIDATES]
                for r, i in enumerate(order, start=1):
                    dense_rank[int(i)] = r
                    dense_score[int(i)] = float(sims[i])
                best_dense = float(sims[order[0]])

        # Out-of-scope gate: weak keyword overlap AND nothing close in meaning
        if coverage < self.min_coverage and (best_dense is None or best_dense < self.min_dense):
            return []

        if not bm25_rank and not dense_rank:
            return []

        fused = {}
        for ranks in (bm25_rank, dense_rank):
            for i, r in ranks.items():
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r)

        results = []
        for i, score in sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]:
            c = chunks[i]
            results.append({
                "chunk_id": c["chunk_id"], "text": c["text"],
                "filename": c["filename"], "page": c["page"],
                "rrf_score": round(score, 5),
                "bm25_rank": bm25_rank.get(i),
                "dense_rank": dense_rank.get(i),
                "dense_score": round(dense_score[i], 4) if i in dense_score else None,
            })
        return results
