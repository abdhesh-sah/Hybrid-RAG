"""Document ingestion: extract text per page, chunk within each page, persist to chunks.jsonl."""
import json
import re
import sys
from pathlib import Path

import pymupdf  # PyMuPDF

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"

CHUNK_CHARS = 450  # roughly 110 tokens
OVERLAP_CHARS = 60
SUPPORTED = {".pdf", ".txt", ".md"}
_SENTENCE_BOUNDARY_RE = re.compile(r"[.!?](?=\s)")
_ABBREVIATION_END_RE = re.compile(r"(?:\b(?:e\.g|i\.e|p)\.)$", re.IGNORECASE)


def read_pages(path: Path):
    """Yield (page_number, text) for each non-empty page."""
    if not path.exists():
        raise ValueError(f"Input file does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Input path is not a file: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"Unsupported file type '{suffix or '(no extension)'}': {path}")
    if suffix == ".pdf":
        with pymupdf.open(path) as doc:
            for i in range(doc.page_count):
                page = doc.load_page(i)
                raw_text = page.get_text("text")
                if isinstance(raw_text, str):
                    text = normalize_page_text(raw_text, suffix).strip()
                    if text:
                        yield i + 1, text
    elif suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if text:
            yield 1, text
            
            
_PIPE_ROW_RE = re.compile(r"\s*\|\s*")
_TRAILING_SLIDE_NO_RE = re.compile(r"(?:\r?\n)+\s*\d{1,3}\s*$")


def normalize_page_text(text: str, suffix: str) -> str:
    cleaned = text.strip()
    if suffix == ".pdf":
        cleaned = _TRAILING_SLIDE_NO_RE.sub("", cleaned)
        lines = []
        for line in cleaned.splitlines():
            parts = [p.strip() for p in _PIPE_ROW_RE.split(line) if p.strip()]
            lines.append(" : ".join(parts) if len(parts) > 1 else line.strip())
        cleaned = "\n".join(line for line in lines if line)
    return cleaned


def chunk_text(text: str, size: int=CHUNK_CHARS, overlap: int=OVERLAP_CHARS):
    text = " ".join(text.split())
    if len(text) <= size:
        return [text] if text else []

    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # prefer breaking at a sentence boundary in the back half of the window
            boundaries = (
                match.start()
                for match in _SENTENCE_BOUNDARY_RE.finditer(text, start + size // 2, end)
                if not _ABBREVIATION_END_RE.search(text[start:match.start() + 1])
            )
            cut = max(boundaries, default=-1)
            if cut != -1:
                end = cut + 1
            else:
                word_cut = text.rfind(" ", start + size // 2, end)
                if word_cut > start:
                    end = word_cut
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        next_start = max(end - overlap, start + 1)
        while next_start < end and next_start > 0 and not text[next_start - 1].isspace():
            next_start += 1
        start = max(next_start, start + 1)
    return chunks


def ingest_file(path: Path):
    """Chunk one file. Chunks never cross page boundaries, so page citations stay correct."""
    records = []
    for page_no, page_text in read_pages(path):
        for n, chunk in enumerate(chunk_text(page_text)):
            records.append({
                "chunk_id": f"{path.name}::p{page_no}::{n}",
                "char_len": len(chunk),
                "text": chunk,
                "filename": path.name,
                "page": page_no,
            })
    if not records:
        print(f"WARNING: no text extracted from {path.name} (scanned PDF? needs OCR)", file=sys.stderr)
    return records


def load_chunks():
    if not CHUNKS_PATH.exists():
        return []
    with CHUNKS_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_chunks(chunks):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CHUNKS_PATH.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    tmp.replace(CHUNKS_PATH)


def save_chunks(new_records, filename: str):
    """Replace any existing chunks for this file (re-uploads don't duplicate), then write all."""
    kept = [c for c in load_chunks() if c["filename"] != filename]
    all_chunks = kept + new_records
    _write_chunks(all_chunks)
    return len(all_chunks)


def delete_file(filename: str):
    kept = [c for c in load_chunks() if c["filename"] != filename]
    _write_chunks(kept)
    return len(kept)


def list_documents():
    docs = {}
    for c in load_chunks():
        d = docs.setdefault(c["filename"], {"filename": c["filename"], "chunks": 0, "pages": set()})
        d["chunks"] += 1
        d["pages"].add(c["page"])
    return [{"filename": d["filename"], "chunks": d["chunks"], "pages": len(d["pages"])}
            for d in sorted(docs.values(), key=lambda x: x["filename"])]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python -m app.ingest <file> [<file> ...]")
    failed = False
    for arg in sys.argv[1:]:
        p = Path(arg)
        try:
            recs = ingest_file(p)
            total = save_chunks(recs, p.name)
            print(f"{p.name}: {len(recs)} chunks (index total: {total})")
            for r in recs[:2]:
                print(f"  [{r['chunk_id']}] {r['text'][:120]}...")
        except Exception as e:
            failed = True
            print(f"ERROR: could not ingest {p}: {e}", file=sys.stderr)
    if failed:
        sys.exit(1)
