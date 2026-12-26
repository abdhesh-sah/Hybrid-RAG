import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import ingest, main
from app.retriever import HybridRetriever, tokenize


class FakeEmbedder:
    dead = False

    def encode(self, texts, **_):
        if self.dead:
            raise ConnectionError("ollama down")
        return np.full((len(texts), 4), 0.5, dtype="float32")


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "DATA_DIR", tmp_path)
    monkeypatch.setattr(ingest, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(ingest, "CHUNKS_PATH", tmp_path / "chunks.jsonl")
    fake, retriever = FakeEmbedder(), HybridRetriever()
    retriever._embedder = fake
    monkeypatch.setattr(main, "retriever", retriever)
    with TestClient(main.app, base_url="http://localhost") as client:
        yield client, fake


def upload(client, name, data, **kw):
    return client.post("/ingest", files=[("files", (name, data))], **kw)


def ask(client, question, **kw):
    return client.post("/query", json={"question": question, "generate": False, **kw})


def test_bad_reupload_keeps_original(env):
    client, _ = env
    upload(client, "a.txt", b"The spare key is in cabinet C9.")
    assert upload(client, "a.txt", b"   ").json()["errors"]
    assert (ingest.UPLOAD_DIR / "a.txt").read_bytes() == b"The spare key is in cabinet C9."


def test_query_and_upload_survive_embedder_outage(env):
    client, fake = env
    upload(client, "a.txt", b"Alarm E-4012 means suction pressure is low.")
    fake.dead = True
    r = ask(client, "alarm E-4012")
    assert r.status_code == 200 and r.json()["retrieved_chunks"]
    assert r.json()["dense_enabled"] is False
    r = upload(client, "b.txt", b"The diesel generator starts automatically.")
    assert r.status_code == 200
    assert ask(client, "diesel generator").json()["retrieved_chunks"]
    fake.dead = False
    ask(client, "diesel generator")
    main.retriever.rebuild()
    assert main.retriever.dense_enabled


def test_cross_origin_and_foreign_host_blocked(env):
    client, _ = env
    assert upload(client, "a.txt", b"hello world", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.get("/documents", headers={"Host": "evil.example"}).status_code == 400
    assert upload(client, "a.txt", b"hello world", headers={"Origin": "http://localhost"}).status_code == 200


def test_keyword_gate(env):
    client, _ = env
    upload(client, "a.txt", b"The diesel backup generator starts automatically.")
    assert not ask(client, "Which python library trains neural generator models?", mode="bm25").json()["retrieved_chunks"]
    assert ask(client, "diesel generator", mode="bm25").json()["retrieved_chunks"]


def test_devanagari_tokens():
    assert tokenize("विद्युत कटौती।") == ["विद्युत", "कटौती"]


def test_chunks_respect_size():
    chunks = ingest.chunk_text("This is a sentence. " * 100)
    assert len(chunks) > 1 and all(len(c) <= ingest.CHUNK_CHARS for c in chunks)


def test_rrf_scores_both_branches(env):
    client, _ = env
    upload(client, "a.txt", b"Alarm E-4012 means suction pressure is low.")
    top = ask(client, "alarm E-4012").json()["retrieved_chunks"][0]
    assert top["rrf_score"] == pytest.approx(2 / 61, abs=1e-4)
