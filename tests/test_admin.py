"""Corpus hot reload: guarded, atomic, and it keeps serving when the new corpus is bad."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.whatsapp import config, pipeline_singleton, server
from chatbot.rag.documents.documents import Document
from chatbot.rag.generator import ContextEchoGenerator
from chatbot.rag.pipeline import RAGPipeline


class _Emb:
    fingerprint = "test"

    def encode_documents(self, texts):
        return np.ones((len(texts), 4), dtype=np.float32)

    def encode_query(self, q):
        return np.ones(4, dtype=np.float32)


@pytest.fixture
def served(monkeypatch, tmp_path):
    old = RAGPipeline(
        [Document(text="old", source="a.json", id="a#1")],
        _Emb(),
        ContextEchoGenerator(),
    )
    monkeypatch.setattr(pipeline_singleton, "_current", old)
    monkeypatch.setattr(config, "ADMIN_TOKEN", "s3cret")
    monkeypatch.setattr(pipeline_singleton, "DEFAULT_STATIC_DIR", tmp_path)
    return old, tmp_path


def _write(dir_, n):
    (dir_ / "docs.txt").write_text(
        "\n\n".join(f"סעיף {i}: זכות מספר {i}" for i in range(n)), encoding="utf-8"
    )


def test_reload_swaps_the_corpus_and_reuses_the_embedder(served):
    old, d = served
    _write(d, 3)
    fresh = pipeline_singleton.reload_pipeline(d)
    assert fresh is not old and pipeline_singleton.get_pipeline() is fresh
    assert fresh.embedder is old.embedder and fresh.generator is old.generator
    assert len(fresh.documents) >= 1


def test_an_empty_corpus_keeps_the_old_one(served):
    old, d = served
    with pytest.raises(RuntimeError):
        pipeline_singleton.reload_pipeline(d)
    assert pipeline_singleton.get_pipeline() is old


def test_the_endpoint_is_404_without_a_token_and_403_with_a_wrong_one(
    served, monkeypatch
):
    client = TestClient(server.app)
    monkeypatch.setattr(config, "ADMIN_TOKEN", "")
    assert (
        client.post("/admin/reload-corpus", headers={"X-Admin-Token": "x"}).status_code
        == 404
    )
    monkeypatch.setattr(config, "ADMIN_TOKEN", "s3cret")
    assert client.post("/admin/reload-corpus").status_code == 403
    assert (
        client.post(
            "/admin/reload-corpus", headers={"X-Admin-Token": "nope"}
        ).status_code
        == 403
    )


def test_the_endpoint_reloads_and_reports(served):
    old, d = served
    _write(d, 4)
    res = TestClient(server.app).post(
        "/admin/reload-corpus", headers={"X-Admin-Token": "s3cret"}
    )
    assert (
        res.status_code == 200
        and res.json()["passages_before"] == 1
        and res.json()["passages_after"] >= 1
    )


def test_a_failed_reload_is_a_500_and_the_old_corpus_serves(served):
    old, d = served  # nothing written: empty dir
    res = TestClient(server.app).post(
        "/admin/reload-corpus", headers={"X-Admin-Token": "s3cret"}
    )
    assert res.status_code == 500 and pipeline_singleton.get_pipeline() is old
