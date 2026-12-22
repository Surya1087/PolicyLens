import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from rag import Chunk, PolicyDocument, PolicyLensError, RAGPipeline
from rag.hosted import MiniLM, SessionStore

ROOT = Path(__file__).resolve().parents[1]


class Encoder:
    def embed_documents(self, texts):
        return [[1., 0.] if text == "first" else [0., 1.] for text in texts]

    def embed_query(self, query):
        return self.embed_documents([query])[0]


def test_sessions_do_not_share_documents_or_leave_old_keywords(tmp_path):
    model = Encoder()
    store = SessionStore(model)
    other = SessionStore(model)
    pipeline = RAGPipeline(tmp_path / "unused", embeddings=model, vector_store=store)
    for key in ("a", "b"):
        chunks = [Chunk(key + word, key, word, 1, "", "example.pdf") for word in ("first", "second")]
        store.index(PolicyDocument(key, "example.pdf", chunks=chunks))
        assert pipeline.retrieve(key, "second", 1)[0] == chunks[1]
        with pytest.raises(PolicyLensError):
            other.retrieve(key, "second", 1)
    pipeline.retain_policies({"b"})
    for mode in ("dense", "bm25"):
        with pytest.raises(PolicyLensError):
            pipeline.retrieve("a", "second", mode=mode)
    assert pipeline.retrieve("b", "first")[0].text == "first"
    assert not (tmp_path / "unused").exists()


def test_cloud_starts_locked(monkeypatch):
    monkeypatch.delenv("POLICYLENS_PRIVATE_READY", raising=False)
    app = AppTest.from_file(str(ROOT / "cloud/private_ui.py")).run()
    assert not app.exception and not app.button and "locked" in app.info[0].value
    monkeypatch.setenv("POLICYLENS_PRIVATE_READY", "yes")
    app.run(timeout=20)
    assert not app.exception and app.title[0].value == "PolicyLens"
    assert "pipeline" not in app.session_state


@pytest.mark.skipif(not os.getenv("POLICYLENS_TEST_ONNX_DIR"), reason="requires MiniLM ONNX assets")
def test_hosted_model_matches_local_encoder():
    import numpy as np
    from rag.embeddings import SentenceTransformerEmbeddings

    hosted = MiniLM(os.environ["POLICYLENS_TEST_ONNX_DIR"])
    local = SentenceTransformerEmbeddings(os.environ["POLICYLENS_TEST_ONNX_DIR"])
    texts = ["Cataract", "Waiting periods and exclusions", "room rent", "policy", "co-payment"]
    assert hosted.token_budget().count(texts[0]) == local.token_budget().count(texts[0])
    np.testing.assert_allclose(hosted.embed_documents(texts), local.embed_documents(texts), atol=1e-5)
