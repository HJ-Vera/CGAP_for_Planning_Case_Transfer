"""SBERT 编码器：按配置名解析本地路径，进程内只加载一次。"""

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _fresh_model_cache():
    from tools import retrieval

    retrieval._MODEL_CACHE.clear()
    yield
    retrieval._MODEL_CACHE.clear()


class _FakeEncoder:
    def encode(self, texts, batch_size=32, **_kw):
        return np.zeros((len(texts), 2))

    def cosine_similarity(self, q, docs):
        return np.zeros(len(docs))


def test_model_is_loaded_once_per_process(monkeypatch):
    import tools.retrieval as r

    loads = []

    def fake_load(path):
        loads.append(path)
        return _FakeEncoder()

    monkeypatch.setattr(r, "_load_sentence_transformer", fake_load)

    r.HybridRetriever()
    r.HybridRetriever()
    r.HybridRetriever()

    assert len(loads) == 1


def test_local_models_dir_is_preferred_when_it_exists(tmp_path):
    import tools.retrieval as r

    (tmp_path / "paraphrase-multilingual-MiniLM-L12-v2").mkdir()

    assert r._resolve_model_path("paraphrase-multilingual-MiniLM-L12-v2", models_dir=tmp_path) == \
        str(tmp_path / "paraphrase-multilingual-MiniLM-L12-v2")
    assert r._resolve_model_path("some-other-model", models_dir=tmp_path) == "some-other-model"


def test_loader_receives_the_resolved_local_path(monkeypatch, tmp_path):
    import tools.retrieval as r

    monkeypatch.setattr(r, "_MODELS_DIR", str(tmp_path))
    (tmp_path / r.SBERT_MODEL_NAME).mkdir()
    loads = []

    def fake_load(path):
        loads.append(path)
        return _FakeEncoder()

    monkeypatch.setattr(r, "_load_sentence_transformer", fake_load)
    r.HybridRetriever().fit(["a", "b"], ["en", "en"])

    assert loads == [str(tmp_path / r.SBERT_MODEL_NAME)]
