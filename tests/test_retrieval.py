"""HybridRetriever.retrieve：注入假编码器，RRF 结果必须与手算一致。"""

import numpy as np
import pytest


class _FakeEncoder:
    """按文本查表给向量；查询与文档的余弦相似度由手算给定。"""

    def __init__(self, vectors):
        self._vectors = vectors

    def encode(self, texts, batch_size=32):
        return np.array([self._vectors[t] for t in texts], dtype=float)

    def cosine_similarity(self, q, docs):
        q = q / np.linalg.norm(q)
        docs = docs / np.linalg.norm(docs, axis=1, keepdims=True)
        return docs @ q


DOCS = ["alpha", "alpha gamma beta", "delta"]
VECS = {
    "alpha": [0.8, 0.6],           # 与查询余弦 0.8 → SBERT 第 2
    "alpha gamma beta": [0.5, 0.866],  # 余弦 0.5 → SBERT 第 3
    "delta": [1.0, 0.0],           # 余弦 1.0 → SBERT 第 1
    "alpha query": [1.0, 0.0],
}
# BM25：doc0 短且含 alpha → 第 1；doc1 长 → 第 2；doc2 无 alpha → 第 3
# RRF(k=60)：doc0 = 1/61+1/62 ≈ .0325225；doc2 = 1/63+1/61 ≈ .0322665；doc1 = 1/62+1/63 ≈ .0320020


def _retriever():
    from tools.retrieval import HybridRetriever

    r = HybridRetriever(sbert=_FakeEncoder(VECS))
    r.fit(DOCS, ["en"] * len(DOCS))
    return r


def test_retrieve_fuses_bm25_and_sbert_ranks_with_rrf():
    results = _retriever().retrieve({"en": "alpha query"}, top_k=3)

    assert [(idx, bm25_rank, sbert_rank) for idx, _, bm25_rank, sbert_rank in results] == [
        (0, 1, 2), (2, 3, 1), (1, 2, 3),
    ]
    scores = [rrf for _, rrf, _, _ in results]
    assert scores == pytest.approx([0.0325225, 0.0322665, 0.0320020], abs=1e-6)


def test_retrieve_respects_top_k():
    assert len(_retriever().retrieve({"en": "alpha query"}, top_k=1)) == 1


def test_retrieve_before_fit_raises():
    from tools.retrieval import HybridRetriever

    with pytest.raises(RuntimeError):
        HybridRetriever(sbert=_FakeEncoder(VECS)).retrieve({"en": "x"})


def test_pe_ranking_goes_through_retrieve_not_retriever_internals():
    """PE 的排序只能走 HybridRetriever.retrieve，不得复制 RRF 或伸手拿私有向量。"""
    import os

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "plan_execute", "sub_agents.py")
    with open(path, encoding="utf-8") as f:
        src = f.read()

    assert "retriever.retrieve(" in src
    for leaked in ("_sbert_doc_vecs", "retriever.bm25", "retriever.sbert", "RRF_K"):
        assert leaked not in src, leaked
