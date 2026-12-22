import pytest

from evaluation.compare_retrieval import summarize
from rag.hybrid import BM25, fuse, tokens
from rag.models import Chunk, PolicyDocument, PolicyLensError
from rag.rag_pipeline import RAGPipeline


def chunk(key, text, policy="a"):
    return Chunk(key, policy, text, 2, "Terms", "policy.pdf")


def test_numeric_formats_and_empty_results():
    assert tokens("₹1,20,000 / 5.5% / 4.2") == ["120000", "5.5%", "4.2"]
    entry = chunk("limit", "Limit of INR 1,20,000")
    index = BM25("a", [entry])
    assert index.search("120000", 3) == [entry]
    assert not index.search("unrelated", 2)
    assert not BM25("a", []).search("test", 1)


def test_rank_fusion_deduplicates_and_preserves_dense_fallback():
    a, b = chunk("1", "first"), chunk("2", "second")
    assert fuse([a, b], [b], 3) == [b, a]
    assert fuse([a, b], [], 1) == [a]


def test_keyword_only_candidate_can_enter_top_six():
    dense = [chunk(str(i), "ordinary") for i in range(12)]
    rare = chunk("rare", "arthroplasty")
    assert rare in fuse(dense, [rare], 6)


class Store:
    reads = 0
    searches = 0

    def get_policy(self, policy_id):
        self.reads += 1
        return PolicyDocument(policy_id, "policy.pdf", chunks=[
            chunk(policy_id, "kidney dialysis", policy_id)])

    def retrieve(self, policy_id, query, k):
        self.searches += 1
        return []


def test_keyword_mode_is_scoped_cached_and_uses_synonyms():
    store = Store()
    p = RAGPipeline(vector_store=store)
    for key in ["a", "b", "a", "c", "b"]:
        hits = p.retrieve(key, "renal", mode="bm25")
        assert not hits
        assert p.retrieve(key, "hemodialysis", mode="bm25")[0].policy_id == key
    assert store.reads == 4
    assert store.searches == 0


def test_reject_cross_policy_and_invalid_inputs():
    with pytest.raises(PolicyLensError):
        BM25("a", [chunk("1", "dental", "b")])
    p = RAGPipeline(vector_store=Store())
    with pytest.raises(PolicyLensError):
        p.retrieve("a", "   ")
    with pytest.raises(ValueError):
        p.retrieve("a", "question", mode="typo")
    assert p.retrieve("a", "test", 0) == []


def test_benchmark_counts_misses_but_excludes_unlabelled_cases():
    rows = [dict(kind="claim", mode="hybrid", rank=r, recall=v)
            for r, v in [(2, 1), (None, 0), (None, None)]]
    assert summarize(rows) == [dict(kind="claim", mode="hybrid", scored=2,
                                    total=3, top1=0, mrr6=.25, recall6=.5)]


def test_fusion_preserves_each_lead_when_consensus_crowds_it_out():
    common = [chunk(str(i), "shared") for i in range(10)]
    semantic, exact = chunk("s", "semantic"), chunk("e", "exact")
    hits = fuse([semantic] + common, [exact] + common, 6)
    assert len(hits) == 6 and semantic in hits and exact in hits
    assert fuse([semantic] + common, [exact] + common, 1) == [common[0]]
