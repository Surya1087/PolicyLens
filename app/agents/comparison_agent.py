from __future__ import annotations

from rag.models import PolicyLensError
from prompts.prompt import COMPARISON_SYSTEM, COMPARISON_TASK

from .base import evidence_call, FactResponse, fact_result, facet_context, llm_or_default
from .grounding import comparison_supported
from .summary_agent import SUMMARY_FACETS


class ComparisonAgent:
    def __init__(self, pipeline, llm=None):
        self.pipeline = pipeline
        self.llm = llm_or_default(llm)

    def run(self, policy_id: str, policy_id_b: str, query: str = "Compare these policies") -> dict:
        if policy_id == policy_id_b:
            raise PolicyLensError("Choose two different policy documents.")
        chunks_a = facet_context(self.pipeline, policy_id, SUMMARY_FACETS, k=3, count=5, chars=7000)
        chunks_b = facet_context(self.pipeline, policy_id_b, SUMMARY_FACETS, k=3, count=5, chars=7000)
        chunks = chunks_a + chunks_b
        if not chunks_a or not chunks_b:
            return {"answer": "Both policies need relevant excerpts before they can be compared.", "sources": [], "retrieved_contexts": [], "policy_ids": [policy_id, policy_id_b]}
        labels = {c.id: "A" for c in chunks_a} | {c.id: "B" for c in chunks_b}
        response = evidence_call(
            self.llm,
            FactResponse,
            COMPARISON_SYSTEM,
            COMPARISON_TASK + " Request: " + query, chunks, labels=labels,
        )
        supported = []
        for item in response.items:
            quotes = {label: [c.quote for c in item.citations if labels.get(c.id) == label]
                      for label in ("A", "B")}
            if comparison_supported(item.statement, quotes):
                supported.append(item)
        result = fact_result(
            supported, chunks, empty="No supported comparison could be produced.",
            retrieved=chunks,
            extras={"policy_ids": [policy_id, policy_id_b], "scope": "Comparison is limited to retrieved excerpts and is not a recommendation."},
        )
        if len(supported) != len(response.items):
            result.setdefault("warnings", []).append("A comparison lacked support from the correct policies.")
            if result["facts"]:
                result["evidence_status"] = "partial"
        return result
