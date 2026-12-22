from __future__ import annotations

from prompts.prompt import QA_SYSTEM, QA_TASK

from .base import evidence_call, limit_context, FactResponse, fact_result, llm_or_default


class InsuranceAgent:
    def __init__(self, pipeline, llm=None):
        self.pipeline = pipeline
        self.llm = llm_or_default(llm)

    def run(self, policy_id: str, query: str = "What does this policy say?") -> dict:
        chunks = limit_context(self.pipeline.retrieve(policy_id, query, k=6), max_chunks=6)
        if not chunks:
            return {"answer": "No relevant policy excerpts were found.", "sources": [], "retrieved_contexts": []}
        response = evidence_call(
            self.llm,
            FactResponse,
            QA_SYSTEM,
            QA_TASK, chunks, question=query,
        )
        return fact_result(response.items, chunks, empty="No supported answer could be produced from the retrieved excerpts.", retrieved=chunks)


PolicyAgent = InsuranceAgent
