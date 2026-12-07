from __future__ import annotations

from .base import (
    evidence_confidence,
    evidence_sentences,
    extractive_result,
    limit_context,
    plain_language_sentence,
    query_terms,
    sentence_match_score,
)


class InsuranceAgent:
    def __init__(self, pipeline, llm=None):
        self.pipeline = pipeline

    def run(self, policy_id: str, query: str = "What does this policy say?") -> dict:
        chunks = self.pipeline.retrieve(policy_id, query, k=4, rerank=False)
        if not chunks:
            confidence = evidence_confidence(chunks, query=query)
            return extractive_result(
                chunks,
                answer="",
                empty="No relevant policy excerpts were found.",
                extras={"evidence_confidence": confidence},
            )
        chunks = limit_context(chunks, max_chunks=4, max_chars=5000)
        terms = query_terms(query)
        matches = [
            (sentence_match_score(sentence, terms), index, chunk, sentence)
            for index, chunk in enumerate(chunks)
            for sentence in evidence_sentences(chunk.text)
        ]
        best = max(matches, key=lambda match: (match[0], -match[1]), default=None)
        if best is None:
            answer = ""
            cited_chunks = []
            warning = "No readable policy sentence was found in the retrieved passages."
        else:
            score, _, cited_chunk, sentence = best
            answer = "The policy says:\n“" + plain_language_sentence(sentence) + "”"
            cited_chunks = [cited_chunk]
            warning = (
                "No direct keyword match was found; verify this passage against the question."
                if terms and score == 0
                else None
            )
        result = extractive_result(
            cited_chunks,
            answer=answer,
            empty="No readable policy sentence was found in the retrieved passages.",
            extras={"evidence_confidence": evidence_confidence(chunks, query=query)},
            retrieved=chunks,
        )
        if warning:
            result["warnings"] = [warning]
        confidence = evidence_confidence(chunks, query=query)
        if confidence["level"] == "low":
            result["warnings"] = [*result.get("warnings", []), "Evidence confidence is low. The complete policy should be checked before relying on this answer."]
        return result


PolicyAgent = InsuranceAgent
