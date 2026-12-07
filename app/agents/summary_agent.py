from __future__ import annotations

from .base import (
    evidence_sentences,
    extractive_result,
    limit_context,
    plain_language_sentence,
    sentence_match_score,
    unique_chunks,
)


SUMMARY_FACETS = (
    "policy coverage benefits inclusions insured events optional covers riders sum insured premium policy period",
    "exclusions limitations waiting periods limits sublimits deductibles copayments",
    "claim notification documents process deadlines renewal cancellation duties definitions",
)
SUMMARY_TOPICS = (
    ("Claims and next steps", {
        "claim", "intimation", "notify", "notification", "admission", "hospitalization",
        "cashless", "reimbursement", "preauthorization", "preauthorisation",
    }),
    ("Exclusions and waiting periods", {
        "excluded", "exclusion", "exclusions", "uncovered", "waiting", "pre-existing",
    }),
    ("Costs and limits", {
        "sum", "premium", "deductible", "copayment", "co-payment",
        "sublimit", "sub-limit", "limit", "limits", "maximum",
    }),
    ("Coverage and benefits", {
        "coverage", "covered", "benefit", "benefits", "insured", "treatment",
        "hospital", "hospitalization", "inpatient",
    }),
    ("Policy details", {
        "policy", "period", "renewal", "cancel", "cancellation", "effective",
    }),
)
SUMMARY_TOPIC_ORDER = (
    "Coverage and benefits",
    "Costs and limits",
    "Exclusions and waiting periods",
    "Claims and next steps",
    "Policy details",
)


class SummaryAgent:
    def __init__(self, pipeline, llm=None):
        self.pipeline = pipeline

    def run(self, policy_id: str, query: str = "Executive summary") -> dict:
        chunks = unique_chunks(
            chunk for facet in SUMMARY_FACETS for chunk in self.pipeline.retrieve(policy_id, facet, k=3, rerank=False)
        )
        chunks = limit_context(chunks, max_chunks=6, max_chars=9000)
        if not chunks:
            return extractive_result(
                chunks,
                answer="",
                empty="No policy excerpts were found for a scoped summary.",
                extras={"scope": "No excerpts reviewed."},
            )

        selected: dict[str, tuple[int, int, object, str]] = {}
        for chunk_index, chunk in enumerate(chunks):
            for sentence in evidence_sentences(chunk.text):
                matches = [
                    (sentence_match_score(sentence, terms), topic)
                    for topic, terms in SUMMARY_TOPICS
                ]
                score, topic = max(matches, key=lambda match: match[0])
                if not score:
                    continue
                current = selected.get(topic)
                candidate = (score, -chunk_index, chunk, sentence)
                if current is None or candidate[:2] > current[:2]:
                    selected[topic] = candidate

        selected_topics = [
            topic for topic in SUMMARY_TOPIC_ORDER if topic in selected
        ][:4]
        cited_chunks = unique_chunks(selected[topic][2] for topic in selected_topics)
        lines = []
        for topic in selected_topics:
            _, _, chunk, sentence = selected[topic]
            lines.extend((
                f"### {topic}",
                f"- {plain_language_sentence(sentence)} [{chunk.id}]",
            ))
        return extractive_result(
            cited_chunks,
            answer="\n".join(lines),
            empty="No concise, relevant policy passages were found for the summary.",
            extras={
                "scope": "Short overview from the most relevant retrieved passages; check the cited pages for full wording."
            },
            retrieved=chunks,
        )
