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
    "policy coverage benefits inclusions insured events treatment hospitalization",
    "exclusions limitations waiting periods limits sublimits deductibles copayments",
    "claim notification intimation documents process deadlines cashless reimbursement",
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
        "premium", "deductible", "copayment", "co-payment",
        "sublimit", "sub-limit", "limit", "limits", "maximum", "sum insured",
    }),
    ("Coverage and benefits", {
        "coverage", "covered", "benefit", "benefits", "treatment",
        "hospital", "hospitalization", "inpatient", "medical", "surgery",
    }),
)
SUMMARY_TOPIC_ORDER = (
    "Coverage and benefits",
    "Costs and limits",
    "Exclusions and waiting periods",
    "Claims and next steps",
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
                lowered = sentence.casefold()
                if any(term in lowered for term in (
                    "proposal form", "nominee", "appointee", "cheque", "check(s)",
                    "witness whereof", "authorized signatory", "authorised signatory",
                    "entered by", "approved by", "details relating to the insured person",
                    "company shall not be liable under the policy",
                )):
                    continue
                matches = [
                    (sentence_match_score(sentence, terms), topic)
                    for topic, terms in SUMMARY_TOPICS
                ]
                score, topic = max(matches, key=lambda match: match[0])
                if not score:
                    continue
                # Prefer informative clauses over generic headings and declarations.
                if len(sentence.split()) < 4 or sentence.isupper():
                    continue
                current = selected.get(topic)
                candidate = (score, -chunk_index, chunk, sentence)
                if current is None or candidate[:2] > current[:2]:
                    selected[topic] = candidate

        selected_topics = [
            topic for topic in SUMMARY_TOPIC_ORDER if topic in selected
        ][:3]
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
