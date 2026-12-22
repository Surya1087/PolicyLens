"""Compare retrieval modes on the same policy index without any hosted LLM."""
import json
from dataclasses import asdict
from statistics import mean

from rag.rag_pipeline import RAGPipeline, claim_retrieval_query
from .metrics import anchor_hits
from .test_cases import ROOT, load_agent_cases, load_claim_cases


def compare(pipeline):
    policies = {}
    rows = []
    cases = load_claim_cases() + [c for c in load_agent_cases() if c["kind"] == "qa"]
    for case in cases:
        filename = case["policy_file"]
        if filename not in policies:
            policies[filename] = pipeline.ingest(ROOT / "data/insurance" / filename).policy_id
        query = (claim_retrieval_query(case["expected_bill_fields"])
                 if case["kind"] == "claim" else case["query"])
        for mode in ("dense", "bm25", "hybrid"):
            chunks = pipeline.retrieve(policies[filename], query, k=6, mode=mode)
            hits = set()
            rank = None
            for position, chunk in enumerate(chunks, 1):
                hits.update(anchor_hits([asdict(chunk)], case["anchors"]))
                if hits and rank is None:
                    rank = position
            count = len(case["anchors"])
            rows.append(dict(case=case["id"], kind=case["kind"], mode=mode,
                             rank=rank, recall=len(hits) / count if count else None))
    return rows


def summarize(rows):
    summaries = []
    for kind, mode in sorted({(row["kind"], row["mode"]) for row in rows}):
        group = [r for r in rows if (r["kind"], r["mode"]) == (kind, mode)]
        scored = [r for r in group if r["recall"] is not None]
        if scored:
            summaries.append(dict(kind=kind, mode=mode, scored=len(scored), total=len(group),
                                  top1=sum(r["rank"] == 1 for r in scored),
                                  mrr6=mean(1 / r["rank"] if r["rank"] else 0 for r in scored),
                                  recall6=mean(r["recall"] for r in scored)))
    return summaries


if __name__ == "__main__":
    rows = compare(RAGPipeline())
    print(json.dumps({"summary": summarize(rows), "cases": rows}, indent=2))
