"""Interactive mode keeps evidence available when hosted generation is unavailable."""
from __future__ import annotations

import hashlib
import json
import re

from config.constants import AMBIGUITY_PHRASES

from llm import GroqClient
from llm.backup import GenerationClient
from rag.models import PolicyLensError
from .base import chunk_dict, facet_context
from .risk_agent import RiskAgent, _configured_patterns, _scan_candidates
from .router import Router
from .summary_agent import SUMMARY_FACETS


def _passages(pipeline, route, policy_id, query="", policy_id_b=None):
    note = "Search results only. Check the full passage and any exceptions on the source page."
    if route == "Ask Question":
        chunks = pipeline.retrieve(policy_id, query, k=6)
    elif route == "Executive Summary":
        chunks = facet_context(pipeline, policy_id, SUMMARY_FACETS)
        note = "Selected policy passages. This is a reading list, not a full summary."
    elif route == "Compare Policies":
        if not policy_id_b or policy_id == policy_id_b:
            raise PolicyLensError("Choose two different policy documents.")
        groups = [facet_context(pipeline, pid, SUMMARY_FACETS, k=3, count=5, chars=7000)
                  for pid in (policy_id, policy_id_b)]
        if not all(groups):
            raise PolicyLensError("Both policies need readable passages.")
        chunks = groups[0] + groups[1]
        note = "Review the passages from A and B. Differences have not been verified."
    elif route == "Risk Analysis":
        policy = pipeline.get_policy(policy_id)
        patterns = _configured_patterns() + [(term, re.escape(term)) for term in AMBIGUITY_PHRASES]
        matches = _scan_candidates(policy.chunks, patterns)
        ids = {item["chunk_id"] for item in matches}
        chunks = [c for c in policy.chunks if c.id in ids][:12]
        note = (f"Found {len(matches)} phrase matches in {len(ids)} passages. "
                f"Showing {len(chunks)} passages. Matches are review prompts, not confirmed risks.")
    else:
        raise PolicyLensError("Unsupported analysis.")
    sources = [chunk_dict(c) for c in chunks]
    if policy_id_b:
        for source in sources:
            source["label"] = "A" if source["policy_id"] == policy_id else "B"
    return {"answer": note, "sources": sources, "retrieved_contexts": sources, "mode": "passages"}


def analyze_request(pipeline, route, *, generate, cache, client=None, backup=None, **kwargs):
    """Use only the calling session's bounded cache. Never cache a failed generation."""
    if not generate:
        backup = None
    identity = dict(kwargs)
    identity["backup_model"] = backup.model if backup is not None else None
    if "bill_source" in identity:
        identity["bill_source"] = hashlib.sha256(identity["bill_source"]).hexdigest()
    key = hashlib.sha256(json.dumps([route, generate, identity], sort_keys=True).encode()).hexdigest()
    if key in cache:
        return {**cache[key], "cached": True}
    provider = GenerationClient(client or GroqClient(max_retries=0), backup)
    failed = False
    if route == "Claim Check":
        from .claim_agent import ClaimAgent
        result = ClaimAgent(pipeline, provider).run(
            **kwargs, local_bill=True, evidence_only=not generate)
        failed = generate and result.get("mode") == "passages"
    elif route == "Risk Analysis" and generate:
        result = _passages(pipeline, route, **kwargs)
        try:
            baseline = RiskAgent(pipeline, provider).baseline(**kwargs)
            result["answer"] = baseline["answer"] + "\n\nLocal scan — " + result["answer"]
            result["mode"] = "analysis"
            result["facts"] = baseline.get("facts", [])
            result["sources"] = list({c["id"]: c for c in baseline["sources"] + result["sources"]}.values())
            result["warnings"] = baseline.get("warnings", [])
            result["retrieved_contexts"] = baseline["retrieved_contexts"] + result["retrieved_contexts"]
        except PolicyLensError:
            failed = True
    elif not generate:
        result = _passages(pipeline, route, **kwargs)
    else:
        try:
            result = Router(pipeline, provider).run(route, **kwargs)
        except PolicyLensError:
            result = _passages(pipeline, route, **kwargs)
            failed = True
    if provider.used and not failed:
        result["provider"] = provider.used
    if failed:
        result.setdefault("warnings", []).append("AI explanation unavailable. Showing source passages. Retry later.")
    elif result.get("sources") and not result.get("warnings"):
        if len(cache) >= 12:
            cache.pop(next(iter(cache)))
        cache[key] = result
    return result
