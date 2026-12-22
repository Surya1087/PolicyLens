from pathlib import Path

import pytest

from app.agents.interactive import analyze_request
from rag.models import Chunk, PolicyDocument, PolicyLensError

BILL = (Path(__file__).parents[1] / "data/synthetic_bills/health_cataract.pdf").read_bytes()


class Pipeline:
    def retrieve(self, policy_id, query, k):
        return [Chunk(policy_id, policy_id, "Waiting period is 24 months.", 1, "Terms", "file.pdf")]

    def get_policy(self, policy_id):
        return PolicyDocument(policy_id, "file.pdf", chunks=self.retrieve(policy_id, "", 1))


class Client:
    calls = 0

    def complete_json(self, system, user, schema):
        self.calls += 1
        if "BILL_FIELDS" in user:
            assert "Phacoemulsification" in user
            assert "Fictional Vision Clinic" not in user and "48000" not in user
            return {"selections": []}
        return {"items": [{"statement": "Waiting period is 24 months.",
                           "citations": [{"id": "a", "quote": "24 months"}]}]}


@pytest.mark.parametrize("route,args", [
    ("Executive Summary", {}), ("Ask Question", {"query": "waiting?"}),
    ("Risk Analysis", {}), ("Claim Check", {"bill_source": BILL}),
    ("Compare Policies", {"policy_id_b": "b"}),
])
def test_no_key_routes(route, args):
    client = Client()
    result = analyze_request(Pipeline(), route, generate=False, cache={}, policy_id="a", client=client, **args)
    assert result["mode"] == "passages" and result["sources"]
    assert client.calls == 0


def test_one_call_for_bill():
    client = Client()
    result = analyze_request(Pipeline(), "Claim Check", generate=True, cache={}, policy_id="a",
                             client=client, bill_source=BILL)
    assert client.calls == 1 and result["claim_status"] == "not_assessed"


def test_session_cache_and_limit_recovery():
    class Limited:
        def complete_json(self, *args):
            raise PolicyLensError("Groq rate limit reached")

    args = dict(generate=True, cache={}, policy_id="a", query="waiting?")
    result = analyze_request(Pipeline(), "Ask Question", client=Limited(), **args)
    assert result["warnings"] and not args["cache"]
    client = Client()
    for _ in range(2):
        result = analyze_request(Pipeline(), "Ask Question", client=client, **args)
    assert result["cached"] and client.calls == 1
    analyze_request(Pipeline(), "Ask Question", client=client, **{**args, "query": "other"})
    assert client.calls == 2


@pytest.mark.parametrize("statement,quote", [
    ("Dental treatment is covered.", "Dental treatment is excluded."),
    ("Waiting period is 12 months.", "Waiting period is 24 months."),
])
def test_reject_obvious_conflicts(statement, quote):
    from app.agents.base import Fact, validate_facts

    item = Fact(statement=statement, citations=[{"id": "x", "quote": quote}])
    assert not validate_facts([item], [Chunk("x", "a", quote, 1, "Terms", "file.pdf")])[0]


def test_risk_scan_budget():
    client = Client()
    result = analyze_request(Pipeline(), "Risk Analysis", generate=True, cache={}, policy_id="a", client=client)
    assert "Local scan" in result["answer"]
    assert client.calls == 1
