"""Paired positive and negative examples, independent of provider availability."""
import pytest

from app.agents.base import Fact, fact_result
from rag.models import Chunk


def check(statement, quote, source=None):
    chunk = Chunk("c", "p", source or quote, 3, "Limits", "policy.pdf")
    fact = Fact(statement=statement, citations=[{"id": "c", "quote": quote}])
    return fact_result([fact], [chunk], empty="Insufficient evidence")


@pytest.mark.parametrize("statement,quote,source", [
    ("Wait 24 days.", "Wait 24 months.", None),
    ("Wait 2 months.", "Wait 2 years.", None),
    ("Limit is USD 500.", "Limit is INR 500.", None),
    ("Copay is 20%.", "Fee is ₹20.", None),
    ("Limit is ₹500.", "₹500", "Limit is ₹5000."),
    ("Limit is INR 500.", "500", "Limit is USD 500."),
    ("Limit is ₹5 lakh.", "Limit is ₹5 crore.", None),
    ("Room rent is ₹5000 per day.", "Room rent is ₹5000 per year.", None),
    ("No waiting period applies.", "A waiting period applies.", None),
    ("A deductible applies.", "No deductible applies.", None),
    ("Dental treatment is covered.", "covered", "Dental treatment is not covered."),
    ("Dental treatment is covered.", "Dental treatment is covered", "Dental treatment is covered only after 2 years."),
    ("Dental treatment is covered.", "Vision treatment is covered.", None),
    ("Dental treatment is covered.", "Dental treatment may be covered.", None),
    ("Dental treatment is excluded.", "Dental treatment is not excluded.", None),
    ("Your claim is approved.", "Your claim is approved.", None),
    ("The insurer will reimburse you.", "The insurer will reimburse you.", None),
    ("Your claim will be denied.", "The policy contains exclusions.", None),
    ("24 months", "24 months", "124 months"),
])
def test_reject(statement, quote, source):
    assert check(statement, quote, source)["answer"] == "Insufficient evidence"


@pytest.mark.parametrize("statement,quote", [
    ("Wait 24 months.", "Waiting period: 24 months."),
    ("Limit is ₹1,00,000.", "Limit is INR 100000.00"),
    ("A 10% copay applies.", "Copay: 10 percent"),
    ("Room rent is Rs. 5,000 per day.", "Room rent is INR 5000 per day."),
    ("Dental treatment is not covered.", "Dental treatment is excluded."),
    ("No waiting period applies.", "There is no waiting period."),
    ("Dental treatment is covered after 24 months.", "Dental treatment is covered after 24 months."),
])
def test_accept(statement, quote):
    assert check(statement, quote)["sources"]


def test_exact_quotes_are_scored_separately_from_source_chunks():
    from evaluation.evaluator import _quoted_evidence
    from evaluation.metrics import citation_scores

    result = check("A deductible applies.", "A deductible applies.", "A deductible applies. Covered after 2 years.")
    quotes = _quoted_evidence(result)
    assert quotes == [{"page": 3, "text": "A deductible applies."}]
    assert citation_scores(quotes, [{"page": 3, "anchor": "Covered after 2 years"}])["citation_recall"] == 0


@pytest.mark.parametrize("statement,quote", [
    ("Up to ₹500", "At least ₹500"),
    ("Before 24 months", "After 24 months"),
    ("Maximum 7 days", "Minimum 7 days"),
])
def test_reversed_limits(statement, quote):
    assert check(statement, quote)["evidence_status"] == "insufficient"


def test_unrelated_clauses_and_verdicts():
    from app.agents.grounding import clause_supported

    for quote in ("Waiting period: 2 years", "Your claim is approved for INR 4000"):
        assert not clause_supported("cost_limit", quote, quote)
    assert clause_supported("cost_limit", "Limit is ₹500.", "Limit is ₹500.")
    assert not clause_supported("network_requirement", "network hospital", "non-network hospital")


def test_partial_result_does_not_export_rejected_facts():
    source = Chunk("c", "p", "Wait 24 months.", 3, "", "policy.pdf")
    facts = [Fact(statement=f"Wait 24 {unit}.", citations=[{"id": "c", "quote": source.text}])
             for unit in ("days", "months")]
    result = fact_result(facts, [source], empty="None")
    assert result["evidence_status"] == "partial"
    assert [f["statement"] for f in result["facts"]] == ["Wait 24 months."]


def test_comparison_keeps_amounts_with_the_right_policy():
    from app.agents.grounding import comparison_supported

    evidence = {"A": ["Limit INR 500."], "B": ["Limit INR 700."]}
    assert comparison_supported("Policy A: ₹500. Policy B: ₹700.", evidence)
    assert not comparison_supported("Policy A: ₹700. Policy B: ₹500.", evidence)
    assert not comparison_supported("The limits are ₹500 and ₹700.", evidence)


def test_ui_can_read_grounded_facts():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    from rag.models import Page, PolicyDocument

    quote = "Wait 24 months."
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app/ui/streamlit_app.py"))
    app.session_state["policy"] = PolicyDocument("p", "sample.pdf", [Page(1, quote)])
    app.session_state["results"] = {"summary": check(quote, quote)}
    app.run(timeout=20)
    assert not app.exception
    assert any("policy.pdf · Page 3" in node.value and quote in node.value for node in app.text)
