"""Small opt-in checks using only the bundled public Optima Lite brochure."""
import hashlib
import re
from pathlib import Path

from app.agents.insurance_agent import InsuranceAgent
from rag.models import PolicyLensError

SAMPLE = next((Path(__file__).resolve().parents[2] / "data/insurance").glob("OptimaLite*.pdf"), None)
CASES = {
    "Room rent": ("What is the daily room rent limit as a percentage of basic sum insured?",
                  9, r"room rent", r"(?<![\d.])1\s*%", "1% of basic sum insured per day"),
    "Cataract": ("How many years is the exclusion for cataract surgery?",
                 11, r"cataract", r"\b2[ -]+years?\b", "2 years"),
}


def run_check(index, policy_id, provider, topic):
    if not SAMPLE or hashlib.sha256(SAMPLE.read_bytes()).hexdigest() != policy_id:
        raise PolicyLensError("Select the built-in Optima Lite sample first.")
    question, page, subject, amount, expected = CASES[topic]
    result = InsuranceAgent(index, provider).run(policy_id, question)
    pages = {s["id"]: s["page"] for s in result["sources"]}
    for fact in result["facts"]:
        statement = fact["statement"]
        if not re.search(subject, statement, re.I) or not re.search(amount, statement, re.I):
            continue
        for ref in fact["citations"]:
            if (pages.get(ref["id"]) == page and re.search(subject, ref["quote"], re.I)
                    and re.search(amount, ref["quote"], re.I)):
                return True, expected, page, statement
    return False, expected, page, ""
