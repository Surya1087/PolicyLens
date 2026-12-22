from pathlib import Path

from app.agents.reader import details, focused, related
from rag.loader import load_pdf_details
from rag.models import Page


def test_schedule_questions():
    items = list(details([Page(2, """Installment Facility Option:No Premium Payment Frequency :Annual Installment Amount Rs. : 0/-
Basic Floater Sum Insured : Rs. 5,00,000/-
Policy Type : FLOATER
Bonus : Rs. 0/-
Optional Cover (Deductible) : No Deductible : Rs. 0/-
Entered by STAFF123""")]))
    assert len(items) == 5
    for q, expected in [
        ("How often do I pay my premium?", "once a year"),
        ("What is my deductible?", "₹0"),
        ("What is my sum insured?", "₹5,00,000"),
        ("What type of policy is this?", "Family floater"),
    ]:
        answer, = focused(q, items)
        assert expected in answer.answer and answer.page == 2
    assert not focused("How much is my premium?", items)
    assert not focused("What is the room rent limit?", items)


def test_specific_wait_and_room_limit_on_sample():
    root = Path(__file__).resolve().parents[1]
    items = list(details(load_pdf_details(next((root / "data/insurance").glob("OptimaLite*"))).pages))
    for q in ("What is the waiting period for cataract surgery?", "Phacoemulsification with intraocular lens"):
        answer, = focused(q, items)
        assert answer.page == 11 and "2-year" in answer.answer and "hernia" not in answer.answer
    room, = focused("What is the room rent limit?", items)
    assert room.page == 9 and "1%" in room.answer
    assert not focused("What is the waiting period for diabetes?", items)
    assert not related("What is the waiting period for diabetes?", [{"page": 1, "text": "A waiting period applies to surgery."}])


def test_guidance_is_not_treated_as_a_verified_answer():
    from app.agents.reader import overview

    pages = [Page(3, "The deductible varies. See the schedule.\nStaff ID: ABC123")]
    items = list(details(pages))
    tip, = overview(items, pages)
    assert tip.page == 3 and tip.quote == "deductible"
    assert not focused("What is my deductible?", items)


def test_floater_explanation_and_supplement_are_grounded():
    from app.agents.reader import cited_detail, extra_details, reading_notes
    items = list(details([Page(2, "Basic Floater Sum Insured : Rs. 5,00,000/-\nBonus : Rs. 0/-")]))
    facts = [{"citations": [{"quote": "Basic Floater Sum Insured : Rs. 5,00,000"}]}]
    assert cited_detail(items[0], facts)
    assert list(extra_details(items, facts)) == [items[1]]
    notes = dict(reading_notes(focused("What is my sum insured?", items)))
    assert "₹2,00,000" in notes["Example only"] and "₹3,00,000" in notes["Example only"]
    assert "Bonus" not in str(notes)
    other = list(details([Page(3, "Basic Floater Sum Insured : Rs. 8,00,000/-")]))
    assert "₹4,80,000" in dict(reading_notes(other))["Example only"]
    assert not list(reading_notes(items + other))


def test_examples_stay_on_topic():
    from app.agents.reader import reading_notes
    items = list(details([Page(1, "Room rent: up to 1% of BSI per day\nWaiting period: 30 days")]))
    notes = dict(reading_notes(focused("What is the room rent limit?", items)))
    assert "₹5,000" in notes["Example only"]
    assert "waiting" not in str(notes)
    assert not list(reading_notes(focused("What is my sum insured?", items)))


def test_risk_scan_checks_later_pages_and_keeps_exceptions():
    from app.agents.reader import review
    clause = "Notify us within 48 hours unless emergency care prevents notice."
    pages = [Page(1, "Deductible: Rs. 0/-\nWaiting period: 24 months."),
             Page(14, clause.replace("48 hours", "\n48 hours").replace("unless", "\nunless") + "\nNo co-payment applies to this option.")]
    terms, prompts = review(list(details(pages)), pages)
    assert [t.topic for t in terms] == ["Waiting period"]
    assert prompts[0].page == 14 and prompts[0].quote == clause
    assert prompts[1].quote.startswith("No co-payment")
    assert review([], [Page(5, "Check page 5.")]) == ([], [])
