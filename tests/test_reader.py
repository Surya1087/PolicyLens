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
