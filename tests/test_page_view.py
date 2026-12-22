from pathlib import Path
from unittest.mock import Mock

from streamlit.testing.v1 import AppTest

from app.ui.reading import explain_page, formatted_page, report_html
from rag.models import Chunk, Page, PolicyDocument

ROOT = Path(__file__).resolve().parents[1]


def test_formatted_schedule_fields_and_literal_highlight():
    body = formatted_page("POLICY SCHEDULE\nPolicy No.: 012 Previous Policy No: 011\n"
                          "Name: <img src=x>\nBasic Floater Sum Insured : Rs. 5,00,000/-", "5,00,000")
    assert body.count('class="pl-field"') == 4
    assert "pl-section" in body and "<mark>5,00,000</mark>" in body
    assert "<img" not in body and "&lt;img" in body
    assert "This benefit is subject to limits." in formatted_page("This benefit is\nsubject to limits.")


def test_readable_report_escapes_untrusted_values():
    body = report_html("Your answer", [("Page 2", "₹50 <script>bad()</script>")])
    assert "₹50" in body and "Page 2" in body and "<script>" not in body
    assert "default-src 'none'" in body


def test_only_selected_policy_and_page_are_sent_and_unverified_amount_rejected():
    text = "Room rent is limited to 1% per day."
    doc = PolicyDocument("a", "test.pdf", chunks=[
        Chunk("x", "a", "other page", 1, "", "test.pdf"),
        Chunk("y", "b", "other policy", 2, "", "second.pdf"),
        Chunk("z", "a", text, 2, "", "test.pdf")])
    client = Mock()
    client.complete_json.return_value = {"items": [
        {"statement": s, "citations": [{"id": "E1", "quote": text}]}
        for s in (text, "Room rent is limited to 9% per day.")]}
    result = explain_page(doc, 2, client)
    prompt = client.complete_json.call_args.args[1]
    assert "other page" not in prompt and "other policy" not in prompt and text in prompt
    assert result["warnings"] and [f["statement"] for f in result["facts"]] == [text]


def test_verification_messages_are_combined_and_json_panel_removed():
    app = AppTest.from_file(str(ROOT / "app/ui/streamlit_app.py"), default_timeout=20)
    app.session_state["policy"] = PolicyDocument("a", "demo.pdf", [Page(1, "Bonus: Rs. 0/-")])
    app.session_state["results"] = {"summary": {"warnings": [
        "A statement lacked a complete, matching quotation.",
        "A number, currency, unit or payment frequency could not be verified."], "sources": []}}
    app.run()
    assert not app.exception and not app.warning
    assert sum("left out" in node.value for node in app.caption) == 1
    assert not any("Technical" in x.label for x in app.expander)
    assert any("Download readable report" == x.label for x in app.get("download_button"))
