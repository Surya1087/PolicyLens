"""Run from the project root: streamlit run app/ui/streamlit_app.py."""
from __future__ import annotations

from base64 import b64encode
import hashlib
import json
import re
from html import escape
import sys
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.agents.interactive import analyze_request
from config.settings import get_settings
from llm.backup import GeminiClient
from rag.models import PolicyLensError
from rag.rag_pipeline import RAGPipeline


UI = Path(__file__).parent
SAMPLES = {
    "OptimaLite": "Optima Lite · Health", "OptimaSecure": "Optima Secure · Health",
    "ICICI": "iProtect Smart Plus · Life", "griha": "Griha · Home",
    "home-shield": "Home Shield · Home", "hdfc-ergo": "Explorer · Travel",
    "travel": "Travel insurance", "long-term": "Two-wheeler · Motor",
    "motor": "Private car · Motor", "solar": "Solar panel insurance",
}


def sample_name(path):
    return next((label for prefix, label in SAMPLES.items() if path.name.startswith(prefix)), path.stem)


def apply_style():
    css = (UI / "style.css").read_text(encoding="utf-8")
    artwork = b64encode((UI / "document.svg").read_bytes()).decode("ascii")
    st.html("<style>" + css.replace("document.svg", "data:image/svg+xml;base64," + artwork) + "</style>")


def policy_inputs(samples):
    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True):
        st.markdown("### Upload a policy")
        st.caption("Select a text-based PDF up to 25 MB. Scans need OCR first.")
        uploaded = st.file_uploader("Insurance policy PDF", type=["pdf"], label_visibility="collapsed",
                                    key=f"policy_upload-{st.session_state.session_id}")
        if st.button("Use uploaded policy", disabled=uploaded is None, use_container_width=True,
                     type="primary", icon=":material/upload_file:"):
            ingest(uploaded.getvalue(), uploaded.name, "policy")
    with right, st.container(border=True):
        st.markdown("### Try a sample policy")
        st.caption("Explore a public brochure without uploading your own file.")
        sample = st.selectbox("Reference brochure", samples, format_func=sample_name)
        if st.button("Use selected brochure", disabled=sample is None, use_container_width=True,
                     type="primary", icon=":material/arrow_forward:"):
            ingest(sample, sample.name, "policy")


def read_page(doc, key):
    pages = {page.page: page.text for page in doc.pages}
    search = st.text_input("Find on any page", placeholder="Search for a word or phrase", key=f"find-{key}")
    phrase = search.strip()
    pattern = re.compile(re.escape(phrase), re.IGNORECASE) if phrase else None
    matches = [n for n, text in pages.items() if not pattern or pattern.search(text)]
    if not matches:
        st.info("No matching pages. Try a shorter phrase or clear the search.")
        return
    if pattern:
        st.caption(f"Matching pages · {len(matches)} of {len(pages)}")
    number = st.selectbox("Physical page", matches, key=f"page-{key}")
    text = pages[number]
    with st.container(border=True):
        st.caption(f"PDF page {number} of {len(pages)}")
        if pattern:
            parts = re.split(f"({re.escape(phrase)})", text, flags=re.I)
            markup = "".join(f"<mark>{escape(part)}</mark>" if i % 2 else escape(part)
                             for i, part in enumerate(parts))
            st.html(f'<div class="pl-match">{markup}</div>')
        else:
            st.text(text or "No extractable text on this page.")


def source_list(sources):
    for i, source in enumerate(sources):
        with st.expander(f"Passage {i + 1} · PDF page {source['page']}", expanded=i == 0):
            st.text(source["text"])
            if source.get("section"):
                st.text(source["section"])
            st.text(source["source"])
            st.code(source["id"], language=None, wrap_lines=True)


def show_sources(sources, key):
    if not sources:
        st.info("No verified citations were produced. Do not infer that a term is absent.")
        return
    st.subheader(f"Source passages · {len(sources)}")
    other = st.session_state.get("policy_b")
    if key == "comparison" and other:
        for col, label, doc in zip(st.columns(2), ("A", "B"), (st.session_state.policy, other)):
            with col:
                st.html(f'<div class="pl-source">Policy {label} · {escape(doc.filename)}</div>')
                source_list([s for s in sources if s["policy_id"] == doc.policy_id])
    else:
        source_list(sources)


def set_question(text):
    st.session_state.question = text


@st.cache_resource(show_spinner=False)
def shared_encoder():
    from rag.hosted import MiniLM
    return MiniLM()


def pipeline() -> RAGPipeline:
    if "pipeline" not in st.session_state:
        if st.session_state.hosted:
            from rag.hosted import SessionStore
            encoder = shared_encoder()
            st.session_state.pipeline = RAGPipeline(embeddings=encoder, vector_store=SessionStore(encoder))
        else:
            settings = get_settings()
            st.session_state.pipeline = RAGPipeline(
                persist_directory=settings.data_dir / "sessions" / st.session_state.session_id
            )
    return st.session_state.pipeline


def display_result(result: dict, key: str) -> None:
    """Render model/document content as text, never HTML or executable links."""
    for warning in result.get("warnings", []) + result.get("bill_warnings", []):
        st.warning(warning)
    if "bill_fields" in result:
        st.subheader("Extracted bill fields")
        rows = [
            {"Field": name.replace("_", " ").title(), "Value": str(field["value"]) if field["value"] is not None else "Not stated / not verified",
             "Bill page": field.get("page"), "Printed evidence": field.get("evidence") or "—"}
            for name, field in result["bill_fields"].items()
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)
        st.caption("Verify these extracted values against your bill. A missing value is not inferred.")
        st.subheader("Clause cross-check — no decision")
    if result.get("provider"):
        st.caption("Generation provider — " + result["provider"])
    if result.get("cached"):
        st.caption("Reused from this session. No new request was sent.")
    with st.container(border=True):
        st.markdown("#### Retrieved passages" if result.get("mode") == "passages" else "#### Analysis")
        if result.get("facts"):
            for fact in result["facts"]:
                st.text("• " + fact["statement"])
            if key == "risk" and "Local scan — " in result["answer"]:
                st.text("Local scan — " + result["answer"].rsplit("Local scan — ", 1)[1])
        elif key == "claim":
            st.text(result.get("answer", "").split("\n\n")[0])
            for finding in result.get("findings", []):
                st.caption(f"{finding['topic'].replace('_', ' ').title()} · Page {finding['page']}")
                st.text(finding["citation"]["quote"])
            st.caption(result.get("disclaimer", "Only the insurer can assess this claim."))
        else:
            st.text(result.get("answer", "No supported answer was returned."))
    if result.get("evidence_status") == "insufficient":
        st.info("Insufficient evidence. Check the original pages before drawing a conclusion.")
    if result.get("facts"):
        sources = {s["id"]: s for s in result["sources"]}
        with st.expander("Check each statement against its quotation"):
            for fact in result["facts"]:
                st.text(fact["statement"])
                for citation in fact["citations"]:
                    source = sources[citation["id"]]
                    st.text(f"{source['source']} · Page {source['page']} — {citation['quote']}")
    if result.get("scope"):
        st.caption(result["scope"])
    if "scan" in result:
        scan = result["scan"]
        st.caption(f"Ambiguity scan: {scan.get('chunks_scanned', 0)} chunks; {scan.get('candidates', 0)} phrase matches.")
        if scan.get("partial"):
            st.warning("The ambiguity review is partial. Unassessed matches are not cleared risks.")
        if result.get("findings"):
            with st.expander("Confirmed ambiguous wording and explanations"):
                for finding in result["findings"]:
                    st.text(f"{finding.get('excerpt', '')}\n{finding.get('why', '')}")
    show_sources(result.get("sources", []), key)
    st.download_button(
        "Download this analysis (JSON)", json.dumps(result, indent=2, ensure_ascii=False),
        file_name=f"policylens-{key}.json", mime="application/json", key=f"download-{key}",
    )
    st.caption("Downloads may contain medical information. Keep them private.")


def action_intro(title: str, description: str, note: str | None = None) -> None:
    """Give every analysis the same calm, plain-language starting point."""
    st.subheader(title)
    st.caption(description)
    if note:
        st.info(note)


def demo_backup_allowed(state, route, *, demo_bill=False, confirmed_question=False):
    """Trust only server-selected demo sources. Upload filenames are never proof."""
    if not (state.get("generation_enabled") and state.get("backup_enabled") and state.get("policy_demo")):
        return False
    if route == "Claim Check":
        return demo_bill
    if route == "Compare Policies":
        return bool(state.get("policy_b_demo"))
    if route == "Ask Question":
        return confirmed_question
    return route in {"Executive Summary", "Risk Analysis"}


def analyze(route: str, result_key: str, *, demo_bill=False, confirmed_question=False, **kwargs) -> None:
    st.session_state.results.pop(result_key, None)
    try:
        with st.spinner("Retrieving policy clauses and validating the analysis…"):
            backup = None
            if demo_backup_allowed(st.session_state, route, demo_bill=demo_bill,
                                   confirmed_question=confirmed_question):
                settings = get_settings()
                backup = GeminiClient(settings.gemini_api_key, settings.gemini_model)
            result = analyze_request(
                pipeline(), route, generate=st.session_state.generation_enabled,
                cache=st.session_state.analysis_cache, backup=backup, **kwargs,
            )
        st.session_state.results[result_key] = result
    except PolicyLensError as exc:
        st.error(str(exc))
    except Exception:
        st.error("Analysis could not finish. Check the local setup and try again. No result from this attempt is shown.")


def ingest(source, filename: str, slot: str) -> None:
    try:
        with st.spinner("Parsing pages and building the local policy index…"):
            document = pipeline().ingest(source, filename=filename)
        if slot == "policy":
            st.session_state.pop("policy_b", None)
            st.session_state.pop("policy_b_demo", None)
        st.session_state[slot + "_demo"] = (
            isinstance(source, Path) and source.resolve().parent == (ROOT / "data/insurance").resolve()
        )
        st.session_state.analysis_cache = {}
        st.session_state[slot] = document
        if st.session_state.hosted:
            pipeline().retain_policies({document.policy_id, st.session_state.policy.policy_id})
        st.session_state.results = {}
        if slot == "policy":
            st.session_state.pop("question", None)
            st.session_state.pop("demo_question", None)
            st.rerun()
    except PolicyLensError as exc:
        st.error(str(exc))
    except Exception:
        st.error("Indexing failed. Check disk space and install the pinned dependencies. The previous active policy is unchanged.")


def main(*, hosted=False) -> None:
    st.set_page_config(page_title="PolicyLens | Insurance, explained", page_icon="📘", layout="wide")
    st.session_state.hosted = hosted
    st.session_state.setdefault("session_id", uuid4().hex)
    st.session_state.setdefault("results", {})
    st.session_state.setdefault("analysis_cache", {})
    apply_style()
    settings = get_settings()
    samples = sorted((p for p in (ROOT / "data/insurance").glob("*.pdf")
                      if not p.name.startswith("LIC_Jeevan")), key=lambda p: (not p.name.startswith("OptimaLite"), p.name))
    policy = st.session_state.get("policy")
    brand, controls = st.columns([3, 1])
    with brand:
        st.title("PolicyLens")
    with controls:
        with st.popover("Privacy & AI", icon=":material/tune:", use_container_width=True):
            st.caption(f"AI access details (advanced) · Model: {settings.groq_model}")
            if settings.groq_api_key:
                st.success("Groq API key is configured (not yet verified).")
            else:
                st.info("Add GROQ_API_KEY to your local .env, then restart Streamlit. Session indexing works without a key.")
            consent = st.checkbox("Use Groq for explanations. Send policy passages, my question and, for bills, the procedure or diagnosis and elapsed days.", key="consent")
            backup_consent = st.checkbox(
                "Allow Gemini backup for bundled demos if Groq is temporarily unavailable.",
                disabled=not (settings.groq_api_key and settings.gemini_api_key and consent),
                key="gemini_consent",
            )
            st.caption("Unpaid Gemini requests may be reviewed by people. Never enter personal, confidential or sensitive details. Uploads stay out of Gemini.")
            if not settings.gemini_api_key:
                st.caption("Optional backup is off. Configure GEMINI_API_KEY on the server to enable it.")
            if st.button("Clear on-screen session", use_container_width=True):
                st.session_state.clear()
                st.rerun()
            if hosted:
                st.caption("Policy indexes live in this server session. Clearing it releases the active documents and results.")
            else:
                st.caption("This clears the screen, not disk. To erase local indexes, stop the app and delete .local_data/. Upload originals are not saved by the UI.")
    if policy is None:
        st.html((UI / "welcome.html").read_text(encoding="utf-8"))
        policy_inputs(samples)
        st.caption("Policy text is indexed on the app host. Use a sample for private demonstrations. PolicyLens cannot decide claims.")
        return
    for warning in policy.warnings:
        st.warning(warning)
    enabled = bool(settings.groq_api_key and consent)
    backup_enabled = bool(enabled and settings.gemini_api_key and backup_consent)
    if (st.session_state.get("generation_enabled", enabled) != enabled
            or st.session_state.get("backup_enabled", False) != backup_enabled):
        st.session_state.results = {}
        st.session_state.analysis_cache = {}
    st.session_state.generation_enabled = enabled
    st.session_state.backup_enabled = backup_enabled
    if backup_enabled:
        if st.session_state.get("policy_demo"):
            st.caption("Gemini backup enabled for demo inputs only. Each provider gets at most one attempt.")
        else:
            st.caption("Uploaded policy · Gemini backup disabled. Groq can still generate explanations.")
    mode = "AI explanations" if enabled else "Passage search"
    title = sample_name(Path(policy.filename)) if st.session_state.get("policy_demo") else policy.filename
    with st.container(border=True):
        st.html(f'<div class="pl-eyebrow">Active policy</div><div class="pl-doc">{escape(title)}</div>'
                f'<div class="pl-meta"><span class="pl-tag">{mode}</span>'
                f'<span><b>{len(policy.pages)}</b> pages</span><span><b>{len(policy.chunks)}</b> passages</span></div>')
    with st.expander("Change policy", icon=":material/swap_horiz:"):
        policy_inputs(samples)
    st.caption("Check the original wording and your policy schedule. PolicyLens cannot approve or reject claims.")
    tabs = st.tabs(["Overview", "Ask", "Risks", "Bill check", "Compare", "Pages"])
    with tabs[0]:
        action_intro("Executive summary" if enabled else "Explore key passages",
                     "Review benefits, exclusions, limits and claim procedures. Some clauses may be omitted.")
        if not enabled:
            st.caption("Passage search uses the document index without sending questions to an AI provider.")
        if st.button("Generate summary" if enabled else "Find key passages", type="primary"):
            analyze("Executive Summary", "summary", policy_id=policy.policy_id)
        if "summary" in st.session_state.results:
            display_result(st.session_state.results["summary"], "summary")
    with tabs[1]:
        action_intro("Ask a question", "Ask about benefits, exclusions, numbers, or what to do next.")
        prompts = {"Waiting periods": "Which waiting periods apply?", "Exclusions": "What exclusions are listed?",
                   "Claim documents": "What documents do I need to submit a claim?"}
        for col, (label, text) in zip(st.columns(3), prompts.items()):
            col.button(label, on_click=set_question, args=(text,), use_container_width=True)
        question = st.text_area("Your question", placeholder="For example: Is there a waiting period for hospital treatment?", max_chars=2000, key="question")
        if question != st.session_state.get("last_question"):
            st.session_state.results.pop("question", None)
            st.session_state.last_question = question
            st.session_state.pop("demo_question", None)
        confirmed_question = False
        if backup_enabled and st.session_state.get("policy_demo") and question.strip():
            confirmed_question = st.checkbox(
                "This question contains no personal, sensitive or confidential information. Allow Gemini backup for it.",
                key="demo_question",
            )
        if st.button("Get an answer" if enabled else "Search policy", disabled=not question.strip(), type="primary"):
            analyze("Ask Question", "question", policy_id=policy.policy_id, query=question.strip(), confirmed_question=confirmed_question)
        if "question" in st.session_state.results:
            display_result(st.session_state.results["question"], "question")
    with tabs[2]:
        action_intro("Review possible risks", "Find limitations and discretionary wording that may deserve a closer look.", "This scan highlights wording to discuss; it does not decide whether a risk applies to you.")
        if st.button("Scan for risks", type="primary"):
            analyze("Risk Analysis", "risk", policy_id=policy.policy_id)
        if "risk" in st.session_state.results:
            display_result(st.session_state.results["risk"], "risk")
    with tabs[3]:
        action_intro("Claim Check", "Match a medical bill or treatment report to relevant policy clauses.", "This is a factual cross-check, not a verdict. It does not approve, reject, or determine coverage for your claim.")
        st.caption("Use a digital bill with one labelled line such as Procedure: Cataract surgery. Check extracted fields against the bill.")
        bill = st.file_uploader("Medical bill or treatment report PDF", type=["pdf"], key=f"bill_upload-{st.session_state.session_id}")
        demo_bills = sorted((ROOT / "data" / "synthetic_bills").glob("*.pdf"))
        demo_bill = st.selectbox("Or choose a synthetic demonstration bill", [None, *demo_bills], format_func=lambda p: "Use my upload" if p is None else p.name)
        if demo_bill is not None:
            labels = json.loads((ROOT / "data/evaluation/claim_labels.json").read_text())
            paired = next((case["policy_file"] for case in labels if case["bill_file"] == demo_bill.name), None)
            if paired:
                st.caption("Fictional bill · Matching sample — " + sample_name(Path(paired)))
        has_start = st.checkbox("I know the policy start date (optional, user-supplied)")
        start = st.date_input("Policy start date", value=None, disabled=not has_start)
        start_iso = start.isoformat() if has_start and start else None
        source = demo_bill.read_bytes() if demo_bill else (bill.getvalue() if bill is not None else None)
        if source:
            st.text("Active bill — " + (demo_bill.name if demo_bill else bill.name))
        if backup_enabled and (start_iso or demo_bill is None):
            st.caption("Gemini is disabled for uploads and user-supplied dates.")
        signature = (hashlib.sha256(source).hexdigest() if source else None, start_iso, policy.policy_id)
        if signature != st.session_state.get("bill_signature"):
            st.session_state.results.pop("claim", None)
            st.session_state.bill_signature = signature
        if st.button("Check Claim", disabled=source is None, type="primary"):
            analyze("Claim Check", "claim", policy_id=policy.policy_id, bill_source=source, policy_start_date=start_iso,
                    demo_bill=demo_bill is not None and start_iso is None)
        if "claim" in st.session_state.results:
            display_result(st.session_state.results["claim"], "claim")
    with tabs[4]:
        action_intro("Compare policies", "Place two indexed policies side by side to explore differences.")
        second = st.file_uploader("Second insurance policy PDF", type=["pdf"], key=f"second_policy-{st.session_state.session_id}")
        second_sample = st.selectbox("Or select a second reference brochure", [None, *samples],
                                     format_func=lambda p: "Use my upload" if p is None else sample_name(p))
        if st.button("Add comparison policy", disabled=second is None and second_sample is None):
            if second_sample is not None:
                ingest(second_sample, second_sample.name, "policy_b")
            else:
                ingest(second.getvalue(), second.name, "policy_b")
        policy_b = st.session_state.get("policy_b")
        if policy_b:
            st.text("Policy B · " + policy_b.filename)
            if policy_b.policy_id == policy.policy_id:
                st.warning("Choose a different second policy before comparing.")
        if st.button("Compare policies" if enabled else "Find passages in both", disabled=policy_b is None or policy_b.policy_id == policy.policy_id, type="primary"):
            analyze("Compare Policies", "comparison", policy_id=policy.policy_id, policy_id_b=policy_b.policy_id)
        if "comparison" in st.session_state.results:
            display_result(st.session_state.results["comparison"], "comparison")
    with tabs[5]:
        action_intro("Source pages", "Read the extracted text behind every answer, starting with the physical PDF page.")
        st.caption("Physical PDF pages, starting at 1. Printed page labels can differ. Section headings are best-effort; the page and original excerpt are authoritative.")
        doc = policy
        if policy_b and policy_b.policy_id != policy.policy_id:
            side = st.radio("Read policy", ["A", "B"], horizontal=True)
            doc = policy if side == "A" else policy_b
        st.text(doc.filename)
        read_page(doc, doc.policy_id)


if __name__ == "__main__":
    main()
