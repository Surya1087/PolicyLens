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

from app.ui.uploads import upload
from app.ui.reading import explain_page, formatted_page, report_html
from app.agents.reader import cited_detail, details, extra_details, focused, overview, reading_notes, related, review
from app.agents.interactive import analyze_request
from config.settings import get_settings
from llm.backup import GeminiClient
from llm.groq_client import GroqClient
from app.agents.provider_check import CASES, run_check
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
        uploaded = upload("Insurance policy PDF", "policy_upload")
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
        if not text.strip():
            st.info("No readable text on this page. A scanned page may need OCR.")
            return
        page = next(p for p in doc.pages if p.page == number)
        points = list(details([page]))
        tips = overview(points, [page])
        if tips:
            st.markdown("#### Key details" if points else "#### What to look for")
            cards = "".join(f"<div><b>{escape(d.topic)}</b>{escape(d.answer)}</div>" for d in tips)
            st.html(f'<div class="pl-tips">{cards}</div>')
        if st.session_state.generation_enabled:
            page_explanation(doc, number)
        st.markdown("#### Formatted text")
        st.html(formatted_page(text, phrase))
        with st.expander("Original extracted text", expanded=bool(phrase)):
            if pattern:
                parts = re.split(f"({re.escape(phrase)})", text, flags=re.I)
                markup = "".join(f"<mark>{escape(part)}</mark>" if i % 2 else escape(part)
                                 for i, part in enumerate(parts))
                st.html(f'<div class="pl-match">{markup}</div>')
            else:
                st.text(text)


def page_explanation(doc, number):
    cache = st.session_state.results.setdefault("page_notes", {})
    identity = (doc.policy_id, number)
    if identity not in cache:
        st.caption("Explain sends text from this page to Groq. Skip it if the page contains private details.")
        if st.button(f"Explain page {number}", key=f"explain-{doc.policy_id}-{number}"):
            try:
                with st.spinner("Checking the explanation against this page…"):
                    result = explain_page(doc, number, GroqClient(max_retries=0))
            except PolicyLensError:
                st.caption("No explanation available right now. You can still read the page below.")
                return
            if not result["facts"]:
                st.caption("I couldn't verify an explanation from this page.")
                return
            if len(cache) >= 12:
                cache.pop(next(iter(cache)))
            cache[identity] = result
    if identity in cache:
        result = cache[identity]
        st.markdown("#### In plain language")
        for fact in result["facts"]:
            st.text("• " + fact["statement"])
        if result["limited"] or result.get("warnings"):
            st.caption("This explanation covers only part of the page.")
        with st.expander("Check the page quotations"):
            for fact in result["facts"]:
                for citation in fact["citations"]:
                    st.text(citation["quote"])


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


def render_details(rows, empty="I couldn't verify that from this document. Try a specific term in Pages."):
    if not rows:
        st.info(empty)
        return
    for row in rows:
        st.text(row.answer)
        st.caption(f"{row.topic} · PDF page {row.page}")
    with st.expander("Check the original wording"):
        for row in rows:
            st.text(f"Page {row.page} — {row.quote}")


def document_items(doc):
    # Never cache policy information across sessions.
    cache = st.session_state.setdefault("reading_details", {})
    if doc.policy_id not in cache:
        cache[doc.policy_id] = list(details(doc.pages))
    return cache[doc.policy_id]


def local_view(result, key):
    policy = st.session_state.policy
    items = document_items(policy)
    sources = result.get("sources", [])
    if key == "comparison":
        second = st.session_state.policy_b
        other = document_items(second)
        if not items or not other:
            st.caption("Where exact details are missing, use the page tips below to check each document.")
            items = overview(items, policy.pages)
            other = overview(other, second.pages)
        topics = list(dict.fromkeys(d.topic for d in items + other))
        if not topics:
            st.info("I couldn't identify comparable terms. Check each document in Pages.")
            return []
        for topic in topics:
            st.text(topic)
            for col, label, entries in zip(st.columns(2), ("A", "B"), (items, other)):
                matches = [d for d in entries if d.topic == topic]
                with col:
                    st.caption("Policy " + label)
                    if not matches:
                        st.text("Not verified")
                    for d in matches:
                        st.text(f"{d.answer} (p. {d.page})")
        with st.expander("Check both policies"):
            for label, rows in (("A", items), ("B", other)):
                for d in rows:
                    st.text(f"{label} · Page {d.page} — {d.quote}")
        return [("Policy A · ", d) for d in items] + [("Policy B · ", d) for d in other]
    if key == "summary":
        rows = overview(items, policy.pages)
        if rows and not items:
            st.caption("I couldn't verify exact policy details. These tips point to terms in the document.")
        render_details(rows, "I couldn't identify standard schedule fields. Try a specific question in Ask.")
    else:
        query = (result["bill_fields"]["procedure_or_diagnosis"]["value"]
                 if key == "claim" else st.session_state.question)
        rows = focused(query, items) or related(query, sources)
        render_details(rows)
    return [("", d) for d in rows]


def show_risks(active, result):
    terms, prompts = review(document_items(active), active.pages)
    sections = []
    sources = {s["id"]: s for s in result["sources"]}
    facts = []
    for fact in result.get("facts", []):
        statement = fact["statement"]
        if re.fullmatch(r"(?:please )?(?:(?:see|check|refer to|review) )?(?:pdf )?(?:page|p\.?)\s*#?\d+[. !]*",
                        statement.strip(), re.I):
            continue
        facts.append(fact)
        refs = list(dict.fromkeys(sources[c["id"]]["page"] for c in fact["citations"]))
        label = " / ".join(f"Page {n}" for n in refs)
        st.text(statement)
        st.caption(label)
        sections.append((label, statement))
        with st.expander("Check the original wording"):
            for c in fact["citations"]:
                st.text(f"Page {sources[c['id']]['page']} — {c['quote']}")

    for title, rows in (("Limits and waiting periods", list(extra_details(terms, facts))),
                        ("Wording worth checking", prompts)):
        if not rows:
            continue
        st.markdown("#### " + title)
        if rows is prompts:
            st.caption("These are questions to check. A mention alone does not mean a restriction applies.")
        for row in rows:
            label = f"{row.topic} · Page {row.page}"
            st.markdown(f"**{label}**")
            st.text(row.answer)
            st.caption("Document excerpt")
            st.text(row.quote)
            sections.append((title + " · " + label, row.answer + " — “" + row.quote + "”"))
    if not sections:
        st.info("I couldn’t verify a specific restriction in this PDF. A policy schedule may only list amounts and dates. Try the full policy wording for exclusions, waiting periods and claim deadlines.")
    return sections, terms


def display_result(result: dict, key: str) -> None:
    sections = []
    context_rows = []
    warnings = result.get("warnings", [])
    notes = list(result.get("bill_warnings", []))
    if warnings:
        if any("AI explanation unavailable" in w for w in warnings):
            notes.append("AI was unavailable. Showing local reading results.")
        else:
            notes.append("Some details were left out because they couldn't be verified against the policy.")
    note = " ".join(dict.fromkeys(notes))
    active = st.session_state.policy
    if st.session_state.get("policy_demo"):
        st.caption("Sample brochure · " + sample_name(Path(active.filename)))
    else:
        st.text("Based on " + active.filename)
    if key == "question":
        sections.append(("Your question", st.session_state.question))
    with st.container(border=True):
        if key == "claim":
            procedure = result["bill_fields"]["procedure_or_diagnosis"]["value"]
            st.text(f"Bill lists {procedure}.")
            sections.append(("Bill", str(procedure)))
            days = result.get("policy_date_context", {}).get("elapsed_days")
            if days is not None:
                interval = f"Treatment was {abs(days)} days {'after' if days >= 0 else 'before'} the start date you entered."
                st.text(interval)
                sections.append(("Timing", interval))
        if key == "risk":
            sections, context_rows = show_risks(active, result)
        elif result.get("facts"):
            if key == "summary":
                st.markdown("#### Key policy terms")
            sources = {s["id"]: s for s in result["sources"]}
            for fact in result["facts"]:
                refs = []
                for citation in fact["citations"]:
                    source = sources[citation["id"]]
                    prefix = ""
                    if key == "comparison":
                        prefix = "Policy A · " if source["policy_id"] == active.policy_id else "Policy B · "
                    refs.append(f"{prefix}Page {source['page']}")
                label = " / ".join(dict.fromkeys(refs))
                st.text(fact["statement"])
                st.caption(label)
                sections.append((label, fact["statement"]))
            with st.expander("Check the original wording"):
                for fact in result["facts"]:
                    for citation in fact["citations"]:
                        source = sources[citation["id"]]
                        st.text(f"{source['source']} · Page {source['page']} — {citation['quote']}")
            if key == "summary":
                context_rows = document_items(active)
                extra = list(extra_details(context_rows, result["facts"]))[:8]
                if extra:
                    st.markdown("#### More details from the document")
                    render_details(extra)
                    sections.extend((f"{d.topic} · Page {d.page}", d.answer) for d in extra)
            elif key == "question":
                context_rows = focused(st.session_state.question, document_items(active))
                context_rows = [r for r in context_rows if cited_detail(r, result["facts"])]
        elif key == "claim" and result.get("findings"):
            for finding in result["findings"]:
                st.caption(f"{finding['topic'].replace('_', ' ').title()} · Page {finding['page']}")
                st.text(finding["citation"]["quote"])
                sections.append((f"Page {finding['page']}", finding["citation"]["quote"]))
        else:
            rows = local_view(result, key)
            sections.extend((f"{prefix}{d.topic} · Page {d.page}", d.answer) for prefix, d in rows)
            if key in {"question", "summary"}:
                context_rows = [d for _, d in rows if d in document_items(active)]
        for heading, explanation in reading_notes(context_rows):
            st.markdown(f"**{heading}**")
            st.text(explanation)
            sections.append((heading, explanation))
        if key == "claim":
            st.caption("Only your insurer can confirm if this bill is payable.")
    if "bill_fields" in result:
        with st.expander("Check the bill details"):
            rows = [
                {"Field": name.replace("_", " ").title(), "Value": str(field["value"]) if field["value"] is not None else "Not verified",
                 "Bill page": field.get("page"), "Printed evidence": field.get("evidence") or "—"}
                for name, field in result["bill_fields"].items()
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)
    if note:
        st.caption(note)
    if sections and (key != "question" or len(sections) > 1):
        title = {"summary": "Policy overview", "question": "Your answer", "risk": "Risks to review",
                 "comparison": "Policy comparison", "claim": "Bill review"}[key]
        if key == "comparison":
            sections[:0] = [("Policy A", active.filename), ("Policy B", st.session_state.policy_b.filename)]
        else:
            sections.insert(0, ("Policy", active.filename))
        st.download_button("Download readable report", report_html(title, sections, note),
                           file_name=f"PolicyLens-{key}.html", mime="text/html", key=f"download-{key}",
                           help="Open in your browser to print or save as PDF. Keep personal reports private.")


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
        with st.status("Reading the PDF and indexing its pages…") as progress:
            st.caption("The first document can take longer while the search model loads.")
            document = pipeline().ingest(source, filename=filename)
            progress.update(label="Index ready", state="complete")
        if slot == "policy":
            st.session_state.pop("switching", None)
            st.session_state.session_id = uuid4().hex
            st.session_state.pop("policy_b", None)
            st.session_state.pop("policy_b_demo", None)
        st.session_state[slot + "_demo"] = (
            isinstance(source, Path) and source.resolve().parent == (ROOT / "data/insurance").resolve()
        )
        st.session_state.analysis_cache = {}
        st.session_state.pop("reading_details", None)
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
        st.error("Indexing failed. Reset the upload and try again. The active policy has not changed.")


def provider_check(settings, consent, backup_consent):
    if not consent or not settings.groq_api_key:
        return
    st.markdown("#### Check AI answers")
    policy = st.session_state.get("policy")
    if not policy or not st.session_state.get("policy_demo") or not policy.filename.startswith("OptimaLite"):
        st.caption("Select the bundled Optima Lite sample to check AI answers against known pages.")
        return
    providers = ["Groq"]
    if settings.gemini_api_key and backup_consent:
        providers.append("Gemini")
    name = st.selectbox("Provider to check", providers)
    topic = st.selectbox("Sample question", list(CASES))
    st.caption("One request using the public sample. This checks a number and citation, not overall accuracy.")
    if st.button("Test " + name + " on sample"):
        client = (GroqClient(max_retries=0) if name == "Groq" else
                  GeminiClient(settings.gemini_api_key, settings.gemini_model))
        try:
            with st.spinner("Checking the answer against the brochure…"):
                matched, expected, page, statement = run_check(pipeline(), policy.policy_id, client, topic)
            if matched:
                st.success(f"{name} matched the expected number and cited page {page}.")
                st.text(statement)
            else:
                st.warning(f"{name} responded, but the check could not confirm {expected} on page {page}.")
        except PolicyLensError as exc:
            st.text(str(exc))
        except Exception:
            st.warning("Could not complete the provider check. Local reading remains available.")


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
                st.success("Groq key configured.")
            else:
                st.info("Local reading is available. To enable AI, add GROQ_API_KEY in Streamlit app settings under Secrets." if hosted else "Add GROQ_API_KEY to your local .env and restart to enable AI.")
            consent = st.checkbox("Use Groq for explanations. Send policy passages, my question and, for bills, the procedure or diagnosis and elapsed days.", key="consent")
            backup_consent = st.checkbox(
                "Allow Gemini backup for bundled demos if Groq is temporarily unavailable.",
                disabled=not (settings.groq_api_key and settings.gemini_api_key and consent),
                key="gemini_consent",
            )
            st.caption("Unpaid Gemini requests may be reviewed by people. Never enter personal, confidential or sensitive details. Uploads stay out of Gemini.")
            if not settings.gemini_api_key:
                st.caption("Optional backup is off. Configure GEMINI_API_KEY on the server to enable it.")
            provider_check(settings, consent, backup_consent)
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
    mode = "AI explanations" if enabled else "Local reading"
    title = sample_name(Path(policy.filename)) if st.session_state.get("policy_demo") else policy.filename
    with st.container(border=True):
        st.html(f'<div class="pl-eyebrow">Active policy</div><div class="pl-doc">{escape(title)}</div>'
                f'<div class="pl-meta"><span class="pl-tag">{mode}</span>'
                f'<span><b>{len(policy.pages)}</b> pages</span></div>')
    if st.session_state.get("switching"):
        st.info("Answers are paused until you confirm a new policy or return to the active one.")
        if st.button("Cancel and return to active policy"):
            st.session_state.pop("switching")
            st.rerun()
        policy_inputs(samples)
        return
    if st.button("Change policy", icon=":material/swap_horiz:"):
        st.session_state.switching = True
        st.session_state.results = {}
        st.session_state.analysis_cache = {}
        st.rerun()
    st.caption("Check the original wording and your policy schedule. PolicyLens cannot approve or reject claims.")
    tabs = st.tabs(["Overview", "Ask", "Risks", "Bill check", "Compare", "Pages"])
    with tabs[0]:
        action_intro("Executive summary" if enabled else "Your policy at a glance",
                     "Check the details we could identify. Your policy schedule determines which options apply.")
        if not enabled:
            st.caption("Check the quoted wording for exceptions and conditions.")
        if st.button("Generate summary" if enabled else "Show key details", type="primary"):
            analyze("Executive Summary", "summary", policy_id=policy.policy_id)
        if "summary" in st.session_state.results:
            display_result(st.session_state.results["summary"], "summary")
    with tabs[1]:
        action_intro("Ask a question", "Ask about benefits, exclusions, numbers, or what to do next.")
        prompts = {"Waiting periods": "Which waiting periods apply?", "Room rent": "What is the room rent limit?",
                   "Basic cover": "What is my sum insured?"}
        for col, (label, text) in zip(st.columns(3), prompts.items()):
            col.button(label, on_click=set_question, args=(text,), use_container_width=True)
        question = st.text_area("Your question", placeholder="For example, what is the room rent limit?", max_chars=2000, key="question")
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
        if st.button("Get an answer" if enabled else "Find answer", disabled=not question.strip(), type="primary"):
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
        bill = upload("Medical bill or treatment report PDF", "bill_upload")
        demo_bills = sorted((ROOT / "data" / "synthetic_bills").glob("*.pdf"))
        demo_bill = st.selectbox("Or choose a synthetic demonstration bill", [None, *demo_bills], format_func=lambda p: "Use my upload" if p is None else p.name)
        if bill is not None and demo_bill is not None:
            st.warning("Select Use my upload or reset the upload before checking the sample bill.")
        if demo_bill is not None:
            labels = json.loads((ROOT / "data/evaluation/claim_labels.json").read_text())
            paired = next((case["policy_file"] for case in labels if case["bill_file"] == demo_bill.name), None)
            if paired:
                st.caption("Fictional bill · Matching sample — " + sample_name(Path(paired)))
        has_start = st.checkbox("I know the policy start date (optional, user-supplied)")
        start = st.date_input("Policy start date", value=None, disabled=not has_start)
        start_iso = start.isoformat() if has_start and start else None
        source = demo_bill.read_bytes() if demo_bill else (bill.getvalue() if bill is not None else None)
        if bill is not None and demo_bill is not None:
            source = None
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
        second = upload("Second insurance policy PDF", "second_policy")
        second_sample = st.selectbox("Or select a second reference brochure", [None, *samples],
                                     format_func=lambda p: "Use my upload" if p is None else sample_name(p))
        if second is not None and second_sample is not None:
            st.warning("Select Use my upload or reset the upload before adding the sample.")
        if st.button("Add comparison policy", disabled=(second is None) == (second_sample is None)):
            if second_sample is not None:
                ingest(second_sample, second_sample.name, "policy_b")
            else:
                ingest(second.getvalue(), second.name, "policy_b")
        policy_b = st.session_state.get("policy_b")
        pending = second_sample is not None and second is not None
        if policy_b:
            if second_sample is not None:
                pending |= not st.session_state.get("policy_b_demo") or policy_b.filename != second_sample.name
            if second is not None:
                pending |= hashlib.sha256(second.getbuffer()).hexdigest() != policy_b.policy_id
            if pending:
                st.session_state.results.pop("comparison", None)
                st.info("Add the selected policy before comparing.")
            st.text("Policy B · " + policy_b.filename)
            if policy_b.policy_id == policy.policy_id:
                st.warning("Choose a different second policy before comparing.")
        if st.button("Compare policies" if enabled else "Compare key details", disabled=pending or policy_b is None or policy_b.policy_id == policy.policy_id, type="primary"):
            analyze("Compare Policies", "comparison", policy_id=policy.policy_id, policy_id_b=policy_b.policy_id)
        if "comparison" in st.session_state.results:
            display_result(st.session_state.results["comparison"], "comparison")
    with tabs[5]:
        action_intro("Read by page", "Choose a PDF page or search for a word. Printed page numbers may differ.")
        st.caption("Formatting is automatic. Check the original PDF for table layout and values.")
        doc = policy
        if policy_b and policy_b.policy_id != policy.policy_id:
            side = st.radio("Read policy", ["A", "B"], horizontal=True)
            doc = policy if side == "A" else policy_b
        st.text(doc.filename)
        read_page(doc, doc.policy_id)


if __name__ == "__main__":
    main()
