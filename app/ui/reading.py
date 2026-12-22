"""Format untrusted PDF and answer text without interpreting it as markup."""
from html import escape
import re

from app.agents.base import FactResponse, evidence_call, fact_result, limit_context
from prompts.prompt import SUMMARY_SYSTEM, SUMMARY_TASK
from rag.models import PolicyLensError


# Split adjacent schedule fields only at recognisable labels. Do not infer
# relationships for loose address lines or tables with lost column positions.
_LABEL = re.compile(
    r"(?:previous policy no\.?|policy no\.?|policy type|policy period|customer (?:name|code)|"
    r"proposer (?:name|code|address|gstin)|issuing office (?:name|code|address)|"
    r"premium payment frequency|installment (?:facility option|amount rs\.?)|"
    r"(?:basic )?(?:floater )?sum insured(?: in words)?|scheme description|"
    r"gstin|sac code|phone no\.?|e-mail id|bonus|optional cover \(deductible\))\s*:", re.I)
_FIELD = re.compile(r"([A-Za-z][\w .&'()/\-]{1,48})\s*:\s*(.+)")
_BULLET = re.compile(r"^(?:[•▪*-]|\d+[.)]|[a-zA-Z]\))\s+")


def formatted_page(text, phrase=""):
    pattern = re.compile(re.escape(phrase), re.I) if phrase else None

    def mark(s):
        if not pattern:
            return escape(s)
        parts, start = [], 0
        for m in pattern.finditer(s):
            parts.extend([escape(s[start:m.start()]), "<mark>" + escape(m[0]) + "</mark>"])
            start = m.end()
        return "".join(parts) + escape(s[start:])

    blocks = []
    pending = []

    def flush():
        if pending:
            blocks.append("<p>" + mark(" ".join(pending)) + "</p>")
            pending.clear()

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            flush()
            continue
        starts = [0] + [m.start() for m in _LABEL.finditer(line) if m.start() > 0]
        for start, end in zip(starts, starts[1:] + [len(line)]):
            piece = line[start:end].strip()
            field = _FIELD.fullmatch(piece)
            if len(starts) > 1:
                flush()
            if field:
                flush()
                blocks.append(f'<div class="pl-field"><b>{mark(field[1].strip())}</b>'
                              f'<span>{mark(field[2])}</span></div>')
            elif piece.isupper() and len(piece) < 78 and len(piece.split()) <= 9:
                flush()
                blocks.append(f'<div class="pl-section">{mark(piece)}</div>')
            elif _BULLET.match(piece):
                flush()
                blocks.append(f'<p class="pl-bullet">{mark(piece)}</p>')
            else:
                if pending and (pending[-1].endswith((".", "?", "!", ":")) or
                                (len(pending[-1]) < 48 and not piece[:1].islower())):
                    flush()
                pending.append(piece)
    flush()
    return '<div class="pl-reader">' + "".join(blocks) + "</div>"


def explain_page(doc, number, client):
    chunks = [c for c in doc.chunks if c.policy_id == doc.policy_id and c.page == number]
    selected = limit_context(chunks, max_chunks=12, max_chars=11000)
    if not selected:
        raise PolicyLensError("No readable passages on this page.")
    response = evidence_call(client, FactResponse, SUMMARY_SYSTEM, SUMMARY_TASK, selected)
    result = fact_result(response.items, selected, empty="No supported points on this page.")
    result["limited"] = len(selected) < len(chunks)
    return result


def report_html(title, sections, note=""):
    """Portable, printable report containing only displayed answers and page references."""
    blocks = "".join(f'<section><h2>{escape(label)}</h2><p>{escape(body)}</p></section>'
                     for label, body in sections)
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>PolicyLens · {escape(title)}</title>
<style>body{{max-width:720px;margin:4vw auto;padding:24px;color:#163339;font:17px/1.6 system-ui;overflow-wrap:anywhere}}
header,h2{{color:#08725f;font-size:15px}}header{{font-weight:bold;letter-spacing:.1em}}
section{{border-top:1px solid #c8dbd7;break-inside:avoid}}p{{white-space:pre-wrap}}
footer{{font-size:14px;color:#48645f;margin-top:28px}}</style>
<header>POLICYLENS</header><h1>{escape(title)}</h1>{blocks}
<footer>{escape(note)} Check the original policy for full terms. Only the insurer can decide a claim.</footer></html>"""
