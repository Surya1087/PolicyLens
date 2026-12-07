"""Build printable PDFs from the editable academic-submission Markdown files."""

from __future__ import annotations

import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
)

ROOT = Path(__file__).resolve().parent


def inline_markup(text: str) -> str:
    escaped = html.escape(text, quote=False)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"\*(.+?)\*", r"<i>\1</i>", escaped)
    return escaped


def build_story(markdown_path: Path):
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="PaperTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=20, leading=25, alignment=TA_CENTER, textColor=colors.HexColor("#173f5f"),
        spaceAfter=12,
    ))
    styles.add(ParagraphStyle(
        name="PaperH1", parent=styles["Heading1"], fontSize=15, leading=19,
        textColor=colors.HexColor("#173f5f"), spaceBefore=14, spaceAfter=7,
    ))
    styles.add(ParagraphStyle(
        name="PaperH2", parent=styles["Heading2"], fontSize=12, leading=15,
        textColor=colors.HexColor("#20639b"), spaceBefore=10, spaceAfter=5,
    ))
    styles.add(ParagraphStyle(
        name="PaperBody", parent=styles["BodyText"], fontName="Times-Roman",
        fontSize=10.5, leading=15, alignment=TA_LEFT, spaceAfter=7,
    ))
    styles.add(ParagraphStyle(
        name="PaperSmall", parent=styles["BodyText"], fontSize=9, leading=12,
        spaceAfter=4,
    ))

    story = []
    paragraph_lines = []

    def flush_paragraph():
        if paragraph_lines:
            text = " ".join(line.strip() for line in paragraph_lines)
            story.append(Paragraph(inline_markup(text), styles["PaperBody"]))
            paragraph_lines.clear()

    for raw in markdown_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            flush_paragraph()
            continue
        if line.startswith("# "):
            flush_paragraph()
            story.append(Paragraph(inline_markup(line[2:]), styles["PaperTitle"]))
            continue
        if line.startswith("## "):
            flush_paragraph()
            story.append(Paragraph(inline_markup(line[3:]), styles["PaperH1"]))
            continue
        if line.startswith("### "):
            flush_paragraph()
            story.append(Paragraph(inline_markup(line[4:]), styles["PaperH2"]))
            continue
        if line.startswith("- [ ]"):
            flush_paragraph()
            story.append(Paragraph("[ ] " + inline_markup(line[5:].strip()), styles["PaperSmall"]))
            continue
        if line.startswith("- "):
            flush_paragraph()
            story.append(Paragraph("• " + inline_markup(line[2:]), styles["PaperSmall"]))
            continue
        if re.match(r"^\d+\.\s", line):
            flush_paragraph()
            story.append(Paragraph(inline_markup(line), styles["PaperSmall"]))
            continue
        paragraph_lines.append(line)
    flush_paragraph()
    return story, styles


def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#dbe7f3"))
    canvas.line(20 * mm, 16 * mm, A4[0] - 20 * mm, 16 * mm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#526477"))
    canvas.drawString(20 * mm, 10 * mm, "PolicyLens academic draft — verify before submission")
    canvas.drawRightString(A4[0] - 20 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def write_pdf(source: str, destination: str):
    story, _ = build_story(ROOT / source)
    path = ROOT / destination
    doc = BaseDocTemplate(
        str(path), pagesize=A4,
        leftMargin=22 * mm, rightMargin=22 * mm,
        topMargin=20 * mm, bottomMargin=22 * mm,
        title="PolicyLens Academic Submission Draft",
        author="[Student name]",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="main")
    doc.addPageTemplates([PageTemplate(id="content", frames=frame, onPage=footer)])
    doc.build(story)
    print(path)


if __name__ == "__main__":
    write_pdf("research_paper.md", "research_paper_draft.pdf")
    write_pdf("references.md", "base_and_reference_papers_list.pdf")
    write_pdf("submission_evidence_template.md", "submission_evidence_checklist.pdf")
