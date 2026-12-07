from __future__ import annotations

import json
import re
from typing import Any, Iterable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from llm import OllamaClient
from rag.models import Chunk, PolicyLensError


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Citation(StrictModel):
    id: str
    quote: str = Field(min_length=1, max_length=1500)


class Fact(StrictModel):
    statement: str = Field(min_length=1, max_length=400)
    citations: list[Citation] = Field(min_length=1, max_length=2)


class FactResponse(StrictModel):
    items: list[Fact] = Field(max_length=30)


SummaryTopic = Literal[
    "Coverage and benefits",
    "Costs and limits",
    "Exclusions and waiting periods",
    "Claims and next steps",
    "Policy details",
]


class SummaryCitation(StrictModel):
    id: str
    quote: str = Field(min_length=1, max_length=300)


class SummaryFact(Fact):
    statement: str = Field(min_length=1, max_length=240)
    citations: list[SummaryCitation] = Field(min_length=1, max_length=1)
    topic: SummaryTopic


class SummaryResponse(StrictModel):
    items: list[SummaryFact] = Field(max_length=3)


def llm_or_default(llm: Any | None) -> Any:
    return llm if llm is not None else OllamaClient()


def chunk_dict(chunk: Chunk) -> dict:
    return {
        "id": chunk.id,
        "policy_id": chunk.policy_id,
        "text": chunk.text,
        "page": chunk.page,
        "section": chunk.section,
        "source": chunk.source,
    }


def unique_chunks(chunks: Iterable[Chunk]) -> list[Chunk]:
    seen: set[str] = set()
    result: list[Chunk] = []
    for chunk in chunks:
        if chunk.id not in seen:
            seen.add(chunk.id)
            result.append(chunk)
    return result


def limit_context(chunks: Iterable[Chunk], *, max_chunks: int = 8, max_chars: int = 16000) -> list[Chunk]:
    """Keep prompts below provider request limits while preserving retrieval order."""
    selected: list[Chunk] = []
    total = 0
    for chunk in chunks:
        if len(selected) >= max_chunks:
            break
        remaining = max_chars - total
        if remaining <= 0:
            break
        text = chunk.text if len(chunk.text) <= remaining else chunk.text[:remaining].rsplit(" ", 1)[0]
        if not text.strip():
            break
        selected.append(chunk if text == chunk.text else Chunk(chunk.id, chunk.policy_id, text, chunk.page, chunk.section, chunk.source))
        total += len(text)
    return selected


def excerpts(chunks: Iterable[Chunk], labels: dict[str, str] | None = None) -> str:
    sections = []
    for chunk in chunks:
        label = labels.get(chunk.id, "") if labels else ""
        sections.append(
            f'<excerpt id="{chunk.id}" policy="{label}" page="{chunk.page}" section="{chunk.section}">\n'
            f"{chunk.text}\n</excerpt>"
        )
    return "\n\n".join(sections)


def model_call(llm: Any, model: type[StrictModel], system: str, user: str) -> StrictModel:
    raw = llm.complete_json(system, user, model.model_json_schema())
    try:
        return model.model_validate(raw)
    except ValidationError as exc:
        raise PolicyLensError("AI response did not match the required structure.") from exc


def validate_facts(items: list[Fact], chunks: Iterable[Chunk]) -> tuple[list[Fact], list[str], list[Chunk]]:
    by_id = {chunk.id: chunk for chunk in chunks}
    valid: list[Fact] = []
    warnings: list[str] = []
    used: dict[str, Chunk] = {}
    for item in items:
        item_ok = bool(item.statement.strip())
        cited_text: list[str] = []
        for citation in item.citations:
            chunk = by_id.get(citation.id)
            quote = citation.quote.strip()
            if chunk is None or not quote or _normalize(quote) not in _normalize(chunk.text):
                item_ok = False
                break
            cited_text.append(quote)
        if item_ok and not _numbers_match(item.statement, cited_text):
            item_ok = False
        if not item_ok:
            warnings.append("An unsupported generated statement was removed.")
            continue
        valid.append(item)
        for citation in item.citations:
            used[citation.id] = by_id[citation.id]
    return valid, warnings, list(used.values())


def render_facts(items: Iterable[Fact]) -> str:
    lines: list[str] = []
    current_topic = None
    for item in items:
        topic = getattr(item, "topic", None)
        if topic and topic != current_topic:
            lines.append(f"### {topic}")
            current_topic = topic
        lines.append(f"- {item.statement} " + " ".join(f"[{c.id}]" for c in item.citations))
    return "\n".join(lines)


def fact_result(items: list[Fact], chunks: Iterable[Chunk], *, empty: str, extras: dict | None = None, retrieved: Iterable[Chunk] | None = None) -> dict:
    chunk_list = list(chunks)
    valid, warnings, used = validate_facts(items, chunk_list)
    result = {
        "answer": render_facts(valid) if valid else empty,
        "sources": [chunk_dict(chunk) for chunk in used],
        "retrieved_contexts": [chunk_dict(chunk) for chunk in unique_chunks(retrieved if retrieved is not None else chunk_list)],
    }
    if warnings:
        result["warnings"] = warnings
    if extras:
        result.update(extras)
    return result


def evidence_confidence(chunks: Iterable[Chunk], *, query: str = "") -> dict:
    """Return conservative local evidence metadata without claiming model certainty."""
    context = list(unique_chunks(chunks))
    query_terms = {term for term in re.findall(r"[A-Za-z0-9]+", query.casefold()) if len(term) > 2}
    matched_terms = {
        term
        for term in query_terms
        if any(term in chunk.text.casefold() for chunk in context)
    }
    score = 0.0
    if context:
        score += min(0.5, len(context) * 0.1)
    if query_terms:
        score += 0.5 * (len(matched_terms) / len(query_terms))
    level = "high" if score >= 0.75 else "medium" if score >= 0.45 else "low"
    return {
        "level": level,
        "score": round(score, 2),
        "retrieved_chunks": len(context),
        "matched_query_terms": len(matched_terms),
    }


def plain_language_sentence(sentence: str) -> str:
    """Translate a few common insurance phrases without changing their meaning."""
    sentence = re.sub(
        r"in the event of hospitalization of (?:the )?insured person",
        "if the insured person is hospitalized",
        sentence,
        flags=re.IGNORECASE,
    )
    sentence = re.sub(
        r"intimation should be given to the company",
        "notify the insurer",
        sentence,
        flags=re.IGNORECASE,
    )
    sentence = re.sub(
        r"however,\s*within\s+(\d+)\s*hrs?\s+from the time of admission",
        r"but no later than \1 hours after admission",
        sentence,
        flags=re.IGNORECASE,
    )
    sentence = re.sub(r"\bhrs?\b", "hours", sentence, flags=re.IGNORECASE)
    return sentence


_ANSWER_STOP_WORDS = {
    "about", "after", "all", "am", "an", "and", "are", "as", "at", "be", "been",
    "before", "can", "does", "for", "from", "how", "in", "is", "it", "me", "of",
    "on", "or", "please", "policy", "tell", "that", "the", "this", "to", "was",
    "what", "when", "where", "which", "who", "why", "with", "would",
}
_BOILERPLATE_TERMS = (
    "in witness whereof", "authorized signatory", "authorised signatory",
    "registered office", "corporate office", "toll free", "website:", "cin :",
    "entered by", "approved by", "proposal form", "nominee", "appointee",
    "dishonor of premium", "dishonour of premium", "void abinitio",
    "void ab initio", "sector classification", "relationship with nominee",
)


def evidence_sentences(text: str) -> list[str]:
    """Split retrieved text into displayable passages, excluding common PDF boilerplate."""
    candidates = re.split(r"(?<=[.!?])\s+|\n+", text)
    sentences = []
    for candidate in candidates:
        sentence = re.sub(r"\s+", " ", candidate).strip(" \t\r\n-:;")
        lowered = sentence.casefold()
        if not 20 <= len(sentence) <= 500 or not re.search(r"[A-Za-z]{3}", sentence):
            continue
        if any(term in lowered for term in _BOILERPLATE_TERMS):
            continue
        sentences.append(sentence)
    return sentences


def query_terms(query: str) -> set[str]:
    terms = set()
    for term in re.findall(r"[a-z0-9]+", query.casefold()):
        if len(term) <= 2 or term in _ANSWER_STOP_WORDS:
            continue
        terms.add(term)
        if term.endswith("ies") and len(term) > 4:
            terms.add(term[:-3] + "y")
        elif term.endswith("s") and not term.endswith(("ss", "us")) and len(term) > 3:
            terms.add(term[:-1])
    return terms


def sentence_match_score(sentence: str, terms: set[str]) -> int:
    lowered = sentence.casefold()
    return sum(bool(re.search(rf"\b{re.escape(term)}\b", lowered)) for term in terms)


def extractive_result(
    chunks: Iterable[Chunk],
    *,
    answer: str,
    empty: str,
    extras: dict | None = None,
    retrieved: Iterable[Chunk] | None = None,
) -> dict:
    """Build an answer from exact retrieved policy text without any generation model."""
    chunk_list = list(chunks)
    result = {
        "answer": answer or empty,
        "sources": [chunk_dict(chunk) for chunk in chunk_list],
        "retrieved_contexts": [
            chunk_dict(chunk)
            for chunk in unique_chunks(retrieved if retrieved is not None else chunk_list)
        ],
    }
    if extras:
        result.update(extras)
    return result


def json_user(instruction: str, chunks: Iterable[Chunk], **context: Any) -> str:
    return instruction + "\nCONTEXT:\n" + json.dumps(context, ensure_ascii=False) + "\nEXCERPTS:\n" + excerpts(chunks)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def _numbers_match(statement: str, cited_text: Iterable[str]) -> bool:
    """Conservative numeric consistency check for generated statements."""
    statement_numbers = re.findall(r"(?<!\w)\d+(?:,\d{3})*(?:\.\d+)?%?(?!\w)", statement)
    if not statement_numbers:
        return True
    evidence = " ".join(cited_text).casefold()
    normalized_numbers = {
        number.replace(",", "").casefold()
        for number in statement_numbers
    }
    evidence_numbers = {
        number.replace(",", "").casefold()
        for number in re.findall(r"(?<!\w)\d+(?:,\d{3})*(?:\.\d+)?%?(?!\w)", evidence)
    }
    return normalized_numbers.issubset(evidence_numbers)
