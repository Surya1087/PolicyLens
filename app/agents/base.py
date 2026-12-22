from __future__ import annotations

from dataclasses import replace
import json
import re
from typing import Any, Iterable

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from llm import GroqClient
from rag.models import Chunk, PolicyLensError


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Citation(StrictModel):
    id: str
    quote: str = Field(min_length=1, max_length=1500)


class Fact(StrictModel):
    statement: str
    citations: list[Citation] = Field(min_length=1)


class FactResponse(StrictModel):
    items: list[Fact] = Field(max_length=30)


def llm_or_default(llm: Any | None) -> Any:
    return llm if llm is not None else GroqClient()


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
    """Keep whole passages. Never cut off a condition just to fill a prompt."""
    selected: list[Chunk] = []
    remaining = max_chars
    seen = set()
    for chunk in chunks:
        if len(selected) >= max_chunks:
            break
        key = (chunk.policy_id, chunk.page, " ".join(chunk.text.split()))
        if not key[2] or key in seen or len(chunk.text) > remaining:
            continue
        seen.add(key)
        selected.append(chunk)
        remaining -= len(chunk.text)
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
        for citation in item.citations:
            chunk = by_id.get(citation.id)
            quote = citation.quote.strip()
            if chunk is None or not quote or _normalize(quote) not in _normalize(chunk.text):
                item_ok = False
                break
        if item_ok and _obvious_conflict(item):
            item_ok = False
        if not item_ok:
            warnings.append("An unsupported generated statement was removed.")
            continue
        valid.append(item)
        for citation in item.citations:
            used[citation.id] = by_id[citation.id]
    return valid, warnings, list(used.values())


def render_facts(items: Iterable[Fact]) -> str:
    return "\n".join(f"- {item.statement} " + " ".join(f"[{c.id}]" for c in item.citations) for item in items)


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


def evidence_call(llm, model, system, instruction, chunks, *, labels=None, **context):
    """Short prompt-only IDs save space. Restore durable IDs before validation."""
    ids = {chunk.id for chunk in chunks}
    aliases = {}
    compact = []
    short_labels = {}
    for i, chunk in enumerate(chunks, 1):
        alias = f"E{i}"
        if alias in ids:
            alias = chunk.id
        aliases[alias] = chunk.id
        compact.append(replace(chunk, id=alias))
        if labels:
            short_labels[alias] = labels[chunk.id]
    if context:
        instruction += "\nCONTEXT:\n" + json.dumps(context, ensure_ascii=False)
    prompt = instruction + "\nEXCERPTS:\n" + excerpts(compact, short_labels)
    response = model_call(llm, model, system, prompt)
    groups = response.items if isinstance(response, FactResponse) else response.selections
    for item in groups:
        for citation in item.citations:
            citation.id = aliases.get(citation.id, citation.id)
    return response


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def facet_context(pipeline, policy_id, facets, *, k=4, count=8, chars=14000):
    """Give each facet a first choice before taking second choices."""
    groups = [list(pipeline.retrieve(policy_id, facet, k=k)) for facet in facets]
    ordered, seen = [], set()
    while len(ordered) < count:
        before = len(ordered)
        for group in groups:
            while group:
                chunk = group.pop(0)
                if chunk.id not in seen:
                    ordered.append(chunk)
                    seen.add(chunk.id)
                    break
        if len(ordered) == before:
            break
    return limit_context(ordered, max_chunks=count, max_chars=chars)


def _obvious_conflict(item: Fact) -> bool:
    """Conservative surface checks only. Passing does not establish entailment."""
    statement = _normalize(item.statement)
    evidence = " ".join(_normalize(c.quote) for c in item.citations)
    number = r"\d+(?:,\d+)*(?:\.\d+)?%?"
    def values(text):
        return {v.replace(",", "") for v in re.findall(number, text)}
    if values(statement) - values(evidence):
        return True
    negative = r"\b(?:excluded|not covered|not included|not payable)\b"
    positive = r"\b(?:is|are|shall be|will be) (?:covered|included|payable)\b"
    return bool((re.search(positive, statement) and re.search(negative, evidence))
                or (re.search(negative, statement) and re.search(positive, evidence)))
