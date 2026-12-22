"""Page-local chunking that never loses physical-page provenance."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from config.constants import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE

from .models import Chunk, Page, PolicyLensError

_HEADING_RE = re.compile(r"^(?:\d+(?:\.\d+)*[.)]?\s+)?[A-Z][A-Za-z0-9 &'(),/\-]{2,80}:?$")


def _section_for(text: str) -> str:
    for line in text.splitlines()[:5]:
        candidate = " ".join(line.split()).strip()
        if candidate and _HEADING_RE.fullmatch(candidate) and len(candidate.split()) <= 12:
            return candidate.rstrip(":")
    return ""


@dataclass(frozen=True)
class TokenBudget:
    count: Callable[[str], int]
    limit: int

    def fit(self, text: str, overlap: int) -> Iterator[str]:
        """Bisect only overflowing spans. Recheck both exact substrings."""
        if self.count(text) <= self.limit:
            yield text
            return
        if len(text) < 2 or self.limit <= self.count(""):
            raise PolicyLensError("Embedding token budget is too small for this document.")
        mid = len(text) // 2
        radius = len(text) // 6
        # Prefer clause and word boundaries without creating tiny trailing chunks.
        for pattern in (r"\n+", r"(?<=[.;!?])\s+", r"\s+"):
            boundaries = [m.end() for m in re.finditer(pattern, text)
                          if abs(m.end() - mid) <= radius]
            if boundaries:
                mid = min(boundaries, key=lambda pos: abs(pos - mid))
                break
        # Bound overlap on dense text and guarantee both children shrink.
        padding = min(overlap // 2, len(text) // 8)
        left_end, right_start = mid + padding, mid - padding
        if text[mid - 1].isspace():
            # Only extend a clean split by complete words.
            while left_end > mid and not text[left_end].isspace():
                left_end -= 1
            while right_start < mid and not text[right_start - 1].isspace():
                right_start += 1
        for part in (text[:left_end], text[right_start:]):
            if part.strip():
                yield from self.fit(part.strip(), overlap)


def split_pages(
    pages: list[Page],
    policy_id: str,
    source: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    budget: TokenBudget | None = None,
) -> list[Chunk]:
    """Split each page independently using LangChain's recursive splitter."""

    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise PolicyLensError("Invalid chunk size or overlap")
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError as exc:  # pragma: no cover - environment configuration
        raise PolicyLensError("Chunking support is unavailable; install langchain-text-splitters") from exc

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        keep_separator=True,
    )
    chunks: list[Chunk] = []
    for page in pages:
        if not page.text.strip():
            continue
        pieces = splitter.split_text(page.text)
        if budget:
            pieces = [part for piece in pieces for part in budget.fit(piece, chunk_overlap)]
        for ordinal, text in enumerate(pieces):
            clean_text = text.strip()
            if not clean_text:
                continue
            digest = hashlib.sha256(clean_text.encode("utf-8")).hexdigest()[:16]
            chunk_id = f"{policy_id}:p{page.page}:c{ordinal}:{digest}"
            chunks.append(
                Chunk(
                    id=chunk_id,
                    policy_id=policy_id,
                    text=clean_text,
                    page=page.page,
                    section=_section_for(clean_text),
                    source=source,
                )
            )
    return chunks
