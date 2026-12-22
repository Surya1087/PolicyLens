"""Policy-scoped BM25 and weighted reciprocal rank fusion, with no extra model."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from heapq import nlargest

from .models import Chunk, PolicyLensError

_STOP = frozenset("""
a an and are as at be by can do does for from how i in is it of on or that the
this to under what when where which with my me tell about there brochure policy
relevant terms conditions related clinical
""".split())


def tokens(text: str) -> list[str]:
    # Retain section numbers, percentages and Indian/Western digit grouping.
    text = re.sub(r"(?<=\d),(?=\d)", "", text.casefold())
    return [t for t in re.findall(r"\d+(?:\.\d+)*%?|[^\W\d_]+", text) if t not in _STOP]


class BM25:
    def __init__(self, policy_id: str, chunks: list[Chunk]):
        self.chunks = tuple(chunks)
        self.postings = defaultdict(list)
        self.lengths = []
        for index, chunk in enumerate(chunks):
            if chunk.policy_id != policy_id:
                raise PolicyLensError("Unexpected policy in keyword index")
            words = tokens(chunk.text)
            self.lengths.append(len(words))
            for term, count in Counter(words).items():
                self.postings[term].append((index, count))
        self.average = sum(self.lengths) / max(len(chunks), 1) or 1.0

    def search(self, query: str, k: int) -> list[Chunk]:
        scores = defaultdict(float)
        k1, b = 1.5, 0.75
        for term in dict.fromkeys(tokens(query)):
            hits = self.postings.get(term, ())
            idf = math.log1p((len(self.chunks) - len(hits) + 0.5) / (len(hits) + 0.5))
            for index, count in hits:
                norm = 1 - b + b * self.lengths[index] / self.average
                scores[index] += idf * count * (k1 + 1) / (count + k1 * norm)
        return [self.chunks[i] for i in nlargest(k, scores, key=scores.get)]


def fuse(dense: list[Chunk], lexical: list[Chunk], k: int) -> list[Chunk]:
    """Reward overlap while preserving semantic order on ties."""
    scores = defaultdict(float)
    chunks = {}
    for ranking, weight in ((dense, 1.0), (lexical, 0.7)):
        for rank, chunk in enumerate(ranking, 1):
            chunks.setdefault(chunk.id, chunk)
            scores[chunk.id] += weight / (4 + rank)
    selected = nlargest(k, scores, key=scores.get)
    # Shared mediocre ranks can crowd out the best hit of either retriever.
    # Preserve both leads when there is room, without changing the RRF order.
    if k >= 2 and dense and lexical:
        leads = (dense[0].id, lexical[0].id)
        for lead in leads:
            if lead not in selected:
                last = next(i for i in reversed(range(len(selected))) if selected[i] not in leads)
                selected.pop(last)
                selected.append(lead)
    return [chunks[cid] for cid in selected]
